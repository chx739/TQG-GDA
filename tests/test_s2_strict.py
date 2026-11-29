"""Exercise the registered strict S2 path on disjoint synthetic TU graph roles."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cela import adaptation, pipeline, warmup
from cela.artifacts import digest, read_json, write_json
from cela.data import build_tu_index, load_task
from experiments.s1_流程验收_20261126.scripts.synthetic import make_fixture
from legacy.s2_20261126.scripts import warm_protocol, warm_run, warm_score


def toy_registration(root):
    inputs = root/'staged'
    receipt, datasets = {}, {}
    for setting, classes in warm_score.CLASSES.items():
        fixture = root/setting
        make_fixture(fixture)
        local, raw = inputs/setting, fixture/'raw'
        typed = setting == 'mutagenicity_edge'
        if not typed:
            (raw/'CELAToy_edge_labels.txt').unlink()
        manifest = read_json(fixture/'manifest.json')
        source_ids = dict(train=list(range(4)), val=list(range(4, 8)))
        hashes, directions = {}, {}
        for role, ids in source_ids.items():
            path = local/f'{role}-labels.json'
            write_json(path, {str(i): classes[i%2] for i in ids})
            hashes[path.name] = digest(path)
        for target in warm_score.TARGETS:
            start = 8 + 4*(target-1)
            ids = source_ids | dict(A=[start, start+1], H=[start+2, start+3])
            path, index = local/f'M{target}.json', local/f'M{target}-index.json'
            write_json(path, manifest | dict(roles=ids, tu_index=index.name, typed_edges=typed))
            build_tu_index(dict(dataset='CELAToy', raw_dir=raw, manifest=path), index)
            directions[str(target)] = dict(manifest_sha256=digest(path), index_sha256=digest(index))
        labels = fixture/'truth.txt'
        labels.write_text(''.join(f'{classes[i%2]}\n' for i in range(20)))
        meta = fixture/'inputs/label_records.json'
        write_json(meta, dict(path=str(labels), sha256=digest(labels), offsets=[[2*i,1] for i in range(20)],
                              mapping={str(c): i for i,c in enumerate(classes)}))
        receipt[setting] = dict(archive=str(fixture), raw_dir=str(raw), labels_sha256=hashes,
                                label_meta_sha256=digest(meta), directions=directions)
        datasets[setting] = dict(dataset='CELAToy', counts=[[4,4],[2,2],[2,2],[2,2]])
    write_json(inputs/'inputs.json', receipt)
    cfg = read_json(warm_protocol.EXPERIMENT/'configs/strict.json')
    cfg.update(gin_ce_epochs=1, datasets=datasets, inputs_sha256=digest(inputs/'inputs.json'), bootstrap_samples=18)
    cfg['cela'].update(hidden=5, blocks=2, inference_orders=3, adapt_orders=2, epochs=1, bootstrap_samples=4)
    config = root/'config.json'
    write_json(config, cfg)
    return cfg, config


class StrictS2Tests(unittest.TestCase):
    def test_strict_registration_refuses_stale_or_unmatched_runs(self):
        registry = warm_protocol.EXPERIMENT/'configs/strict.json'
        plan = read_json(registry)
        self.assertEqual((plan['gin_ce_epochs'],plan['cela']['epochs'], plan['cela']['warmup_epochs']), (100,100,0))
        self.assertEqual(plan['cela']['backbone'], 'pyg_gin')
        self.assertGreater(plan['cela']['bootstrap_samples'],0)
        self.assertEqual(plan['bootstrap_samples'],2000)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'mutagenicity_edge/cela').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'no registration'):
                warm_protocol.prepare(root, registry)
        for cfg in (dict(warmup_epochs=1), dict(bootstrap_samples=0), dict(backbone='prefix_gin'), dict(epochs=99)):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError,'Strict S2'):
                warm_protocol.protocol_record(registry, plan | dict(cela=plan['cela'] | cfg))

    def test_six_direction_strict_source_deploy_freeze_and_scores(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/'run'
            plan, config = toy_registration(root)
            self.enterContext(patch.object(warm_protocol, 'INPUTS_SHA256', plan['inputs_sha256']))
            with patch.object(warm_protocol.inputs, 'prepare', side_effect=lambda path, _: shutil.copytree(root/'staged', path)):
                warm_protocol.prepare(run, config)
                warm_protocol.prepare(run, config)
            original = adaptation._solve_prior

            def fail_optional_prior(*args):
                result, diag = original(*args)
                return result, dict(diag, status='solver_stopped', converged=False)

            for setting in plan['datasets']:
                cfg = warm_protocol.task_config(run, plan, setting, 1, source_labels=True)
                with patch.object(warmup, 'load_warmup_encoder', side_effect=AssertionError('encoder transferred')):
                    warm_run.train_sources(run, setting, cfg, 1)
                    warm_run.train_sources(run, setting, cfg, 1)
                weights = run/setting/'cela/source.pt'
                ck, model, opts = pipeline.source_model(weights, cfg)
                gin = torch.load(run/setting/'gin_ce/source.pt', map_location='cpu', weights_only=True)
                self.assertEqual(ck['initialization'], 'random')
                self.assertNotIn('warmup_sha256', ck)
                self.assertNotEqual(ck['initial_encoder_sha256'], gin['encoder_sha256'])
                for target in warm_score.TARGETS:
                    cfg = warm_protocol.task_config(run, plan, setting, target)
                    folder = run/setting/f'M{target}'
                    if setting == 'mutagenicity_edge' and target == 1:
                        def stop_before_publish(path, record):
                            if path == folder/'predictions.json':
                                raise InterruptedError
                            write_json(path, record)

                        with patch.object(warm_run, 'write_json', side_effect=stop_before_publish):
                            with self.assertRaises(InterruptedError):
                                warm_run.predict(run, setting, target, cfg, 1)
                        marker = folder/'.predict/identity.json'
                        original_marker = marker.read_bytes()
                        marker.write_text(json.dumps(read_json(marker) | dict(version=1)))
                        with self.assertRaisesRegex(ValueError, 'differs from the replay'):
                            warm_run.predict(run, setting, target, cfg, 1)
                        marker.write_bytes(original_marker)
                        with patch.object(warm_run.deploy, 'adapt', side_effect=AssertionError('refitted A')):
                            warm_run.predict(run, setting, target, cfg, 1)
                    elif setting == 'proteins_edge' and target == 3:
                        with patch.object(adaptation,'_solve_prior',side_effect=fail_optional_prior):
                            warm_run.predict(run, setting, target, cfg, 1)
                    else:
                        warm_run.predict(run, setting, target, cfg, 1)
                    fit = read_json(folder/'adaptation.json')
                    predictions = read_json(folder/'predictions.json')
                    self.assertEqual(predictions['version'], 2)
                    self.assertEqual(fit['graph_bootstrap_samples'], 4)
                    self.assertEqual(predictions['inference_orders'], 3)
                    graphs = load_task(cfg['data'], roles=('H',), preprocessing=ck['preprocessing']).graphs['H']
                    with torch.no_grad():
                        for graph, row in zip(graphs, predictions['records'], strict=True):
                            traces = [model.trace(graph, o) for o in pipeline.orders(graph, opts.seed, 'predict', 3)]
                            self.assertEqual(set(row['order_sd']), set(fit['modes']))
                            for name, mode in fit['modes'].items():
                                eta = torch.tensor(mode['eta'], dtype=torch.float64)
                                components = torch.tensor(mode['components'])
                                bias = torch.tensor(mode['nu'], dtype=torch.float64)
                                joint = torch.stack([(tr.prior_logits.double()+bias).log_softmax(0)
                                                     + pipeline.edge_log_probs(tr, eta, components).sum(0) for tr in traces])
                                post = joint.softmax(1)
                                weighted = joint.logsumexp(0).log_softmax(0)
                                expected = dict(order_sd=post.std(0,unbiased=False),
                                                likelihood_weighted_log_probability=weighted,
                                                likelihood_weighted_probability=weighted.exp())
                                for key, value in expected.items():
                                    actual = torch.tensor(row[key][name], dtype=torch.float64)
                                    torch.testing.assert_close(actual, value, rtol=0, atol=2e-14)
            strict_pred = run/'mutagenicity_edge/M1/predictions.json'
            original_bytes = strict_pred.read_bytes()
            blob = read_json(strict_pred)
            del blob['records'][0]['order_sd']['zero']
            strict_pred.write_text(json.dumps(blob))
            with patch.object(warm_score.inputs, 'score_labels', side_effect=AssertionError('premature truth access')):
                with self.assertRaisesRegex(ValueError,'order sensitivity roster'):
                    warm_score.execute('freeze', run, config)
                strict_pred.write_bytes(original_bytes)
                adapt_path = strict_pred.with_name('adaptation.json')
                original_fit = adapt_path.read_bytes()
                fit = read_json(adapt_path)
                fit['diagnostics']['structure']['graph_bootstrap']['valid_samples'] += 1
                adapt_path.write_text(json.dumps(fit))
                with self.assertRaisesRegex(ValueError,'A graph bootstrap count'):
                    warm_score.execute('freeze', run, config)
                fit = json.loads(original_fit)
                fit['diagnostics']['structure']['graph_bootstrap']['eta_support_count'][0] += 1
                adapt_path.write_text(json.dumps(fit))
                with self.assertRaisesRegex(ValueError,'eta support count'):
                    warm_score.execute('freeze', run, config)
                for mode in warm_run.NATIVE_MODES:
                    fit = json.loads(original_fit)
                    statuses = fit['diagnostics']['mode_status']
                    statuses[mode] = 'no_calibration_information' if statuses[mode] == 'fitted' else 'fitted'
                    adapt_path.write_text(json.dumps(fit))
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError,'adaptation mode status'):
                        warm_score.execute('freeze', run, config)
                fit = json.loads(original_fit)
                fit['diagnostics']['structure']['converged'] = False
                adapt_path.write_text(json.dumps(fit))
                with self.assertRaisesRegex(ValueError,'structural solver'):
                    warm_score.execute('freeze', run, config)
                adapt_path.write_bytes(original_fit)
                sha = warm_score.execute('freeze', run, config)
            frozen = read_json(run/'FROZEN.json')
            self.assertIn(['structural_only', 'prior_only'], frozen['pairs'])
            self.assertIn(['structural_only', 'gin_ce'], frozen['pairs'])
            self.assertEqual(frozen['A_graph_bootstrap_samples'], 4)
            self.assertEqual(frozen['H_paired_bootstrap_samples'], 18)
            self.assertEqual(frozen['mode_status']['proteins_edge/M3']['prior_only'], 'fit_failed')
            outcome = warm_score.execute('score', run, config, sha)
            self.assertEqual(outcome['metrics'], 34)
            self.assertEqual(warm_score.execute('report', run, config), outcome)
            report = (run/'report.md').read_text()
            for heading in ('随机初始化', '最大总变差', '有效重复', '每个词元的支持数', 'fit_failed', '独立 GIN-CE'):
                self.assertIn(heading, report)


if __name__ == '__main__':
    unittest.main()
