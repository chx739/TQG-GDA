"""H-only graph pairing, complete global freeze, and independent score publication."""
import csv
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cela.artifacts import digest, read_json, write_json
from cela.metrics import metrics
from legacy.s2_20261126.scripts import fixed_score as score


def logp(odds):
    odds = np.array(odds)
    return np.column_stack([-np.logaddexp(0, odds), -np.logaddexp(0, -odds)])


class PairTests(unittest.TestCase):
    def test_paired_graph_draws_corrected_counts_failed_method_and_single_class(self):
        ids = [9, 8, 0, 4, 6]
        truth = np.array([1, 1, 1, 0, 1])
        z = logp([0., -1000., 0., .4, 1.])
        a, b = np.roll(z, 1, axis=0), z
        scores = dict.fromkeys(score.METHODS, b)
        scores['structural_only'] = a
        del scores['prior_calibrated']
        missing = {'prior_calibrated':'fit_failed (solver_stopped)'}
        samples, seed = 77, 3410
        rows, contrasts = score.evaluate_direction(dict(seed=seed), ids, truth, scores, missing, samples)
        self.assertEqual((len(rows), len(contrasts)), (6, 11))
        failed = next(r for r in contrasts if r['left'] == 'prior_calibrated')
        self.assertEqual(failed['status'], 'missing')
        self.assertIsNone(failed['accuracy_valid_draws'])
        pair = next(r for r in contrasts if (r['left'],r['right']) == ('structural_only','zero'))
        draws = np.random.default_rng(seed).integers(len(ids), size=(samples, len(ids)))
        deltas = {k:[] for k in score.METRICS}
        for ix in draws:
            u, v = [metrics(np.exp(x[ix]), truth[ix], log_probabilities=x[ix]) for x in (a, b)]
            for field in score.METRICS:
                key = 'balanced_accuracy' if field == 'ba' else field
                if u[key] is not None:
                    deltas[field].append((1 if field == 'nll' else 100)*(u[key]-v[key]))
        for field, values in deltas.items():
            self.assertEqual(pair[field+'_valid_draws'], len(values))
            np.testing.assert_allclose([pair[field+'_ci_low'], pair[field+'_ci_high']], np.quantile(values, [.025, .975]),
                                       atol=1e-10)
        natural = [x.argmax(1) for x in (a, b)]
        q = sum(natural[0])
        top_q = []
        for x in (a, b):
            act = np.zeros(len(ids), dtype=int)
            act[np.lexsort((ids, x[:,0]-x[:,1]))[:q]] = 1
            top_q.append(act)
        for prefix, (left, right) in [('', natural), ('same_', top_q)]:
            self.assertEqual(pair[prefix+'corrected'], ((left == truth) & (right != truth)).sum())
            self.assertEqual(pair[prefix+'harmed'], ((right == truth) & (left != truth)).sum())
        _, one_class = score.evaluate_direction(dict(seed=seed), ids, np.zeros_like(truth), scores, missing, samples)
        for row in one_class:
            if row['status'] == 'complete':
                self.assertEqual(row['ba_valid_draws'], 0)
                self.assertIsNone(row['auroc_ci_high'])
                self.assertIsNone(row['auroc_delta'])


class FreezeTests(unittest.TestCase):
    def test_full_five_seed_grid_freeze_grant_integrity_recovery_and_report(self):
        # All data, predictions and source receipts here are synthetic.
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = run/'fixture.json'
            plan = dict(settings={s:dict(dataset='fixture', split=s) for s in ('node','edge')},
                        domains=list(range(4)), seeds=list(range(3405, 3410)), profile='smoke',
                        protocol='fixture', score_bootstrap_samples=19, cela=dict(bootstrap_samples=2))
            write_json(config, plan)
            write_json(run/'protocol.json', {'fixture':True})
            write_json(run/'inputs/inputs.json', {'fixture':True})
            common = dict(config_sha256=digest(config), protocol_sha256=digest(run/'protocol.json'),
                          inputs_sha256=digest(run/'inputs/inputs.json'))
            rosters, targets, source_records = {}, {}, {}
            for setting in plan['settings']:
                domains = {str(t):list(range(5*t, 5*t+5)) for t in plan['domains']}
                write_json(run/'inputs'/setting/'domains.json', domains)
                for tag, ids in domains.items():
                    target = int(tag)
                    # Different H sets in each partition: test raw-ID deduplication as well.
                    h = ids[1:4] if setting == 'node' else ids[2:5]
                    a = [i for i in ids if i not in h]
                    rosters[setting, target] = a, h
                    path = run/'inputs'/setting/f't{target}.json'
                    write_json(path, dict(roles=dict(A=a, H=h)))
                    targets[setting, target] = dict(data=dict(manifest=str(path)))
                for source, seed in product(plan['domains'], plan['seeds']):
                    ids = domains[str(source)]
                    base = score.fixed_run.source_dir(run, setting, source, seed)
                    path = run/'inputs'/setting/f's{source}-{seed}.json'
                    write_json(path, dict(roles=dict(train=ids[:3], val=ids[3:]), class_values=[0,1]))
                    for file in ('cela/source.pt', 'gin_ce/source.pt', 'gin_ce/history.json', 'cela/history.json',
                                 'cela/latest.pt', 'lineage.json'):
                        write_json(base/file, {})
                    src = dict(common, setting=setting, source=source, seed=seed, source_manifest_sha256=digest(path),
                               train_ids=list(map(str,ids[:3])), val_ids=list(map(str,ids[3:])), class_values=[0,1],
                               sources={m:digest(base/m/'source.pt') for m in ('gin_ce','cela')},
                               history_sha256={m:digest(base/m/'history.json') for m in ('gin_ce','cela')},
                               lineage_sha256=digest(base/'lineage.json'))
                    source_records[setting, source, seed] = src, dict(data=dict(manifest=str(path)))
                    for target in plan['domains']:
                        if target == source:
                            continue
                        a, h = rosters[setting, target]
                        out = score.fixed_run.direction_dir(run, setting, source, target, seed)
                        role_sha = digest(targets[setting,target]['data']['manifest'])
                        opts = score.Settings(**(plan['cela'] | dict(seed=seed)))
                        fid = f'{setting}/s{source}-t{target}/seed-{seed}/fixed'
                        shared = dict(src, fit_id=fid, protocol=score.PROTOCOL, version=1, role_sha256=role_sha,
                                      target=target, split=setting, dataset='fixture', ids=list(map(str,a)),
                                      prediction_ids=list(map(str,h)), adapt_orders=opts.adapt_orders,
                                      inference_orders=opts.inference_orders, graph_bootstrap_samples=opts.bootstrap_samples)
                        statuses = dict.fromkeys(score.METHODS[1:], 'fitted')
                        if seed == 3405 and source == 0 and target == 1:
                            statuses['prior_calibrated'] = 'fit_failed'
                        modes = tuple(m for m, status in statuses.items() if status == 'fitted')
                        solver = 'solver_stopped' if 'prior_calibrated' not in modes else 'root_converged'
                        diag = dict(mode_status=statuses, structure=dict(status='gradient_converged'),
                                    prior_only=dict(status='root_converged'), prior_calibrated=dict(status=solver))
                        write_json(out/'adaptation.json', dict(shared, kind='s2-fixed-adaptation', diagnostics=diag,
                                                               modes=dict.fromkeys(modes, {}), mode_status=statuses))
                        fit_sha = digest(out/'adaptation.json')
                        write_json(out/'adaptation-freeze.json', dict(kind='s2-fixed-fit-freeze', version=1,
                                   fit_id=fid, role_sha256=role_sha, adaptation_sha256=fit_sha))
                        records = []
                        for gid in h:
                            z = logp([gid%3 - 1])[0]
                            methods = ('gin_ce', *modes)
                            records.append(dict(id=str(gid), fit_id=fid, order_sha256='a'*64,
                                log_probability=dict.fromkeys(methods, z.tolist()), decisions=dict.fromkeys(methods, int(z.argmax())),
                                order_sd=dict.fromkeys(modes,[0.,0.]), likelihood_weighted_probability=dict.fromkeys(modes,np.exp(z).tolist()),
                                likelihood_weighted_log_probability=dict.fromkeys(modes,z.tolist()), native_zero_max_abs_logp_difference=0.))
                        pred = dict(shared, kind='s2-fixed-predictions', records=records, native_zero_checked=len(h),
                                    native_zero_max_abs_logp_difference=0., mode_status=statuses, adaptation_sha256=fit_sha)
                        write_json(out/'predictions.json', pred)
                        write_json(out/'direction.json', dict(shared, kind='s2-fixed-direction', adaptation_sha256=fit_sha,
                                   predictions_sha256=digest(out/'predictions.json')))

            self.enterContext(patch.object(score.fixed_protocol, 'check', return_value=plan))
            self.enterContext(patch.object(score.fixed_inputs, 'verify_inputs'))
            self.enterContext(patch.object(score.fixed_inputs, 'target_config', side_effect=lambda r,c,s,t: targets[s,t]))
            self.enterContext(patch.object(score.fixed_inputs, 'target_ids', side_effect=lambda r,s,t: rosters[s,t][1]))
            def source_config(r, c, s, d, seed, *, source_labels):
                self.assertFalse(source_labels)
                return source_records[s,d,seed][1]
            self.enterContext(patch.object(score.fixed_inputs, 'source_config', side_effect=source_config))
            self.enterContext(patch.object(score.fixed_run, 'verify_source', side_effect=lambda r,c,s,d,j:source_records[s,d,j][0]))
            self.enterContext(patch.object(score.fixed_run, 'available_modes', side_effect=lambda fit,opts:tuple(fit['modes'])))
            reads = []
            @contextmanager
            def reader(r,c,sha):
                self.assertEqual(digest(r/'FROZEN.json'), sha)
                frozen, directions, statuses = score.collect(r, c, plan)
                self.assertEqual(read_json(r/'FROZEN.json'), frozen)
                def labels(s,t,ids,classes):
                    self.assertEqual(ids, rosters[s,t][1])
                    self.assertEqual(classes, [0,1])
                    reads.append((s,t))
                    return [i%2 for i in ids]
                yield labels, directions, statuses
            self.enterContext(patch.object(score.fixed_inputs, 'evaluation_reader', side_effect=reader))
            def phase(name, sha=None):
                return score.execute(name, run, config, sha)
            path = out/'predictions.json'
            data = path.read_bytes()
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                phase('freeze')
            self.assertFalse((run/'FROZEN.json').exists())
            with self.assertRaises(FileNotFoundError):
                phase('score', 'wrong')
            path.write_bytes(data)
            # Even a resealed prediction cannot claim a graph from A as an H prediction.
            receipt_path = out/'direction.json'
            old_receipt = receipt_path.read_bytes()
            forged = read_json(path)
            forged['records'][0]['id'] = str(a[0])
            path.unlink()
            write_json(path, forged)
            receipt = read_json(receipt_path) | dict(predictions_sha256=digest(path))
            receipt_path.unlink()
            write_json(receipt_path, receipt)
            with self.assertRaisesRegex(ValueError, 'incorrect H IDs'):
                phase('freeze')
            path.write_bytes(data)
            receipt_path.write_bytes(old_receipt)
            sha = phase('freeze')
            with self.assertRaisesRegex(ValueError, 'unrecognized freeze'):
                phase('score', 'wrong')
            self.assertEqual(reads, [])
            with patch.object(score, 'publish', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    phase('score', sha)
            self.assertEqual(set(reads), set(rosters))
            status = phase('score', sha)
            self.assertEqual(status, phase('score', sha))
            self.assertEqual(status, phase('report'))
            self.assertEqual(status, phase('verify'))
            self.assertEqual(len(reads), 8)
            self.assertEqual([status[k] for k in ('units','fits','fit_applications','metrics','contrasts',
                        'metric_summaries','contrast_summaries')], [120,120,720,720,1320,216,396])
            self.assertEqual((status['unique_heldout_graphs'], status['setting_heldout_graphs'], status['evaluation_slots']),
                             (16,24,360))
            report = (run/'report.md').read_text()
            self.assertIn('工程验收', report)
            self.assertIn('16 张 H 图', report)
            paired = run/'score/paired.csv'
            original = paired.read_bytes()
            with paired.open(newline='') as stream:
                records = list(csv.DictReader(stream))
            frozen = read_json(run/'FROZEN.json')
            def replace(fields, rows):
                with paired.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fields, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(rows)
            fields = list(records[0])
            replace([k for k in fields if k != 'nll_valid_draws'], records)
            with self.assertRaisesRegex(ValueError, 'invalid columns'):
                score.verify_tables(run/'score', plan, frozen)
            replace(fields, records[:-1])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.verify_tables(run/'score', plan, frozen)
            complete = next(r for r in records if r['status'] == 'complete')
            complete['same_n_positive'] = '9'
            replace(fields, records)
            with self.assertRaisesRegex(ValueError, 'corrections differ'):
                score.verify_tables(run/'score', plan, frozen)
            paired.write_bytes(original)
            with path.open('ab') as stream:
                stream.write(b' ')
            with self.assertRaisesRegex(ValueError, 'frozen artifact changed'):
                phase('verify')


if __name__ == '__main__':
    unittest.main()
