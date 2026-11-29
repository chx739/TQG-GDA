"""Independent full S2 scoring, graph pairing, failure coverage and seed aggregation."""
import csv
from contextlib import contextmanager
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cela.artifacts import digest, read_json, write_json
from cela.metrics import metrics
from legacy.s2_20261126.scripts import full_score as score
from legacy.s2_20261126.scripts import full_score_tables as tables


def log_probs(odds):
    odds = np.array(odds)
    return np.column_stack([-np.logaddexp(0., odds), -np.logaddexp(0., -odds)])


class StatisticsTests(unittest.TestCase):
    def test_same_graph_bootstrap_oracle_and_equal_counts(self):
        ids = [8, 1, 5, 0, 9]
        y = np.array([0, 0, 1, 1, 1])
        scores = {}
        for j,method in enumerate(score.METHODS):
            z = log_probs(np.roll([0, 0, -.3, 1000, -500.], j))
            for protocol in score.PROTOCOLS:
                scores[protocol,method] = z if protocol == 'crossfit' or j <= 1 else z[::-1]
        del scores['crossfit','prior_calibrated']
        n_boot, seed = 75, 123
        rows, pairs = tables.evaluate_direction(dict(seed=seed), ids, y, scores,
                                   {('crossfit','prior_calibrated'):'fold-2 fit_failed'}, n_boot)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(pairs), 28)
        missing, = [r for r in rows if r['status'] == 'missing']
        self.assertEqual(missing['reason'], 'fold-2 fit_failed')
        self.assertIsNone(missing['accuracy'])
        draws = np.random.default_rng(seed).integers(len(y), size=(n_boot,len(y)))
        for left, right in [(('crossfit','structural_only'),('crossfit','zero')),
                            (('transductive','structural_only'),('crossfit','structural_only'))]:
            row, = [r for r in pairs if (r['left_protocol'],r['left']) == left and (r['right_protocol'],r['right']) == right]
            a,b = scores[left],scores[right]
            oracle = {f:[] for f in score.METRICS}
            for ix in draws:
                m,n = [metrics(np.exp(z[ix]), y[ix], log_probabilities=z[ix]) for z in (a,b)]
                for f in oracle:
                    k = 'balanced_accuracy' if f == 'ba' else f
                    if m[k] is not None:
                        oracle[f].append((1 if f == 'nll' else 100)*(m[k]-n[k]))
            for f,values in oracle.items():
                np.testing.assert_allclose([row[f+'_ci_low'],row[f+'_ci_high']], np.quantile(values,[.025,.975]), atol=1e-10)
                self.assertEqual(row[f+'_valid_draws'],len(values))
            q = a.argmax(1).sum()
            actions = []
            for z in (a,b):
                action = np.zeros(len(y), dtype=int)
                action[np.lexsort((ids,z[:,0]-z[:,1]))[:q]] = 1
                actions.append(action)
            for (cand, ref), prefix in [((a.argmax(1),b.argmax(1)),''), (actions,'same_')]:
                self.assertEqual(row[prefix+'corrected'], ((cand == y) & (ref != y)).sum())
                self.assertEqual(row[prefix+'harmed'], ((cand != y) & (ref == y)).sum())

    def test_require_every_seed_and_direction_for_macro(self):
        seeds = [3405,3406,3407,3408,3409]
        plan = dict(seeds=seeds, domains=list(range(4)))
        rows = []
        for seed_index,seed in enumerate(seeds):
            for s in range(4):
                for t in range(4):
                    if s != t:
                        rows.append(dict(setting='fixture', protocol='crossfit', method='x', source=s, target=t,
                                         seed=seed, status='complete', accuracy=s*.1 + t*.01 + seed_index*.001))
        def summary():
            return tables.summarize(rows, ('protocol','method'), ('accuracy',), plan)
        by_level = summary()
        whole, = [r for r in by_level if r['level'] == 'directions_then_seeds']
        self.assertAlmostEqual(whole['accuracy'], .167)
        self.assertAlmostEqual(whole['accuracy_sd'], stdev([i*.001 for i in range(5)]))
        direction, = [r for r in by_level if r['source'] == 0 and r['target'] == 1]
        self.assertAlmostEqual(direction['accuracy'], .012)
        rows[0].update(status='missing', accuracy=None)
        whole, = [r for r in summary() if r['level'] == 'directions_then_seeds']
        self.assertEqual(whole['complete'], 4)
        self.assertIsNone(whole['accuracy'])
        rows.pop()
        with self.assertRaisesRegex(ValueError, 'incomplete registered group'):
            summary()


class DirectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.opts = dict(cela=dict(inference_orders=3,adapt_orders=2,bootstrap_samples=2))
        self.identity = dict(setting='small',source=0,target=1,seed=3405)
        self.source = dict(class_values=[0,1])
        ids = [4, 2, 9, 8, 5, 7]
        assignment = {g: j % 3 for j,g in enumerate(ids)}
        folds = {}
        self.root = score.full_run.direction_dir(self.run,'small',0,1,3405)
        fits = {}
        for k in (0, 1, 2, None):
            tag = 'full' if k is None else f'fold-{k}'
            held = ids if k is None else [g for g in ids if assignment[g] == k]
            a = ids if k is None else [g for g in ids if assignment[g] != k]
            protocol = 'transductive' if k is None else 'crossfit'
            folds[tag] = protocol, k, 'role-'+tag, a, held
            fid = f'small/s0-t1/seed-3405/{tag}'
            header = self.identity | dict(fit_id=fid,role_sha256='role-'+tag, protocol=protocol, fold=k,
                                          prediction_ids=list(map(str,held)),ids=list(map(str,a)),class_values=[0,1],adapt_orders=2,
                                          inference_orders=3,graph_bootstrap_samples=2)
            statuses = dict.fromkeys(score.METHODS[1:],'fitted')
            if k == 2:
                statuses['prior_calibrated'] = 'fit_failed'
            modes = [m for m,s in statuses.items() if s == 'fitted']
            fit = self.root/tag/'adaptation.json'
            diag = dict(mode_status=statuses, structure=dict(status='gradient_converged'),
                        prior_only=dict(status='root_converged'),
                        prior_calibrated=dict(status='solver_stopped' if k == 2 else 'root_converged'))
            write_json(fit,header | dict(kind='s2-full-adaptation', version=1, mode_status=statuses,
                                         diagnostics=diag, modes=dict.fromkeys(modes,{})))
            records = []
            for gid in held:
                z = log_probs([gid%3-1])[0]
                records.append(dict(id=str(gid),fit_id=fid,fold=k,heldout_fold=assignment[gid],order_sha256='0'*64,
                                    native_zero_max_abs_logp_difference=0.,log_probability=dict.fromkeys(['gin_ce',*modes],z.tolist()),
                                    decisions=dict.fromkeys(['gin_ce',*modes],int(z.argmax())),
                                    order_sd=dict.fromkeys(modes,[0,0]),likelihood_weighted_probability=dict.fromkeys(modes,np.exp(z).tolist()),
                                    likelihood_weighted_log_probability=dict.fromkeys(modes,z.tolist())))
            path = self.root/tag/'predictions.json'
            write_json(path,header | dict(version=1,kind='s2-full-predictions',mode_status=statuses,records=records,adaptation_sha256=digest(fit),
                       native_zero_checked=len(held),native_zero_max_abs_logp_difference=0))
            fits[tag] = dict(fit_id=fid,adaptation_sha256=digest(fit),predictions_sha256=digest(path))
        self.registered = ids,assignment,folds
        write_json(self.root/'direction.json',self.identity | dict(kind='s2-full-direction',version=1,
                                                target_ids=list(map(str,ids)),fits=fits))
        self.enterContext(patch.object(score.full_run,'available_modes',side_effect=lambda fit,opts: tuple(fit['modes'])))

    def read(self):
        return score.read_direction(self.run, self.opts,'small',0,1,3405,self.registered,self.source,self.identity,digest)

    def test_reassemble_and_drop_whole_method_on_one_missing_fold(self):
        matrices, missing, status = self.read()
        self.assertEqual(missing, {('crossfit','prior_calibrated'):'fold-2 fit_failed (solver_stopped)'})
        self.assertEqual(set(matrices), {(p,m) for p in score.PROTOCOLS for m in score.METHODS} - set(missing))
        np.testing.assert_array_equal(matrices['crossfit','zero'],log_probs([i%3-1 for i in self.registered[0]]))
        self.assertEqual(len(status),24)

    def test_forged_identity_or_prediction_rejected_even_if_resealed(self):
        path, receipt = self.root/'full/predictions.json', self.root/'direction.json'
        def replace(change):
            pred = read_json(path)
            change(pred['records'][0])
            path.unlink()
            write_json(path,pred)
            ck = read_json(receipt)
            ck['fits']['full']['predictions_sha256'] = digest(path)
            receipt.unlink()
            write_json(receipt,ck)
        replace(lambda row: row.update(order_sha256='1'*64))
        with self.assertRaisesRegex(ValueError,'permutations differ'):
            self.read()
        def swap(row):
            row.update(order_sha256='0'*64)
            row['log_probability']['zero'] = log_probs([.2])[0].tolist()
            row['decisions']['zero'] = 1
        replace(swap)
        with self.assertRaisesRegex(ValueError,'zero protocol predictions differ'):
            self.read()
        replace(lambda row: row.update(heldout_fold=9))
        with self.assertRaisesRegex(ValueError,'lineage'):
            self.read()


class PublicationTests(unittest.TestCase):
    def test_freeze_grant_commit_recovery_and_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root/'config.json'
            plan = dict(settings={'small':{}}, seeds=[3405], domains=[0,1], folds=3, profile='smoke', score_bootstrap_samples=8)
            write_json(config,plan)
            pred = root/'pred.json'
            write_json(pred,{})
            z = log_probs([1,0,-1.])
            scores = {(p,m):z for p in score.PROTOCOLS for m in score.METHODS}
            directions = {('small',s,t,3405):(scores,{}) for s,t in ((0,1),(1,0))}
            frozen = dict(kind='s2-full-freeze',config_sha256=digest(config),members={'pred.json':digest(pred)},
                          unique_setting_target_graphs=6,evaluation_slots_per_protocol=6,evaluation_slots_both_protocols=12,
                          H={'small/t0':[0,1,2],'small/t1':[3,4,5]},units=2,fits=8,class_values={'small':[0,1]})
            statuses = []
            for (setting,src,target,seed) in directions:
                for tag, fold in [('fold-0',0),('fold-1',1),('fold-2',2),('full',None)]:
                    pool = 3 if fold is None else 2
                    for method in score.METHODS:
                        direct = method in ('gin_ce','zero')
                        statuses.append(dict(setting=setting,source=src,target=target,seed=seed,
                            protocol='transductive' if fold is None else 'crossfit',fold=fold,
                            fit_id=f'{setting}/s{src}-t{target}/seed-{seed}/{tag}', method=method,
                            status='source_only' if direct else 'fitted', solver_status='',
                            n_pool=pool, n_target_fit=0 if direct else pool, n_predict=3 if fold is None else 1))
            directions['small',0,1,3405] = ({k:v for k,v in scores.items() if k != ('crossfit','prior_only')},
                                             {('crossfit','prior_only'):'fold-0 fit_failed (solver_stopped)'})
            next(r for r in statuses if r['source'] == 0 and r['fold'] == 0 and r['method'] == 'prior_only').update(
                status='fit_failed', solver_status='solver_stopped')
            self.enterContext(patch.object(score.full_protocol,'check',return_value=plan))
            self.enterContext(patch.object(score.full_inputs,'verify_inputs'))
            self.enterContext(patch.object(score,'collect',return_value=(frozen,directions,statuses)))
            access = []
            def read(s,t,ids,classes):
                self.assertEqual(digest(root/'FROZEN.json'), sha)
                self.assertEqual(frozen['H'][f'{s}/t{t}'],ids)
                access.append((s,t))
                return [1,0,1]
            @contextmanager
            def reader(run, config, expected_sha):
                self.assertEqual(expected_sha,sha)
                yield read, directions, statuses
            self.enterContext(patch.object(score.full_inputs,'evaluation_reader',side_effect=reader,create=True))
            def phase(name, sha=None):
                return score.execute(name, root, config, sha)
            with self.assertRaises(FileNotFoundError):
                phase('score','wrong')
            sha = phase('freeze')
            with self.assertRaisesRegex(ValueError,'unrecognized freeze'):
                phase('score','wrong')
            self.assertEqual(access,[])
            with patch.object(score,'publish',side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    phase('score',sha)
            self.assertEqual(access,[('small',0),('small',1)])
            status = phase('score',sha)
            self.assertEqual(status['metrics'],24)
            self.assertEqual(status['evaluation_slots_both_protocols'], 12)
            self.assertEqual(phase('score',sha),status)
            self.assertEqual(phase('report'),phase('verify'))
            self.assertEqual(access,[('small',0),('small',1)])
            self.assertIn('工程验收', (root/'report.md').read_text())
            with (root/'score/metrics.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            self.assertEqual(status['contrasts'],56)
            self.assertEqual(status['fit_applications'],48)
            path = root/'score/paired.csv'
            original = path.read_bytes()
            with path.open() as f:
                rows = list(csv.DictReader(f))
            def write_pairs(fields):
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fields, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(rows)
            fields = list(rows[0])
            write_pairs([k for k in fields if not k.endswith(('_ci_low','_ci_high','_valid_draws'))])
            with self.assertRaisesRegex(ValueError,'invalid columns'):
                score.verify_tables(root/'score',plan,frozen)
            complete = next(r for r in rows if r['status'] == 'complete')
            missing = next(r for r in rows if r['status'] == 'missing')
            for row, field, corrupt in [(complete,'nll_valid_draws','0'), (complete,'ba_ci_low','-101'),
                                        (complete,'auroc_valid_draws','0'), (missing,'accuracy_valid_draws','0')]:
                with self.subTest(field=field):
                    old = row[field]
                    row[field] = corrupt
                    write_pairs(fields)
                    with self.assertRaises(ValueError):
                        score.verify_tables(root/'score',plan,frozen)
                    row[field] = old
            path.write_bytes(original)
            # Verify every CSV from its observed keys, even if a publisher seals a partial table.
            for name in score.OUTPUTS[:5]:
                path = root/'score'/name
                original = path.read_bytes()
                lines = original.splitlines(keepends=True)
                with self.subTest(truncated=name):
                    path.write_bytes(b''.join(lines[:-1]))
                    with self.assertRaisesRegex(ValueError,'incomplete'):
                        score.verify_tables(root/'score',plan,frozen)
                    path.write_bytes(original)
                with self.subTest(duplicated=name):
                    path.write_bytes(original + lines[-1])
                    with self.assertRaisesRegex(ValueError,'duplicate key'):
                        score.verify_tables(root/'score',plan,frozen)
                    path.write_bytes(original)
            with (root/'report.md').open('a') as f:
                f.write('!')
            with self.assertRaisesRegex(ValueError,'published report changed'):
                phase('verify')
            with pred.open('a') as f:
                f.write(' ')
            with self.assertRaisesRegex(ValueError,'frozen artifact changed'):
                phase('score',sha)


if __name__ == '__main__':
    unittest.main()
