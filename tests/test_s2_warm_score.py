"""Score synthetic H records through the same six-direction freeze and label reader as S2."""
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cela.artifacts import digest, read_json, write_json
from cela.metrics import metrics
from cela.pipeline import Settings
from legacy.s2_20261126.scripts import warm_score as score


class WarmScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'run'
        self.config = self.root/'config.json'
        self.roles = dict(train=[1, 2, 3, 4], val=[5, 6])
        self.held, self.probabilities, self.labels = {}, {}, {}
        prepared, datasets = {}, {}
        for si, (s, classes) in enumerate(score.CLASSES.items()):
            local = self.run/'inputs'/s
            hashes = {}
            dataset = s.split('_')[0]
            for role, ids in self.roles.items():
                file = local/f'{role}-labels.json'
                write_json(file, {str(i): classes[i % 2] for i in ids})
                hashes[file.name] = digest(file)
            # The scorer reads labels using the actual indexed byte reader, in a temporary fixture directory.
            archive = self.root/s
            archive.mkdir()
            values = [classes[(i + si) % 2] for i in range(60)]
            label_file = archive/'labels.txt'
            label_file.write_text(''.join(f'{v}\n' for v in values))
            meta = archive/'inputs/label_records.json'
            write_json(meta, dict(path=str(label_file), sha256=digest(label_file),
                                  offsets=[[2*i,1] for i in range(len(values))],
                                  mapping={str(c): i for i,c in enumerate(classes)}))
            counts, directions = [[4,2]], {}
            for t in score.TARGETS:
                ids = list(range(10*t+1, 10*t+4+t+si))
                self.held[s,t] = ids
                self.labels[s,t] = np.array([classes.index(values[i]) for i in ids])
                counts.append([1,len(ids)])
                index, manifest = local/f'M{t}-index.json',local/f'M{t}.json'
                write_json(index, {})
                write_json(manifest, dict(dataset=dataset, source_labels=dict(train='train-labels.json',
                           val='val-labels.json'), tu_index=index.name, roles=self.roles | dict(A=[10*t], H=ids)))
                directions[str(t)] = dict(index_sha256=digest(index), manifest_sha256=digest(manifest))
            prepared[s] = dict(archive=str(archive), label_meta_sha256=digest(meta), directions=directions,
                               labels_sha256=hashes)
            datasets[s] = dict(dataset=dataset, counts=counts)
        receipt = self.run/'inputs/inputs.json'
        write_json(receipt, prepared)
        self.enterContext(patch.object(score.warm_protocol, 'INPUTS_SHA256', digest(receipt)))
        opts = dict(epochs=2, warmup_epochs=2, seed=3405)
        plan = dict(seed=3405, cela=opts, targets=list(score.TARGETS), datasets=datasets,
                    protocol=score.warm_protocol.PROTOCOL, executor='TSBA-experiment', bootstrap_samples=120,
                    inputs_sha256=digest(receipt))
        write_json(self.config, plan)
        protocol = self.run/'protocol.json'
        write_json(protocol, score.warm_protocol.protocol_record(self.config,plan))
        for si, (s, classes) in enumerate(score.CLASSES.items()):
            warm, joint = self.run/s/'warmup',self.run/s/'cela'
            warm.mkdir(parents=True)
            joint.mkdir()
            role_ids = {k+'_ids':list(map(str,v)) for k,v in self.roles.items()}
            identity = dict(setting=s, protocol_sha256=digest(protocol), **role_ids)
            fields = dict(version=1, source_ids=role_ids['train_ids']+role_ids['val_ids'],
                          settings=asdict(Settings(**opts)), dataset=datasets[s]['dataset'],
                          preprocessing=dict(class_values=classes))
            encoder = dict(weight=torch.tensor([1.25 + si]))
            enc_sha = score.encoder_digest(encoder)
            losses = [1.5, 1.5]
            torch.save(identity | fields | dict(kind='cela-source-warmup', best_epoch=1, validation_ce=losses,
                       encoder=encoder, head=dict(weight=torch.ones(2,2)), encoder_sha256=enc_sha), warm/'source.pt')
            warm_sha = digest(warm/'source.pt')
            write_json(warm/'history.json', identity | dict(source_sha256=warm_sha, encoder_sha256=enc_sha,
                       epoch_count=2, best_epoch=1, validation_ce=losses))
            chain = identity | dict(warmup_sha256=warm_sha, initial_encoder_sha256=enc_sha)
            model = {'encoder.weight':torch.tensor([3.0 + si])}
            history = [dict(epoch=1,ce=1.),dict(epoch=2,ce=.5)]
            torch.save(chain | fields | dict(kind='cela-source', best_epoch=2, validation_ce=[1.,.5], model=model),
                       joint/'source.pt')
            torch.save(dict(identity=chain, epoch=2, best_epoch=2, best_ce=.5, history=history, best=model),
                       joint/'latest.pt')
            joint_sha = digest(joint/'source.pt')
            write_json(joint/'history.json', chain | dict(source_sha256=joint_sha, history=history, best_epoch=2))
            for t in score.TARGETS:
                out = self.run/s/f'M{t}'
                ids = self.held[s,t]
                header = dict(setting=s, target=t, role_sha256=prepared[s]['directions'][str(t)]['manifest_sha256'],
                              protocol_sha256=digest(protocol))
                adaptation = out/'adaptation.json'
                write_json(adaptation, header | dict(kind='cela-adaptation', version=1, source_sha256=joint_sha,
                           ids=[str(10*t)], modes={m:{} for m in score.METHODS[1:]}))
                records = []
                for j, m in enumerate(score.METHODS):
                    rng = np.random.default_rng(1400+100*si+10*t+j)
                    # Include saturated two-class posteriors and an exact tie in every run.
                    odds = rng.integers(-3, 4, len(ids)).astype(float)
                    odds[0], odds[-1] = 1000 if j % 2 else -999, 0
                    self.probabilities[s,t,m] = np.stack([-np.logaddexp(0,odds),-np.logaddexp(0,-odds)], axis=1)
                for i, gid in enumerate(ids):
                    logp = {m:self.probabilities[s,t,m][i].tolist() for m in score.METHODS}
                    records.append(dict(id=str(gid), log_probability=logp,
                                        decisions={m:int(np.argmax(v)) for m,v in logp.items()}))
                write_json(out/'predictions.json', header | dict(kind='warm-gin-cela-predictions', version=1,
                           sources=dict(gin_ce=warm_sha,cela=joint_sha), class_values=classes, records=records,
                           adaptation_sha256=digest(adaptation), native_zero_checked=len(ids),
                           native_zero_max_abs_logp_difference=0.))

    def phase(self, phase, sha=None):
        return score.execute(phase, self.run, self.config, sha)

    def test_independent_grants_all_scores_and_report(self):
        actual_read = score.inputs.score_labels
        calls = []

        def labels(info, ids):
            self.assertTrue((self.run/'FROZEN.json').is_file())
            s = Path(info['archive']).name
            self.assertIn(ids,[v for (k,t),v in self.held.items() if k == s])
            calls.append((s,list(ids)))
            return actual_read(info, ids)

        with patch.object(score.inputs, 'score_labels', side_effect=labels):
            with self.assertRaises(FileNotFoundError):
                self.phase('score','premature')
            sha = self.phase('freeze')
            with self.assertRaisesRegex(ValueError,'unrecognized freeze'):
                self.phase('score','incorrect')
            self.assertEqual(calls,[])
            status = self.phase('score',sha)
            self.assertEqual(status['metrics'],36)
            self.assertEqual(status['contrasts'],54)
            self.assertEqual(status['H_ids'],sum(map(len,self.held.values())))
            self.assertEqual(self.phase('report'),status)
            self.assertEqual(self.phase('verify'),status)
            with self.assertRaises(FileExistsError):
                self.phase('score',sha)
        self.assertCountEqual(calls,[(s,ids) for (s,t),ids in self.held.items()])
        self.check_report_against_oracle()
        report = self.run/'report.md'
        report.write_text(report.read_text().replace('0.000','0.012',1))
        with self.assertRaisesRegex(ValueError,'report differs'):
            self.phase('verify')

    def check_report_against_oracle(self):
        report = (self.run/'report.md').read_text().splitlines()
        oracle = {}
        for (s,t,m),z in self.probabilities.items():
            oracle[s,t,m] = metrics(np.exp(z),self.labels[s,t],log_probabilities=z)
        fields = [('accuracy',100),('balanced_accuracy',100),('auroc',100),('nll',1)]
        summary = [line for line in report if any(f'| {m} |' in line for m in score.METHODS)
                   and 'M0→' not in line]
        expected, expected_primary = [], []
        for s, title in [*score.NAMES.items(),(None,'全部')]:
            directions = [(k,t) for k,t in self.held if s is None or k == s]
            for m in score.METHODS:
                averages = [f'{scale*fmean(oracle[k,t,m][f] for k,t in directions):.3f}' for f,scale in fields]
                expected.append('| '+' | '.join([title,str(len(directions)),m,*averages])+' |')
            delta = [f"{scale*fmean(oracle[k,t,'structural_only'][f]-oracle[k,t,'zero'][f] for k,t in directions):.3f}"
                     for f,scale in fields]
            counts = np.zeros(4,dtype=int)
            for k,t in directions:
                baseline = self.probabilities[k,t,'zero']
                candidate = self.probabilities[k,t,'structural_only']
                y,ids = self.labels[k,t],self.held[k,t]
                actions = np.stack([baseline.argmax(1),candidate.argmax(1)])
                same = np.zeros_like(actions)
                q = int(actions[1].sum())
                for i, scores in enumerate((baseline,candidate)):
                    order = np.lexsort((ids, scores[:,0] - scores[:,1]))
                    same[i,order[:q]] = 1
                for i,(ref,act) in enumerate([actions,same]):
                    counts[2*i] += np.count_nonzero((ref != y) & (act == y))
                    counts[2*i+1] += np.count_nonzero((ref == y) & (act != y))
            expected_primary.append('| '+' | '.join([title,str(len(directions)),*delta,f'{counts[0]}／{counts[1]}',
                                    f'{counts[2]}／{counts[3]}'])+' |')
        self.assertCountEqual(summary,expected)
        for expected in expected_primary:
            self.assertIn(expected,report)
        table = score.read_csv(self.run/'score/paired.csv')
        for p in table:
            k,t,a,b = p['setting'], int(p['target']), p['left'], p['right']
            z,w = self.probabilities[k,t,a],self.probabilities[k,t,b]
            y = self.labels[k,t]
            self.assertEqual(int(p['corrected']),np.count_nonzero((z.argmax(1) == y) & (w.argmax(1) != y)))
            self.assertEqual(int(p['harmed']),np.count_nonzero((z.argmax(1) != y) & (w.argmax(1) == y)))

    def test_lineage_and_native_prediction_checks_precede_any_label_access(self):
        path = self.run/'proteins_edge/M3/predictions.json'
        pred = read_json(path)
        with patch.object(score.inputs,'score_labels') as reader:
            for replacement, why in [
                (dict(kind='anchored-cela-predictions'), 'lineage'),
                (dict(sources=dict(gin_ce=pred['sources']['cela'],cela=pred['sources']['gin_ce'])), 'lineage'),
                (dict(role_sha256='other'), 'lineage'), (dict(protocol_sha256='old'), 'lineage'),
                (dict(adaptation_sha256='other'), 'lineage'), (dict(class_values=[0,1]), 'lineage'),
                (dict(native_zero_checked=len(pred['records'])-1), 'native zero'),
                (dict(native_zero_max_abs_logp_difference=1e-4), 'native zero'),
                (dict(records=pred['records'][::-1]), 'incorrect H'),
            ]:
                with self.subTest(why=why,replacement=list(replacement)):
                    path.write_text(json.dumps(pred | replacement))
                    with self.assertRaisesRegex(ValueError,why):
                        self.phase('freeze')
            path.write_text(json.dumps(pred))
            joint = self.run/'proteins_edge/cela/latest.pt'
            ck = torch.load(joint,weights_only=True)
            ck['identity']['initial_encoder_sha256'] = 'different encoder'
            torch.save(ck,joint)
            with self.assertRaisesRegex(ValueError,'latest.pt'):
                self.phase('freeze')
            reader.assert_not_called()
        self.assertFalse((self.run/'FROZEN.json').exists())

    def test_modified_frozen_input_prevents_scoring(self):
        sha = self.phase('freeze')
        with (self.run/'proteins_edge/M3/predictions.json').open('a') as stream:
            stream.write(' ')
        with patch.object(score.inputs,'score_labels') as reader:
            with self.assertRaisesRegex(ValueError,'changed after freeze'):
                self.phase('score',sha)
            reader.assert_not_called()

    def test_restart_score_publication_without_reopening_labels(self):
        sha = self.phase('freeze')
        with patch.object(score,'publish_score',side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.phase('score',sha)
        with patch.object(score.inputs,'score_labels') as reader:
            self.phase('score',sha)
            self.phase('report')
            reader.assert_not_called()

    def test_bootstrap_ties_saturation_and_absent_class(self):
        z = self.probabilities['proteins_edge',2,'zero']
        for y in [self.labels['proteins_edge',2], np.zeros(len(z),dtype=int)]:
            draws = np.random.default_rng(31).integers(len(z),size=(70,len(z)))
            counts = np.zeros_like(draws)
            np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
            aggregate = score.boot_metrics(z,y,draws,counts)
            direct = [metrics(np.exp(z[ix]),y[ix],log_probabilities=z[ix]) for ix in draws]
            for field,key in [('ba','balanced_accuracy'),('auroc','auroc'),('nll','nll')]:
                np.testing.assert_allclose(aggregate[field],[r[key] for r in direct if r[key] is not None],atol=1e-12)


if __name__ == '__main__':
    unittest.main()
