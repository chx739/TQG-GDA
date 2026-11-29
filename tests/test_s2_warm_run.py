import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cela import pipeline, warmup
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from experiments.s1_流程验收_20261126.scripts.synthetic import make_fixture
from legacy.s2_20261126.scripts import warm_run as runner
from scripts.run_task import config_from


class WarmSourceRunTests(unittest.TestCase):
    def test_interrupted_training_and_unlabeled_deployment(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            fixture = run / 'fixture'
            cfg = config_from(make_fixture(fixture))
            (fixture / 'H-labels.json').unlink()
            cfg['settings'] = dict(seed=3405, hidden=6, blocks=2, warmup_epochs=3, epochs=2,
                                   batch_size=4, adapt_orders=2, inference_orders=2)
            setting = 'synthetic'
            write_json(run / 'protocol.json', dict(fixture=True))
            roles = read_json(cfg['data']['manifest'])['roles']
            base = run / setting
            joint = base / 'cela'
            out = base / 'M1'
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            train_args = run, setting, cfg, 1
            real_save = runner.source.save

            def stop_after_epoch_one(path, value, **kwargs):
                real_save(path, value, **kwargs)
                if path == joint / 'latest.pt':
                    raise InterruptedError

            with patch.object(runner.source, 'save', side_effect=stop_after_epoch_one):
                with self.assertRaises(InterruptedError):
                    runner.train_sources(*train_args)
            warm_path = base / 'warmup/source.pt'
            warm_sha = digest(warm_path)
            state = torch.load(joint / 'latest.pt', weights_only=True)
            self.assertEqual(state['epoch'], 1)
            self.assertEqual(state['identity']['warmup_sha256'], warm_sha)

            # The completed first epoch and CE baseline survive a crash. A changed run refuses the partial epoch.
            protocol = run / 'protocol.json'
            original = protocol.read_bytes()
            try:
                protocol.write_bytes(original + b' ')
                with self.assertRaisesRegex(ValueError, 'registered inputs'):
                    runner.train_sources(*train_args)
            finally:
                protocol.write_bytes(original)
            with patch.object(warmup, 'train_warmup', side_effect=AssertionError('retrained warmup')):
                with patch.object(runner.source, 'write_json', side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        runner.train_sources(*train_args)
                self.assertFalse((joint / 'history.json').exists())
                self.assertTrue((joint / 'source.pt').exists())
                with patch.object(runner.source, 'train', side_effect=AssertionError('retrained CELA')):
                    runner.train_sources(*train_args)
                    runner.train_sources(*train_args)
            cp, model, opts = pipeline.source_model(joint / 'source.pt', cfg)
            ck = torch.load(warm_path, weights_only=True)
            self.assertEqual(cp['initial_encoder_sha256'], warmup.encoder_digest(ck['encoder']))
            self.assertEqual(warm_sha, cp['warmup_sha256'])
            self.assertEqual(cp['train_ids'], list(map(str, roles['train'])))
            self.assertEqual(cp['val_ids'], list(map(str, roles['val'])))
            self.assertEqual(cp['best_epoch'], 1 + cp['validation_ce'].index(min(cp['validation_ce'])))
            history = read_json(joint / 'history.json')
            self.assertEqual(history['history'][0], state['history'][0])
            self.assertEqual(history['source_sha256'], digest(joint / 'source.pt'))

            for name in ('train-labels.json', 'val-labels.json'):
                (fixture / name).unlink()
            args = run, setting, 1, cfg, 1
            pred_path = out / 'predictions.json'

            def stop_before_predictions(path, record):
                if path == pred_path:
                    raise InterruptedError
                write_json(path, record)
            with patch.object(runner, 'write_json', side_effect=stop_before_predictions):
                with self.assertRaises(InterruptedError):
                    runner.predict(*args)
            self.assertFalse(pred_path.exists())
            self.assertTrue((out / '.predict' / f'{roles["H"][0]}.json').exists())
            state = read_json(out / 'adaptation.json')
            self.assertEqual(state['ids'], list(map(str, roles['A'])))
            with patch.object(runner.deploy, 'adapt', side_effect=AssertionError('refitted adaptation')):
                runner.predict(*args)
                first = digest(pred_path)
                runner.predict(*args)
            self.assertEqual(digest(pred_path), first)
            self.assertFalse((out / '.predict').exists())

            h = load_task(cfg['data'], roles=('H',), preprocessing=cp['preprocessing']).graphs['H']
            gin = warmup.warmup_predict(ck, h)
            result = read_json(pred_path)
            self.assertEqual(result['sources'], dict(cela=digest(joint / 'source.pt'), gin_ce=warm_sha))
            self.assertEqual(result['role_sha256'], digest(cfg['data']['manifest']))
            self.assertEqual(result['adaptation_sha256'], digest(out / 'adaptation.json'))
            self.assertEqual(result['native_zero_checked'], len(h))
            self.assertEqual(result['class_values'], ck['preprocessing']['class_values'])
            with torch.no_grad():
                for g, baseline, record in zip(h, gin, result['records'], strict=True):
                    orders = list(pipeline.orders(g, opts.seed, 'predict', opts.inference_orders))
                    per_order = torch.stack([model(g, order).log_softmax(0) for order in orders])
                    expected = dict(gin_ce=baseline, zero=(per_order.logsumexp(0) - math.log(len(orders))).log_softmax(0))
                    traces = [model.trace(g, order) for order in orders]
                    for name in set(runner.NATIVE_MODES) - {'zero'}:
                        m = state['modes'][name]
                        expected[name] = pipeline.ensemble(traces, torch.tensor(m['eta'], dtype=torch.float64),
                            torch.tensor(m['components']), torch.tensor(m['nu'], dtype=torch.float64))[0]
                    self.assertEqual(record['id'], g.id)
                    self.assertEqual(set(record['log_probability']), set(expected))
                    self.assertEqual(record['decisions'], {k: int(v.argmax()) for k, v in expected.items()})
                    for name, reference in expected.items():
                        actual = torch.tensor(record['log_probability'][name], dtype=torch.float64)
                        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-12)

            # An intact header does not allow substituting one classifier's outputs for another.
            result['records'][0]['log_probability']['zero'] = result['records'][0]['log_probability']['gin_ce']
            pred_path.unlink()
            write_json(pred_path, result)
            with self.assertRaisesRegex(ValueError, 'differs from the replay'):
                runner.predict(*args)
            # Appending bytes leaves torch.load usable but breaks the complete baseline checksum.
            with warm_path.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'warmup checksum'):
                runner.predict(*args)


if __name__ == '__main__':
    unittest.main()
