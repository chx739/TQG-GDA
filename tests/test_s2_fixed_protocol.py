"""Exercise run ownership through the actual source checkpoint and restart paths."""
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

import torch

from cela.artifacts import digest, read_json
from legacy.s2_20261126.scripts import fixed_inputs, fixed_protocol, fixed_run, fixed_smoke


class FixedProtocolTests(unittest.TestCase):
    def test_registration_requires_a_persistent_run_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixed_smoke.make_fixture(root / 'fixture')
            run = root / 'run'
            registration = fixed_protocol.register(run, config)
            self.assertEqual(UUID(registration['run_id']).version, 4)
            self.assertEqual(fixed_protocol.register(run, config), registration)
            for invalid in ({}, {'run_id': 'broken'}, {'run_id': str(UUID(int=0))}):
                record = {k: v for k, v in registration.items() if k != 'run_id'} | invalid
                (run / 'protocol.json').write_text(json.dumps(record))
                with self.subTest(invalid=invalid):
                    for verify in (fixed_protocol.check, fixed_protocol.register):
                        with self.assertRaises(ValueError):
                            verify(run, config)

    def test_foreign_checkpoints_are_rejected_and_moved_run_resumes(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixed_smoke.make_fixture(root / 'fixture')
            first, second = root / 'first', root / 'second'
            for run in (first, second):
                fixed_protocol.register(run, config)
                fixed_inputs.prepare(run, config)
            first_registration = read_json(first / 'protocol.json')
            first_sha = digest(first / 'protocol.json')
            self.assertNotEqual(first_sha, digest(second / 'protocol.json'))
            setting, source, seed = 'mutagenicity_node', 0, 3405

            def train(run):
                return fixed_run.train_source(run, config, setting, source, seed, 1)

            selected = fixed_run.source_dir(first, setting, source, seed).relative_to(first)
            stage = selected.with_name(f'.{selected.name}.training')
            save = fixed_run.trainer.save

            def stop_after_epoch(path, payload, **kwargs):
                save(path, payload, **kwargs)
                if path.name == 'latest.pt':
                    raise InterruptedError

            with patch.object(fixed_run.trainer, 'save', side_effect=stop_after_epoch):
                with self.assertRaises(InterruptedError):
                    train(first)
            first_epoch = torch.load(first / stage / 'cela/latest.pt', weights_only=True)['history']
            # Persist the second run's own GIN, then copy only the foreign optimizer state.
            with patch.object(fixed_run.trainer, 'train', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    train(second)
            copytree(first / stage / 'cela', second / stage / 'cela')
            with self.assertRaisesRegex(PermissionError, 'resume input'):
                train(second)

            moved = first.rename(root / 'moved')
            self.assertEqual(fixed_protocol.register(moved, config), first_registration)
            self.assertEqual(first_sha, digest(moved / 'protocol.json'))
            evidence = train(moved)
            self.assertEqual(evidence['protocol_sha256'], first_sha)
            self.assertEqual(read_json(moved / selected / 'cela/history.json')['history'][:1], first_epoch)
            self.assertEqual(evidence, fixed_run.verify_source(moved, config, setting, source, seed))

            copytree(moved / selected, second / selected)
            with self.assertRaisesRegex(ValueError, 'registered inputs'):
                train(second)


if __name__ == '__main__':
    unittest.main()
