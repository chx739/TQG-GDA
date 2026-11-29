"""P1 role capabilities and graph-level partition diagnostics."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cela.artifacts import digest, read_json, write_json
from legacy.s2_20261126.scripts import full_inputs

PACKAGE = 'experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts'
inputs = import_module(PACKAGE + '.inputs')
protocol = import_module(PACKAGE + '.protocol')
fixture = import_module(PACKAGE + '.smoke_fixture')


class P1InputTests(unittest.TestCase):
    def test_killed_atomic_registration_resumes_only_from_native_tempfiles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = fixture.make_fixture(root / 'toy')
            run = root / 'run'
            run.mkdir()
            (run / '.cela-a2b4_c8d').write_text('interrupted')
            other = run / 'unregistered.json'
            other.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Nonempty unregistered'):
                protocol.registration(run, data, smoke=True, create=True)
            other.unlink()
            protocol.registration(run, data, smoke=True, create=True)
            self.assertTrue((run / 'protocol.json').exists())

    def test_target_labels_only_open_after_matrix_freeze(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = fixture.make_fixture(root / 'toy')
            plan = protocol.runtime_config(data, smoke=True)
            run = root / 'run'
            run.mkdir()
            write_json(run / 'protocol.json', {'smoke': True})
            write_json(run / 'config.json', plan)
            with patch.object(full_inputs, '_read_selected', wraps=full_inputs._read_selected) as reader:
                receipt = inputs.prepare(run, plan)
                self.assertEqual(reader.call_count, 2)
                for setting, call in zip(plan['settings'], reader.call_args_list, strict=True):
                    source = read_json(run / 'inputs' / setting / 'domains.json')['1']
                    self.assertEqual(set(call.args[-1]), set(source))
                self.assertEqual(receipt['protocol_sha256'], digest(run / 'protocol.json'))
                for setting in plan['settings']:
                    for domain in plan['targets']:
                        cfg = inputs.target(run, plan, setting, domain)
                        manifest = read_json(cfg['data']['manifest'])
                        self.assertEqual(set(manifest['roles']), {'A', 'H'})
                        self.assertFalse(set(manifest['roles']['A']) & set(manifest['roles']['H']))
                        self.assertNotIn('source_labels', manifest)
                        with self.assertRaises((FileNotFoundError, PermissionError, ValueError)):
                            inputs.held_labels(run, plan, setting, domain, '0' * 64)
                self.assertEqual(reader.call_count, 2)
                (run / 'protocol.json').write_text('{}')
                with self.assertRaises(PermissionError):
                    inputs.verify(run, plan)
