import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cela.artifacts import digest, read_json, write_json
from legacy.s2_20261126.scripts import full_inputs as inputs
from legacy.s2_20261126.scripts import full_protocol, full_smoke


class FullInputsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = full_smoke.make_fixture(self.root / 'fixture')
        self.run = self.root / 'run'
        self.plan = read_json(self.config)
        full_protocol.register(self.run, self.config)

    def test_index_identity_order_and_exact_r5_source_split(self):
        inputs.prepare(self.run, self.config)
        for setting, spec in self.plan['settings'].items():
            for target in self.plan['domains']:
                original = np.load(Path(self.plan['index_dir']) / f'{spec["split"]}_{spec["dataset"]}_{target}.npy')
                ordered = inputs.target_ids(self.run, setting, target)
                self.assertEqual(original.tolist(), ordered)
                held = []
                for f in range(3):
                    cfg = inputs.target_config(self.run, self.config, setting, target, f)
                    self.assertEqual(cfg['data']['role_scope'], 'target')
                    manifest = read_json(cfg['data']['manifest'])
                    self.assertNotIn('source_labels', manifest)
                    a, h = manifest['roles']['A'], manifest['roles']['H']
                    self.assertFalse(set(a) & set(h))
                    self.assertEqual(a, [i for i in ordered if i not in set(h)])
                    held.extend(h)
                self.assertEqual(sorted(held), sorted(ordered))
                cfg = inputs.target_config(self.run, self.config, setting, target, 'full')
                self.assertEqual(read_json(cfg['data']['manifest'])['roles'], {'A': ordered})
                src = inputs.source_config(self.run, self.config, setting, target, 3405)
                path = Path(src['data']['manifest'])
                m = read_json(path)
                self.assertEqual(src['data']['role_scope'], 'source')
                self.assertEqual(sorted(m['roles']['train'] + m['roles']['val']), sorted(ordered))
                for role, gids in m['roles'].items():
                    self.assertEqual(sorted(gids), gids)
                    self.assertEqual(read_json(path.parent / m['source_labels'][role]), {
                        str(i): i % 2 + int(spec['dataset'] == 'PROTEINS') for i in gids})
        # Round each 40% component independently (nine graphs -> 4+4, seven -> 3+3).
        ids = list(range(16))
        y = {i: int(i > 8) + 1 for i in ids}
        roles, classes = inputs._source_roles(ids[::-1], y, 3405)
        rng = np.random.RandomState(3405)
        first = rng.permutation(9)
        second = 9 + rng.permutation(7)
        self.assertEqual(roles, dict(train=sorted([*first[:8], *second[:6]]),
                                     val=sorted([first[-1], second[-1]])))
        self.assertEqual(classes, [1, 2])

    def test_corrupt_domain_indices_and_raw_feature_bytes(self):
        setting = 'proteins_node'
        dataset = 'PROTEINS'
        sizes = np.arange(40)[::-1]
        arrays = [np.arange(i * 10, i * 10 + 10) for i in range(4)]
        def register_arrays():
            for i, rows in enumerate(arrays):
                path = Path(self.plan['index_dir']) / f'node_{dataset}_{i}.npy'
                np.save(path, rows)
                self.plan['index_sha256'][path.name] = digest(path)
        register_arrays()
        got = inputs._domains(self.config, self.plan, dataset, 'node', sizes)
        self.assertEqual(got['0'], list(range(10)))
        arrays[0][1] = 0
        register_arrays()
        with self.assertRaisesRegex(ValueError, 'partition'):
            inputs._domains(self.config, self.plan, dataset, 'node', sizes)
        arrays[0][:2] = [1, 0]
        register_arrays()
        with self.assertRaisesRegex(ValueError, 'descending'):
            inputs._domains(self.config, self.plan, dataset, 'node', sizes)
        path = Path(self.plan['index_dir']) / 'node_PROTEINS_0.npy'
        path.write_bytes(path.read_bytes() + b'x')
        with self.assertRaisesRegex(PermissionError, 'checksum'):
            inputs._domains(self.config, self.plan, dataset, 'node', sizes)
        raw = Path(self.plan['datasets'][dataset]['raw_dir'])
        (raw / 'PROTEINS_A.txt').write_bytes(b'1,2\n')
        with self.assertRaisesRegex(PermissionError, 'checksum'):
            inputs._feature_index(self.root, dataset, self.plan['datasets'][dataset],
                                  self.plan['settings'][setting]['typed'])

    def test_source_and_target_roles_never_authenticate_other_sidecars(self):
        inputs.prepare(self.run, self.config)
        setting = 'proteins_edge'
        src = inputs.source_config(self.run, self.config, setting, 0, 3405)
        path = Path(src['data']['manifest'])
        (path.parent / 'train-labels.json').write_text('{}')
        inputs.source_config(self.run, self.config, setting, 1, 3405)
        inputs.source_config(self.run, self.config, setting, 0, 3405, source_labels=False)
        inputs.target_config(self.run, self.config, setting, 0, 0)
        with self.assertRaisesRegex(PermissionError, 'train-labels'):
            inputs.source_config(self.run, self.config, setting, 0, 3405)
        with self.assertRaisesRegex(PermissionError, 'train-labels'):
            inputs.prepare(self.run, self.config)

    def test_only_authorized_mutable_spans_are_read_and_decoded(self):
        path = self.root / 'labels.txt'
        # This file contains undecodable graph labels outside the authorized role.
        payload = b'1\n\xff\n2\r\nunknown\n'
        path.write_bytes(payload)
        checksum = hashlib.sha256(payload).hexdigest()
        meta = inputs._label_metadata(path, checksum, 4, [[0, 2]])
        access = []
        original_open = Path.open

        class Guard:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def __getattr__(self, key):
                return getattr(self.stream, key)
            def read(self, size):
                span = (self.stream.tell(), size)
                if span not in [(0, 2), (4, 3)]:
                    raise AssertionError(f'Unexpected read {span}')
                access.append(span)
                return self.stream.read(size)

        def checked_open(path, mode, buffering):
            self.assertEqual(buffering, 0)
            return Guard(original_open(path, mode, buffering=buffering))

        with patch.object(Path, 'open', checked_open):
            self.assertEqual(inputs._read_selected(meta, path, checksum, [2, 0], [0, 2]), {2: 2, 0: 1})
            with self.assertRaisesRegex(PermissionError, 'outside'):
                inputs._read_selected(meta, path, checksum, [1], [0, 2])
        self.assertEqual(access, [(4, 3), (0, 2)])
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertEqual(inputs._read_selected(meta, path, checksum, [0, 2], [0, 2]), {0: 1, 2: 2})
        path.write_bytes(payload.replace(b'1', b'2'))
        with self.assertRaisesRegex(PermissionError, 'changed'):
            inputs._read_selected(meta, path, checksum, [0, 2], [0, 2])

    def test_independent_scoring_requires_freeze_and_target_membership(self):
        inputs.prepare(self.run, self.config)
        setting = 'proteins_edge'
        ids = inputs.target_ids(self.run, setting, 0)
        seal = self.run / 'FROZEN.json'
        with self.assertRaises(FileNotFoundError):
            with inputs.evaluation_reader(self.run, self.config, 'missing'):
                self.fail('Unsealed input cannot grant label access')
        frozen = dict(kind='s2-full-freeze', inputs_sha256=digest(self.run/'inputs/inputs.json'),
                      H={f'{setting}/t0': ids}, class_values={setting:[1, 2]})
        write_json(seal, frozen)
        with patch.object(inputs, '_read_selected', side_effect=AssertionError('premature truth access')):
            with self.assertRaisesRegex(PermissionError, 'Incomplete'):
                with inputs.evaluation_reader(self.run, self.config, digest(seal)):
                    self.fail('Partial freeze cannot grant label access')
            frozen['units'] = 48
            seal.write_text(json.dumps(frozen))
            # Filling in the count still cannot replace source and prediction artifacts.
            with self.assertRaises((FileNotFoundError, ValueError, PermissionError, KeyError)):
                with inputs.evaluation_reader(self.run, self.config, digest(seal)):
                    self.fail('Fake full matrix cannot grant label access')
        # Unit-test roster checks separately from the matrix-level authorization.
        for rejected in [ids[::-1], inputs.target_ids(self.run, setting, 1), [ids[0], ids[0]]]:
            with self.assertRaisesRegex(PermissionError, 'roster'):
                inputs._read_target_labels(self.run, self.config, frozen, setting, 0, rejected, [1, 2])


if __name__ == '__main__':
    unittest.main()
