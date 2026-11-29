"""Use synthetic data to check the role boundary and global evaluation freeze."""
from importlib import import_module
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cela.artifacts import digest, read_json, write_json

oracle = import_module('experiments.s3_共享结构偏移与源损失诊断_20261129.scripts.oracle')


class OracleInputs(unittest.TestCase):
    def test_independent_roles_ignore_every_held_and_source_id(self):
        roles, audit = oracle.select_roles([0,1,2,3,4,5,6,7], [[0,8],[1,8]], [[7,0],[6,9]], size=2)
        self.assertEqual(set(roles['fit']+roles['eval']), {2,3,4,5})
        self.assertEqual(len(roles['fit']), 2)
        self.assertFalse(set(roles['fit']) & set(roles['eval']))
        self.assertEqual(audit['A_in_both'], 1)
        reversed_roles, _ = oracle.select_roles([7,6,5,4,3,2,1,0], [[1,8],[8,0]], [[9,6],[0,7]], size=2)
        self.assertEqual(roles, reversed_roles)
        with self.assertRaisesRegex(ValueError, 'Unexpected number'):
            oracle.select_roles(list(range(9)), [[0],[1]], [[6],[7]], size=2)

    def test_reader_seeks_only_authorized_records(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'graph_labels.txt'
            path.write_bytes(b'1\nx!0\n0\n1\n')
            roster = dict(roles=dict(fit=[4,2],eval=[0,3]), raw_label_archive=dict(
                path=str(path), identity=oracle.full_inputs._identity(path.stat()), graph_count=5, record_bytes=2))
            real_pread = os.pread
            with patch.object(oracle.os, 'pread', wraps=real_pread) as reader:
                self.assertEqual(oracle._role_labels(roster,'fit',[4,2]).tolist(), [1,0])
                self.assertEqual([c.args[1:] for c in reader.call_args_list], [(2,8),(2,4)])
                for invalid in ([0,3],[2,4],[4,2,1],[4,4]):
                    with self.assertRaises(PermissionError):
                        oracle._role_labels(roster,'fit',invalid)
                self.assertEqual(reader.call_count, 2)
            with patch.object(oracle.os, 'pread', wraps=real_pread) as reader:
                self.assertEqual(oracle._role_labels(roster,'eval',[0,3]).tolist(), [1,0])
                self.assertEqual([c.args[1:] for c in reader.call_args_list], [(2,0),(2,6)])
            # Replace the archive identity deterministically even on filesystems
            # that coalesce consecutive writes into the same timestamp tick.
            replacement = Path(tmp) / 'replacement.txt'
            replacement.write_bytes(b'1\nx!0\n0\n0\n')
            os.replace(replacement, path)
            with patch.object(oracle.os,'pread', side_effect=AssertionError('late archive check')):
                with self.assertRaisesRegex(PermissionError, 'identity changed'):
                    oracle._role_labels(roster,'fit',[4,2])

    def test_global_freeze_reconstructs_all_predictions_before_label_release(self):
        with TemporaryDirectory() as tmp, patch.object(oracle, 'OUT', Path(tmp)):
            roster = dict(roles=dict(fit=[0,3],eval=[2,1]), plan_sha256='synthetic')
            write_json(oracle.OUT/'roster.json', roster)
            with self.assertRaises(PermissionError):
                oracle.prediction_freeze(roster, create=False)
            for seed in oracle.SEEDS[:-1]:
                self._make_cache_fit(roster, seed)
            with self.assertRaises(FileNotFoundError):
                oracle.prediction_freeze(roster, create=True)
            self.assertFalse((oracle.OUT/'predictions').exists())
            self._make_cache_fit(roster, oracle.SEEDS[-1])
            logs = oracle.prediction_freeze(roster, create=True)
            rebuilt = oracle.prediction_freeze(roster, create=False)
            self.assertEqual(set(rebuilt), set(oracle.SEEDS))
            for seed in oracle.SEEDS:
                self.assertEqual(set(logs[seed]), set(oracle.METHODS))
                for mode in oracle.METHODS:
                    np.testing.assert_allclose(rebuilt[seed][mode], logs[seed][mode])
            path = oracle.OUT/'predictions/seed3406.json'
            obj = read_json(path)
            obj['ids'] = [1,2]
            path.unlink()
            write_json(path, obj)
            with self.assertRaisesRegex(ValueError, 'predictions differ'):
                oracle.prediction_freeze(roster, create=False)

    @staticmethod
    def _make_cache_fit(roster, seed):
        paths = oracle._cache_paths(seed)
        receipts = {}
        for role, path in paths.items():
            ids = roster['roles'][role]
            arrays = dict(ids=np.array(ids), zero_log_odds=np.full((2,8),-.4),
                          lengths=np.zeros((2,8), dtype=int), log_rho=np.empty((0,2,10)),
                          order_hashes=np.array(['e'*64,'f'*64]),
                          gine_meanmax=np.tile(np.log([.45,.55]), (2,1)))
            oracle._save_npz(path, arrays)
            receipts[role] = dict(graphs=2,orders=16,steps=0,
                                  max_abs_logp_native=dict(zero=0.,hat=0.), file_sha256=digest(path))
        hat = [0.]*10
        write_json(oracle.OUT/'cache'/f'seed{seed}.json', dict(
            roster_sha256=digest(oracle.OUT/'roster.json'), source=dict(seed=seed,hat_eta=hat),
            roles=receipts, orders=8, phase='predict'))
        solution = dict(eta=hat, fit_nll=1.)
        write_json(oracle._fit_path(seed), dict(oracle._fit_id(seed), fit_count=2,hat_eta=hat,
                                                fits=dict(sphere=solution, unrestricted=solution)))


if __name__ == '__main__':
    unittest.main()
