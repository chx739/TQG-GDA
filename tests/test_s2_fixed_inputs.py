import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


from cela.artifacts import digest, read_json, write_json
from legacy.s2_20261126.scripts import fixed_inputs as inputs
from legacy.s2_20261126.scripts import fixed_protocol, fixed_smoke, full_inputs


class FixedSplitTests(unittest.TestCase):
    def test_target_membership_and_order_depend_only_on_domain_and_salt(self):
        domain = list(range(32, 0, -1))
        salt = 'cela-v3-s2-ah-v1'
        expected = sorted(domain, key=lambda i: hashlib.sha256(f'{salt}|graph_edge|M3|{i}'.encode()).digest())[:10]
        forward = inputs._target_roles(domain, 'graph_edge', 3, salt, .3)
        reverse = inputs._target_roles(domain[::-1], 'graph_edge', 3, salt, .3)
        self.assertEqual(forward['H'], [i for i in domain if i in expected])
        self.assertEqual(forward['A'], [i for i in domain if i not in expected])
        self.assertEqual(reverse, {role: ids[::-1] for role, ids in forward.items()})
        self.assertEqual(forward, inputs._target_roles(domain, 'graph_edge', 3, salt, .3))
        with self.assertRaisesRegex(ValueError, 'original domain'):
            inputs._target_roles([2, 2], 'graph_edge', 3, salt, .3)

    def test_source_is_stratified_in_an_independent_seed_and_domain_namespace(self):
        ids = list(range(50))
        labels = {i: int(i < 35) for i in ids}
        salt = 'cela-v3-s2-source-v1'
        def split(setting='graph_edge', source=2, seed=3405):
            roles, classes = inputs._stratified_source(ids[::-1], labels, setting, source, seed, salt, .8)
            self.assertEqual(classes, [0, 1])
            self.assertEqual([sum(labels[i] == c for i in roles['train']) for c in classes], [12, 28])
            self.assertEqual([sum(labels[i] == c for i in roles['val']) for c in classes], [3, 7])
            self.assertEqual(set(roles['train']) | set(roles['val']), set(ids))
            self.assertFalse(set(roles['train']) & set(roles['val']))
            return roles
        roles = split()
        self.assertEqual(roles, split())
        self.assertNotEqual(roles, split(seed=3406))
        self.assertNotEqual(roles, split(source=1))
        self.assertNotEqual(roles, split(setting='graph_node'))
        self.assertEqual(roles, inputs._stratified_source(ids, labels, 'graph_edge', 2, 3405, salt, .8)[0])
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            inputs._stratified_source(ids, labels | {100: 0}, 'graph_edge', 2, 3405, salt, .8)


class FixedInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.run_dir = root / 'run'
        cls.config = fixed_smoke.make_fixture(root / 'fixture')
        cls.plan = read_json(cls.config)
        cls.plan['seeds'] = [3405, 3406]
        cls.config.write_text(json.dumps(cls.plan))
        fixed_protocol.register(cls.run_dir, cls.config)
        cls.receipt = inputs.prepare(cls.run_dir, cls.config)

    def test_roles_offsets_and_source_split(self):
        for setting in self.plan['settings']:
            for target in self.plan['domains']:
                cfg = inputs.target_config(self.run_dir, self.config, setting, target)
                target_manifest = read_json(cfg['data']['manifest'])
                roles = target_manifest['roles']
                self.assertEqual(cfg['data']['role_scope'], 'target')
                self.assertNotIn('source_labels', target_manifest)
                self.assertEqual(inputs.target_ids(self.run_dir, setting, target), roles['H'])
                self.assertFalse(set(roles['A']) & set(roles['H']))
                offsets = Path(cfg['data']['manifest']).with_name('evaluation-offsets.json')
                meta = read_json(offsets)
                self.assertEqual(set(meta['scope_sha256']), {full_inputs._scope_key(roles['H'])})
                self.assertEqual({i for i, offset in enumerate(meta['offsets']) if offset is not None}, set(roles['H']))
                for seed in self.plan['seeds']:
                    src = inputs.source_config(self.run_dir, self.config, setting, target, seed)
                    manifest = read_json(src['data']['manifest'])
                    domain = roles['A'] + roles['H']
                    # The artificial source classes coincide with graph ID parity.
                    source, classes = inputs._stratified_source(
                        domain, {i: i % 2 for i in domain}, setting, target, seed,
                        self.plan['source_split'], self.plan['source_train_fraction'])
                    self.assertEqual((manifest['roles'], manifest['class_values']), (source, classes))
                    self.assertEqual(src['data']['role_scope'], 'source')
        self.assertEqual(inputs.prepare(self.run_dir, self.config), self.receipt)

    def test_target_roles_and_source_identity_can_be_loaded_with_all_label_reads_blocked(self):
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path.name.endswith(('_graph_labels.txt', '-labels.json')) or path.name == 'evaluation-offsets.json':
                raise AssertionError(f'Unexpected label access for {path.name}')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            setting, target = 'mutagenicity_edge', 1
            expected = inputs.target_ids(self.run_dir, setting, target)
            for source in [0, 2, 3]:
                for seed in self.plan['seeds']:
                    inputs.source_config(self.run_dir, self.config, setting, source, seed, source_labels=False)
                    cfg = inputs.target_config(self.run_dir, self.config, setting, target)
                    self.assertEqual(read_json(cfg['data']['manifest'])['roles']['H'], expected)

    def test_domain_or_role_changes_fail_even_with_a_rehashed_receipt(self):
        bundle = self.run_dir / 'inputs'
        setting, target = 'mutagenicity_edge', 0
        cfg = inputs.target_config(self.run_dir, self.config, setting, target)
        manifest = Path(cfg['data']['manifest'])
        domains_path = bundle / setting / 'domains.json'
        restore = {p: p.read_bytes() for p in (bundle / 'inputs.json', manifest, domains_path)}
        try:
            domains = read_json(domains_path)
            # Even a consistent swap of both target roles and domain membership
            # must fail against the independently registered original TU index.
            domains['0'], domains['1'] = domains['1'], domains['0']
            domains_path.write_text(json.dumps(domains))
            record = read_json(manifest)
            record['roles'] = inputs._target_roles(domains['0'], setting, target, self.plan['target_split'],
                                                  self.plan['target_holdout_fraction'])
            manifest.write_text(json.dumps(record))
            receipt = read_json(bundle / 'inputs.json')
            for path in [manifest, domains_path]:
                receipt['files'][str(path.relative_to(bundle))] = digest(path)
            (bundle / 'inputs.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(PermissionError, 'original index'):
                inputs.target_config(self.run_dir, self.config, setting, target)
            with self.assertRaisesRegex(PermissionError, 'original index'):
                inputs.verify_inputs(self.run_dir, self.config)
        finally:
            for path, blob in restore.items():
                path.write_bytes(blob)

    def test_freeze_must_exist_and_validate_actual_predictions_before_label_access(self):
        from legacy.s2_20261126.scripts import fixed_score

        seal = self.run_dir / 'FROZEN.json'
        self.addCleanup(seal.unlink, missing_ok=True)
        with patch.object(full_inputs, '_read_selected', side_effect=AssertionError('premature label access')):
            with self.assertRaises(FileNotFoundError):
                with inputs.evaluation_reader(self.run_dir, self.config, 'missing'):
                    self.fail('Missing freeze granted label access')
            write_json(seal, dict(kind='s2-fixed-freeze', units=0))
            with self.assertRaisesRegex(PermissionError, 'Incomplete'):
                with inputs.evaluation_reader(self.run_dir, self.config, digest(seal)):
                    self.fail('Partial matrix granted label access')
            units = len(self.plan['settings']) * 12 * len(self.plan['seeds'])
            seal.write_text(json.dumps(dict(kind='s2-fixed-freeze', units=units)))
            with patch.object(fixed_score, 'collect', wraps=fixed_score.collect) as collect:
                with self.assertRaises((FileNotFoundError, ValueError, KeyError, PermissionError)):
                    with inputs.evaluation_reader(self.run_dir, self.config, digest(seal)):
                        self.fail('Claimed direction count granted label access')
                collect.assert_called_once()

    def test_source_training_rejects_an_alternate_balanced_split(self):
        bundle = self.run_dir / 'inputs'
        args = (self.run_dir, self.config, 'mutagenicity_node', 0, 3405)
        path = Path(inputs.source_config(*args)['data']['manifest'])
        record = read_json(path)
        train, val = record['roles']['train'], record['roles']['val']
        left, right = next(i for i in train if i % 2 == 0), next(i for i in val if i % 2 == 0)
        train[train.index(left)], val[val.index(right)] = right, left
        train.sort()
        val.sort()
        changed = {path: record}
        for role, roster in record['roles'].items():
            changed[path.parent / record['source_labels'][role]] = {str(i): i % 2 for i in roster}
        receipt_path = bundle / 'inputs.json'
        originals = {p:p.read_bytes() for p in [*changed, receipt_path]}
        try:
            receipt = read_json(receipt_path)
            for p, payload in changed.items():
                p.write_text(json.dumps(payload))
                receipt['files'][str(p.relative_to(bundle))] = digest(p)
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(PermissionError, 'seeded CELA split'):
                inputs.source_config(*args)
        finally:
            for p, blob in originals.items():
                p.write_bytes(blob)

    def test_scoped_grant_reads_only_ordered_h_and_expires(self):
        from legacy.s2_20261126.scripts import fixed_score

        setting, target = 'mutagenicity_node', 1
        roles = read_json(inputs.target_config(self.run_dir, self.config, setting, target)['data']['manifest'])['roles']
        a, h = roles['A'], roles['H']
        key = f'{setting}/t{target}'
        frozen = dict(kind='s2-fixed-freeze', units=len(self.plan['settings']) * 12 * len(self.plan['seeds']),
                      A={key:a}, H={key:h}, class_values={setting:[0, 1]},
                      inputs_sha256=digest(self.run_dir / 'inputs/inputs.json'))
        seal = self.run_dir / 'FROZEN.json'
        self.addCleanup(seal.unlink, missing_ok=True)
        write_json(seal, frozen)
        # Matrix authorization is exercised separately above. Isolate the read
        # boundary here and instrument which label bytes enter the scorer.
        with patch.object(fixed_score, 'collect', return_value=(frozen, {}, [])):
            with inputs.evaluation_reader(self.run_dir, self.config, digest(seal)) as (read, _, _):
                with patch.object(full_inputs, '_read_selected', wraps=full_inputs._read_selected) as selected:
                    for invalid in (a, a + h, h[::-1], h[:-1], [h[0]] * len(h)):
                        with self.assertRaisesRegex(PermissionError, 'roster'):
                            read(setting, target, invalid, [0, 1])
                    with self.assertRaisesRegex(PermissionError, 'class mapping'):
                        read(setting, target, h, [1, 0])
                    selected.assert_not_called()
                    self.assertEqual(read(setting, target, h, [0, 1]), [i % 2 for i in h])
                    self.assertEqual(selected.call_args.args[-2:], (h, h))
            with self.assertRaisesRegex(PermissionError, 'Expired'):
                read(setting, target, h, [0, 1])


if __name__ == '__main__':
    unittest.main()
