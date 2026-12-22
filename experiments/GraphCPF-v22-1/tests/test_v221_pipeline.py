"""Run with CPU-only, single-thread Python. All files are generated under a fresh temp root."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import v221_pipeline as p
import v221_role as role
import v221_approval as gate
import v221_archive as archive


def synthetic(base):
    import numpy as np
    name = 'Synthetic'
    files = {}
    def raw(key, rows):
        file = base / f'{name}_{key}.txt'
        file.write_text(''.join(str(r) + '\n' for r in rows))
        files[file.name] = p.sha(file)
        return file.name
    raw('graph_indicator', [i + 1 for i in range(32) for _ in range(4)])
    node_type = raw('node_labels', [(i * 3 + k) % 7 for i in range(32) for k in range(4)])
    raw('A', [f'{4*i+a},{4*i+b}' for i in range(32)
              for a, b in [(1, 1), (1, 2), (2, 1), (2, 3), (3, 4)]])
    spec = dict(raw_root=str(base), tu_dataset=name, graphs=32, raw_sha256=files.copy(),
                graphs_by_domain={str(i): 8 for i in range(4)},
                node_type_field=node_type, continuous_node_fields=[])
    raw('graph_labels', [-2, 5]*16)
    pins = {}
    for i in range(4):
        path = base / f'split_{i}.npy'
        np.save(path, np.arange(8*i, 8*i+8)[::-1])
        pins[path.name] = p.sha(path)
    reg = dict(inputs=spec, pins=pins, units=12, outputs_per_unit=12)
    plan = copy.deepcopy(p.PLAN)
    plan.update(datasets=[name], seeds=[3405], grid={k: [v] for k, v in plan['defaults'].items()})
    plan['epoch_diagnostic']['units'] = [name]
    plan['grid']['source_loss'].append('natural')
    return name, plan, reg


class Pipeline(unittest.TestCase):
    def test_denial(self):
        with tempfile.TemporaryDirectory(dir=gate.DISK) as tmp:
            root = Path(tmp)
            allow, deny = root / 'allow', root / 'deny'
            allow.write_text('ok')
            deny.write_text('private')
            def check():
                role.restrict([allow], [], [deny])
                self.assertEqual(allow.read_text(), 'ok')
                with self.assertRaises(PermissionError):
                    os.open(allow, os.O_WRONLY)
            p.schedule(check, [()])

    def test_approval(self):
        spec = dict(datasets=p.PLAN['datasets'], snapshot='0'*64, versions={}, primary_key='C')
        d = spec['datasets'][0]
        fields = dict(spec, approval_id='mock', run_id='sample', reviewer_session='review',
                      coordinator_signoff='lead', runner_session='run', scorer_session='score',
                      author_sessions=['author'], user_run_auth='synthetic', authorized=True,
                      allowed_actions=['blind'], verdict='PASS', review_evidence='mock:1',
                      synthetic_tests='unit')
        for changes in (dict(verdict='HOLD'), dict(reviewer_session='author'),
                        dict(authorized=False), dict(snapshot='1'*64), dict(allowed_actions=[])):
            with self.assertRaises(ValueError):
                gate.approved(dict(fields, **changes), spec, d, 'blind', 'run')
        with self.assertRaises(ValueError):
            gate.approved(fields, spec, d, 'score', 'score')
        binding = dict(run_id='mock', snapshot='0'*64, approval_sha256='1'*64, coordinator_signoff='lead')
        with self.assertRaises(ValueError):
            gate.released(dict(binding, freezes={d: 'a'*64}), binding, spec['datasets'], d, 'a'*64)

    def test_missing_external_approval(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(KeyError):
            gate.protected('APPROVAL_JSON')

    def test_lineage_and_device(self):
        with tempfile.TemporaryDirectory(dir=gate.DISK) as tmp:
            root = Path(tmp)
            unit = p._Unit(root / 'new', next(iter(p.REG)), dict(run_id='new', prior_run_id='old'), None, 1)
            args = (unit.pilot_fit, 0, 3405, None, True)
            self.assertIsNone(unit.attempt(*args)['prior_attempt'])
            old = root / 'old' / unit.pilot_fit.relative_to(unit.base) / 'ledger'
            old.mkdir(parents=True)
            token = p.producer.attempt_id('old', unit.d, 0, 3405, None, True)
            (old / (token + '.jsonl')).touch()
            self.assertEqual(unit.attempt(*args)['prior_attempt'], token)
            self.assertNotEqual(unit.attempt(*args)['attempt_id'], token)
        card = dict(index=1, name='NVIDIA GeForce RTX 4080 SUPER', total_mib=16376,
                    used_mib=0, pci='00000000:01:00.0', driver='555.11',
                    uuid='GPU-11111111-1111-1111-1111-111111111111')
        p.producer.hardware(card)
        for changes in (dict(used_mib=512), dict(pci=''), dict(uuid='bad'), dict(extra=1)):
            with self.assertRaises(ValueError):
                p.producer.hardware(dict(card, **changes))

    def test_recipes(self):
        recipes = list(p.run.recipes(p.PLAN))
        self.assertEqual(len(set(map(p.encode, recipes))), 16)
        self.assertTrue(all(p.PLAN['defaults'][k] == v for k, v in recipes[0].items()))

    def check_producer(self, base, d, reg, plan, binding, unit):
        original = p.read(unit.export / 'unit.json')
        ids = p.indices(reg)
        pin = p.sha(unit.export / 'unit.json')
        p.producer.check_local(base, d, pin, original, plan)
        for mutate in [lambda u: u.pop('fits'), lambda u: u['fits'].pop('0-3405'),
                       lambda u: u['binding'].update(snapshot='2'*64),
                       lambda u: u['binding'].update(run_id='other'),
                       lambda u: u['binding'].update(versions={}),
                       lambda u: u.update(source_ready='3'*64),
                       lambda u: u.update(host='different'),
                       lambda u: u['audit'].update(denied=[]),
                       lambda u: u['blocks']['0-1-3405.bin'].update(fit_sha256='0'*64),
                       lambda u: u['fits']['0-3405']['weights'].pop('0'),
                       lambda u: u.update(unexpected=True)]:
            damaged = copy.deepcopy(original)
            mutate(damaged)
            with self.assertRaises(ValueError):
                p.producer.validate(damaged, d, plan, reg, binding, base, ids)
        with self.assertRaises(ValueError):
            p.producer.check_local(base, d, '0'*64, original, plan)
        receipt = unit.targets / '0-1-3405/receipt'
        receipt.rename(receipt.with_suffix('.saved'))
        with self.assertRaises(FileNotFoundError):
            p.producer.check_local(base, d, pin, original, plan)
        receipt.with_suffix('.saved').rename(receipt)
        extra = unit.export / 'extra'
        extra.touch()
        with self.assertRaises(ValueError):
            p.producer.check_local(base, d, pin, original, plan)
        extra.unlink()

    def test_clean_chain(self):
        import v221_evidence as ev
        import v221_adapt as adapt
        original = adapt._Scope.source_control

        def observed(scope, cfg):
            v, a, info = original(scope, cfg)
            if scope.target is not None:
                transform = [None if x is None else x.tolist() for x in (scope.P, scope.mu, v)]
                info = dict(info, test_transform=p.digest(p.encode([transform, a])))
            return v, a, info
        with tempfile.TemporaryDirectory(dir=gate.DISK) as tmp:
            base = Path(tmp)
            d, plan, reg = synthetic(base)
            (base / 'configs').mkdir()
            p.put(base / 'configs/plan.json', plan)
            placeholder = base / 'empty'
            placeholder.touch()
            def cpu_only(card):
                self.assertEqual(card, dict(device='cpu'))

            with patch.multiple(p, ROOT=base, REPO=base, PLAN=plan, REG={d: reg}, LABELS={d: role.label_path(reg['inputs'])},
                                INDEX={d: [base / k for k in reg['pins']]}), \
                    patch.object(role, 'REPO', base), patch.object(ev, '_registered', lambda _: None), \
                    patch.object(adapt._Scope, 'source_control', observed), \
                    patch.object(p.producer, 'hardware', cpu_only), \
                    patch.object(archive, '_approval', lambda *_: None), \
                    patch.dict(os.environ, APPROVAL_JSON=str(placeholder)):
                binding = dict(run_id='synthetic', snapshot='1'*64, approval_id='fixture',
                               approval_sha256=p.sha(placeholder), versions=dict(cpu='fixture'),
                               host=p.socket.gethostname(), coordinator_signoff='fixture')
                unit = p._Unit(base, d, binding, None, 1)
                pilot = unit.pilot()
                self.assertFalse(unit.export.exists())
                with self.assertRaises(ValueError):
                    unit.blind('0'*64)
                unit.blind(pilot)
                with self.assertRaises(FileExistsError):
                    unit.blind(pilot)
                costs = p.read(unit.export / 'costs.json')
                self.assertEqual(costs['h_fits'], 4)
                self.assertEqual(costs['stages']['fit']['completed'], 8)
                self.assertEqual(costs['stages']['fold']['completed'], 16)
                self.assertEqual(costs['first_default']['stages']['fit']['completed'], 1)
                self.assertEqual(costs['stages']['family']['counts']['logical_rows'], 12*(12+4))
                self.assertIn('write_seconds', costs['first_default'])
                first = p.read(unit.pilot_fit / 'receipt')['fits'][0]
                self.assertEqual(first, p.read(unit.sources / '0-3405/receipt')['fits'][0])
                self.assertEqual(p.read(unit.targets / '0-1-3405/receipt')['reused_block'],
                                 p.read(unit.fragment / 'receipt')['block'])
                self.check_producer(base, d, reg, plan, binding, unit)
                folder = unit.sources / '0-3405'
                record = p.read(folder / 'receipt')['fits'][0]['h']
                with self.assertRaises(ValueError):
                    p.run.control(folder, record, 'bad')
                self.assertEqual(len(p.run.control(folder, record, record['checkpoint'])), 1)
                for target in (1, 2, 3):
                    root = unit.targets / f'0-{target}-3405'
                    _, _, rows, _ = ev._read(root, (d, 0, target, 3405), list(range(8*target, 8*target+8)))
                    h = rows['H'][1]
                    if target == 1:
                        first = h
                    self.assertEqual(h['beta'], first['beta'])
                    self.assertEqual(h['alpha'], first['alpha'])
                    self.assertEqual(h['source_control_sha256'], record['sha256'])
                    self.assertEqual(h['test_transform'], first['test_transform'])
                for action in ('freeze', 'score', 'verify'):
                    slot = base / action
                    slot.mkdir()
                    release = dict(binding, freezes={d: p.sha(unit.export / 'unit.json')})
                    if action != 'freeze':
                        release['global_sha256'] = p.sha(base / 'freeze/blind/freeze.json')
                    p.schedule(p._global_role, [(action, base, binding, slot, release)])
                result = p.read(base / 'verify/receipt')['result']
                self.assertTrue(result['rescored'])
                self.assertEqual(len(result['families']), 2)
                slot = base / 'common' / d
                slot.mkdir(parents=True)
                p.schedule(p.project, [(base, d, slot, binding, release)])
                reports = base / 'reports' / d
                self.assertEqual(p.read(reports / 'diagnostic_manifest.json')['predictions'], 144)
                self.assertEqual(p.read(reports / 'diagnostic_manifest.json')['grid_predictions'], 48)
                self.assertTrue(p.read(reports / 'grid/verify_receipt.json')['rescored'])
                self.assertIn(p.read(unit.private / 'ready.json'), (base / 'logs' / d / 'run.log').read_text())
                self.assertIn('rescored=True', (base / 'logs' / d / 'run.log').read_text())


if __name__ == '__main__':
    unittest.main()
