"""CPU-only fixture, no registered data. Run with one BLAS thread."""
from pathlib import Path
import sys
from unittest.mock import patch
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_v221_pipeline import synthetic, p, role, gate
import v221_evidence as ev

DATA = p.PLAN['datasets']
GROUPS = dict(single=DATA[:2], dual=DATA[2:])
WIDTH = {d: 4 if d in ('PROTEINS_node', 'NCI1_edge') else 12 for d in DATA}


def fixture(root):
    _, plan, reg = synthetic(root)
    plan['datasets'] = DATA
    plan['epoch_diagnostic']['units'] = DATA[-2:]
    regs = {d: dict(reg, outputs_per_unit=len(ev.expected_core(plan, d))) for d in DATA}
    p.PLAN, p.REG = plan, regs
    p.LABELS = {d: role.label_path(reg['inputs']) for d in DATA}
    p.INDEX = {d: [root / k for k in reg['pins']] for d in DATA}
    role.REPO = p.REPO = root
    def check(plan_arg):
        gate.need(plan_arg == plan, 'fixture registration')
    ev._registered = check
    def cpu(card):
        gate.need(card == dict(device='cpu'), 'CPU only')
    p.producer.hardware = cpu


def produce(root, side):
    base = root / side
    binding = dict(run_id=side, snapshot='1'*64, approval_id=side,
                   approval_sha256=p.digest(side.encode()), versions=dict(cpu='fixture'),
                   runner_session='runner'+side, host='host'+side, coordinator_signoff='lead')
    with patch.object(p.socket, 'gethostname', lambda: binding['host']):
        for d in GROUPS[side]:
            print('Synthetic launch', side, d, WIDTH[d])
            unit = p._Unit(base, d, binding, None, WIDTH[d])
            unit.blind(unit.pilot())
    return binding

import closeout as c
import shutil
from copy import deepcopy


class Distributed(unittest.TestCase):
    def test_controller_pins(self):
        import os
        with tempfile.TemporaryDirectory(dir=gate.DISK) as tmp:
            path = Path(tmp) / 'record'
            for data in (b'{"side":1,"side":2}', b'{"side":2}'):
                path.write_bytes(data)
                with patch.dict(os.environ, PIN_TEST=str(path), PIN_TEST_SHA256=p.sha(path)):
                    with self.assertRaises(ValueError):
                        c.trusted('PIN_TEST')
                    path.chmod(0o400)
                    if data.count(b'side') == 2:
                        with self.assertRaises(ValueError):
                            c.trusted('PIN_TEST')
                    else:
                        self.assertEqual(c.trusted('PIN_TEST'), dict(side=2))
                    path.chmod(0o600)

    def test_chain(self):
        with tempfile.TemporaryDirectory(dir=gate.DISK) as temp:
            out = Path(temp)
            root = out
            fixture(root)
            bindings = {s: produce(root, s)
                        for s in GROUPS}
            origins = {s: dict(host='host'+s, run=s, approval=bindings[s]['approval_sha256'],
                               runner='runner'+s, scorer='score'+s, verifier='verify'+s)
                       for s in GROUPS}
            a = dict(code=p.sha(Path(c.__file__)), snapshot=c.PARENT, authors=['writer'],
                     reviewer='reviewer', controller='controller', review='e'*64, verdict='PASS',
                     authorized=True, origins=origins)
            spec = dict(snapshot=c.PARENT, datasets=DATA)
            c.approval(a, spec)
            with self.assertRaises(ValueError):
                c.approval(dict(a, reviewer='writer'), spec)
            with self.assertRaises(ValueError):
                c.authorize(a, 'score', 'dual', 'runnerdual')
            with self.assertRaises(ValueError):
                c.authorize(a, 'verify', 'dual', 'scoredual')
            paths = {s: c.Paths(root / s, out / 'isolated' / s) for s in GROUPS}
            original = dict(approval=c.pin(a), units={})
            for s, names in GROUPS.items():
                for d in names:
                    file = root / s / 'exports' / d / 'unit.json'
                    unit = p.read(file)
                    original['units'][d] = dict(seal=p.sha(file), pilot=unit['pilot_sha256'],
                                                ready=unit['source_ready'], workers=WIDTH[d])
            c.originals(a, original)
            bad = deepcopy(original)
            del bad['units'][DATA[0]]
            with self.assertRaises(ValueError):
                c.originals(a, bad)
            bad = deepcopy(original)
            bad['units'][DATA[1]] = bad['units'][DATA[0]]
            with self.assertRaises(ValueError):
                c.originals(a, bad)

            def run(action, side, record=original, frozen=None, release=None):
                with patch.object(p.socket, 'gethostname', lambda: 'host'+side), \
                        patch.object(c, 'device', lambda u, s: p.producer.hardware(u['card'])):
                    return c.local_action(action, paths[side], side, bindings[side], record,
                                          frozen, release)
            bad = deepcopy(original)
            for d, width in WIDTH.items():
                for wrong in (16 - width, float(width), True):
                    bad = deepcopy(original)
                    bad['units'][d]['workers'] = wrong
                    with self.assertRaisesRegex(ValueError, 'launch schedule'):
                        c.originals(a, bad)
            bad = deepcopy(original)
            del bad['units']['NCI1_edge']['workers']
            with self.assertRaises(ValueError):
                c.originals(a, bad)
            bad = deepcopy(original)
            bad['units']['NCI1_edge']['workers'] = 12
            bad['units']['NCI1_node']['workers'] = 4
            with self.assertRaisesRegex(ValueError, 'launch schedule'):
                c.originals(a, bad)
            # Independently exercise local comparison with real fixture seals unchanged.
            with self.assertRaises(ValueError):
                run('freeze', 'dual', bad)
            self.assertFalse((paths['dual'] / 'freeze').exists())
            print('Opposite and swapped widths rejected, original seals unchanged')
            bad = deepcopy(original)
            x, y = bad['units'][DATA[0]], bad['units'][DATA[2]]
            x['seal'], y['seal'] = y['seal'], x['seal']
            with self.assertRaises(ValueError):
                run('freeze', 'single', bad)
            with self.assertRaises(ValueError):
                run('score', 'single')
            hosts = {s: run('freeze', s) for s in GROUPS}
            pins = {s: c.pin(h) for s, h in hosts.items()}
            with self.assertRaises(ValueError):
                c.joint(original, dict(single=hosts['single']), pins)
            with self.assertRaises(ValueError):
                c.joint(original, hosts, dict(single=pins['dual'], dual=pins['single']))
            bad = deepcopy(hosts)
            bad['dual']['families'].popitem()
            with self.assertRaises(ValueError):
                c.joint(original, bad, dict(pins, dual=c.pin(bad['dual'])))
            frozen = c.joint(original, hosts, pins)
            self.assertEqual(sum(len(h['families']) for h in hosts.values()), 12)
            print('Joint freeze complete: six units, twelve families')
            release = dict(global_sha256=c.pin(frozen), authorize='score+verify', controller='controller')
            with self.assertRaises(ValueError):
                c.release_ok(a, frozen, dict(release, global_sha256=pins['single']))
            c.release_ok(a, frozen, release)
            reports = {}
            for s in GROUPS:
                run('score', s, original, frozen, release)
                reports[s] = run('verify', s, original, frozen, release)
                with patch.object(p.socket, 'gethostname', lambda: 'host'+s):
                    p.schedule(c.audit_local, [(paths[s], s, bindings[s], original, True)])
                for d in GROUPS[s]:
                    path = paths[s].out / 'analysis' / d / 'ANALYSIS.md'
                    path.parent.mkdir(parents=True)
                    path.write_text('fixture')
                record = c.analysis_record(paths[s], s, reports[s])
                path.write_text('modified')
                self.assertNotEqual(record, c.analysis_record(paths[s], s, reports[s]))
            bad = deepcopy(reports)
            bad['single']['results'][DATA[0]]['private'] = []
            with self.assertRaises(ValueError):
                c.merge(bad, frozen, release, out / 'bad')
            c.merge(reports, frozen, release, out / 'merged')
            blind = out / 'reference'
            for s, names in GROUPS.items():
                for d in names:
                    shutil.copytree(root / s / 'exports' / d / 'blocks', blind / d / 'blocks')
            idx = {d: p.indices(p.REG[d]) for d in DATA}
            ref = dict(fixture=True)
            h = ev.freeze(blind, p.PLAN, idx, ref)
            def labels(d, source, target, gids):
                return role.split_labels(p.LABELS[d], gids, 32)['y']
            expected = out / 'expected'
            ev.score(blind, expected, p.PLAN, idx, ref, h, labels)
            for rel in ev._inventory(expected) - {'score_manifest.json'}:
                name = rel.split('/')[0]
                actual = out / 'merged'
                if name in DATA:
                    side = next(s for s in GROUPS if name in GROUPS[s])
                    actual = paths[side] / 'score' / 'out'
                self.assertEqual((expected / rel).read_bytes(), (actual / rel).read_bytes(), rel)
            print('Equivalent outputs', len(ev._inventory(expected))-1)
            altered = paths['single'] / 'score' / 'out/grid_deltas.csv'
            altered.write_bytes(altered.read_bytes()+b'x')
            with self.assertRaises(ValueError):
                c.aggregate(paths['single'], 'single', frozen, release)
            local = dict(freezes=c.seals(original, 'single'), originals=c.pin(original),
                         global_sha256=hosts['single']['freeze'], joint=c.pin(frozen),
                         release=c.pin(release))
            redo = out / 'redo'
            redo.mkdir()
            class Recheck(c.Paths):
                def __truediv__(self, key):
                    return redo if key == 'verify' else super().__truediv__(key)
            with patch.object(p.socket, 'gethostname', lambda: 'hostsingle'), self.assertRaises(ValueError):
                p.schedule(c.restricted, [('verify', Recheck(root/'single', paths['single'].out),
                                           'single', bindings['single'], local)])
            self.assertFalse((redo / 'receipt').exists())


if __name__ == '__main__':
    unittest.main()
