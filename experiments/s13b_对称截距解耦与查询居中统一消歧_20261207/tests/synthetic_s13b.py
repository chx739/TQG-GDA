"""Synthetic inputs and independent frozen-history generation for CLI tests."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'scripts'))
from s13b_io import digest, encode, install_frozen_imports, load_registered, publish

PLAN = load_registered()
install_frozen_imports(PLAN)

from s9_io import Unit as OldUnit
from s10_linear import logistic_head
from s10_stats import q5
from s11b_v2_blind import Pack as Track1Pack
from s11b_v2_hypotheses import groups_by_size
from s11b_v2_io import query_tag, rng_for, tag
from s11b_v2_oracle import Grant, LabelSpec, append_event
from s11b_v2_update import ActiveFits, fold_out, minority_count
from s12_engine import BlindPack as Track2Pack
from s12_io import Unit as ExternalUnit
from s13b_engine import cohorts, native_query_key, save_predictions, zero_margins
from s13b_oracle import npz_channel, receipt_channel
from s13b_registry import PredictionReference, Roles, Unit
from s13b_score import _track1_scope_seed_keys, _track1_tag, parity_keys


class SyntheticRegistry:
    def __init__(self, folder, *, generate=False):
        self.folder = folder
        self.plan = dict(PLAN, budgets=[4], div_seeds=[1], gate_budget=4, bootstrap=12)
        units = [
            Unit(1, OldUnit('mol', 'full_gine', 'H3', 3405)),
            Unit(2, ExternalUnit('DD', 'up', 'gin', 3405)),
            Unit(2, ExternalUnit('molhiv', 'up', 'gcn', 3405)),
            Unit(2, ExternalUnit('molhiv', 'up', 'gin', 3405)),
            Unit(2, ExternalUnit('NCI1', 'down', 'gine', 3405)),
            Unit(2, ExternalUnit('molbbbp', 'down', 'gcn', 3405)),
        ]
        self.units = tuple(units)
        self.splits = {u.native.split_key: dict(n_graphs=100) for u in units if u.track == 2}
        self.paths = {i: folder / f'history{i}' for i in (1, 2)}
        self.upstream = {i: dict(self.plan, updates=dict(tau_uni=.25, dfr_rho=1., beta=[0, .25, .5, 1, 2, 4],
                              kl=.5, mu=[0, .25, 1, 4, 16, 64], min_gain_se=1., dir_lambda=1.),
                                 logit_clip=12., parity=1e-6,
                                 div=dict(min_exact=5, min_merged=10, heads=5, pca=64)) for i in (1, 2)}
        x = np.random.default_rng(541).normal(size=(98, 2))
        self.xa, self.xh, self.xs = x[:18], x[18:38], x[38:]
        self.ya, self.yh, self.ys = ((part[:, 0] + .21 * part[:, 1] > 0).astype(int)
                                     for part in (self.xa, self.xh, self.xs))
        self.a, self.h = np.arange(18), np.arange(18, 38)
        self.sizes = np.tile([5, 5, 12, 10], 5)
        self.grant = Grant(frozenset(self.a.tolist()), frozenset(self.h.tolist()) | {99},
                           frozenset(range(38, 98)))
        self.label_pins = {}
        self.blind = {1: dict(query_audit={}, files={}), 2: dict(blind_files={}, label_h_pins={'mode': 'isolated'})}
        self.a1 = NS(label_spec=lambda _: self.label_spec())
        if generate:
            self.generate()
        self.blind = json.loads((folder / 'historical_pins.json').read_bytes())
        self.blind = {int(k): v for k, v in self.blind.items()}
        self.diagnostic = {i: json.loads((p / 'diagnostic_manifest.json').read_bytes())
                           for i, p in self.paths.items()}

    def open_features(self):
        pass

    def roles(self, unit):
        tail = q5(self.h, self.sizes) if unit.dataset == 'ogbg-molhiv' else np.empty(0, dtype=int)
        return Roles(self.a, self.h, np.tile([5, 12], 9), self.sizes, tail, self.grant)

    def prediction_reference(self, unit, roles):
        data, _, _, _, _ = self.input_for(unit, roles)
        zero = {name: (p.a, p.h, p.lh) for name, p in zero_margins(unit, data).items()}
        return PredictionReference(self.a, self.xa[:, 1], self.xh[:, 1], None, 1., 0., 1.,
                                   1. if unit.direction == 'up' else -1., zero)

    def stage_asset(self, section, key):
        assert section == 'labels'
        path = self.folder / f'synthetic_{key[-1]}.npz'
        return path, json.loads((self.folder / 'synthetic_label_pins.json').read_bytes())[key[-1]]

    def active_channel(self, unit, roles):
        if unit.track == 1:
            rel = f'results/{unit.name}/oracle_receipts.jsonl'
            ref = {query_tag(strategy, k, s): native_query_key(unit, strategy, k, s)
                   for strategy, k, s in cohorts(self.plan)}
            return receipt_channel(self.paths[1] / rel, self.blind[1]['files'][rel], ref)
        path, expected = self.stage_asset('labels', 'fixture_A')
        return npz_channel(path, expected, self.a)

    def track2_history(self, unit):
        rel = f'results/blind/{unit.name}.json'
        raw = (self.paths[2] / rel).read_bytes()
        assert digest(raw) == self.blind[2]['blind_files'][rel]
        return json.loads(raw)

    def authorize_oracle(self, init):
        from s13b_engine import query_replay

        unit = next(u for u in self.units if u.name == init['unit'])
        roles = self.roles(unit)
        frozen = query_replay(self, unit)
        rows = [dict(key=query_tag(strategy, k, seed), rounds=[k],
                     first=frozen[native_query_key(unit, strategy, k, seed)])
                for strategy, k, seed in cohorts(self.plan)]
        grant = roles.grant
        if (init['channel'] != self.active_channel(unit, roles)
                or init['grants'] != [sorted(v) for v in (grant.a, grant.held, grant.source)]
                or init['registration'] != rows or Path(init['root']) != self.folder
                or init['journal'] != f'results/blind/{unit.name}/oracle.jsonl'):
            raise PermissionError('Synthetic independent Oracle grant differs')

    def label_spec(self):
        return LabelSpec(self.folder / 'synthetic_records.txt', self.label_pins.get('raw') or
                         json.loads((self.folder / 'synthetic_label_pins.json').read_bytes())['raw'], 100, False)

    def input_for(self, unit, roles):
        a, h = NS(ids=roles.a), NS(ids=roles.h, sizes=self.sizes)
        a_rank, h_rank = self.xa @ np.array([1., .35]), self.xh @ np.array([1., .35])
        a.wl, h.wl = self.xa[:, 1], self.xh[:, 1]
        a.gine, h.gine = a_rank, h_rank
        a.fixed_calls, h.fixed_calls = a_rank > 0, h_rank > 0
        base = logistic_head(self.xs, self.ys, 1.)
        xw = np.diag([.3, .2])
        sw = logistic_head(self.xs, self.ys, 1., extra=xw)
        up = unit.direction == 'up'
        sa = np.column_stack([a_rank, a.wl, a_rank, base(self.xa), sw(self.xa),
                              (sw if up else base)(self.xa), a.wl])
        sh = np.column_stack([h_rank, h.wl, h_rank, base(self.xh), sw(self.xh),
                              (sw if up else base)(self.xh), h.wl])
        data = NS(u=unit.native, a=a, h=h, y=self.ys, rho=1., precond=None,
                  delta_size=1. if up else -1., up_scale=up, scores_a=sa, scores_h=sh, logits_a=sa,
                  logits_h=sh, x_a=self.xa, x_h=self.xh, x_s=self.xs, base=base, sw_wl=sw, sw_penalty=xw,
                  anchor=NS(refs=np.arange(len(self.a)), a=a, h=h, alpha=1., intercept=0.),
                  alpha=1., intercept=0.)
        for suffix, x, score in (('a', self.xa, sa), ('h', self.xh, sh)):
            for name, idx in (('gnn', 0), ('tent', 1), ('wl', 1), ('wl_l', 1), ('fus', 2),
                              ('fus_l', 2), ('plain', 3), ('sw', 4), ('dir', 5)):
                attr = name + suffix if name.endswith('_l') else name + '_' + suffix
                setattr(data, attr, score[:, idx])
        committees = {j: dict(logit_a=np.column_stack([sa, sa[:, :3]]),
                              logit_h=np.column_stack([sh, sh[:, :3]]),
                              diagnostic=dict(fallback_count=0, effective_classes=6, unique_heads=6,
                                              mean_abs_rank_corr=.5)) for j in (0, 1)}
        groups = groups_by_size(roles.a_sizes, roles.a, 5, 10)
        diag = dict(group_sizes=[len(g) for g in groups], components=2,
                    delta_size=data.delta_size, up_scale=data.up_scale)
        if unit.track == 1:
            diag['wl_zero_rows'] = 0
        queries = {}
        for strategy, k, seed in cohorts(self.plan):
            rng = np.random.default_rng(113 * seed + len(strategy))
            queries[native_query_key(unit, strategy, k, seed)] = rng.permutation(len(a.ids))[:k]
        if unit.scope == 'DD/up/gin':
            # Exercise oracle-confirmed single-class fallback for one stability cohort.
            queries[native_query_key(unit, 'ad_v2_query', 4, 1)] = np.array([0, 1, 2, 4])

        if unit.track == 1:
            pack = Track1Pack(data)
        else:
            pack = Track2Pack(data)
        return data, committees, diag, queries, pack

    def generate(self):
        raw = self.folder / 'synthetic_records.txt'
        raw.write_bytes(b''.join(b'1\n' if i else b'0\n' for i in [*self.ya, *self.yh, *self.ys, 0, 0]))
        raw.chmod(0o600)
        self.label_pins['raw'] = digest(raw.read_bytes())
        for name, ids, y in (('A', self.a, self.ya), ('H', self.h, self.yh)):
            p = self.folder / f'synthetic_{name}.npz'
            save_predictions(p, dict(ids=ids, y=y))
            self.label_pins[name] = digest(p.read_bytes())
        publish(self.folder / 'synthetic_label_pins.json', encode(self.label_pins))

        history = {1: dict(blind_sha256='1' * 64, scopes={}), 2: dict(blind_sha256='2' * 64, units={})}
        for unit in self.units:
            plan = self.upstream[unit.track]
            data, hyp, _, queries, pack = self.input_for(unit, self.roles(unit))
            for name, margins in zero_margins(unit, data).items():
                pack.pair('gine_raw' if unit.track == 1 and name == 'gnn_raw' else name, 0, 0, margins)
            fits = ActiveFits(data, plan['updates'])
            for strategy, k, seed in cohorts(self.plan):
                if strategy != 'ad_v2_query':
                    continue
                ix = np.sort(queries[native_query_key(unit, strategy, k, seed)])
                y = self.ya[ix]
                folds = fold_out(y, rng_for(plan, unit.name, 'label-folds', *self.a[ix].tolist())) if minority_count(y) else None
                dr = fits.dir_anchored(ix, y, folds)
                pack.pair('ad_v2_dir_anchored', k, seed, dr[0])
                if not seed or unit.track == 1:
                    pack.pair('ad_v2_unified', k, seed, fits.unified(hyp[seed], ix, y, dr, fits.reweight(ix, y, folds))[0])
            path = self.paths[unit.track]
            arrays = pack.result()
            reference = {key: self.a[index].tolist() for key, index in queries.items()}
            if unit.track == 1:
                self.blind[1]['query_audit'][unit.name] = {key: dict(rounds=[dict(ids=ids)]) for key, ids in reference.items()}
                rel = f'results/{unit.name}/oracle_receipts.jsonl'
                journal = path / rel
                journal.parent.mkdir(parents=True)
                with journal.open('wb') as stream:
                    journal.chmod(0o600)
                    for key, ids in reference.items():
                        request = dict(query=key, round=0, ids=ids)
                        append_event(stream, request, 'reserved')
                        append_event(stream, dict(request, labels=self.ya[ids].tolist()), 'complete')
                self.blind[1]['files'][rel] = digest(journal.read_bytes())
                records = {}
                for key in parity_keys(self.plan, unit):
                    native = _track1_tag(key)
                    if key.split('__')[2] == 'R0':
                        members = _track1_scope_seed_keys(key, self.upstream[1]['div_seeds'])
                        vals = [float(roc_auc_score(self.yh, arrays['score'][pack.out[_track1_tag(t)]['slot']]))
                                for t in members]
                        records[native] = dict(auc=dict(primary=vals[0], mean=float(np.mean(vals)), n_seeds=len(vals)))
                history[1]['scopes'][unit.scope] = {'all': dict(points=records)}
                for leaf, payload in (('blind_artifacts.json', encode(dict(methods=pack.out))), ('blind_predictions.npz', arrays)):
                    rel = f'results/{unit.name}/{leaf}'
                    if isinstance(payload, bytes):
                        publish(path / rel, payload)
                    else:
                        save_predictions(path / rel, payload)
                    self.blind[1]['files'][rel] = digest((path / rel).read_bytes())
            else:
                rel = f'results/blind/{unit.name}.json'
                publish(path / rel, encode(dict(query_ids=reference, rho=data.rho)))
                self.blind[2]['blind_files'][rel] = digest((path / rel).read_bytes())
                history[2]['units'][unit.name] = dict(metrics={
                    key: dict(auc=float(roc_auc_score(self.yh, arrays['score'][pack.out[key]['slot']])))
                    for key in parity_keys(self.plan, unit)
                })
        for track, table in history.items():
            raw_history = encode(table)
            path = self.paths[track]
            publish(path / 'results_aggregate.json', raw_history)
            pin = {'files': {'results_aggregate.json': digest(raw_history)}} if track == 1 else {
                'results_aggregate_sha256': digest(raw_history)}
            publish(path / 'diagnostic_manifest.json', encode(dict(blind_sha256=table['blind_sha256'], **pin)))
        publish(self.folder / 'historical_pins.json', encode(self.blind))


if __name__ == '__main__':
    import s13b_engine
    import s13b_oracle
    import s13b_score
    import s13b_seal
    from s13b_update import CenteredFits, QueryCenter
    from s11b_v2_update import Margins
    from s13b_run import main

    folder, *argv = sys.argv[1:]
    folder = Path(folder)
    if argv and argv[0] == 'unregistered-oracle-test':
        s13b_oracle.serve(argv[1:], lambda _: None)
        raise SystemExit(0)
    if argv and argv[0] == 'synthetic-oracle':
        registry = SyntheticRegistry(folder)
        s13b_oracle.serve(argv[1:], registry.authorize_oracle)
        raise SystemExit(0)
    if argv == ['generate']:
        SyntheticRegistry(folder, generate=True)
        raise SystemExit(0)
    if argv[0] == 'blind':
        def forbid_evaluation_files(event, args):
            if event == 'open' and isinstance(args[0], (str, bytes)):
                name = os.fsdecode(args[0])
                if name.endswith(('synthetic_records.txt', 'synthetic_H.npz', 'results_aggregate.json')):
                    raise AssertionError(f'Blind subprocess opened protected data: {name}')

        sys.addaudithook(forbid_evaluation_files)

    read_h = s13b_score.evaluation_labels

    def track_decode(*args):
        with (folder / 'h_decodes.log').open('a') as stream:
            stream.write('H decode\n')
        return read_h(*args)

    def prepare_fixture(registry, unit, roles):
        return registry.input_for(unit, roles)

    s13b_score.evaluation_labels = track_decode
    s13b_engine.prepare_input = prepare_fixture
    s13b_oracle._command = lambda: [sys.executable, '-B', __file__, str(folder), 'synthetic-oracle']
    fault = os.environ.get('S13B_FIXTURE_FAULT')
    if fault == 'unaligned':
        QueryCenter.fit = classmethod(lambda cls, values, rows, clip: cls(0., 1. - 1e-8, clip))
    elif fault == 'forged-direction':
        original = CenteredFits.dir_sym

        def forge(fits, ix, y, folds):
            pred, diag, oof = original(fits, ix, y, folds)
            if diag['n_min'] != 0:
                pred = Margins.logits(fits.an.base_a + .1, fits.an.base_h + .1)
                diag.update(mu=.25, mu_cv=.25, fallback=False, cv={'0.25': dict(gain=.3, se=.01)},
                            calibration={'0': diag['calibration']['0'], '0.25': [.1] * 3})
            return pred, diag, oof

        CenteredFits.dir_sym = forge
    if os.environ.get('S13B_FIXTURE_LEGACY_SEAL') == '1':
        s13b_seal.replay_all = lambda *_: None
    main(argv, folder=folder, registry_factory=lambda _: SyntheticRegistry(folder))
