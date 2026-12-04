"""Independent post-freeze replay, scoring and deterministic report checks."""
import math

import numpy as np

from access import Archive, S7_SUMMARY_SHA
from adapt import unit_path
from analysis import score
from common import EXP, S7, S7_RUN, checked, encode_json, load, units
from report import render
from seal import Seal, verify_seal


def verify_s7_blind(seal, run=S7_RUN):
    for unit in units(seal.plan):
        item = load(unit_path(seal.folder, unit))
        p = run / 'predictions' / (unit.name + '.json')
        historical = checked(p, seal.archive.s7_member(p))
        local = item['suites']['main']['methods']
        if item['ids'] != historical['ids']:
            raise ValueError(f'S7 blind roster mismatch for {unit.name}')
        fields_by_method = (
            ('gine', 'gine', ('score', 'natural', 'equal')),
            # S7 applies its reference budget to the WL candidate's natural action.
            ('wl', 'wl', ('score', 'equal')),
            ('fixed_fusion', 'mid', ('score', 'natural', 'equal')),
        )
        for s8, s7, fields in fields_by_method:
            for field in fields:
                if not np.array_equal(local[s8][field], historical['methods'][s7][field]):
                    raise ValueError(f'S7 blind prediction mismatch for {unit.name}/{s8}/{field}')
        if not np.array_equal(local['wl']['natural'], np.asarray(local['wl']['score']) > 0.):
            raise ValueError(f'Frozen WL-SVM natural threshold differs for {unit.name}')
    return len(units(seal.plan))


def verify_s7_metrics(summary, published):
    if summary['independent_test'] is not False:
        raise ValueError('Historical evaluation designation differs')
    fields = {'natural_acc': 'natural_acc', 'natural_ba': 'natural_ba', 'auc': 'auc',
              'equal_acc': 'equal_acc', 'delta_tp_vs_gine': 'delta_tp', 'n_positive': 'n_positive'}

    def key(row):
        return tuple(row[k] for k in ('track', 'split', 'case', 'seed'))

    s7 = {key(r): r['metrics']['mid'] for r in published['units'] if r['case'] != 'S3_alt'}
    s8 = {key(r): r for r in summary['units']}
    if len(s8) != len(summary['units']) or set(s8) != set(s7):
        raise ValueError('Published S7 metric coverage differs')
    for identity, row in s8.items():
        actual = row['suites']['main']['methods']['fixed_fusion']['metrics']
        reference = s7[identity]
        for name, old in fields.items():
            if not math.isclose(actual[name], reference[old], rel_tol=0., abs_tol=1e-12):
                raise ValueError(f'Published S7 mid metric differs for {identity}/{name}')
    return len(s8)


def verify(seal, *, historical_run=S7_RUN, historical_summary=None):
    digest = verify_seal(seal)
    n_blind = verify_s7_blind(seal, historical_run)
    summary, aggregate = score(seal)
    if historical_summary is None:
        historical_summary = checked(S7 / 'results_summary.json', S7_SUMMARY_SHA)
    n_metrics = verify_s7_metrics(summary, historical_summary)
    expected = {'results_summary.json': encode_json(summary),
                'results_aggregate.json': encode_json(aggregate),
                'REPORT.md': render(summary, aggregate).encode()}
    for name, rendered in expected.items():
        if (seal.folder / name).read_bytes() != rendered:
            raise ValueError(f'Rendered output differs: {name}')
    return dict(frozen_sha256=digest, s7_blind_units=n_blind, s7_metric_units=n_metrics)


def main():
    plan = load(EXP / 'configs/plan.json')
    print('INDEPENDENT VERIFY', verify(Seal(EXP, Archive.open(), plan)), flush=True)


if __name__ == '__main__':
    main()
