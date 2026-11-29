"""Summarize the registered H replay without reading any labels or score tables."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np


SETTINGS = ('mutagenicity_node', 'mutagenicity_edge')
TARGETS = (0, 2, 3)
SEEDS = range(3405, 3410)
KEYS = ('b_norm', 'cosine', 'local_max', 'linear', 'actual')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def statistics(rows):
    values = np.asarray([[v[k] for k in KEYS] for v in rows], dtype=float)
    norm, cos, local_max, linear, actual = values.T
    if not np.isfinite(values[:, [0, 2, 3, 4]]).all():
        raise ValueError('nonfinite response')
    cos = cos[np.isfinite(cos)]
    abs_cos = np.abs(cos)
    residual = np.abs(actual - linear)
    margin = np.abs([row['zero_log_odds'] for row in rows])
    return dict(count=len(rows), cosine_defined=len(cos), mean_norm=norm.mean(),
                median_norm=np.median(norm), q90_norm=np.quantile(norm, .9),
                proportion_norm_lt_01=np.mean(norm < .1), proportion_norm_ge_05=np.mean(norm >= .5),
                mean_cosine=cos.mean() if len(cos) else None,
                mean_abs_cosine=abs_cos.mean() if len(cos) else None,
                median_abs_cosine=np.median(abs_cos) if len(cos) else None,
                proportion_abs_cosine_lt_01=np.mean(abs_cos < .1) if len(cos) else None,
                mean_local_max=local_max.mean(), mean_abs_linear=np.abs(linear).mean(),
                mean_abs_actual=np.abs(actual).mean(), mean_abs_linearization_error=residual.mean(),
                proportion_abs_actual_exceeds_local_max=np.mean(np.abs(actual) > local_max + 1e-10),
                proportion_margin_within_linear_radius=np.mean(margin <= local_max),
                weighted_abs_cosine=np.sum(np.abs(linear))/local_max.sum() if local_max.sum() else None)


def common_direction_rms(graphs, eta):
    """One shared direction, identical L2 radius, maximizing local RMS across this unit."""
    b = np.array([g['b'] for g in graphs], dtype=float)
    largest = np.linalg.eigvalsh(b.T @ b / len(b))[-1]
    rms = np.sqrt(np.mean((b @ eta)**2))
    ceiling = np.linalg.norm(eta) * np.sqrt(max(largest, 0.))
    return dict(rms_linear=rms, max_rms_shared_same_radius=ceiling,
                rms_fraction=rms/ceiling if ceiling else None)


def summarize(directory):
    tables = dict(graph=[], direction=[], unit=[], common=[])
    for setting, target in product(SETTINGS, TARGETS):
        accumulated = dict(graph=[], order=[])
        for seed in SEEDS:
            identity = dict(setting=setting, target=target, seed=seed)
            path = directory / setting / f'P1-P{target}' / f'seed{seed}.json'
            shard = json.loads(path.read_text())
            if any(shard[k] != val for k, val in identity.items()):
                raise ValueError(f'unexpected unit in {path}')
            records = shard['records']
            if len(records) != 325 + (target == 3) or len({g['id'] for g in records}) != len(records):
                raise ValueError(f'H coverage mismatch in {path}')
            if any(len(g['orders']) != 8 for g in records):
                raise ValueError(f'order coverage mismatch in {path}')
            levels = dict(graph=[g['graph'] for g in records],
                          order=[o for g in records for o in g['orders']])
            eta = np.asarray(shard['eta'])
            tables['common'].append(identity | common_direction_rms(levels['graph'], eta))
            for g, item in zip(records, levels['graph'], strict=True):
                row = dict(identity, graph_id=g['id'], eta_norm=np.linalg.norm(eta))
                row.update({k:item[k] for k in (*KEYS, 'zero_log_odds', 'adapted_log_odds')})
                row.update({f'b_{i}':a for i, a in enumerate(item['b'])})
                tables['graph'].append(row)
            for level, rows in levels.items():
                accumulated[level].extend(rows)
                tables['unit'].append(dict(identity, level=level, **statistics(rows)))
        for level, rows in accumulated.items():
            tables['direction'].append(dict(setting=setting, target=target, level=level, **statistics(rows)))
    if len(tables['graph']) != 9760:
        raise ValueError('expected the complete five-seed P1 H roster')
    for key, filename in [('graph', 'per-graph.csv'), ('direction', 'direction-summary.csv'),
                          ('unit', 'unit-summary.csv'), ('common', 'shared-direction-rms.csv')]:
        write_csv(directory / filename, tables[key])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    summarize(parser.parse_args().directory)
