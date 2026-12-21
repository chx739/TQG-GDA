"""Per-unit scores. H rows follow the original printed column order in Tables 17–22."""
import csv
import io
import numpy as np
from scipy.stats import rankdata

from config import ADAPTERS, PLAN, DIRECTIONS, REFERENCES, SEEDS, keys, require
from storage import read_json

ORDER = tuple(map(tuple, PLAN['reference_order']))
H = {row['key']: (row['table'], row['H_average'], row['H_directions'])
     for ds in ADAPTERS.values() for row in ds['shifts'].values()}
REPORTS = ('summary.csv', 'directions.csv', 'seeds.csv')


def win(acc, baseline):
    return int(acc > baseline + 1e-8)


def metrics(y, pred, pi, verify):
    z, evidence, probe = (np.asarray(pred[k], dtype=float) for k in ('z', 'evidence', 'probe'))
    neural=np.asarray(pred['neural'],dtype=float)
    for x in (z, evidence, probe, neural):
        require(x.shape == y.shape and np.isfinite(x).all(), 'invalid prediction')
    require(pi == .5 and np.array_equal(z, evidence), 'prior adjustment forbidden')
    pos = y == 1
    n, m = int(pos.sum()), int((~pos).sum())
    require(n and m and np.isin(y, [0, 1]).all(), 'invalid target classes')

    def auc(x):
        return 100. * (rankdata(x)[pos].sum() - n * (n + 1) / 2.) / (n * m)

    right = (z >= 0) == pos
    result = dict(ACC=100. * right.mean(), AUROC=auc(z),
                  balanced=50. * (right[pos].mean() + right[~pos].mean()),
                  NLL=np.logaddexp(0., np.where(pos, -z, z)).mean(),
                  positive=100. * (z >= 0).mean(), evidence_ACC=100. * ((evidence >= 0) == pos).mean(),
                  evidence_AUROC=auc(evidence), probe_AUROC=auc(probe),neural_AUROC=auc(neural))
    if verify:
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        check = [100 * np.count_nonzero((z >= 0) == y) / len(y), 100 * roc_auc_score(y, z),
                 100 * balanced_accuracy_score(y, z >= 0), (np.logaddexp(z, 0.) - y * z).mean(),
                 100 * np.count_nonzero(z >= 0) / len(y), 100 * np.count_nonzero((evidence >= 0) == y) / len(y),
                 100 * roc_auc_score(y, evidence), 100 * roc_auc_score(y, probe), 100 * roc_auc_score(y, neural)]
        require(np.allclose(list(result.values()), check, rtol=0., atol=1e-10), 'metric disagreement')
    return result


def mean_rows(rows):
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def table(rows, ref, wins=None, **identity):
    for method, row in rows.items():
        rec = dict(**identity, method=method, ACC=row['ACC'], delta_H=row['ACC'] - ref,
                   wins_H=win(row['ACC'], ref) if wins is None else wins[method])
        rec.update(row)
        for name in REFERENCES:
            rec['delta_' + name] = row['ACC'] - rows[name]['ACC']
            rec['probe_delta_' + name] = row['probe_AUROC'] - rows[name]['probe_AUROC']
            rec['neural_delta_'+name] = row['neural_AUROC'] - rows[name]['neural_AUROC']
            rec['auc_delta_'+name] = row['AUROC'] - rows[name]['AUROC']
        rec['replay_AUROC']=row['probe_AUROC']
        yield rec


def csv_bytes(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f'{v:.12f}' if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    return buf.getvalue().encode()


def filename(s, t, seed):
    return f's{s}_t{t}/{seed}.json'


def calculate(unit, profile, groups, truth, load, verify=False):
    names = keys(profile)
    _, ref, values = H[unit]
    by_direction = dict(zip(ORDER, values))
    seeds, directions, averages = [], [], []
    wins = dict.fromkeys(names, 0)
    for s, t in DIRECTIONS:
        group = []
        for seed in SEEDS:
            blob = load(s, t, seed)
            require((blob['unit'], blob['source'], blob['target'], blob['seed']) == (unit, s, t, seed)
                    and blob['ids'] == groups[t] and .04 <= blob['prior'] <= .96
                    and set(blob['methods']) == set(names), 'incomplete blind predictions')
            rows = {k: metrics(truth[t], blob['methods'][k], blob['prior'], verify) for k in names}
            group.append(rows)
            seeds.extend(table(rows, by_direction[s, t], unit=unit, source=s, target=t, seed=seed))
        avg = {k: mean_rows([r[k] for r in group]) for k in names}
        averages.append(avg)
        for k in names:
            avg[k]['extreme_fraction']=float(avg[k]['positive']<=5. or avg[k]['positive']>=95.)
            wins[k] += win(avg[k]['ACC'], by_direction[s, t])
        directions.extend(table(avg, by_direction[s, t], unit=unit, source=s, target=t))
    overall = {k: mean_rows([r[k] for r in averages]) for k in names}
    summary = list(table(overall, ref, wins=wins, unit=unit))
    return dict(zip(REPORTS, map(csv_bytes, (summary, directions, seeds))))


def blind_files():
    return {filename(s, t, seed) for s, t in DIRECTIONS for seed in SEEDS}


def check_blind(path, hashes):
    from storage import digest
    require(set(hashes) == {p.relative_to(path).as_posix() for p in path.rglob('*') if not p.is_dir()} == blind_files(), 'blind inventory mismatch')
    for name, expected in hashes.items():
        require(digest(path / name) == expected, f'tampered blind input {name}')


def rescore(path, unit, profile, groups, truth, hashes, verify):
    def load(s, t, seed):
        name = filename(s, t, seed)
        return read_json(path / 'blind' / name, hashes[name])

    reports = path / 'reports'
    payload = calculate(unit, profile, groups, truth, load, verify)
    require({p.name for p in reports.iterdir()} == (set(REPORTS) if verify else set()), 'report inventory')
    for name, raw in payload.items():
        dest = reports / name
        if verify:
            require(not dest.is_symlink() and dest.read_bytes() == raw, f'changed report {dest}')
    return payload
