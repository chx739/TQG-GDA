"""Blind evidence primitives. The approved pipeline owns process isolation and receipts."""
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
import math
import zlib
from pathlib import Path

import numpy as np

SOURCE = ("learning_rate", "weight_decay", "batch_size", "source_loss", "epoch")
METRICS = ("ACC", "AUROC", "Bal-ACC", "NLL", "ECE", "extreme_fraction",
           "pred_pos_rate", "flip_rate", "wrong_to_right", "right_to_wrong",
           "neural_AUROC", "deployment_rate")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def key(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _registered(plan):
    registered = Path(__file__).resolve().parents[1] / "configs" / "plan.json"
    _require(key(plan) == key(json.loads(registered.read_bytes())), "unregistered plan")


def _source(cfg):
    return key({a: cfg[a] for a in SOURCE})


def expected_grid(plan):
    """Every logical grid key maps to its own matched source key."""
    grid = plan["grid"]
    pairs = {}
    for values in itertools.product(*grid.values()):
        cfg = dict(zip(grid, values))
        base = _source(cfg)
        pairs[base] = base
        pairs[key(cfg)] = base
    return dict(sorted(pairs.items()))


def expected_core(plan, dataset):
    cv = plan["epoch_diagnostic"]
    return sorted(list(plan["core_arms"]) + (cv["outputs"] if dataset in cv["units"] else []))


def _ids(gids):
    ids = np.asarray(gids)
    _require(ids.ndim == 1 and ids.size and ids.dtype.kind in "iu"
             and np.all(ids[1:] > ids[:-1]), "invalid graph order")
    return ids.tolist()


def block_path(root, dataset, source, target, seed):
    _require(dataset.isidentifier() and all(type(i) is int for i in (source, target, seed))
             and source != target, "invalid unit")
    return Path(root) / dataset / "blocks" / f"{source}-{target}-{seed}.bin"


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return _sha(data)


def write_block(root, dataset, source, target, seed, gids, rows, *, selected_epoch=None):
    """Compress logical records separately from exact little-endian float32 vectors."""
    unit = [dataset, source, target, seed]
    path = block_path(root, *unit)
    gids = _ids(gids)
    vectors, records = {}, {}
    for name, logits, diag in rows:
        _require(isinstance(name, str) and name not in records and isinstance(diag, dict),
                 "invalid or duplicate row")
        if name == "G":
            _singleton(diag)
        z = np.asarray(logits)
        _require(z.dtype.kind in "fiu" and z.shape == (len(gids),), "logit shape/type")
        z = z.astype("<f4", copy=False)
        _require(np.isfinite(z).all(), "nonfinite logits")
        slot = vectors.setdefault(z.tobytes(), len(vectors))
        records[name] = [slot, diag]
    header = zlib.compress(key([unit, gids, selected_epoch, records]).encode(), 1)
    return _write(path, len(header).to_bytes(8, "little") + header + b"".join(vectors))


def _read(root, unit, gids, digest=None):
    data = block_path(root, *unit).read_bytes()
    actual = _sha(data)
    _require(digest is None or actual == digest, "block digest")
    end = 8 + int.from_bytes(data[:8], "little")
    identity, stored, epoch, rows = json.loads(zlib.decompress(data[8:end]))
    _require(key([identity, stored]) == key([unit, gids]), "block identity or graph order")
    z = np.frombuffer(data, dtype="<f4", offset=end).reshape(-1, len(gids))
    _require(np.isfinite(z).all(), "nonfinite block")
    return actual, epoch, rows, z


def _angle(diag):
    value = diag.get("beta")
    _require(type(value) in (int, float) and math.isfinite(value), "missing deployment angle")
    return value


def _coverage(plan, dataset, core, pairs, epoch, rows, z):
    _require(rows.keys() == pairs.keys() | set(core), "logical coverage")
    slots = set()
    for slot, diag in rows.values():
        _require(type(slot) is int and isinstance(diag, dict), "invalid record")
        slots.add(slot)
    _require(slots == set(range(len(z))), "vector coverage")
    _require(("A_cv" in core and type(epoch) is int and epoch in plan["epoch_diagnostic"]["epochs"])
             or ("A_cv" not in core and epoch is None), "CV selection")
    for suffix, e in [("", plan["defaults"]["epoch"]), ("_cv", epoch)]:
        if e is None:
            continue
        cfg = dict(plan["defaults"], epoch=e)
        if e in plan["grid"]["epoch"]:
            for arm, match in [("A", _source(cfg)), ("C", key(cfg))]:
                _require(rows[arm + suffix][0] == rows[match][0], "grid/core alias")
        if not _angle(rows["C" + suffix][1]):
            _require(rows["A" + suffix][0] == rows["C" + suffix][0], "identity mismatch")
    for name, (slot, diag) in rows.items():
        base = pairs.get(name, "A_cv" if name.endswith("_cv") else "A")
        angle = _angle(diag)
        if name == base:
            _require(angle == 0, "source deployment")
        if not angle:
            _require(slot == rows[base][0], "unmatched identity prediction")
    c = _angle(rows["C"][1])
    for arm in ("I", "J"):
        _require(math.isclose(abs(_angle(rows[arm][1])), abs(c)), "angle control")
    if rows["C"][1].get("rank") == 2:
        _require(rows["I"][0] == rows["J"][0], "rank two duplicate")
    if not c:
        _require(rows["I"][0] == rows["J"][0] == rows["A"][0], "identity controls")


def _directions(plan):
    return itertools.permutations(plan["domains"], 2)


CURVE_HEADER = ["source", "target", "seed", "arm", "epoch", "vector", "diagnostics_json"]


COUNTER_UNITS = {
    **dict.fromkeys(("direction_solves", "group_solves", "single_solves"), "solver invocation"),
    **dict.fromkeys(("source_feature_calls", "target_feature_calls", "masked_feature_calls",
                    "source_prediction_calls", "target_prediction_calls"), "engine call"),
    **dict.fromkeys(("feature_batches", "prediction_batches"), "minibatch forward"),
    **dict.fromkeys(("direction_hits", "simulation_hits", "prediction_hits", "h_hits"), "cache hit"),
}


def _singleton(diag):
    _require("groups" not in diag and "trials" not in diag, "G requires aggregate diagnostics")
    if "singleton_summary" not in diag:
        _require(not _angle(diag), "missing G summary")
        return
    summary = diag["singleton_summary"]
    quantiles = ("angle_p10", "angle_p50", "angle_p90")
    _require(set(summary) == {"n", "nonzero", "failures", *quantiles}, "G summary fields")
    failures = summary["failures"]
    _require(set(failures) == {"missing_class", "scalar_solver", "no_descent"}
             and all(type(x) is int and x >= 0 for x in
                     (summary["n"], summary["nonzero"], *failures.values()))
             and summary["n"] == sum(failures.values()) + summary["nonzero"] > 0,
             "G summary counts")
    q = [summary[k] for k in quantiles]
    _require(all(type(x) in (float, int) and math.isfinite(x) for x in q)
             and q == sorted(q), "G quantiles")


def _public(arm, diag):
    """Only bounded solver summaries and aggregate health measurements leave the host."""
    if arm == "G":
        _singleton(diag)
    scalar = set(("beta alpha updated reason rank displacement direction_cos inherited duplicate "
                  "p10 p50 p90 std pred_pos_rate flip_rate mean_abs_change corr_log_size eff_rank "
                  "mean_cosine zero_norm rel_body_movement target_body_grad_norm seed edgeless "
                  "endpoint_variance missing_rate oov_rate mean_norm domain_norm cancellation "
                  "axis_share mask_cos na_reason n_reference n_observed theta objective feasible "
                  "iterations status angle size loss eligible").split())
    nested = {"basis", "source", "target", "direction", "source_relation", "target_relation",
              "baseline", "candidate", "final"}
    limits = {"groups": 3, "strengths": 5, "single_masks": 2}

    def select(obj):
        result = {}
        for k, value in obj.items():
            if k in scalar:
                _require(value is None or type(value) in (int, float, bool, str), "aggregate scalar")
                result[k] = value
            elif k in nested:
                result[k] = select(value)
            elif k in limits:
                _require(len(value) <= limits[k], "aggregate group count")
                result[k] = [select(item) for item in value]
            elif k in ("delta", "endpoint_margin", "slack", "v"):
                _require(len(value) <= 8 and all(type(x) in (int, float) for x in value),
                         "bounded solver coordinates")
                result[k] = value
        return result
    result = select(diag)
    if arm == "G" and "singleton_summary" in diag:
        result["singleton_summary"] = diag["singleton_summary"]
    return result


def _curve(plan, s, t, seed, arm, epoch, rows):
    return [s, t, seed, arm, epoch if arm.endswith("_cv") else plan["defaults"]["epoch"],
            rows[arm][0], key(_public(arm, rows[arm][1]))]


def _seal(root, plan, index, binding, digest=None):
    _registered(plan)
    _require(isinstance(binding, dict) and binding and set(index) == set(plan["datasets"]),
             "binding or index")
    root = Path(root)
    pairs = expected_grid(plan)
    seal = dict(plan_sha256=_sha(key(plan).encode()), binding=binding, manifests={})
    files = {"freeze.json"}
    hashes = {}

    def manifest(rel, obj):
        files.add(rel)
        data = (key(obj) + "\n").encode()
        if digest is None:
            return _write(root / rel, data)
        _require((root / rel).read_bytes() == data, "changed manifest " + rel)
        return _sha(data)

    for dataset in plan["datasets"]:
        core = expected_core(plan, dataset)
        ids = {d: _ids(index[dataset][d]) for d in plan["domains"]}
        _require(sum(map(len, ids.values())) == len(set(itertools.chain(*ids.values()))),
                 "overlapping graph IDs")
        blocks, choices = {}, {}
        curves = io.StringIO()
        writer = csv.writer(curves, lineterminator="\n")
        writer.writerow(CURVE_HEADER)
        for s, t in _directions(plan):
            for seed in plan["seeds"]:
                unit = (dataset, s, t, seed)
                rel = block_path(root, *unit).relative_to(root).as_posix()
                files.add(rel)
                actual, epoch, rows, z = _read(root, unit, ids[t])
                _coverage(plan, dataset, core, pairs, epoch, rows, z)
                _require(choices.setdefault((s, seed), epoch) == epoch, "CV changed by target")
                writer.writerows(_curve(plan, s, t, seed, k, epoch, rows) for k in core)
                hashes[unit] = actual
                blocks[rel] = dict(sha256=actual, selected_epoch=epoch, unique=len(z))
        rel = dataset + "/adapt_curves.csv"
        files.add(rel)
        data = curves.getvalue().encode()
        if digest is None:
            _write(root / rel, data)
        else:
            _require((root / rel).read_bytes() == data, "changed blind diagnostics")
        for family, keys in [("core", core), ("grid", pairs)]:
            rel = f"{dataset}/{family}/blind_manifest.json"
            seal["manifests"][rel] = manifest(rel, dict(dataset=dataset, family=family, run=binding,
                blocks=blocks, keys_sha256=_sha(key(keys).encode()), keys_per_unit=len(keys),
                primary_key=plan["primary_key"], count=len(blocks) * len(keys),
                adapt_curves_sha256=_sha(data)))
    actual = manifest("freeze.json", seal)
    _require(digest is None or digest == actual, "freeze digest")
    _require(_inventory(root) == files, "blind inventory")
    return actual, hashes, seal


def _inventory(root):
    files = set()
    for p in root.rglob("*"):
        _require(not p.is_symlink(), "unexpected link")
        if not p.is_dir():
            files.add(p.relative_to(root).as_posix())
    return files


def freeze(root, plan, index, binding):
    return _seal(root, plan, index, binding)[0]


def _metrics(y, vectors, ids, bases, deployed):
    """Rank logits before sigmoid saturation. Compute once per unique vector."""
    from scipy.special import expit
    from scipy.stats import rankdata

    y = np.asarray(y)
    n = vectors.shape[1]
    _require(y.shape == (n,) and np.isin(y, [0, 1]).all(), "invalid target classes")
    pos = y.astype(bool)
    count = int(pos.sum())
    result = np.full((len(vectors), len(METRICS)), np.nan)
    correct = (vectors >= 0) == pos
    hits = correct.sum(axis=1)
    for start in range(0, len(vectors), 256):
        sl = slice(start, start + 256)
        z = vectors[sl].astype(float)
        r = result[sl]
        r[:, 0] = hits[sl] * 100 / n
        if 0 < count < n:
            ranks = rankdata(z, axis=1, method="average")
            u = ranks[:, pos].sum(axis=1) - count * (count + 1) / 2
            r[:, 1] = r[:, 10] = 100 * u / (count * (n - count))
            r[:, 2] = 50 * (correct[sl][:, pos].mean(1) + correct[sl][:, ~pos].mean(1))
        r[:, 3] = np.logaddexp(0, np.where(pos, -z, z)).mean(1)
        p = expit(z)
        bins = np.minimum((15 * p).astype(int), 14) + 15 * np.arange(len(z))[:, None]
        errors = np.bincount(bins.ravel(), (p - pos).ravel(), minlength=15 * len(z))
        r[:, 4] = np.abs(errors.reshape(-1, 15)).sum(1) / n
        r[:, 5] = ((p <= .01) | (p >= .99)).mean(1)
        r[:, 6] = (z >= 0).mean(1)
    m = result[ids]
    for start in range(0, len(ids), 256):
        sl = slice(start, start + 256)
        a, b = correct[ids[sl]], correct[bases[sl]]
        m[sl, 7] = (a != b).mean(1)
        m[sl, 8] = (a & ~b).mean(1)
        m[sl, 9] = (~a & b).mean(1)
    m[:, 11] = deployed
    return m, hits[ids]


def metrics(y, logits, baseline=None):
    z = np.asarray([logits if baseline is None else baseline, logits], dtype=float)
    _require(z.ndim == 2 and z.shape[1] and np.isfinite(z).all(), "invalid logits")
    m, _ = _metrics(y, z, [1], [0], [np.nan])
    return dict(zip(METRICS, _values(m[0])))


def _values(row):
    return [None if math.isnan(x) else float(x) for x in row]


class _Output:
    """Use the same serializer for fresh writes and streaming exact comparisons."""
    def __init__(self, out, verify):
        self.root = Path(out)
        self.verify = verify
        self.hashes = {}
        if not verify:
            self.root.mkdir(parents=True, exist_ok=True)
            if any(self.root.iterdir()):
                raise FileExistsError("score directory must be empty")

    def emit(self, rel, chunks):
        path = self.root / rel
        if not self.verify:
            path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with path.open("rb" if self.verify else "xb") as f:
            for data in chunks:
                h.update(data)
                if self.verify:
                    _require(f.read(len(data)) == data, "byte mismatch " + rel)
                else:
                    f.write(data)
            if self.verify:
                _require(not f.read(1), "extra bytes " + rel)
        self.hashes[rel] = h.hexdigest()

    def table(self, rel, header, rows):
        def chunks():
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            writer.writerow(header)
            for row in rows:
                writer.writerow(["NA" if v is None else v for v in row])
                if buffer.tell() >= 262144:
                    yield buffer.getvalue().encode()
                    buffer.seek(0)
                    buffer.truncate()
            yield buffer.getvalue().encode()
        self.emit(rel, chunks())

    def json(self, rel, obj):
        self.emit(rel, [(key(obj) + "\n").encode()])


def _contrasts(core, pairs):
    # Each list of terms is applied to seed-level rows before averaging.
    terms = {f"C-{arm}": [("C", 1), (arm, -1)] for arm in core if len(arm) == 1 and arm != "C"}
    if "A_cv" in core:
        terms.update({"A_cv-A": [("A_cv", 1), ("A", -1)],
                      "C_cv-C": [("C_cv", 1), ("C", -1)],
                      "CV_interaction": [("C_cv", 1), ("A_cv", -1), ("C", -1), ("A", 1)]})
    terms.update({k: [(k, 1), (v, -1)] for k, v in pairs.items() if k != v})
    indices = {k: i for i, k in enumerate(core + list(pairs))}
    plus = [indices[t[0][0]] for t in terms.values()]
    minus = [indices[t[1][0]] for t in terms.values()]

    def apply(data):
        diff = data[plus] - data[minus]
        if "CV_interaction" in terms:
            diff[list(terms).index("CV_interaction")] -= data[indices["C"]] - data[indices["A"]]
        return diff
    return list(terms), apply


def _subset(core, updated, duplicate, measures, directions):
    n = int(updated.sum())
    info = dict(n=n, total=updated.size, rank_two_duplicates=int((updated & duplicate).sum()),
                directions={}, mean={})
    if not n:
        return info
    for arm in ("I", "J"):
        delta = measures[:, :, core.index("C")] - measures[:, :, core.index(arm)]
        rows = {f"{s}-{t}": delta[i, mask].mean(0) for i, ((s, t), mask)
                in enumerate(zip(directions, updated)) if mask.any()}
        info["directions"][arm] = {k: _values(v) for k, v in rows.items()}
        info["mean"][arm] = _values(np.mean(list(rows.values()), axis=0))
    return info


def _sensitivity(plan, directions, diffs):
    by_seed = diffs.mean(0)
    return dict(metrics=METRICS, seeds={str(seed): _values(row)
                for seed, row in zip(plan["seeds"], by_seed)},
                minimum=_values(by_seed.min(0)), maximum=_values(by_seed.max(0)),
                leave_one_out={f"{role}-{d}": _values(diffs[[x[i] != d for x in directions]].mean(1).mean(0))
                    for i, role in enumerate(("source", "target")) for d in plan["domains"]})


def _distribution(x):
    return dict(zip(("min", "q1", "median", "q3", "max"), _values(np.quantile(x, [0, .25, .5, .75, 1]))),
                positive=int((x > 0).sum()), ties=int((x == 0).sum()), negative=int((x < 0).sum()))


def _grid_reports(out, dataset, plan, names, delta, absolute):
    prefix = dataset + "/grid/"
    lookup = dict(zip(names, range(len(names))))
    acc, auc = delta[:, 0], delta[:, 1]
    best = int(acc.argmax())
    high = int(absolute.argmax())
    out.json(prefix + "distribution.json", dict(
        attempts=len(names), ACC_delta=_distribution(acc),
        default=key(plan["defaults"]), default_delta=acc[lookup[key(plan["defaults"])]],
        best_delta_key=names[best], best_delta=acc[best],
        best_absolute_key=names[high], best_ACC=absolute[high],
        AUROC_improved=float((auc > 0).mean()) if np.isfinite(auc).all() else None,
        joint_improvement=float(((acc > 0) & (auc > 0)).mean()) if np.isfinite(auc).all() else None))
    configs = [json.loads(k) for k in names]
    axes = plan["grid"]

    def effects():
        for a, levels in axes.items():
            for lo, hi in itertools.combinations(levels, 2):
                for i, cfg in enumerate(configs):
                    if cfg[a] == lo:
                        j = lookup[key(dict(cfg, **{a: hi}))]
                        yield [a, lo, hi, names[i], names[j], absolute[j] - absolute[i],
                               acc[j] - acc[i], *_values([auc[j] - auc[i]])]
    out.table(prefix + "axis_pairs.csv", ["axis", "from", "to", "key_from", "key_to",
              "ACC_change", "gain_change", "AUROC_gain_change"], effects())

    def interactions():
        for a, b in [("source_loss", "semantic_loss"), ("epoch", "source_loss"),
                     ("epoch", "semantic_loss"), ("angle_cap_deg", "lambda")]:
            for x, y in itertools.product(axes[a], axes[b]):
                mask = [c[a] == x and c[b] == y for c in configs]
                yield [a, x, b, y, sum(mask), absolute[mask].mean(), *_values(delta[mask].mean(0))]
    out.table(prefix + "interactions.csv", ["axis1", "value1", "axis2", "value2", "n",
              "absolute_ACC", *METRICS], interactions())


def _partition(root, out, plan, dataset, index, hashes, labels, pairs):
    core = expected_core(plan, dataset)
    names = core + list(pairs)
    controls = [(k if k.startswith("A") else "A_cv" if k == "C_cv" else "A")
                for k in core] + list(pairs.values())
    contrasts, diff = _contrasts(core, pairs)
    directions = list(_directions(plan))
    seeds = plan["seeds"]
    shape = (len(directions), len(seeds), len(names))
    measures = np.empty((*shape, len(METRICS)))
    hits = np.empty(shape, dtype=np.int64)
    updated = np.zeros(shape[:2], dtype=bool)
    duplicate = np.zeros_like(updated)
    selected = {}
    single_class = []
    sizes = []
    triggers, costs = Counter(), Counter()
    prefix = dataset + "/"

    def curves():
        for i, (s, t) in enumerate(directions):
            gids = _ids(index[t])
            sizes.append(len(gids))
            y = np.asarray(labels(dataset, s, t, gids.copy()))
            if len(np.unique(y)) == 1:
                single_class.append([s, t])
            for j, seed in enumerate(seeds):
                unit = (dataset, s, t, seed)
                _, epoch, rows, vectors = _read(root, unit, gids, hashes[unit])
                if epoch is not None:
                    selected[f"{s}-{seed}"] = epoch
                slots = [rows[k][0] for k in names]
                bases = [rows[k][0] for k in controls]
                deployed = []
                for k, base in zip(names, controls):
                    diag = rows[k][1]
                    angle = _angle(diag)
                    deployed.append(int(angle != 0))
                    method = k if k in core else "source" if k == base else "grid"
                    reason = "deployed" if angle else diag.get("reason", "identity")
                    triggers[s, method, reason, diag.get("rank"), diag.get("alpha")] += 1
                    for field in ("incremental_cost", "incremental_reuse"):
                        for op, value in diag.get(field, {}).items():
                            _require(op in COUNTER_UNITS and type(value) is int and value > 0,
                                     "invalid adaptation counter")
                            costs[s, method, op, COUNTER_UNITS[op]] += value
                    if k in core:
                        yield _curve(plan, s, t, seed, k, epoch, rows)
                updated[i, j] = bool(_angle(rows["C"][1]))
                c = rows["C"][1]
                duplicate[i, j] = c.get("rank", c.get("r")) == 2
                measures[i, j], hits[i, j] = _metrics(y, vectors, slots, bases, deployed)

    out.table(prefix + "adapt_curves.csv", CURVE_HEADER, curves())
    out.table(prefix + "gates.csv", ["source", "method", "reason", "rank", "alpha", "n"],
              ((*k, v) for k, v in triggers.items()))
    out.table(prefix + "adapt_costs.csv", ["source", "method", "operation", "unit", "count"],
              ((*k, v) for k, v in costs.items()))
    out.json(prefix + "diagnostic_manifest.json", dict(
        gates_sha256=out.hashes[prefix + "gates.csv"],
        costs_sha256=out.hashes[prefix + "adapt_costs.csv"],
        adapt_curves_sha256=out.hashes[prefix + "adapt_curves.csv"],
        grid_diagnostics="blind blocks, keyed by canonical configuration",
        single_class_AUROC_and_Bal_ACC_NA=single_class,
        selected_epochs=selected, earlier=sum(e < plan["defaults"]["epoch"] for e in selected.values()),
        updated_subset=_subset(core, updated, duplicate, measures, directions)))
    # Integer net correct counts determine wins, including the CV difference of differences.
    delta = np.array([[diff(row) for row in direction] for direction in measures])
    net = np.array([[diff(row) for row in direction] for direction in hits])
    counts = np.asarray(sizes)
    delta[..., 0] = net * 100 / counts[:, None, None]
    directional = delta.mean(1)
    signs = net.sum(1)
    directional[..., 0] = 100 * signs / (counts[:, None] * len(seeds))
    paired = directional.mean(0)
    denominator = math.lcm(*sizes)
    numerator = sum(row.astype(object) * (denominator // n) for row, n in zip(signs, sizes))
    paired[:, 0] = np.asarray(numerator, float) * 100 / (denominator * len(seeds) * len(sizes))
    means = measures.mean(1)
    absolute = means.mean(0)
    positions = dict(zip(names, range(len(names))))
    split = len(contrasts) - sum(k != v for k, v in pairs.items())
    for family, indices, comparisons in [
            ("core", range(len(core)), range(split)),
            ("grid", range(len(core), len(names)), range(split, len(contrasts)))]:
        folder = prefix + family + "/"
        header = ["key", "matched_source", *METRICS]
        out.table(folder + "seeds.csv", ["source", "target", "seed", "correct", "n", *header],
                  ([s, t, seed, hits[i, j, k], sizes[i], names[k], controls[k], *_values(measures[i, j, k])]
                   for i, (s, t) in enumerate(directions) for j, seed in enumerate(seeds) for k in indices))
        out.table(folder + "directions.csv", ["source", "target", *header],
                  ([s, t, names[k], controls[k], *_values(means[i, k])]
                   for i, (s, t) in enumerate(directions) for k in indices))
        out.table(folder + "summary.csv", header,
                  ([names[k], controls[k], *_values(absolute[k])] for k in indices))
        out.table(folder + "paired_directions.csv", ["source", "target", "contrast", "net_correct", *METRICS],
                  ([s, t, contrasts[k], signs[i, k], *_values(directional[i, k])]
                   for i, (s, t) in enumerate(directions) for k in comparisons))

        def comparisons_table():
            for k in comparisons:
                column = signs[:, k]
                worst = directional[:, k, 0].argmin()
                yield [contrasts[k], (column > 0).sum(), (column == 0).sum(), (column < 0).sum(),
                       *directions[worst], directional[worst, k, 0], *_values(paired[k])]
        out.table(folder + "paired_summary.csv", ["contrast", "wins", "ties", "losses",
                  "worst_source", "worst_target", "worst_ACC_delta", *METRICS], comparisons_table())
    primary = contrasts.index("C-A")
    out.json(prefix + "results_aggregate.json", dict(
        primary_key=plan["primary_key"], evidence=plan["evidence"], contrast="C-A",
        A_ACC=absolute[positions["A"], 0], C_ACC=absolute[positions["C"], 0],
        delta=_values(paired[primary]), sensitivity=_sensitivity(plan, directions, delta[:, :, primary])))
    candidates = contrasts[split:]
    _grid_reports(out, dataset, plan, candidates, paired[split:],
                  absolute[[positions[k] for k in candidates], 0])
    return paired[split:, 0]


def _run(root, out, plan, index, binding, digest, labels, verify):
    _require(isinstance(digest, str) and len(digest) == 64, "trusted freeze required")
    root = Path(root)
    _, hashes, seal = _seal(root, plan, index, binding, digest)
    output = _Output(out, verify)
    pairs = expected_grid(plan)
    candidates = [k for k, v in pairs.items() if k != v]
    gains = np.column_stack([_partition(root, output, plan, dataset, index[dataset],
                                        hashes, labels, pairs) for dataset in plan["datasets"]])
    output.table("grid_deltas.csv", ["key", *plan["datasets"]],
                 ([k, *row] for k, row in zip(candidates, gains)))
    output.json("common_improvement.json", dict(attempts=len(candidates),
                all_positive=int((gains > 0).all(axis=1).sum())))
    output.json("score_manifest.json", dict(freeze=digest, files=output.hashes))
    _require(_inventory(output.root) == set(output.hashes), "score inventory")
    receipt = dict(freeze=digest, score_sha256=output.hashes["score_manifest.json"], rescored=verify)
    families = {}
    for rel, h in seal["manifests"].items():
        dataset, family, _ = rel.split("/")
        units = len(list(_directions(plan))) * len(plan["seeds"])
        width = len(pairs) if family == "grid" else len(expected_core(plan, dataset))
        families[rel.replace("blind_manifest.json", "verify_receipt.json")] = dict(
            receipt, dataset=dataset, family=family, primary_key=plan["primary_key"],
            run=binding, units=units, predictions=units * width, blind_manifest_sha256=h)
    return dict(receipt, families=families)


def score(root, out, plan, index, binding, digest, labels):
    return _run(root, out, plan, index, binding, digest, labels, False)


def verify(root, out, plan, index, binding, digest, labels):
    return _run(root, out, plan, index, binding, digest, labels, True)
