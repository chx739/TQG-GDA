"""Blind V28 block codec and numerical scores for independent post-freeze roles.

Source keys, direction identities, target order and archive offsets are bound
externally by the controller. A block contains no labels or Python objects.
The registry is represented by contiguous ranges, never a million strings.
"""

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from v28_protocol import CFG, DEFAULT, SEEDS, need


CORE = ("B00", "B01", "B02") + tuple(f"R0.A{i:02}" for i in range(1, 8))
HEADS = ("B00", "B01", "fixed_beta", "R0.A02", "R0.A01")
SOURCES = tuple(f"S{i:03}" for i in range(243))
DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
REPEATS = ("R0", "R1", "R2")
GRID = 194400
G = len(CORE)
D = G + 3*GRID
F = D + 3*GRID
S = F + 2700
TOTAL = S + len(SOURCES)*len(HEADS)
ALIASES = {3: G+102088, 4: D+102088, S: 0, S+1: 1, S+2: F+1417, S+3: 4, S+4: 3}
DEPLOY = (0, 3, 1, 4, 5)
REGISTRY = hashlib.sha256(json.dumps(
    [CORE, HEADS, REPEATS, G, D, F, S, TOTAL, ALIASES, CFG["grids"]],
    separators=(",", ":")).encode()).hexdigest()
need(tuple(CFG["arms"]) == CORE and tuple(CFG["grids"]["S"]["keys"]) == HEADS
     and CFG["budget"]["outputs_per_unit"] == TOTAL, "registry differs from plan")


def _validate_layout(ref, k, tau, fb, scores, default):
    n = scores.shape[1]
    need(np.array_equal(ref[-5:-3], [0, 1]) and not tau[-5:-3].any()
         and not fb[-5:-3].any(), "source baseline heads")
    need((ref[-3:] == 1-fb[-3:]).all(), "source decision heads")
    if not default:
        return
    f, w, _, q1, q3, m, p, j, pm, jm = scores
    for actual, expected in ((f, (p+j)/2), (w, (f+m)/2), (q1, .75*f+.25*m),
                             (q3, .25*f+.75*m), (pm, (p+m)/2), (jm, (j+m)/2)):
        need(np.array_equal(actual, expected), "inconsistent score basis")
    need(np.array_equal(ref[:3], [0, 1, 2]) and not tau[:3].any() and not fb[:3].any(),
         "baseline heads")
    need(np.array_equal(ref[3:7], [1-fb[3], 1-fb[4], 1, 0])
         and (ref[8:10] == 2).all() and (ref[7] == 0 if fb[7] else ref[7] in (0, 6, 7, 5, 8, 9, 1)),
         "core decision heads")
    for i in (6, 8):
        ordered = np.sort(scores[ref[i]])[::-1]
        cut = k[3]
        feasible = 5*n <= 100*cut <= 95*n and ordered[cut-1] > ordered[cut]
        need(fb[i] == int(not feasible) and (not feasible or k[i] == cut), "invalid count transfer")
    for field in (ref, k, tau.view("<u8"), fb):
        need(all(field[i] == field[j] for i, j in ALIASES.items()), "alias differs")
        for r in range(3):
            a, b = G+r*GRID, D+r*GRID
            need(np.array_equal(field[a:a+GRID//5], field[b:b+GRID//5]), "G != D at a=0")
    for a, b in ((G, F), (F, S)):
        actual = ref[a:b].reshape(-1, 5, (GRID if a == G else S-F)//5)
        need((actual == (1-fb[a:b].reshape(actual.shape))*np.array(DEPLOY, "u1")[None, :, None]).all(),
             "wrong deployment head")
    counts = 100*k[G:S].reshape(-1, 3)
    floors = np.array([1, 5, 10])*n
    need(((fb[G:S].reshape(-1, 3) == 1) |
          ((counts >= floors) & (counts <= 100*n-floors))).all(), "grid count outside floor")


def _unique(ref, k, tau, n):
    """An allowed threshold is either zero or the unique midpoint at k.

    Linear-time grouping by (head, k, zero kind) avoids sorting a million
    FP64 pairs. Check the exact bits of all rows before accepting any group.
    """
    groups = (ref.astype(np.int32)*(n+1) + k)*3
    groups += (tau == 0).astype(np.int32)*(1+np.signbit(tau).astype(np.int32))
    slots = np.full(int(groups.max())+1, -1, dtype=np.int32)
    slots[groups] = np.arange(len(groups), dtype=np.int32)
    used = slots >= 0
    rows = slots[used]
    slots[used] = np.arange(len(rows), dtype=np.int32)
    lookup = slots[groups]
    bits = tau.view("<u8")
    need(np.array_equal(bits, bits[rows][lookup]), "inconsistent thresholds at same cut")
    return rows, lookup


def _validate(block, key):
    need(key in SOURCES and set(block) == {"scores", "source_key", "rank_ref", "k", "threshold",
                                           "fallback"} and block["source_key"] == key, "block schema")
    scores, ref, k, tau, fb = (block[name] for name in ("scores", "rank_ref", "k", "threshold", "fallback"))
    default = key == DEFAULT
    size = S+5 if default else 5
    need(scores.ndim == 2 and scores.shape[0] == (10 if default else 2) and scores.shape[1]
         and scores.dtype == np.dtype("<f8") and np.isfinite(scores).all(), "invalid score basis")
    n = scores.shape[1]
    for a, kind in ((ref, "u1"), (k, "<i4"), (tau, "<f8"), (fb, "u1")):
        need(a.shape == (size,) and a.dtype == np.dtype(kind), "invalid decision array")
    need((ref < len(scores)).all() and (fb <= 1).all() and (k >= 0).all() and (k <= n).all()
         and np.isfinite(tau).all() and not tau[fb == 1].any(), "invalid decision")
    _validate_layout(ref, k, tau, fb, scores, default)
    regular = fb == 0
    regular[-5:-3] = False
    if default:
        regular[:3] = False
    for sl in (slice(-3, None), slice(3, 10) if default else slice(0, 0)):
        need(((~regular[sl]) | ((100*k[sl] >= 5*n) & (100*k[sl] <= 95*n))).all(), "core floor")
    rows, lookup = _unique(ref, k, tau, n)
    mid = np.zeros(len(rows), dtype=bool)
    for start in range(0, len(rows), 256):
        dest = slice(start, start+256)
        ix = rows[dest]
        z = scores[ref[ix]]
        margin = z-tau[ix, None]
        pos = margin >= 0
        need(np.isfinite(margin).all() and np.array_equal(pos.sum(axis=1), k[ix]),
             "decoded positive count mismatch")
        high = np.where(pos, z, np.inf).min(axis=1)
        low = np.where(pos, -np.inf, z).max(axis=1)
        centre = (high+low)*.5
        mid[dest] = (k[ix] > 0) & (k[ix] < n) & (
            tau[ix] == np.where((low < centre) & (centre <= high), centre, high))
    need((mid[lookup] | ~regular).all(), "threshold is not registered midpoint")
    return rows, lookup


def encode_block(block, source_key=None):
    key = block["source_key"] if source_key is None else source_key
    rows, lookup = _validate(block, key)
    scores = block["scores"]
    meta = ["V28", key, REGISTRY, scores.shape[1], len(rows)]
    header = json.dumps(meta, separators=(",", ":")).encode() + b"\n"
    fields = [scores, *(block[k][rows] for k in ("rank_ref", "k", "threshold")),
              lookup.astype("<u2" if len(rows) <= 65536 else "<u4"), np.packbits(block["fallback"])]
    return zlib.compress(header + b"".join(a.tobytes() for a in fields), level=3)


def _decode(blob, key):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob) + decoder.flush()
    need(decoder.eof and not decoder.unused_data, "truncated or trailing bytes")
    header, buf = raw.split(b"\n", 1)
    version, identity, registry, n, count = json.loads(header)
    size = S+5 if key == DEFAULT else 5
    need(version == "V28" and identity == key and key in SOURCES and registry == REGISTRY
         and n > 0 and 0 < count <= size, "wrong block or key registry")
    offset = 0

    def take(kind, length):
        nonlocal offset
        a = np.frombuffer(buf, dtype=kind, count=length, offset=offset)
        offset += a.nbytes
        return a

    scores = take("<f8", n*(10 if key == DEFAULT else 2)).reshape(-1, n)
    ref, k, tau = take("u1", count), take("<i4", count), take("<f8", count)
    idx = take("<u2" if count <= 65536 else "<u4", size)
    flags = np.unpackbits(take("u1", (size+7)//8))
    need(offset == len(buf) and (idx < count).all() and not flags[size:].any(), "invalid payload")
    block = dict(source_key=key, scores=scores, rank_ref=ref[idx], k=k[idx],
                 threshold=tau[idx], fallback=flags[:size])
    rows, lookup = _validate(block, key)
    need(len(rows) == count and np.array_equal(lookup, idx), "noncanonical lookup")
    return block, rows, lookup


def decode_block(blob, source_key=DEFAULT):
    return _decode(blob, source_key)[0]


def save_block(path, block):
    payload = encode_block(block)
    with Path(path).open("xb") as stream:
        stream.write(payload)


def load_indexed(path, source_key):
    if isinstance(path, tuple):
        archive, offset, length = path
        need(offset >= 0 and length > 0, "invalid archive slice")
        with Path(archive).open("rb") as stream:
            stream.seek(offset)
            blob = stream.read(length)
            need(len(blob) == length, "short read")
    else:
        blob = Path(path).read_bytes()
    return _decode(blob, source_key)


def load_block(path, source_key=DEFAULT):
    return load_indexed(path, source_key)[0]


METRICS = ("ACC", "BACC", "AUROC", "NLL", "ECE", "pred_pos_rate", "true_pos_rate",
           "recall_0", "recall_1", "minority_recall", "extreme_fraction")


def _labels(y):
    y = np.asarray(y)
    need(y.ndim == 1 and len(y) and ((y == 0) | (y == 1)).all(), "invalid labels")
    return y.astype(bool)


def _auc(scores, y):
    """Mann–Whitney statistic with average ranks on the unshifted head."""
    pos, n = int(y.sum()), len(y)
    if not 0 < pos < n:
        return np.full(len(scores), np.nan)
    order = np.argsort(scores, axis=1, kind="stable")
    z = np.take_along_axis(scores, order, axis=1)
    boundaries = z[:, 1:] != z[:, :-1]
    ranks = np.arange(1, n+1)
    edge = np.ones((len(scores), 1), bool)
    lo = np.maximum.accumulate(np.hstack((edge, boundaries))*ranks, axis=1)
    end = np.where(np.hstack((boundaries, edge)), ranks, n)
    hi = np.minimum.accumulate(end[:, ::-1], axis=1)[:, ::-1]
    double_u = ((lo+hi)*y[order]).sum(axis=1) - pos*(pos+1)
    return 50.*double_u / (pos*(n-pos))


def _metrics(z, y, auc):
    n, pos = len(y), int(y.sum())
    d = z >= 0
    k = d.sum(axis=1)
    correct = (d == y).sum(axis=1)
    tp = (d & y).sum(axis=1)
    missing = np.full(len(z), np.nan)
    rec1 = 100*tp/pos if pos else missing
    rec0 = 100*(correct-tp)/(n-pos) if pos < n else missing
    minority = rec1 if 2*pos < n else rec0 if 2*pos > n else missing
    nll = np.logaddexp(0., np.where(y, -z, z)).mean(axis=1)
    prob = np.exp(-np.logaddexp(0., -z))
    bins = np.searchsorted(np.arange(1, 15)/15, prob, side="right")
    groups = bins + 15*np.arange(len(z))[:, None]
    errors = np.bincount(groups.ravel(), (prob-y).ravel(), minlength=15*len(z))
    ece = np.abs(errors.reshape(-1, 15)).sum(axis=1)/n
    need(np.isfinite(nll).all() and np.isfinite(ece).all(), "nonfinite calibration metrics")
    return np.column_stack((100*correct/n, (rec0+rec1)/2, auc, nll, ece, k/n, np.full(len(z), pos/n),
                            rec0, rec1, minority, (100*k < 6*n) | (100*k > 94*n)))


def compact_metrics(block, rows, y):
    scores = block["scores"]
    need(scores.shape[1] == len(y), "label order length mismatch")
    auc = _auc(scores, y)
    parts = []
    for start in range(0, len(rows), 256):
        ix = rows[start:start+256]
        ref = block["rank_ref"][ix]
        z = scores[ref]-block["threshold"][ix, None]
        parts.append(_metrics(z, y, auc[ref]))
    return np.vstack(parts)


def score_block(block, y):
    """Expand a single block for synthetic tests. Reports use compact_metrics."""
    rows, idx = _validate(block, block["source_key"])
    return dict(zip(METRICS, compact_metrics(block, rows, _labels(y))[idx].T))


def score_unit(blocks, labels, outdir, reference=None):
    paths = {}
    for s, t, seed, key, path in blocks:
        ix = (s, t, seed, key)
        need(ix not in paths, "duplicate block")
        paths[ix] = path
    need(set(paths) == {(s, t, seed, key) for s, t in DIRECTIONS for seed in SEEDS for key in SOURCES},
         "incomplete or unexpected blocks")
    need(set(labels) == set(range(4)), "incomplete target label set")
    from v28_metrics import report
    report(paths, {t: _labels(y) for t, y in labels.items()}, Path(outdir), reference)
