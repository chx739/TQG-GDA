"""V27 compact blind evidence and post-freeze scoring.

Blind adapters use encode_block(block) -> bytes or save_block(path, block).
load_block(path_or_slice, source_key) validates and restores all logical rows.
The controller binds each blob to the unit, graph order, source, target, seed,
source_key and approval via external receipts. Only its independent post-freeze
score and verify roles call score_unit(blocks, labels, new_dir, reference).
Each input tuple is (source, target, seed, source_key, path_or_slice), where a
slice is (archive_path, byte_offset, byte_length). Labels follow target order.
"""

import hashlib
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from v27_scan import ranks


DEFAULT = "S121"
SOURCES = tuple(f"S{i:03}" for i in range(243))
HEADS = ("F00", "F01", "R0.A04", "R0.A01")
REPEATS = ("R0", "R1", "R2")
CORE = tuple(f"F{i:02}" for i in range(8)) + tuple(
    f"{r}.A{i:02}" for r in REPEATS for i in range(1, 23))
G_KEYS = tuple(f"{r}.G{i:05}" for r in REPEATS for i in range(17496))
F_KEYS = tuple(f"F{i:03}" for i in range(243))
ALL_KEYS = CORE + G_KEYS + F_KEYS + tuple(f"{s}.{h}" for s in SOURCES for h in HEADS)
INDEX = {k: i for i, k in enumerate(ALL_KEYS)}
ALIASES = {f"{r}.G{i:05}": f"{r}.A{a:02}" for r in REPEATS for i, a in
           ((13486, 1), (13485, 2), (12028, 4), (12027, 5), (14215, 10), (13477, 11))}
ALIASES.update({"F121": "F01", "F120": "F02", **{f"S121.{h}": h for h in HEADS}})
DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
SEEDS = tuple(range(3405, 3415))
FIELDS = dict(rank_ref="<i2", threshold="<f8", k="<i4", fallback="u1", estimated="?",
              Ghat="<f8", U="<f8", E="<f8", candidates="<i4")
META = {"source_key", "keys", "aliases", "diag", "r_raw", "bf2", "events", "r_S", "o", "scores"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=243)
def _layout(source_key):
    require(source_key in SOURCES, "unknown source configuration")
    default = source_key == DEFAULT
    keys = (CORE + G_KEYS + F_KEYS if default else ()) + tuple(f"{source_key}.{h}" for h in HEADS)
    aliases = ALIASES if default else {}
    canonical = {key: i for i, key in enumerate(k for k in keys if k not in aliases)}
    keep = np.array([i for i, k in enumerate(keys) if k in canonical])
    decode = np.array([canonical[aliases.get(k, k)] for k in keys])
    indexes = np.array([INDEX[k] for k in keys])
    digest = hashlib.sha256(("\n".join(keys) + json.dumps(aliases, sort_keys=True)).encode()).hexdigest()
    return keys, aliases, keep, decode, indexes, digest


def _array(value, shape, kind, name):
    value = np.asarray(value)
    require(value.shape == shape and value.dtype == np.dtype(kind)
            and np.isfinite(value).all(), f"invalid {name}")
    return value


def _unit(x):
    return (x >= 0).all() and (x <= 1).all()


def _unique(block):
    # Keyed by the exact FP64 bits (including signed zero). A lookup table
    # reproduces every prediction even if distinct keys have the same decision.
    ref, tau = block["rank_ref"], block["threshold"]
    if len(ref) == 4:
        return np.arange(4), np.arange(4)
    pairs = np.empty(len(ref), dtype=[("ref", "<i2"), ("bits", "<u8")])
    pairs["ref"], pairs["bits"] = ref, tau.view("<u8")
    _, unique, inverse = np.unique(pairs, return_index=True, return_inverse=True)
    return unique, inverse.reshape(-1)


def _margins(block, unique):
    for start in range(0, len(unique), 512):
        rows = unique[start:start + 512]
        yield block["scores"][block["rank_ref"][rows]] - block["threshold"][rows, None]


def _validate(block, source_key):
    keys, aliases, keep, decode, _, _ = _layout(source_key)
    require(set(block) == META | set(FIELDS) and block["source_key"] == source_key
            and tuple(block["keys"]) == keys and block["aliases"] == aliases, "wrong registry")
    default = source_key == DEFAULT
    n = len(block["o"])
    require(n > 0 and _unit(_array(block["o"], (n,), "<f8", "o")), "invalid OOV")
    scores = _array(block["scores"], (19 if default else 8, n), "<f8", "scores")
    width = 15 if default else 7
    require(np.array_equal(scores[:width], ranks(scores[1:4], width)), "inconsistent ranks")
    for name, dtype in FIELDS.items():
        a = _array(block[name], (len(keys),), dtype, name)
        if default:
            require(a[keep][decode].tobytes() == a.tobytes(), f"alias mismatch in {name}")
    ref, k, fb, est = (block[name] for name in ("rank_ref", "k", "fallback", "estimated"))
    require((ref >= 0).all() and (ref < len(scores)).all() and (fb <= 2).all()
            and (block["candidates"] >= 0).all(), "invalid action index")
    require((ref[fb != 0] == 0).all() and (block["threshold"][fb != 0] == 0).all()
            and not est[fb == 2].any(), "invalid fallback")
    for name in ("Ghat", "U", "E"):
        require((block[name][~est | (fb != 0)] == 0).all(), "unavailable risk must use zero placeholder")
    require((block["U"] >= 0).all() and (block["U"] <= block["Ghat"] + 1e-12).all()
            and (np.abs(block["Ghat"]) <= 1 + 1e-12).all()
            and (np.abs(block["E"]) <= 1 + 1e-12).all(), "invalid gain or exposure")
    require(ref[0] == 0 and block["threshold"][0] == 0 and not est[0], "invalid original head")
    require(fb[0] == 0 and est[1] and (block["U"][est & (fb == 0)] > 1e-8).all(),
            "invalid selected estimate")
    if not default:
        require((ref < 7).all(), "invalid S direction")
    if default:
        require(not est[4:8].any() and (ref[4:8] == [15, 3, 2, 1]).all()
                and (block["threshold"][4:8] == 0).all() and (fb[4:8] == 0).all()
                and est[1:4].all(), "invalid member heads")
        grid = slice(len(CORE), -len(HEADS))
        widths = np.array([1, 7, 15])
        floors = np.repeat([1, 5, 10], 3)
        floor = np.tile(floors, (len(G_KEYS) + len(F_KEYS)) // 9)
        require((ref[grid].reshape(-1, 3) < widths).all() and (est[grid] == (fb[grid] != 2)).all()
                and est[-len(F_KEYS)-4:-4].all()
                and ((fb[grid] != 0) | ((100*k[grid] >= floor*n)
                                        & (100*k[grid] <= (100-floor)*n))).all(), "invalid grid decision")
    caps = {48, 96, 192} if default else {96}
    require(abs(block["r_S"]) <= 1 and all(set(block[name]) == caps
            for name in ("r_raw", "bf2", "events")), "invalid event fields")
    for cap in caps:
        e, norm = block["events"][cap], block["bf2"][cap]
        require(0 <= e <= cap and int(e) == e and np.isfinite(norm) and norm >= 0
                and np.isfinite(block["r_raw"][cap]), "invalid evidence")
    diag = block["diag"]
    expected = set()
    for i, key in enumerate(CORE if default else HEADS):
        head = key.split(".")[-1]
        eligible = head not in ("F00", "F04", "F05", "F06", "F07", "A15", "A22")
        require(est[i] == (eligible and fb[i] != 2), f"missing estimate flag for {key}")
        if head == "A15" and fb[i] != 2:
            require(fb[i] == 0 and ref[i] == 16+int(key[1]) and block["threshold"][i] == 0,
                    "wrong sign head")
        if head == "A22":
            require(ref[i] < 7, "wrong source-selected direction")
        if default and est[i]:
            expected.add(key)
    require(set(diag) == expected, "missing or extra core diagnostics")
    for key, d in diag.items():
        require(set(d) == {"s", "o", "r", "r_sh", "refs", "lock"}, "unexpected diagnostic")
        s = d["s"]
        loo = key.endswith(".A21")
        require(not loo or len(s) in (4, 5), "invalid leave-one-out count")
        _array(s, (len(s), n) if loo else (n,), "<f8", "s")
        require((np.abs(s) <= 1).all() and _unit(_array(d["o"], (n,), "<f8", "o"))
                and abs(d["r"]) <= 1 and abs(d["r_sh"]) <= 1, "invalid diagnostic input")
        head = key.split(".")[-1]
        refs = (0,) if head in ("F02", "A02", "A05", "A08") else (
            (16 + int(key[1]),) if head == "A16" else tuple(range(15 if head == "A17" else 7)))
        require(tuple(d["refs"]) == refs
                and d["lock"] == (head in ("F03", "A03", "A06", "A09")), "invalid candidate family")
        i = INDEX[key]
        if fb[i] == 0:
            require(ref[i] in refs and 5*n <= 100*k[i] <= 95*n and (not d["lock"] or k[i] == k[0]),
                    "invalid selected cut")
    digest = hashlib.sha256()
    unique, inverse = _unique(block)
    counts = []
    for z in _margins(block, unique):
        require(np.isfinite(z).all(), "nonfinite deployment margin")
        counts.append((z >= 0).sum(axis=1))
        digest.update(z.tobytes())
    require(np.array_equal(np.concatenate(counts)[inverse], k), "decoded positive count mismatch")
    digest.update(inverse.astype("<u4").tobytes())
    return digest.hexdigest()


def _planes(raw, undo=False):
    """Lossless FP64 byte transpose. No floating-point arithmetic."""
    b = np.frombuffer(raw, dtype=np.uint8)
    return b.reshape((8, -1) if undo else (-1, 8)).T.tobytes()


def encode_block(block):
    """JSON schema metadata + little-endian numeric data. No object arrays."""
    key = block["source_key"]
    margin_hash = _validate(block, key)
    _, _, keep, _, _, registry_hash = _layout(key)
    buf = bytearray()
    scores = block["scores"]
    # Recompute the linear combinations exactly from p,j,m. Preserve the
    # raw neural head and non-affine risk references separately.
    for a in (scores[1:4], scores[15 if key == DEFAULT else 7:], block["o"]):
        buf.extend(_planes(a.tobytes()))
    for name in FIELDS:
        buf.extend(block[name][keep].tobytes())
    diag = {}
    for name, d in sorted(block["diag"].items()):
        diag[name] = [list(map(int, d["refs"])), bool(d["lock"]), float(d["r"]),
                      float(d["r_sh"]), d["s"].shape[0] if d["s"].ndim == 2 else 0]
        buf.extend(d["s"].tobytes())
        buf.extend(d["o"].tobytes())
    events = [[cap, int(e), float(block["bf2"][cap]), float(block["r_raw"][cap])]
              for cap, e in sorted(block["events"].items())]
    meta = [key, registry_hash, margin_hash, len(block["o"]), float(block["r_S"]), events, diag]
    header = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return b"V271F1" + zlib.compress(header + b"\n" + buf, level=3)


def decode_block(blob, source_key):
    keys, aliases, keep, decode, _, expected = _layout(source_key)
    stream = zlib.decompressobj()
    require(blob.startswith(b"V271F1"), "unknown byte-plane codec")
    raw = stream.decompress(blob[6:]) + stream.flush()
    require(stream.eof and not stream.unused_data, "truncated or trailing bytes")
    header, data = raw.split(b"\n", 1)
    key, registry, margin_hash, n, prior, events, diag = json.loads(header)
    require(key == source_key and registry == expected and n > 0, "wrong source row or key table")
    offset = 0

    def take(kind, count, planes=False):
        nonlocal offset
        a = np.frombuffer(data, dtype=kind, count=count, offset=offset)
        offset += a.nbytes
        if planes:
            return np.frombuffer(_planes(a.tobytes(), undo=True), dtype=kind)
        return a

    width = 15 if key == DEFAULT else 7
    combinations = ranks(take("<f8", 3*n, True).reshape(3, n), width)
    extra = take("<f8", n * (4 if key == DEFAULT else 1), True).reshape(-1, n)
    block = dict(source_key=key, keys=list(keys), aliases=aliases.copy(),
                 scores=np.vstack((combinations, extra)), o=take("<f8", n, True), diag={}, r_S=prior,
                 events={c: e for c, e, _, _ in events}, bf2={c: b for c, _, b, _ in events},
                 r_raw={c: r for c, _, _, r in events})
    for name, kind in FIELDS.items():
        block[name] = take(kind, len(keep))[decode]
    for name, (refs, lock, r, r_sh, loo) in sorted(diag.items()):
        s = take("<f8", n*loo).reshape(loo, n) if loo else take("<f8", n)
        block["diag"][name] = dict(refs=tuple(refs), lock=lock, r=r, r_sh=r_sh,
                                    s=s, o=take("<f8", n))
    require(offset == len(data) and margin_hash == _validate(block, source_key), "invalid margin digest")
    return block


def save_block(path, block):
    payload = encode_block(block)
    with Path(path).open("xb") as stream:
        stream.write(payload)


def load_block(path, source_key=DEFAULT):
    if isinstance(path, tuple):
        archive, offset, length = path
        require(offset >= 0 and length > 0, "invalid slice")
        with Path(archive).open("rb") as stream:
            stream.seek(offset)
            blob = stream.read(length)
            require(len(blob) == length, "short read")
    else:
        blob = Path(path).read_bytes()
    return decode_block(blob, source_key)


METRICS = ("ACC", "BACC", "AUROC", "neural_AUROC", "NLL", "ECE", "pred_pos_rate",
           "true_pos_rate", "recall_0", "recall_1", "extreme_fraction", "constant_fraction",
           "neg_to_pos", "pos_to_neg", "C", "H", "changed_fraction", "C_pp", "H_pp", "G_pp")


def _labels(y):
    y = np.asarray(y)
    require(y.ndim == 1 and len(y) and ((y == 0) | (y == 1)).all(), "invalid target labels")
    return y.astype(bool)


def _auc(z, y):
    """Percent probability of strict concordance plus half of exact ties."""
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return np.full(len(z), np.nan)
    order = np.argsort(z, kind="stable", axis=1)
    sorted_z = np.take_along_axis(z, order, axis=1)
    boundaries = sorted_z[:, :-1] != sorted_z[:, 1:]
    ranks = np.arange(1, len(y)+1)
    edge = np.ones((len(z), 1), bool)
    lo = np.maximum.accumulate(np.hstack((edge, boundaries))*ranks, axis=1)
    end = np.where(np.hstack((boundaries, edge)), ranks, len(y))
    hi = np.minimum.accumulate(end[:, ::-1], axis=1)[:, ::-1]
    double_u = ((lo + hi)*y[order]).sum(axis=1) - pos*(pos+1)
    return 50.0*double_u / (pos*(len(y)-pos))


def _metrics(z, y, d0, neural):
    n, pos = len(y), int(y.sum())
    d = z >= 0
    k = d.sum(axis=1)
    correct = d == y
    acc = correct.sum(axis=1)
    tp = (d & y).sum(axis=1)
    rec1 = 100*tp/pos if pos else np.full(len(z), np.nan)
    rec0 = 100*(acc-tp)/(n-pos) if pos < n else np.full(len(z), np.nan)
    nll = np.logaddexp(0, np.where(y, -z, z)).mean(axis=1)
    prob = np.exp(-np.logaddexp(0, -z))
    bins = np.searchsorted(np.arange(1, 15)/15, prob, side="right")
    groups = bins + 15*np.arange(len(z))[:, None]
    errors = np.bincount(groups.ravel(), (prob-y).ravel(), minlength=15*len(z))
    ece = np.abs(errors.reshape(-1, 15)).sum(axis=1)/n
    changed = d != d0
    up = (changed & d).sum(axis=1)
    down = (changed & ~d).sum(axis=1)
    c = (changed & correct).sum(axis=1)
    h = (changed & ~correct).sum(axis=1)
    require(np.array_equal(c+h, up+down) and np.array_equal(c-h, acc-(d0 == y).sum()),
            "correction / harm identity failed")
    values = np.column_stack((100*acc/n, (rec0+rec1)/2, _auc(z, y), np.full(len(z), neural),
                              nll, ece, k/n, np.full(len(z), pos/n), rec0, rec1,
                              (100*k < 6*n) | (100*k > 94*n), (k == 0) | (k == n),
                              up, down, c, h, (up+down)/n, 100*c/n, 100*h/n, 100*(c-h)/n))
    require(np.isfinite(values[:, [0, 4, 5]]).all(), "nonfinite ACC, NLL or ECE")
    return values, np.packbits(d, axis=1)


def _compact_metrics(block, y):
    require(len(y) == len(block["o"]), "label order length mismatch")
    unique, inverse = _unique(block)
    neural_ref = 15 if block["source_key"] == DEFAULT else 7
    neural = _auc(block["scores"][[neural_ref]], y)[0]
    d0 = block["scores"][0] >= 0
    parts, actions = [], set()
    for z in _margins(block, unique):
        values, packed = _metrics(z, y, d0, neural)
        parts.append(values)
        actions.update(map(bytes, packed))
    return np.vstack(parts), inverse, actions


def score_block(block, y):
    """Synthetic compact-versus-expanded check or independent post-freeze use."""
    _validate(block, block["source_key"])
    values, inverse, _ = _compact_metrics(block, _labels(y))
    return dict(zip(METRICS, values[inverse].T))


def score_unit(blocks, labels, outdir, reference=None):
    """Reject an incomplete split before producing any score file."""
    paths = {}
    for s, t, seed, key, path in blocks:
        ix = (s, t, seed, key)
        require(ix not in paths, "duplicate block")
        paths[ix] = path
    require(set(paths) == {(s, t, seed, key) for s, t in DIRECTIONS
                           for seed in SEEDS for key in SOURCES}, "incomplete or unexpected block set")
    require(set(labels) == set(range(4)), "incomplete target label set")
    from v27_metrics import report
    report(paths, {t: _labels(y) for t, y in labels.items()}, Path(outdir), reference)
