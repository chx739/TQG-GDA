"""Byte identities, numerical limits and immutable V6 imports."""

import secrets, io, json, os, sys, stat, hashlib, tempfile
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
REPO = EXP.parent
PLAN = ROOT / "configs/plan.json"


def require(ok, msg="invalid V7 record"):
    if not ok:
        raise ValueError(msg)


def regular(path):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and path.resolve() == path, str(path))
    return path


def digest(path):
    with regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def read(p):
    return json.loads(regular(p).read_bytes())


def blob(x):
    b = io.BytesIO()
    torch.save(x, b)
    return b.getvalue()


def load(p):
    return torch.load(regular(p), map_location="cpu", weights_only=True)


def publish(p, data):
    require(p.parent.resolve() == p.parent and not p.exists() and not p.is_symlink(), str(p))
    tmp = p.parent / (".tmp-" + secrets.token_hex(16))
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, p)
    finally:
        os.unlink(tmp)
    fd = os.open(p.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha(data)


def tensor_sha(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        a = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        require(np.isfinite(a).all(), k)
        h.update(encode([k, str(a.dtype), a.shape]))
        h.update(a.tobytes())
    return h.hexdigest()


def error(x, y, tol=1e-10, absolute=False):
    a, b = np.asarray(x), np.asarray(y)
    require(a.shape == b.shape)
    e = float(np.max(abs(a - b), initial=0.0))
    r = e / max(1.0, float(np.max(abs(b), initial=0.0)))
    require(np.isfinite(r) and (e if absolute else r) < tol, f"error {e} relative {r} limit {tol}")
    return dict(absolute=e, normalized=r)


def ratio(a, b):
    return float(a / b) if b else None


def stats(x):
    a = np.asarray(x, float).flatten()
    a = a[~np.isnan(a)]
    require(np.isfinite(a).all())
    return dict(
        n=len(a),
        **dict(
            zip(
                ("mean", "std", "median", "p90", "max"),
                (
                    [float(v) for v in (a.mean(), a.std(), np.median(a), np.quantile(a, 0.9), a.max())]
                    if len(a)
                    else [None] * 5
                ),
            )
        ),
    )


def corr(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    valid = len(a) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0
    return dict(
        n=len(a),
        pearson=float(np.corrcoef(a, b)[0, 1]) if valid else None,
        spearman=float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]) if valid else None,
    )


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return monotonic()


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(81011)


def unit(i, s, t):
    return f"{i}-M{s}-M{t}"


P = read(PLAN)
D = range(4)
DIRS = [(s, t) for s in D for t in D if s != t]
ARMS = P["arms"]
PURE = ARMS[1:4]
OLD = P["historical"]
INPUTS = {k: (REPO if k.startswith("data/") else Path(P["raw"])) / k for k in P["pins"]}
RAW = Path(P["raw"]) / "Mutagenicity_graph_labels.txt"
V6 = Path(P["work"])
HISTORY = {REPO / k: v for k, v in P["history"].items()}
for path, d in HISTORY.items():
    require(digest(path) == d, str(path))
sys.path.extend(str(EXP / p / "src") for p in ("GraphCPF-v6", "GraphCPF-pool-readout"))


def assets():
    return {
        **HISTORY,
        **{EXP / k: v for k, v in P["outer"].items()},
        **{INPUTS[k]: v for k, v in P["pins"].items()},
        **{V6 / k: v for k, v in P["assets"].items()},
    }


def snapshot():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for name in ("docs", "src", "scripts", "configs", "tests")
        for p in sorted((ROOT / name).rglob("*"))
        if p.is_file()
    }
