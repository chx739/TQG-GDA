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


def require(ok, msg="invalid V8 record"):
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
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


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
    a = np.asarray(x, float).ravel()
    require(np.isfinite(a).all())
    names = "mean std p01 p10 median p90 p99 max".split()
    values = (
        [a.mean(), a.std(), *np.quantile(a, [0.01, 0.1, 0.5, 0.9, 0.99]), a.max()] if len(a) else [None] * 8
    )
    return dict(n=len(a), **dict(zip(names, values)))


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
CONFIG = ROOT / "configs/design.json"
require(digest(CONFIG) == P["config"])
SPEC = read(CONFIG)
PURE = SPEC["fit_per_source"]
ARMS = SPEC["fit_per_unit"] + PURE
OLD = SPEC["no_fit"][:4]
KEYS = ARMS + SPEC["no_fit"]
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
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".md", ".sh", ".py", ".json")
    }
