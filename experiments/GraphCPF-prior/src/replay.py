from pathlib import Path
import sys, json, hashlib

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
root = Path(__file__).resolve().parents[1]
config = json.loads((root / "configs/plan.json").read_text())
P = root.parent / "GraphCPF-pool-readout"
R = P / "reports/stage1b"
W = P / config["work"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


seal = config["blind_sha256"]
assert sha(R / "blind_manifest.json") == seal
man = load(R / "blind_manifest.json")
assert all(sha(P / k) == h for k, h in man["code"].items())
assert all(
    sha(R / k) == h for k, h in load(R / "diagnostic_manifest.json")["outputs"].items()
)
assert all(sha(W / k) == h for k, h in man["source_artifacts"].items())
assert sha(W / "history_files.json") == man["history_files_sha256"]
assert len(man["units"]) == 36
plan = load(P / "configs/plan.json")
hist = load(W / "history_files.json")
sys.path.insert(0, str(P / "src"))
import numpy as np
from pool_score import metrics, summary
import torch
from pool_flow import read_graphs
from pool_stages import infer_checkpoint
from pool_adapt import cavity, freeze_graphs, model_margins
from graphcpf_train import (
    Pool,
    Coordinates,
    Conditioner,
    regularized_model,
    mse_per_graph,
    configure_torch,
)
from graphcpf_assets import torch_read


def fmt(x):
    return " ".join(f"{v:.5f}" for v in np.ravel(x))


ids = [np.load(P.parents[1] / f"data/idx_Mutagenicity_{i}.npy") for i in range(4)]
raw = Path(plan["raw"])
for k, h in plan["pins"].items():
    assert sha((P.parents[1] if k.startswith("data/") else raw) / k) == h
D = {}
for name, h in man["units"].items():
    path = next((W / "payload").glob("*/" + name))
    assert sha(path) == h
    z = load(path)
    s, t, i = z["source"], z["target"], z["seed"]
    assert np.array_equal(z["ids"], ids[t])
    D[s, t, i] = {k: np.array(v) for k, v in z["adaptation"]["U0+R1"].items()}
    D[s, t, i]["A"] = np.array(z["grid"]["U0+R1"])
    D[s, t, i]["A0"] = np.array(z["grid"]["U0+R0"])
assert len(D) == 36
import subprocess, pickle
from pool_flow import load_labels
from pool_heads import Readout, native_margins, margins, fit_logistic
from pool_stages import edge_sizes, stratified_folds
from graphcpf_protection import allow_reads, runtime_paths, check_denied

cv = P / "reports/stage1a/cv_lock.json"
assert sha(cv) == man["stage1a_sha256"]
lock = load(cv)["sources"]
B, C, T = "V3_g0p01_B", "V3_g0p01_C", "V3_g0p01_C_T"
from calibration import probe, invariance

rng = np.random.default_rng(81011)
invariance(
    (rng.normal(size=120), rng.normal(size=80), np.arange(120) % 2, np.arange(60), 1.6),
    rng.integers(2, size=80),
)


def worker(s):
    device = "cuda"
    folder = W / f"private/M{s}"
    shards = [W / f"source_labels/M{d}.json" for d in range(4)]
    ck = [
        P.parent / f"GraphCPF-v1/results/blind/checkpoint-seed{i}-M{s}.pt"
        for i in range(3)
    ]
    allow_reads(
        [*runtime_paths(), P / "src", folder, shards[s], *ck, W / "target_graphs"],
        [],
        devices=[p for p in Path("/dev").glob("nvidia*") if p.is_char_device()],
    )
    check_denied(
        [raw / "Mutagenicity_graph_labels.txt", *[p for p in shards if p != shards[s]]]
    )
    y = load_labels(shards[s], s, ids[s], lock[str(s)]["label_sha256"])
    configure_torch(device)
    gs = [
        read_graphs(
            W / f"target_graphs/M{i}.pt", man["assets"]["hashes"][str(i)], i, ids[i]
        )
        for i in range(4)
    ]
    e = list(map(edge_sizes, gs))
    order = np.lexsort((ids[s], e[s]))
    n = len(order) // 2
    out = {}
    peak = 0
    with torch.no_grad():
        for i in range(3):
            assert sha(ck[i]) == hist["files"][str(ck[i].relative_to(P.parent))]
            model = infer_checkpoint(
                plan, "U0", i, s, torch_read(ck[i].read_bytes()), device, old=True
            )
            rf = folder / f"ref-U0-R1-seed{i}.pt"
            ref = torch_read(rf.read_bytes())
            coord = ref["coordinates"]
            coords = Coordinates(
                coord["replacement"], coord["mu"].numpy(), coord["sigma"]
            )
            psi = Conditioner(plan["settings"]).to(device)
            psi.load_state_dict(ref["psi"])
            psi.eval()
            w = ref["w"].to(device)
            temp = lock[str(s)]["temperatures"]["U0+R1"]["per_seed"][str(i)]
            pools = []
            src = {}
            for j in range(4):
                frozen = freeze_graphs(model, gs[j], 64, device)
                readout = Readout(ref["mu"].numpy(), ref["scales"])
                X = readout.features(frozen)["R1"]
                mu = margins(X, ref["head"].numpy())
                a0 = native_margins(model, gs[j], device)
                if j == s:
                    oof = np.empty(len(y))
                    for v in stratified_folds(y, plan["temperature"]):
                        tr = np.setdiff1d(np.arange(len(y)), v)
                        oof[v] = margins(
                            X[v], fit_logistic(X[tr], y[tr], solver=plan["new_fit"])
                        )
                    src.update(A0=a0, A=mu, OOF=oof)
                else:
                    peak = max(
                        peak,
                        max(abs(mu - D[s, j, i]["A"])),
                        max(abs(a0 - D[s, j, i]["A0"])),
                    )
                pool = Pool(cavity(model, frozen, coords, device), mu, device)
                pool.cache_reference(psi, 64, w)
                pools.append(pool)
            for t in range(4):
                if s == t:
                    continue
                z = D[s, t, i]
                ad = torch_read((folder / f"adapt-U0-R1-seed{i}-M{t}.pt").read_bytes())
                assert ad["reference_sha256"] == sha(rf)
                ratios = {}
                for tag in (B, C):
                    net = regularized_model(psi, w, 0.01, target=tag == C)
                    net.load_state_dict(ad["state"][tag])
                    net.eval()
                    losses = []
                    for d in (s, t):
                        pool = pools[d]
                        pred = model_margins(net, pool, 64)
                        if d == s:
                            src[tag] = pred
                        else:
                            peak = max(peak, max(abs(pred - z[tag])))
                        mse = []
                        for j in range(0, len(pool), 64):
                            ba = pool.batch(np.arange(j, min(j + 64, len(pool))))
                            mse.extend(
                                mse_per_graph(ba, net.branch(ba)[0]).cpu().tolist()
                            )
                        losses.append(np.mean(np.asarray(mse)[pool.counts > 0]))
                    ratios[tag] = losses[1] / losses[0]
                src["BT"] = src[B] / temp
                src[T] = src[C] / temp
                assert np.max(abs(z[C] / temp - z[T])) < 1e-12
                near = order[-n:] if np.median(e[t]) > np.median(e[s]) else order[:n]
                record = {}
                for arm in ("A0", "A", "OOF", B, "BT", T):
                    x = z[B] / temp if arm == "BT" else z["A" if arm == "OOF" else arm]
                    r = ratios.get(C if arm == T else B if arm in (B, "BT") else "")
                    args = (src[arm], x, y, near, r)
                    invariance(args, np.arange(len(x)) % 2)
                    record[arm] = (x, r, probe(*args), metrics(src[arm], y))
                out[s, t, i] = record
    assert peak < 1e-6, peak
    print("source", s, "peak", peak, "denied OK", file=sys.stderr)
    sys.stdout.buffer.write(pickle.dumps(out))


if len(sys.argv) > 1:
    worker(int(sys.argv[1]))
    sys.exit()
data = {}
for source in range(4):
    data.update(
        pickle.loads(
            subprocess.check_output([sys.executable, "-B", __file__, str(source)])
        )
    )
assert len(data) == 36
# Evaluation only
Y = np.loadtxt(raw / "Mutagenicity_graph_labels.txt", dtype=int)
ys = [Y[x] for x in ids]


def eval_input(frozen):
    x, _, methods, _ = frozen
    return np.array([[u, d, *(a * x + d)] for u, d, a in methods.values()])


def eval_test():
    rng = np.random.default_rng(81011)
    for (_, t, _), units in data.items():
        for frozen in units.values():
            original = eval_input(frozen)
            for changed in [rng.permutation(ys[t]), 1 - ys[t]]:
                saved = ys[t]
                ys[t] = changed
                try:
                    assert np.max(abs(original - eval_input(frozen))) == 0.0
                finally:
                    ys[t] = saved
    print("REAL evaluation label shuffle/flip: max 0.0")


eval_test()
agg = load(R / "results_aggregate.json")
assert agg["blind_sha256"] == seal
keys = sorted(data)
pairs = sorted(set(k[:2] for k in keys))
draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))


def stat(v):
    st = summary(
        [(s, a) for (s, t), a in zip(pairs, np.array(v).reshape(12, 3))],
        draws,
        paired=True,
    )
    return np.array([st["mean"], *st["ci95"]])


err = 0
for arm in ("A0", "A", B, C, T):
    ref = agg["strata"]["macro"]["scores"][
        {"A0": "U0+R0", "A": "U0+R1"}.get(arm, "U0+R1/" + arm)
    ]
    for m in ["ACC", "AUC", "NLL"]:
        r = stat([metrics(D[k][arm], ys[k[1]])[m] for k in keys])
        err = max(err, max(abs(r - [ref[m]["mean"], *ref[m]["ci95"]])))
assert err < 1e-12, err
print("VERIFY", err, "INVARIANCE", 0.0)


def direct(a):
    return np.asarray(a).reshape(12, 3, -1).mean(1)


ps = np.array([ys[s].mean() for s, t, i in keys])
pt = np.array([ys[t].mean() for s, t, i in keys])
base = 100 * abs(ps - pt)
print("BASE", base.mean(), [y.mean() for y in ys])
print(
    "arm method MAE hits dMAE[mean lo hi] ACC dACC[mean lo hi] NLL dNLL[mean lo hi] ACC-H"
)
print(
    "EM MLLS; H/S hard/soft BBSE; N near; Shift/Platt near-MLLS; D half O one Y sym 5 log5"
)
print(
    "META source target ps pt mse_ratio one sym; DIR per direction pi delta acc dacc nll dnll"
)
aucerr = 0
for arm in ("A0", "A", "OOF", B, "BT", T):
    rows = [data[k][arm] for k in keys]
    print("SOURCE", arm, fmt(np.mean([list(r[3].values()) for r in rows], axis=0)))
    results = {}
    for method in rows[0][2]:
        z = []
        for k, (x, ratio, methods, _) in zip(keys, rows):
            u, d, a = methods[method]
            v = metrics(x * a + d, ys[k[1]])
            z.append([u, d, *v.values()])
        u, d, acc, auc, nll = np.array(z).T
        if method == "raw":
            acc0, auc0, nll0 = acc, auc, nll
        aucerr = max(aucerr, max(abs(auc - auc0)))
        mae = abs(u - pt) * 100
        sign = np.sum(direct(u - ps) * direct(pt - ps) > 0)
        results[method] = (
            acc.mean(),
            direct(np.array([u, d, acc, acc - acc0, nll, nll - nll0]).T),
        )
        print(
            arm,
            method,
            fmt(
                [
                    mae.mean(),
                    sign,
                    *stat(mae - base),
                    acc.mean(),
                    *stat(acc - acc0),
                    nll.mean(),
                    *stat(nll - nll0),
                    acc.mean() - 74.3167,
                ]
            ),
        )
    if arm == T:
        ratios = np.array([r[1] for r in rows])
        for j, pair in enumerate(pairs):
            print(
                "META",
                *pair,
                fmt(
                    direct(
                        np.array(
                            [
                                ps,
                                pt,
                                ratios,
                                np.exp(-np.maximum(0, ratios - 1)),
                                np.exp(-abs(np.log(ratios))),
                            ]
                        ).T
                    )[j]
                ),
            )
        for name, (value, arr) in results.items():
            if not name.endswith("5"):
                for (s, t), row in zip(pairs, arr):
                    print("DIR", name, f"M{s}->M{t}", fmt(row))
print("AUCERR", aucerr)
assert aucerr < 1e-12
