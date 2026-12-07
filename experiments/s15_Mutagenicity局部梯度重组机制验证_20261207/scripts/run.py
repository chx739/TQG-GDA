"""Compute and seal blind updates, then evaluate and independently rescore."""
import argparse
from collections import Counter
from hashlib import sha256
import json

from time import perf_counter

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import rankdata

from baselines import UPSTREAM, graph_weights, reference_heads, wl_count_matrix
from diagnostics import conditionals
from gradients import BLOCKS, GRID, capture, combine, frequencies, reweight, stats, target_ratios, to_gpu, updated_logits, wl_inputs
from model import CACHE, IDX, ROOT, SEEDS, Inputs, Model, checkpoint, labels, raw_file


def dump(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def model_for(seed, source):
    ck = torch.load(checkpoint(seed, source), weights_only=True, map_location="cpu")
    model = Model().cuda().double()
    model.load_state_dict(ck.pop("state"))
    return model.eval(), ck


def cells():
    for seed in SEEDS:
        for source in range(4):
            yield seed, source, [t for t in range(4) if t != source]


def tag(seed, source, target):
    return f"seed{seed}_M{source}_M{target}"


def filename(seed, source, target, phase):
    return CACHE / f"{phase}_{tag(seed, source, target)}.pt"


def prep():
    data = Inputs()
    colors, names = wl_inputs(data)
    ids = [np.sort(roster) for roster in data.domains]
    node_colors = [[np.concatenate([colors[g][h] for g in roster]) for h in (1, 2)] for roster in ids]
    # The source WL reference uses source-projected, L2-normalized subtree counts.
    rows = [[Counter(c) for c in levels] for levels in colors]
    return data, ids, node_colors, names, rows, wl_count_matrix(colors, names)


def path_key(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def verify_blind(expected=None):
    path = ROOT / "blind_manifest.json"
    observed = digest(path)
    if expected is not None:
        assert expected == observed
    for file, recorded in json.loads(path.read_text())["files"].items():
        assert digest(ROOT / file) == recorded, file
    return observed


def blind():
    start = perf_counter()
    data, ids, colors, _, rows, counts = prep()
    filelist = [*IDX, *UPSTREAM, ROOT / "run.sh", ROOT / ".gitignore", ROOT / "EXPERIMENT_DESIGN.md",
                *sorted((ROOT / "scripts").glob("*.py")),
                *(raw_file(k) for k in ("A", "graph_indicator", "node_labels", "edge_labels"))]
    weights = {(s, t): graph_weights(counts, ids[s], ids[t])
               for s in range(4) for t in range(4) if s != t}
    for seed, source, targets in cells():
        model, ck = model_for(seed, source)
        source_ids = ids[source]
        source_y = labels(source_ids, source_ids)
        source_cap = capture(model, data.batch(source_ids), source_y)
        target_caps = [capture(model, data.batch(ids[t])) for t in targets]
        refs, reference_fit = reference_heads(rows, source_ids, np.sort(ck["fit"]), np.sort(ck["val"]),
                                               source_y, source_cap, data.size,
                                               [ids[t] for t in targets], target_caps)
        packets = [dict(ref=ref, fit=reference_fit, steps={}, ratios={}) for ref in refs]
        for block in BLOCKS:
            for t, cap, packet in zip(targets, target_caps, packets, strict=True):
                alpha, weight_info = weights[source, t]
                packet["weights"] = weight_info
                packet["steps"][block] = {
                    "source_ce": [updated_logits(cap, block, source_cap.gradient[block])],
                    "graph_reweight": [updated_logits(cap, block, reweight(source_cap, block, alpha))],
                }
            for j, h in enumerate((1, 2)):
                sc, sw, products, _, _ = stats(source_cap, colors[source][j], block)
                for t, cap, packet in zip(targets, target_caps, packets, strict=True):
                    tc, _, tw, _ = frequencies(cap, colors[t][j])
                    ratio, cov = target_ratios(sc, sw, tc, tw)
                    candidate = combine(products, ratio) / cov
                    trial = updated_logits(cap, block, candidate)
                    # Positive scalar multiple of the same direction, so logit
                    # matches and metrics coincide with rescaled step length.
                    raw = [dict(step, eta=step["eta"] / cov) for step in trial]
                    methods = packet["steps"][block]
                    methods[f"local_recombine_h{h}"] = [trial]
                    methods[f"local_raw_h{h}"] = [raw]
                    shuffled = []
                    values = ratio.cpu().numpy()
                    for permutation in range(5):
                        rng = np.random.default_rng(np.random.SeedSequence([seed, source, t, h, permutation]))
                        rearranged = values[rng.permutation(len(values))]
                        assert np.array_equal(np.sort(values), np.sort(rearranged))
                        shuffled.append(updated_logits(cap, block, combine(products, to_gpu(rearranged)) / cov))
                    methods[f"shuffled_recombine_h{h}"] = shuffled
                    packet["ratios"][str(h)] = dict(coverage=cov, count=len(values),
                                                     nonzero=int(np.count_nonzero(values)),
                                                     shuffle_histogram_checks=5)
        filelist.append(checkpoint(seed, source))
        for t, packet in zip(targets, packets, strict=True):
            path = filename(seed, source, t, "blind")
            # Pickle only locally emitted packets, checked by the manifest before loading.
            torch.save(packet, path)
            filelist.append(path)
        print(f"BLIND seed={seed} M{source} {perf_counter()-start:.1f}s")
    manifest = ROOT / "blind_manifest.json"
    dump(manifest, dict(protocol="full-target-transductive, source-only candidates",
                        files={path_key(p): digest(p) for p in filelist}))
    print(f"BLIND FREEZE {digest(manifest)}")
    (CACHE / "blind_time.json").write_text(json.dumps(perf_counter() - start))


def metrics(y, logits):
    pred = logits.argmax(axis=1)
    margin = logits[:, 1] - logits[:, 0]
    ranks = rankdata(margin)
    pos = int(y.sum())
    neg = len(y) - pos
    return dict(nll=float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])),
                acc=100. * float(np.mean(pred == y)),
                auc=100. * float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)))


def scored(y, blind_packet, oracle):
    refs = {key: metrics(y, z) for key, z in blind_packet["ref"].items()}
    baseline = refs["gine_raw"]
    updates = {}
    for block in BLOCKS:
        table = updates[block] = {}
        methods = dict(blind_packet["steps"][block], target_oracle=[oracle[block]])
        for method, repeats in methods.items():
            values = []
            for k, d in enumerate(GRID):
                samples = []
                for trial in repeats:
                    step = trial[k]
                    value = metrics(y, step["logits"])
                    samples.append(dict(eta=step["eta"], rms=step["rms"],
                                        delta={name: value[name] - baseline[name] for name in baseline}))
                assert all(abs(x["rms"] - d) < 1e-4 for x in samples)
                mean = {name: float(np.mean([x["delta"][name] for x in samples])) for name in baseline}
                values.append(dict(target_rms=d, delta=mean, trials=samples))
            table[method] = values
    return refs, updates


def loaded_blind(seed, s, t):
    return torch.load(filename(seed, s, t, "blind"), weights_only=False)


def table22():
    pairs = [(0,1),(1,0),(0,2),(2,0),(0,3),(3,0),(1,2),(2,1),(1,3),(3,1),(2,3),(3,2)]
    data = {
        "E": [(77.6,.4),(75.5,.5),(70.2,1.2),(75.5,1.),(66.1,.3),(66.8,4.7),
              (77.9,.4),(82.3,.1),(67.,.8),(69.9,3.2),(71.8,.2),(74.4,.4)],
        "S": [(78.,.5),(76.6,.9),(71.,.6),(75.8,.6),(68.2,1.),(71.5,1.1),
              (78.7,.3),(83.1,.4),(71.8,.4),(72.8,3.7),(73.1,.5),(75.6,.8)],
        "H": [(78.3,.7),(76.3,1.4),(71.3,.4),(76.1,1.3),(67.7,.9),(69.2,1.5),
              (79.,1.4),(83.3,1.5),(68.3,1.9),(73.,1.3),(73.3,1.4),(76.,1.6)],
    }
    return {f"M{s}→M{t}": {k: v[i] for k,v in data.items()} for i,(s,t) in enumerate(pairs)}


def score(expected):
    start = perf_counter()
    blind_sha = verify_blind(expected)
    data, ids, colors, names, _, _ = prep()
    truth = [labels(roster, roster) for roster in ids]
    units = []
    checkpoints = {}
    diagnostic_files = {}
    for seed, s, targets in cells():
        model, ck = model_for(seed, s)
        checkpoints[f"seed{seed}_M{s}"] = ck
        sc = capture(model, data.batch(ids[s]), truth[s])
        tcaps = {t: capture(model, data.batch(ids[t]), truth[t]) for t in targets}
        diagnostics = {t: {} for t in targets}
        oracle = {t: {} for t in targets}
        for block in BLOCKS:
            for t, tc in tcaps.items():
                oracle[t][block] = updated_logits(tc, block, tc.gradient[block])
                diagnostics[t][block] = {}
            for j,h in enumerate((1,2)):
                ss = stats(sc, colors[s][j], block, True)
                for t, tc in tcaps.items():
                    ts = stats(tc, colors[t][j], block, True)
                    diagnostics[t][block][str(h)] = conditionals(ss, ts, names[h])
        for t in targets:
            b = loaded_blind(seed, s, t)
            diagnostic_path = filename(seed, s, t, "oracle")
            torch.save(oracle[t], diagnostic_path)
            diagnostic_files[path_key(diagnostic_path)] = digest(diagnostic_path)
            refs, updates = scored(truth[t], b, oracle[t])
            units.append(dict(seed=seed, source=s, target=t, references=refs, updates=updates,
                              ratio_info=b["ratios"], graph_weights=b["weights"], reference_fit=b["fit"],
                              decomposition=diagnostics[t]))
        print(f"SCORE seed={seed} M{s} {perf_counter()-start:.1f}s")
    units.sort(key=lambda u:(u["source"], u["target"], u["seed"]))
    domains = [dict(n=len(r), min_edges=int(data.edge_size[r].min()), max_edges=int(data.edge_size[r].max()),
                    mean_nodes=float(data.size[r].mean()), mean_edges=float(data.edge_size[r].mean()),
                    mutagen_pct=100.*float(np.mean(y == 0))) for r,y in zip(ids, truth, strict=True)]
    result = ROOT / "results_aggregate.json"
    dump(result, dict(blind_sha256=blind_sha, rms_grid=GRID, domains=domains, checkpoints=checkpoints,
                      train_seconds=json.loads((CACHE / "train_time.json").read_text()),
                      blind_seconds=json.loads((CACHE / "blind_time.json").read_text()),
                      score_seconds=perf_counter()-start, disrfm_table22_acc_mean_sd=table22(), units=units))
    diagnostic_files[path_key(result)] = digest(result)
    dump(ROOT / "diagnostic_manifest.json", dict(blind_sha256=blind_sha, files=diagnostic_files,
                                                truth_sha256=digest(raw_file("graph_labels"))))


def verify(expected):
    start = perf_counter()
    manifest = json.loads((ROOT / "diagnostic_manifest.json").read_text())
    blind_sha = verify_blind(expected or manifest["blind_sha256"])
    assert blind_sha == manifest["blind_sha256"]
    assert digest(raw_file("graph_labels")) == manifest["truth_sha256"]
    for file, recorded in manifest["files"].items():
        assert digest(ROOT / file) == recorded, file
    result = json.loads((ROOT / "results_aggregate.json").read_text())
    assert len(result["units"]) == 36 and len(result["checkpoints"]) == 12
    assert len({(u["seed"],u["source"],u["target"]) for u in result["units"]}) == 36
    ids = [np.sort(np.load(p, allow_pickle=False)) for p in IDX]
    truth = [labels(roster, roster) for roster in ids]
    for unit in result["units"]:
        seed,s,t = (unit[k] for k in ("seed","source","target"))
        b = loaded_blind(seed, s, t)
        oracle = torch.load(filename(seed, s, t, "oracle"), weights_only=False)
        refs, updates = scored(truth[t], b, oracle)
        assert refs == unit["references"] and updates == unit["updates"]
        for block in BLOCKS:
            for h in ("1","2"):
                d = unit["decomposition"][block][h]
                assert max(d["checks"].values()) < 1e-7
                assert d["error"]["closure"] < 1e-7
                assert abs(d["coverage"] - b["ratios"][h]["coverage"]) < 1e-12
    print(f"INDEPENDENT VERIFY {blind_sha} rescored=True units=36 {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["blind", "score", "verify"])
    parser.add_argument("--blind-sha256")
    args = parser.parse_args()
    if args.phase == "blind":
        blind()
    elif args.phase == "score":
        score(args.blind_sha256)
    else:
        verify(args.blind_sha256)
