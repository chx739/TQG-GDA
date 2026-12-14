"""No historical target predictor is available to these jobs."""

from common import (
    P,
    torch,
    np,
    require,
    ARMS,
    PURE,
    unit,
    stats,
    tensor_sha,
    clock,
    blob,
    encode,
    publish,
    load,
)
from geometry import extract, modules, scales, fallback
from comparator import Head, Inputs, fit, infer, contributions, PROBES
from moments import build, sign


def state_key(i, s, arm, t=None):
    return f"{i}-M{s}-{arm}" if arm in PURE else f"{unit(i,s,t)}-{arm}"


def checked_state(path, key, expected=None):
    rec = load(path)
    r = rec["report"]
    require(
        rec["key"] == key
        and tensor_sha(rec["state"]) == r["final"]
        and (expected is None or r["final"] == expected),
        key,
    )
    net = Head(0)
    net.load_state_dict(rec["state"], strict=True)
    require(tensor_sha(net.state_dict()) == r["final"])
    return net, r


def run(i, s, t, src, tgt, y, device, synthetic, out, source_dir):
    start = clock(device)
    nets = modules(i, s, src["ids"], device, synthetic)
    g = extract(nets, src, device)
    scale = scales(g, nets[-1])
    epochs = 2 if synthetic else 100
    files = {}
    weights = {}

    def train(data, arm):
        net, rec = fit(data, y, arm, i, s, epochs)
        name = state_key(i, s, arm, t)
        rec["key"] = name
        weights[name] = rec["report"]["final"]
        files[name + ".pt"] = publish(out / (name + ".pt"), blob(rec))
        files[name + ".trace"] = publish(out / (name + ".trace"), encode(rec["report"]))
        return net

    if t is None:
        bank = build(g, g, scale, "SS", "Full", device)
        data = Inputs(g, bank)
        for arm in PURE:
            train(data, arm)
        return (
            files,
            weights,
            dict(
                geometry=g.identity(),
                scales=scale,
                cache=bank.report["cache"],
                seconds=clock(device) - start,
            ),
        )
    h = extract(nets, tgt, device)
    require(not fallback(g, h, None), "unexpected fallback")
    name = unit(i, s, t)
    margins = {}
    diagnostics = {}
    private = {}
    for kernel in ("Full", "TypeRef"):
        domains = dict(S=g, T=h)
        banks = {
            r: build(domains[r[0]], domains[r[1]], scale, r, kernel, device)
            for r in ("SS", "ST", "TS", "TT")
        }
        for r, bank in banks.items():
            bank.mutual(banks[r[::-1]])
            private[kernel + r] = dict(
                neighbors=np.asarray(domains[r[1]].ids)[bank.neighbors].tolist(),
                distance=[[float(x) if np.isfinite(x) else None for x in row] for row in bank.distance],
            )
        diagnostics[kernel] = {r: b.report for r, b in banks.items()}
        net = train(Inputs(g, banks["SS"], banks["ST"]), kernel)
        data = Inputs(h, banks["TS"], banks["TT"])
        if kernel == "Full":
            diagnostics["sign"] = sign(banks)
            rho = [float(x) if np.isfinite(x) else None for x in banks["TT"].rho]
            m, pieces = infer(net, data, "Full", parts=True)
            margins["R/Full"] = m
            private["components"], diagnostics["contributions"] = contributions(net, m, pieces, h, banks)
            for probe in PROBES:
                margins[f"Probe/{probe}/R"] = infer(net, data, "Full", probe)
            margins["Swap/Source32/10/R"] = infer(net, data, "Source32")
            for arm in PURE:
                key = state_key(i, s, arm)
                model, report = checked_state(source_dir / (key + ".pt"), key)
                weights[key] = report["final"]
                model.to(device)
                margins["R/" + arm] = infer(model, data, arm)
                if arm == "Source32":
                    margins["Swap/Source32/01/R"] = infer(model, data, "Full")
        else:
            margins["R/TypeRef"] = infer(net, data, "TypeRef")
        del banks, bank, data, net
    diagnostics.update(
        seconds=clock(device) - start,
        scales=scale,
        geometry=[g.identity(), h.identity()],
        fallback=0,
        target_logits={k: stats(v) for k, v in margins.items()},
    )
    row = dict(
        unit=name,
        ids=h.ids,
        source_ids=g.ids,
        sizes=h.sizes.tolist(),
        rho=rho,
        weights=weights,
        margin={k: v.tolist() for k, v in margins.items()},
    )
    for suffix, obj in ((".R", row), (".diag", diagnostics), (".local", private)):
        files[name + suffix] = publish(out / (name + suffix), encode(obj))
    return files, weights, {}
