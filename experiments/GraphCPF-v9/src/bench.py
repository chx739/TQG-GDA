from assets9 import *


def batches(name, fn, items, cuda=True):
    width = len(cards()) if cuda else 2
    results = []
    for start in range(0, len(items), width):
        selected = inventory() if cuda else [None] * width
        jobs = [
            (name + str(k), card, lambda k=k: fn(k))
            for k, card in zip(items[start : start + width], selected)
        ]
        results.extend(launch(jobs))
    return results


def benchmark(s):
    temp = Path(tempfile.mkdtemp(dir=ROOT / "results"))
    t = 0 if s else 1
    guard([pack(s), pack(t, True), index(s), index(t), *weights(0, s)], [RAW], [temp], cuda=True)
    w = extract(0, s, roster(s))
    S = features(w, graphs(s, roster(s)), "cuda")
    T = features(w, graphs(t, roster(t), True), "cuda")
    y = torch.arange(len(S["m"]), device="cuda", dtype=torch.double) % 2
    result = {}
    for name, target in [("SourceOnly", None), ("Full", T)]:
        p = core.init(C["dataset_code"], 0, s, "cuda")
        opt = torch.optim.Adam(p, lr=0.001, foreach=False)
        for j in range(25):
            if j == 5:
                torch.cuda.synchronize()
                start = monotonic()
            opt.zero_grad(set_to_none=True)
            l, *_ = core.forward(S, target, p)
            loss = core.loss(l, y, p)
            loss.backward()
            require(torch.isfinite(torch.stack([loss] + [a.grad.norm() for a in p])).all())
            opt.step()
        torch.cuda.synchronize()
        result[name] = (monotonic() - start) / 20
    return dict(source=s, target=t, seconds=result, peak=torch.cuda.max_memory_allocated())
