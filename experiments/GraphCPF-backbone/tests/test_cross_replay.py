"""CPU-only acceptance. No historical source heads, shards or scores."""

from checks import *

POOL = ROOT.parent / "GraphCPF-pool-readout/src"
V6 = ROOT.parent / "GraphCPF-v6/src"
PINS = {
    POOL / "graphcpf_entry.py": "e6cbf030c10767c504a49f92a5f5a65268df9e46a80feaf841e7850ef26d3844",
    POOL / "graphcpf_data.py": "474a6f7bceb13e7313498fa7a49541494dd8b3e02421aab4051cd3500775e26f",
    POOL / "graphcpf_context.py": "67c7c1f0dd9ee1a9c780cc2c25e33cb2e1a3c3a01cfd54df600f29daeb4df49b",
    POOL / "pool_heads.py": "6fa8b64aa4b83c3a58a11c82bcf2f8832d35a9baeab2c4ca3abe12ab16b719eb",
    V6 / "graph.py": "b2aa0cb976990fb99cc5418b5cefef50c4fe07057e6832633010d93b31cde762",
}
for path, h in PINS.items():
    get(path, h)
sys.path.append(str(V6))
import graphcpf_data as data
import graphcpf_context as ctx
import pool_heads
import graph

for path in PINS:
    require(Path(sys.modules[path.stem].__file__) == path)

ARCHIVES = {"stage0": "/tmp/gcpf-stage0.yKk64ZBF", "stage05": "/tmp/gcpf-stage05.psu1zRM1"}
REF = ROOT.parent / "GraphCPF-v9/frozen-readout"


def prepare_reference(out, ids):
    guard([*INPUT], [RAW, *PRIVATE, *OLD], [out])

    # Independent TU parse, with original Stage 0 constructors. Keep TU order
    # separately to isolate the effect of the permutation on native margins.
    def values(key, dtype=int):
        p = RAWROOT / f"{ID}_{key}.txt"
        return np.loadtxt(io.BytesIO(get(p, INPUT[p])), delimiter=",", dtype=dtype)

    sizes = np.bincount(values("graph_indicator") - 1)
    bounds = np.r_[0, sizes.cumsum()]
    x = (values("node_labels") - int(ID == "NCI1"))[:, None]
    if P_DATA:
        x = np.column_stack((x, values("node_attributes", float)))
    e = values("A") - 1
    a = values("edge_labels") if M else None
    groups = [[] for _ in sizes]
    for j, k in enumerate(np.searchsorted(bounds[1:], e[:, 0], side="right")):
        groups[k].append(j)
    result = []
    for t in D:
        rows = []
        for k in ids[t]:
            lo, hi = bounds[k : k + 2]
            ix = groups[k]
            rows.append(
                (
                    torch.tensor(x[lo:hi]),
                    torch.tensor((e[ix] - lo).T.copy()),
                    torch.tensor(a[ix, None]) if M else None,
                )
            )
        result.append(publish(out / f"tu{t}", blob(rows)))
    return result


def sanitize(out, s, ids):
    guard([index(s), *(weight("D2W64", i, s) for i in I)], [RAW, *PRIVATE, *INPUT, *OLD], [out])
    require(roster(s) == ids)
    return publish(out / "states", blob([extract("D2W64", i, s, ids) for i in I]))


class Protein(original.SourceGINE):
    def encode_inputs(self, g):
        z = (g.x[:, 1:2] - self.moments[0]) / self.moments[1]
        return self.nodes(g.x[:, :1].long(), None) + self.projection(z.float())


@torch.no_grad()
def cross(out, s, t, ids, weights, graphs, tu, scales=None):
    state = out / str(s) / "states"
    path = graph_files(out, t)
    raw = out / f"tu{t}"
    pred = [Path(base) / ID / f"blind{s}/predictions.json" for base in ARCHIVES.values()]
    seals = [REF / "reports" / ID / stage / "blind_manifest.json" for stage in ARCHIVES]
    linear = [REF / stage / "linear.py" for stage in ARCHIVES]
    guard([state, path, raw, *([] if s == t else pred), *seals, *linear], [RAW, *PRIVATE, *INPUT, *OLD])
    refs = []
    for p, seal, code, count in zip(pred, seals, linear, (13, 7)):
        manifest = read(seal, PUBLIC[seal])
        require(manifest["ids"] == ids and manifest["dataset"] == ID)
        if s != t:
            ready = manifest["ready"]
            doc = read(p, ready["blind"][s])
            require((doc["ds"], doc["s"], doc["source"]) == (ID, s, ready["source"][s]))
            require(len(doc["pred"]) == 9)
            for i in I:
                z = np.asarray(doc["pred"][f"{i}-{t}"])
                require(z.shape == (count, len(ids[t])) and np.isfinite(z).all())
            if count == 13:
                sealed = doc["pred"]
        mod = {}
        exec(compile(get(code, PUBLIC[code]), str(code), "exec"), mod)
        refs.append(mod["features"])
    rows = domain(path, graphs[str(t)], ids[t])
    old = load(raw, tu[t])
    construct = data.Graph if M else graph.Graph.from_records
    original_rows = [construct(x, e, data.EdgeAttributes(a)) for x, e, a in old]
    for (x, e, a), g in zip(rows, original_rows, strict=True):
        assert torch.equal(x, g.x) and torch.equal(e, g.edge_index)
        assert (a is None and g.edge_attr.discrete is None) or torch.equal(a, g.edge_attr.discrete)
    changed = []
    source_scales = []
    for i, w in enumerate(load(state, weights[s])):
        net = Model("D2W64", i)
        net.load_state_dict(w)
        b, m, _ = forward(net.freeze(), rows)
        ref = (Protein if P_DATA else original.SourceGINE)(
            [len(C["node_categories"])], [3] if M else [], 64
        )
        if P_DATA:
            ref.register_buffer("moments", torch.empty_like(w["moments"]))
            ref.projection = nn.Linear(1, 64, bias=False)
        ref.load_state_dict(w)
        ref.freeze()
        native = pool_heads.native_margins(ref, original_rows, "cpu")
        assert np.array_equal(m, native)
        if s != t:
            assert np.array_equal(m, sealed[f"{i}-{t}"][0])
            before = forward(net, old)[1]
            changed.append(int(np.count_nonzero(native != before)))
        h = [g.full.numpy().astype(float) for g in ctx.freeze_graphs(ref, original_rows, 64, "cpu")]
        r = dict(
            mean=np.stack([v.mean(0) for v in h]),
            maximum=np.stack([v.max(0) for v in h]),
            std=np.stack([v.std(0) for v in h]),
            n=list(map(len, h)),
            c0=np.zeros_like(b["m"]),
        )
        source = None if scales is None else scales[i]
        xs, actual = features(b, source)
        source_scales.append(actual)
        for fn, keys in zip(refs, ({0: "R1", 1: "R2", 2: "R3", 4: "R5"}, {3: "R16"})):
            expected, checked = fn(r, None if source is None else dict(source, s=1.0, c=1.0, l=1.0))
            assert all(checked[k] == actual[k] for k in actual)
            for k, name in keys.items():
                assert np.array_equal(xs[name], expected[k])
                assert xs[name].strides == expected[k].strides
    return source_scales if s == t else changed


def test_cross_replay(tmp_path):
    setup()
    print("snapshot", sha(encode(snapshot())))
    ids = [roster(s) for s in D]
    hashes = one("graphs", lambda: prepare_graphs(tmp_path, ids))
    tu = one("tu", lambda: prepare_reference(tmp_path, ids))
    for s in D:
        (tmp_path / str(s)).mkdir()
    weights = launch(
        [(f"state{s}", None, lambda s=s: sanitize(tmp_path / str(s), s, ids[s])) for s in D]
    )
    scales = launch(
        [(f"source{s}", None, lambda s=s: cross(tmp_path, s, s, ids, weights, hashes, tu)) for s in D]
    )
    for s in D:
        diff = launch(
            [
                (
                    f"cross{s}{t}",
                    None,
                    lambda t=t: cross(tmp_path, s, t, ids, weights, hashes, tu, scales[s]),
                )
                for t in D
                if s != t
            ]
        )
        print(ID, "source", s, "TU order R0 mismatches by target and seed", diff)
    print(ID, "sealed R0 36/36 exact, original native and five static designs 48/48 exact")
