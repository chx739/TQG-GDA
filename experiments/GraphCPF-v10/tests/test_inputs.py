import pytest
import assets10 as a
from assets10 import *
from nn10 import Domain, Encoder, Streams


def test_real_boundaries():
    result = one("real", check_graphs)
    print(result["domains"])
    assert [v["count"] for v in result["domains"]] == C["domain_counts"]
    assert len(result["fields"]) == 3 + int(ID == "PROTEINS")
    assert all("edge" not in k for k in result["fields"])
    assert result["probes"]["denied"] == len(FORBIDDEN)

    def forward():
        guard(INPUT, FORBIDDEN)
        graphs = raw_graphs()
        batch = [min(graphs, key=lambda r: len(r[1])), max(graphs, key=lambda r: len(r[1]))]
        data = Domain(C, batch, "cpu")
        y = Encoder(data, Streams(C, 0, 0))(next(data.batches()))
        return y.isfinite().all().item()

    assert one("min/max", forward)


def test_identity(tmp_path, monkeypatch):
    p = tmp_path / "idx.npy"
    monkeypatch.setattr(a, "index", lambda s: p)
    ids = np.arange(C["domain_counts"][0])
    np.save(p, ids)
    monkeypatch.setitem(PUBLIC, p, digest(p))
    assert roster(0) == ids.tolist()
    for v in (ids[::-1], ids + len(ids), ids * 0):
        np.save(p, v)
        with pytest.raises(ValueError, match="digest"):
            roster(0)
    for v in (ids.astype(float), ids[:, None], ids[:-1]):
        np.save(p, v)
        monkeypatch.setitem(PUBLIC, p, digest(p))
        with pytest.raises(ValueError, match="index"):
            roster(0)
    with pytest.raises(ValueError, match="coverage"):
        coverage([[0], [1], [1], [3]], 4)


def test_tu_fields_no_bond_effect(tmp_path, monkeypatch):
    assert one("bond", lambda: probe_bond(tmp_path, monkeypatch))


def probe_bond(tmp_path, monkeypatch):
    setup()
    monkeypatch.setattr(a, "RAWROOT", tmp_path)
    monkeypatch.setitem(C, "domain_counts", [1] * 4)

    def write(k, body):
        p = tmp_path / f"{ID}_{k}.txt"
        p.write_text(body)
        if k != "edge_labels":
            monkeypatch.setitem(INPUT, p, digest(p))

    write("graph_indicator", "1\n1\n1\n2\n3\n4\n")
    write("node_labels", "".join(f"{j+C['node_type_offset']}\n" for j in [0, 1, 2, 1, 2, 0]))
    write("node_attributes", "1\n2\n3\n4\n5\n6\n")
    write("A", "2,1\n1,2\n")

    def output(bonds):
        write("edge_labels", bonds)
        rows = raw_graphs()
        assert rows[0][2].tolist() == [[0, 1], [1, 0]] and rows[0][1][:, 0].tolist() == [0, 1, 2]
        data = Domain(C, rows, "cpu")
        model = Encoder(data, Streams(C, 0, 0))
        y = model(next(data.batches()))
        y.square().sum().backward()
        return blob(rows), y, [p.grad for p in model.parameters()]

    raw, y, g = output("1\n1\n")
    raw2, y2, g2 = output("bogus\n")
    assert (
        raw == raw2
        and torch.equal(y, y2)
        and all(torch.equal(x, z) for x, z in zip(g, g2, strict=True))
    )
    for bad in ("1,2\n1,3\n", "1,4\n4,1\n", "1,1\n2,2\n", "1,2\n2,1\n" * 2):
        write("A", bad)
        with pytest.raises(ValueError):
            raw_graphs()
    write("A", "1,2\n2,1\n")
    if ID == "PROTEINS":
        write("node_attributes", "1\n2\n3\n4\n5\nnan\n")
        with pytest.raises(ValueError, match="scalar"):
            raw_graphs()
    write("node_labels", "999\n" * 6)
    with pytest.raises(ValueError, match="category"):
        raw_graphs()

    return True


def test_synthetic_records(tmp_path):
    p = tmp_path / "fake"
    p.write_bytes(b"".join(f"{c}\n".encode() for c in C["graph_classes"]))
    assert records(p, [1, 0], 2) == bytes([1, 0])
    p.write_bytes(b"9\n9\n")
    with pytest.raises(ValueError, match="encoding"):
        records(p, [0], 2)
