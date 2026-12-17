"""The selected ID always runs the real unlabelled gate."""

import pytest
from assets12 import *


def test_unlabelled(tmp_path):
    checked = preflight(tmp_path / "preflight")
    assert checked["access"]["denied"] >= 2
    for d, row in enumerate(checked["domains"]):
        assert row["ids"] == sha(encode(ids(d, False)))
        assert row["size"] == C["domain_counts"][d]
        assert row["median"] == C["edge_medians"][d]


def test_pairs():
    pairs = np.array([[2, 0], [0, 1], [1, 0], [0, 2], [0, 1], [1, 0]])
    edge, a = inp._tu_edges(pairs, np.array([[1, 2, 0, 1, 0, 2]]).T)
    assert edge.tolist() == [[0, 0, 0, 1, 1, 2], [1, 1, 2, 0, 0, 0]]
    assert a[:, 0].tolist() == [0, 2, 1] * 2
    with pytest.raises(ValueError):
        inp._tu_edges(pairs[:-1], None)
    with pytest.raises(ValueError):
        inp._tu_edges(pairs, np.arange(6)[:, None])
    with pytest.raises(ValueError):
        inp._tu_edges(np.array([[0, 0]]), None)
    assert inp._tu_edges(np.empty((0, 2), int), None)[0].shape == (2, 0)


def test_tu_boundaries():
    cfg = dict(C, domain_counts=[2])
    data = {
        ID + "_" + k + ".txt": v
        for k, v in dict(
            A=b"",
            graph_indicator=b"1\n2\n",
            node_labels=(str(min(C["node_categories"])) + "\n").encode() * 2,
            edge_labels=b"",
            node_attributes=b"1.5\n-3.0\n",
        ).items()
    }
    g = list(inp._tu(cfg, data))
    assert g[1]["x"].tolist() == [[0]] and g[1]["edge_index"].shape == (2, 0)
    if ID == "PROTEINS":
        assert g[1]["continuous"].item() == -3.0
        with pytest.raises(ValueError):
            list(inp._tu(cfg, {**data, "PROTEINS_node_attributes.txt": b"1\nnan\n"}))
    data[ID + "_A.txt"] = b"1,2\n2,1\n"
    with pytest.raises(ValueError, match="cross-graph"):
        list(inp._tu(cfg, data))
    with pytest.raises(ValueError):
        inp._table(b"1.5\n", 1)


def test_same_bytes_and_coverage(tmp_path):
    cfg = dict(C, pins={}, domain_counts=[2] * 4)
    (tmp_path / "data").mkdir()
    paths = inp.index_files(cfg, tmp_path)

    def write(s, v):
        np.save(paths[s], np.asarray(v))
        cfg["pins"][str(paths[s].relative_to(tmp_path))] = digest(paths[s])

    for s in D:
        write(s, [2 * s + 1, 2 * s])
    assert inp.domain_ids(cfg, tmp_path, 1).tolist() == [3, 2]
    np.save(paths[1], [2, 3])
    with pytest.raises(ValueError, match="SHA256"):
        inp.domain_ids(cfg, tmp_path, 1)
    write(1, [1, 2])
    with pytest.raises(ValueError, match="coverage"):
        inp.domain_ids(cfg, tmp_path, 1)
    write(1, [2, 2])
    with pytest.raises(ValueError, match="coverage"):
        inp.domain_ids(cfg, tmp_path, 1)


def test_rules_independent():
    import source12 as src

    g, t = inp.fixture(C, 0), inp.fixture(C, 1)
    b = src.prepare(C, g, np.arange(32) % 2, 0)
    h = sha(blob(b))
    src.labels(b, t)
    t[0]["x"].fill(0)
    src.labels(b, t)
    assert sha(blob(b)) == h
