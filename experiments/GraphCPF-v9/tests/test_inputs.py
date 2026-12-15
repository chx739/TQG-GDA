import pytest
import assets9 as a
from assets9 import *
from flow import records


def test_real_replay():
    result = one("raw", check_graphs)
    ids = result["ids"]
    assert result["private"] == [68, 56][C["dataset_code"]]
    assert result["graphs"] == sum(C["domain_counts"]) and result["units"] == 36
    assert all(one("frozen", lambda: check_source(s, ids[s])) == 3 for s in D)


def test_index_identity_order_wrong_domain_duplicates_missing(tmp_path, monkeypatch):
    path = tmp_path / "index.npy"
    monkeypatch.setattr(a, "index", lambda s: path)
    ids = np.arange(C["domain_counts"][0])
    np.save(path, ids)
    monkeypatch.setitem(PUBLIC, path, digest(path))
    assert roster(0) == ids.tolist()
    for v in (ids[::-1], ids + len(ids), ids * 0):
        np.save(path, v)
        with pytest.raises(ValueError):
            roster(0)
    with pytest.raises(ValueError):
        coverage([[0], [0]], 2)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        roster(0)
    path.symlink_to(PLAN)
    with pytest.raises(ValueError):
        roster(0)


def test_old_wrong_identity_and_raw_fixed_width(tmp_path):
    ids = [[j] for j in D]
    row = dict(unit=unit(0, 0, 1), source_ids=[0], ids=[1], prob={k: [0.5] for k in ("C", "Damp", "Full")})
    assert validate_old(row, (0, 0, 1), ids)["V8_Full"] == [0.5]
    for delta in (dict(ids=[2]), dict(source_ids=[2]), dict(unit=unit(1, 0, 1))):
        with pytest.raises(ValueError):
            validate_old(dict(row, **delta), (0, 0, 1), ids)
    p = tmp_path / "synthetic"
    p.write_bytes(b"0\n1\nxx")
    assert records(p, [1, 0], 3) == bytes([1, 0])
    for ids in ([0, 0], [2], [-1], [3]):
        with pytest.raises(ValueError):
            records(p, ids, 3)
