import pytest
import flow10 as flow
from flow10 import *


def test_isolated_roles(tmp_path):
    f = Flow(tmp_path / "receipts", sha(encode(snapshot())), True, False)
    f.prepare_all()
    assert all(stat.S_IMODE(f.shard(s).stat().st_mode) == 0o600 for s in D)

    def source():
        probes = f.protect([f.graph(0), f.shard(0)])
        check_denied([f.graph(1), f.shard(1), f.raw, f.receipt / "prepare", *FORBIDDEN])
        assert len(f.domain(0)) == 8 and f.check_shard(0, f.prepared[0]).dtype == np.int64
        with pytest.raises(ValueError, match="source receipt"):
            f.check_shard(0, f.prepared[1])
        return probes

    assert one("isolated", source)["denied"] >= 9

    def blind():
        f.protect([])
        check_denied([f.raw, *(f.shard(s) for s in D)])
        return True

    assert one("coordinator", blind)
    with pytest.raises(ValueError, match="source barrier"):
        f.compute(0, 0, 1)
    with pytest.raises(FileExistsError):
        publish(f.shard(0), b"")

    def wrong_order():
        def forbidden(*args):
            raise AssertionError("read classes before index")

        flow.records = forbidden
        f.ids[0] = list(reversed(f.ids[0]))
        with pytest.raises(ValueError, match="source order"):
            f.prepare(0)
        return True

    assert one("order", wrong_order)


def test_snapshot_and_gpu_identity(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="review"):
        Flow(tmp_path / "receipt", "0" * 64, True, False)
    monkeypatch.setenv("V10_GPUS", "0")
    rows = [r + ["10", "24576", "0"] for r in P["devices"]]
    assert gpu_gate(rows, rows[1][2]) == [rows[0][2]]
    with pytest.raises(ValueError):
        gpu_gate(rows, rows[0][2])
    rows[0][4] = "512"
    with pytest.raises(ValueError):
        gpu_gate(rows, "")
    rows[0][2] = "unknown"
    with pytest.raises(ValueError, match="identity"):
        gpu_gate(rows, "")
