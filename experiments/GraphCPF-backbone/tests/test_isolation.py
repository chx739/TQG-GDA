from flow import *
import pytest


def test_landlock_reads_and_writes(tmp_path):
    a, b = tmp_path / "own", tmp_path / "other"
    for path in (a, b):
        publish(path, b"private")

    def child():
        result = guard([a], [b, RAW, OLD[0], weight("D2W64", 0, 1)])
        require(get(a) == b"private")
        check_denied([a, b], os.O_WRONLY)
        return result

    assert one("landlock", child)["denied"] == 4
    with pytest.raises(FileExistsError):
        publish(a, b"other")
    assert a.read_bytes() == b"private"


def test_wrong_review_and_card():
    with pytest.raises(ValueError):
        Flow(Path("/tmp/none"), "0" * 64, True, False)
    rows = [r + ["10", "24576", "0"] for r in P["devices"]]
    with pytest.raises(ValueError):
        gpu_gate(rows, rows[cards()[0]][2])
    with pytest.raises(ValueError):
        gpu_gate(rows[::-1], "")
    rows[cards()[0]][4] = "512"
    with pytest.raises(ValueError):
        gpu_gate(rows, "")


def test_source_guard(tmp_path):
    f = Flow(tmp_path / "d", sha(encode(snapshot())), True, False)
    f.setup()
    for s in D:
        one("prepare", lambda: f.prepare(s))

    def probe():
        own = [f.shard(0), f.graph(0)]
        prohibited = [f.raw, RAW, *OLD, f.shard(1), f.graph(1), *PRIVATE]
        f.protect(own)
        check_denied(prohibited)
        return True

    assert one("source", probe)
    with pytest.raises(ValueError):
        f.compute((0, 1))
    f.ids[0].reverse()

    def reject():
        try:
            f.prepare(0)
        except ValueError:
            return True
        return False

    assert one("wrong-order", reject)
