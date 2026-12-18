"""Adversarial synthetic timings and private measurement receipts. No device probes."""

import shutil
import pytest
import budget13 as b


def test_crossed_rounds_and_sources():
    def run(a, c):
        return {
            **b.queue("inner", [[[a, a]] * 3] + [[[1, 1]] * 3] * 3, 3),
            **b.queue("final", [[[1, 1]] * 3] * 3 + [[[c, c]] * 3], 3),
        }

    first, second = run(10, 1), run(1, 10)
    assert max(b.total(row)[1] for row in (first, second)) == 11
    assert b.total(b.combine([first, second])) == [11, 20]
    with pytest.raises(ValueError):
        b.combine([first, {}])


def test_three_training_scales_and_fixed_costs():
    def parts(vector):
        return {k: [x, x] for k, x in zip((*b.TRAIN, "score", "verify"), vector, strict=True)}

    merged = b.combine([parts([10, 1, 1, 20, 2]), parts([1, 10, 2, 1, 20])])
    assert b.total(merged)[1] == 62
    for width in (1, 2, 3, 4, 6, 8):
        for count in (3, 8, 9):
            wave = b.queue("stage", [[[1, 1]] * count] * 4, width)
            assert b.total(wave) == pytest.approx([count / width, b.ceil(count / width)])


def test_blind_target_order_and_separate_commands():
    stages = {}
    for phase in b.PHASES["blind"]:
        rows = [dict(key=f"{phase}U{s}{t}{i}", source=s, wall=t + 1) for s, t, i in b.UNITS]
        stages[phase + "U"] = {"2": dict(rows=rows, seconds=20, safe=True)}
    values = b.projection(dict(stages=stages), {}, "U", "blind", 2)
    for phase in b.PHASES["blind"]:
        assert [values[f"{phase}/{k}"][1] for k in range(5)] == [2, 3, 3, 4, 4]
        assert values[phase + "/dispatch"][1] > 0
    rows = stages["wrongU"]["2"]["rows"]
    rows[:9] = rows[3:9] + rows[:3]
    with pytest.raises(ValueError, match="queue order"):
        b.projection(dict(stages=stages), {}, "U", "blind", 2)


def test_policy_barrier():
    stages = {}
    for phase in b.PHASES["policy"]:
        rows = []
        for s in b.D:
            for i in range(3):
                row = dict(key=f"{phase}S{s}{i}", source=s, wall=1)
                if phase == "validate":
                    row["wall"] = 50 if s == 1 else 1
                else:
                    row.update(
                        candidates=dict.fromkeys(range(22 if phase == "controlinner" else 33)),
                        windows=[dict(steps=v, seconds=v / 50) for v in (50, 50, 50, 100)],
                    )
                    row["wall"] = 10 if s == 0 else 1
                rows.append(row)
        stages[phase + "S"] = dict.fromkeys(("1", "3"), dict(rows=rows, seconds=51, safe=True))
    values = b.projection(dict(stages=stages), {}, "S", "policy", 3)
    assert values["controlinner/0"][1] == pytest.approx(10 + 22 * 1.96)
    assert values["controlfinal/0"][1] == pytest.approx(10 + 33 * 1.96)
    assert values["validate/0"][1] == 50


def test_teacher_counts_and_calibration():
    def sample(scale, epochs):
        return dict(
            scale=scale,
            n=65,
            tail=1,
            updates=2 * epochs,
            epochs=epochs,
            stats=dict(init=1, gnn=epochs * (scale + 1), readout=1, head=1),
        )

    pilot = [sample(k, 25) for k in range(3) for _ in range(3)]
    wave = dict(rows=[dict(rows=pilot + [sample(2, 200)])] * 4)
    assert [b.train_cost(wave, wave, 0, 1, k, True) for k in range(3)] == [203, 403, 603]
    pilot[0]["updates"] = 49
    with pytest.raises(ValueError):
        b.train_cost(wave, wave, 0, 1, 0, True)


def test_originals(tmp_path, monkeypatch):
    expected = dict(hardware="mock", locks={"D": "v1"})
    monkeypatch.setattr(b, "identity", lambda: expected)
    monkeypatch.setattr(b, "originals", lambda: ["trial/timings.json"])

    def make(name, raw):
        root = tmp_path / name
        (root / "trial").mkdir(parents=True)
        b.start(root)
        b.publish(root / "trial/timings.json", raw)
        b.seal(root)
        return root

    first = make("a", b"1")
    second = make("b", b"2")
    assert len(b.verified([first, second], expected)) == 2
    copied = shutil.copytree(first, tmp_path / "copied")
    for other in (first, copied, make("repacked", b"1")):
        with pytest.raises(ValueError):
            b.verified([first, other], expected)
    for key in expected:
        with pytest.raises(ValueError):
            b.verified([first, second], dict(expected, **{key: "changed"}))
    (second / "trial/timings.json").write_bytes(b"3")
    with pytest.raises(ValueError, match="changed measurement"):
        b.verified([first, second], expected)


@pytest.mark.parametrize(
    "rounds,seconds,passed", [(1, 1, True), (1, 11000, True), (1, 11500, False), (2, 1, False)]
)
def test_wall(rounds, seconds, passed):
    data = {d: dict(upper=seconds, regular=1) for d in b.IDS}
    result = b.summarize(data, {}, list(range(rounds)))
    assert result["conservative"] == pytest.approx(seconds * 3 * 1.15)
    assert result["pass_window"] is passed


def test_six_width_publication(tmp_path, monkeypatch):
    """One tiny synthetic validation teacher exercises the isolated launch and archival path."""
    import bench13
    from flow13 import Broker, jobs

    monkeypatch.setenv("GRAPHCPF_NCI1_RAW", str(tmp_path))
    monkeypatch.setattr(bench13, "capacity", lambda rows, n: True)
    trial = bench13.Trial.__new__(bench13.Trial)
    Broker.__init__(trial, "NCI1", tmp_path / "work", smoke=True)
    trial.base, trial.specs, trial.stages = tmp_path, [], {}
    trial.start()
    try:
        trial.short = trial.launcher
        trial.job("graphsU", jobs.graphs, ("U",))
        trial.stage("graphsU", 1)
        Broker.job(trial, "prepare0", jobs.prepare, (0,))
        Broker.stage(trial, "prepare-source", 1)
        trial.job("splitinnerU0", jobs.split, ("U", 0, "inner"), ["graphsU/0", "prepare0/labels"])
        trial.stage("splitinnerU", 1)
        trial.job(
            "traininnerU080",
            jobs.train,
            ("U", 0, "inner", 8, 0),
            ["splitinnerU0/graphs8", "splitinnerU0/8"],
        )
        name = "validation teachersU"
        trial.stage(name, 8)
        for n in b.BUDGET["training_jobs"]:
            record = trial.stages[name][n]
            assert record["rows"][0]["isolated"]
            path = trial.work if n == 8 else tmp_path / f"{name}-{n}"
            assert b.digest(path / "traininnerU080/0") == record["outputs"]["traininnerU080/0"]
    finally:
        trial.close()


def test_teacher_stage_projection():
    def sample(k, epochs):
        return dict(
            scale=k,
            n=64,
            tail=0,
            updates=epochs,
            epochs=epochs,
            stats=dict(init=1, gnn=epochs, readout=1, head=1),
        )

    pilot = [sample(k, 50) for k in range(3) for _ in range(3)]
    lane = dict(rows=pilot + [sample(2, 200)], startup=1)
    train = {n: dict(rows=[lane] * (4 * n), safe=True) for n in (1, 6)}
    stages = {}
    for phase in b.TRAIN:
        rows = []
        for s in b.D:
            for j in range(3 if phase == b.TRAIN[1] else 8):
                key = f"traininnerS{s}8{j}" if phase == b.TRAIN[1] else f"{phase}S{s}{j}"
                kernels = {
                    f"{i}-{m}": dict(gnn=1)
                    for i in range(1 if phase == b.TRAIN[1] else 3)
                    for m in range(4)
                }
                rows.append(dict(key=key, source=s, wall=1 + len(kernels), **kernels))
        stages[phase + "S"] = {"6": dict(rows=rows, safe=True, seconds=30)}
    values = b.projection(dict(stages=stages), train, "S", "training", 6)
    for phase in b.TRAIN:
        service = 203 * (4 if phase == b.TRAIN[1] else 12) + 1
        assert values[phase + "/0"][1] == service
        assert (phase + "/1" in values) == (phase != b.TRAIN[1])
    train[6]["safe"] = False
    assert b.projection(dict(stages=stages), train, "S", "training", 6) is None
