"""Reproduce the long schedule on a slice, in serial and with competing siblings."""

from pathlib import Path
import os
import subprocess
import sys
from runtime13 import sha, environment, np
from flow13 import Broker, jobs, TRACKS


def long_teacher(j, r):
    import host13

    gs = j.load(f"splitinner{r}0/graphs8")
    y = jobs.labels(j.load(f"splitinner{r}0/8"), gs)
    init, batch = host13.teacher_seeds(j.cfg, 0, 0, 8, 0, 13004)
    state = host13.fit(j.cfg, r, gs, y, 0, init, batch, j.device, 200)
    rng = np.random.default_rng(batch)
    assert state["diag"]["order_sha256"] == sha(
        b"".join(rng.permutation(len(gs)).tobytes() for _ in range(200))
    )
    assert state["diag"]["updates"] == 200
    j.save("member", state)
    j.save("model", jobs.inference_models([state])[0])


def long_controller(j, r):
    import probe13, policy13

    gs = j.load(f"graphs{r}/0")
    y = jobs.labels(j.load("prepare0/labels"), gs)
    teachers = {e: j.load(f"sample{r}{e}/0") for e in range(8)}
    m = j.load(f"serial{r}0/model")
    args = (j.cfg, j.plan, r, 0, 0, gs, y, teachers, [m] * 4)
    run, info = probe13.window(*args, device=j.device)
    out = run(steps=100)
    assert info["numerics"]["probability_max"] < 1e-4
    assert np.isfinite(out["theta"]).all() and "grad_norm" in out["last"]
    state = policy13.fit(*args, device=j.device, steps=2)
    j.save("trained", (state, out))
    j.save("inference", policy13.inference_state(state))
    j.times["numerics"] = info["numerics"]


def replay(j, r):
    import policy13

    state = j.load(f"ctrl{r}0/inference")
    member = j.load(f"serial{r}0/model")
    gs = j.load(f"graphs{r}/1")
    result = policy13.blind(state, j.plan, 1, gs, [member] * 36, np.zeros(len(gs)), "H09")
    j.save("result", result)


def parallel(dataset, work, device, slots):
    from main13 import preload

    environment()
    preload()
    b = Broker(dataset, work, True, device == "cuda", slots)
    b.start()
    b.views()
    b.prepare()
    for r in TRACKS:
        for phase in ("inner", "final"):
            b.job(f"split{phase}{r}0", jobs.split, (r, 0, phase), [f"graphs{r}/0", "prepare0/labels"])
        b.stage("split", 1)
        for e in range(8):
            b.job(
                f"sample{r}{e}",
                jobs.train,
                (r, 0, "final", e, 0),
                [f"splitfinal{r}0/graphs{e}", f"splitfinal{r}0/{e}"],
            )
        b.stage("episode", 1)
        for fn, serial, prefix, n, key, gpu, deps in (
            (
                long_teacher,
                "serial",
                "teachers",
                slots[0],
                "member",
                True,
                [f"splitinner{r}0/graphs8", f"splitinner{r}0/8"],
            ),
            (
                long_controller,
                "ctrl",
                "controllers",
                slots[1],
                "trained",
                True,
                [
                    f"graphs{r}/0",
                    "prepare0/labels",
                    f"serial{r}0/model",
                    *(f"sample{r}{e}/0" for e in range(8)),
                ],
            ),
            (
                replay,
                "replay",
                "seeds",
                slots[2],
                "result",
                False,
                [f"graphs{r}/1", f"ctrl{r}0/inference", f"serial{r}0/model"],
            ),
        ):
            for tag, width in [(serial, 1), (prefix, n)]:
                for i in range(width):
                    b.job(f"{tag}{r}{i}", fn, (r,), deps, gpu=gpu)
                b.stage(tag + r, width)
            ref = b.files[f"{serial}{r}0/{key}"]
            for i in range(n):
                for artifact in {
                    "member": ("member", "model"),
                    "trained": ("trained", "inference"),
                    "result": ("result",),
                }[key]:
                    assert b.files[f"{prefix}{r}{i}/{artifact}"] == b.files[f"{serial}{r}0/{artifact}"]
            print(dataset, device, r, key, n, ref, b.records[f"{serial}{r}0"].get("numerics"))

    b.close()


if __name__ == "__main__":
    parallel(sys.argv[1], Path(sys.argv[2]), sys.argv[3], tuple(map(int, sys.argv[4].split(","))))
else:
    import pytest

    @pytest.mark.parametrize("dataset", ["NCI1", "PROTEINS", "Mutagenicity"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_parallel(tmp_path, dataset, device):
        subprocess.run(
            [
                sys.executable,
                "-B",
                __file__,
                dataset,
                tmp_path / "work",
                device,
                os.environ.get("V13_SLOTS", "8,3,3"),
            ],
            check=True,
        )
