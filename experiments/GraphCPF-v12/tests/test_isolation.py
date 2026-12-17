"""Real denial probes and negative replay cases use synthetic private artifacts."""

import pytest
from fixture12 import *
from jobs12 import *


def test_role_access(tmp_path):
    src, other, out = [tmp_path / k for k in ("source", "held", "out")]
    src.write_text("ok")
    other.write_text("deny")
    out.mkdir()

    def probe():
        access = guard([src], [*DENY, other], [out])
        check_denied([src, other], os.O_WRONLY)
        publish(out / "ok", get(src))
        return access

    assert one("landlock", probe)["denied"] >= 3
    assert get(out / "ok") == b"ok"
    with pytest.raises(FileExistsError):
        publish(out / "ok", b"replace")


def test_minimal_roles():
    for stage, jobs in stages([3] * 4):
        for name, s, keys, (i, src, t) in jobs:
            u = f"{s}-{i}-{t}"
            if stage == "train":
                assert keys == [f"graph-{t}", f"cache-{u}/train"]
            if stage == "predict":
                assert keys == [f"train-{u}", f"cache-{u}/held_source"]
            if stage.startswith("wrong"):
                d = sorted(set(D) - {s, t})[int(stage[-1]) - 1]
                assert keys == [f"graph-{t}", f"cache-{u}/base", f"adjust-{s}-{i}-{d}/donor"]


def test_wrong_domain_order():
    row = dict(seed=0, s=1, t=0, ids=[0, 1], edges=[0, 0])
    with pytest.raises(ValueError, match="identity"):
        api.validate(row, 0, 2, 0, [0, 1], [0, 0])
    with pytest.raises(ValueError, match="roster"):
        api.validate(row, 0, 1, 0, [1, 0], [0, 0])


def test_held_disturbance_and_wrong_mean(tmp_path_factory):
    import transfer12 as tr
    from bench12 import fingerprint

    root, _ = sealed(tmp_path_factory.getbasetemp())
    work = root / "results" / ID / "external"
    files = read(root / "reports" / ID / "blind_manifest.json")["files"]

    def obj(k):
        return unpack(work, k, files[k])

    g = obj("graph-1")
    d = obj("cache-0-0-1/train")
    src = obj("cache-0-0-1/held_source")
    z = obj("cache-0-0-1/main")["data"]
    a, p = z["A"], z["P0"]

    def split():
        return api.split_training(a, p, z, dict(vS=z["vS"], cont=z["cont"]))

    assert fingerprint(d) == fingerprint(split())

    def fit():
        state = tr.holdout_train(C, g, 0, 0, d, "cpu", steps=2)
        return fingerprint((state, tr.holdout_predict(state, *src)))

    first = fit()
    h = z["families"] > 10
    a[:, h] = 1 - a[:, h]
    p[:, h] = 1 - p[:, h]
    d = split()
    assert fit() == first
    donor = obj("adjust-0-0-2/donor")
    p, v = obj("cache-0-0-1/base")
    full = tr.wrong(C, g, p, v, donor, "cpu")
    sub = tr.wrong(C, g[:7], p[:7], v[:7], donor, "cpu")
    np.testing.assert_allclose(full[:7], sub, rtol=0, atol=1e-6)


def test_flip(tmp_path, tmp_path_factory):
    a, _ = sealed(tmp_path_factory.getbasetemp())
    b, _ = fixture(tmp_path, 0)
    left, right = [read(r / "reports" / ID / "blind_manifest.json")["files"] for r in (a, b)]
    assert left["bank-0"] != right["bank-0"]
    for k, h in left.items():
        if k.startswith("graph-") or k.split("-")[1] != "0":
            assert h == right[k], k


@pytest.mark.parametrize("kind", ["receipt", "payload", "report", "shard"])
def test_reject_before_class(tmp_path, tmp_path_factory, kind):
    root, review = sealed(tmp_path_factory.getbasetemp())
    # Modify a fresh mirror, never the sealed original. Even an identical
    # copied shard cannot impersonate the original device/inode commitment.
    copy = tmp_path / "mirror"
    shutil.copytree(root.parents[1], copy)
    replica = copy / "experiments" / ROOT.name
    config = read(review)
    receipt = Path(config[ID]["digest_dir"])
    if kind == "receipt":
        receipt = tmp_path / "external"
        shutil.copytree(Path(config[ID]["digest_dir"]), receipt)
        config[ID]["digest_dir"] = str(receipt)
    work = replica / "results" / ID / "external"
    path = dict(
        receipt=receipt / "prepare" / "receipt",
        report=replica / "reports" / ID / "REPORT.md",
        payload=work / "unit-0-0-1" / "data",
        shard=work / "labels-1" / "data",
    )[kind]
    if kind == "receipt":
        path.write_bytes(encode(dict(read(path), stage="invalid")))
    else:
        path.write_bytes(get(path) + b"!")
    new = tmp_path / "review.json"
    publish(new, encode(config))
    output = reopen(replica, new, False)
    reason = dict(
        receipt="receipt chain", report="REPORT.md", payload="digest ", shard="shard identity"
    )[kind]
    assert reason in output
