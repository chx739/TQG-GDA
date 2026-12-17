"""Run the unchanged public checker and independent verifier in a private mirror."""

from fixture12 import *


def test_closure(tmp_path_factory):
    root, review = sealed(tmp_path_factory.getbasetemp())
    record = read(root / "reports" / ID / "archive.json")
    blind = record["blind_sha256"]
    manifest = read(root / "reports" / ID / "blind_manifest.json", blind)
    assert manifest["smoke"] and manifest["run"]["snapshot"] == snapshot()
    assert len([k for k in manifest["files"] if k.startswith("unit-")]) == 36
    assert len([k for k in manifest["files"] if k.startswith("wrong")]) == 72
    assert len([k for k in manifest["files"] if k.startswith("evaluate-")]) == 36
    assert "sealed" in command(root, "scripts/run.sh", "check", "--dataset", ID)
    assert f"INDEPENDENT VERIFY {blind} units=36 predictions=612 rescored=True" in reopen(root, review)
    bad = read(review)
    bad[ID]["blind_sha256"] = "0" * 64
    wrong = review.with_name("invalid.json")
    publish(wrong, encode(bad))
    assert "wrong blind" in reopen(root, wrong, False)
