"""Validate the public archive. No training, labels, checkpoints or predictions."""
from pathlib import Path
import hashlib
import json

import numpy as np
from openpyxl import load_workbook

from stage05.stats0 import DIRS, METRICS, _paired


ROOT = Path(__file__).resolve().parent
DATASETS = ("Mutagenicity", "NCI1", "PROTEINS")
PROVENANCE = json.loads((ROOT / "provenance.json").read_bytes())
DRAW = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0, equal_nan=False)


def read(ds, stage, arms):
    root = ROOT / "reports" / ds / stage
    meta = PROVENANCE[stage]
    hashes = meta["datasets"][ds]
    for name, expected in hashes.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    blind = json.loads((root / "blind_manifest.json").read_bytes())
    receipt = json.loads((root / "receipt.json").read_bytes())
    scores = json.loads((root / "scores.json").read_bytes())
    n = len(arms) * 36
    assert receipt == dict(blind=hashes["blind_manifest.json"], score=hashes["scores.json"],
                           units=36, predictions=n, rescored=True)
    assert blind["dataset"] == ds and blind["snapshot"] == meta["original_snapshot"]
    assert blind["units"] == 36 and blind["outputs"] == n
    assert len(scores["units"]) == 36 and len(scores["directions"]) == 12
    for table in (scores["units"], scores["directions"], {"macro": scores["macro"]}):
        assert all(set(row) == {f"R{i}" for i in arms} for row in table.values())
    for i, ids in enumerate(blind["ids"]):
        np.testing.assert_array_equal(ids, np.load(ROOT.parents[2] / "data" / f"idx_{ds}_{i}.npy"))
    lines = (root / "run.log").read_text().splitlines()
    markers = [
        f"SOURCE READY {ds}", f"BLIND FREEZE {ds} {receipt['blind']}",
        f"{ds} score 0 {receipt['score']} ", f"{ds} verify 0 {hashes['receipt.json']} ",
        f"INDEPENDENT VERIFY {ds} {receipt['blind']} units=36 predictions={n} rescored=True",
    ]
    pos = []
    for marker in markers:
        index, = [i for i, line in enumerate(lines) if line.startswith(marker)]
        pos.append(index)
    assert pos == sorted(pos)
    return blind, scores


def merge(ds):
    a, first = read(ds, "stage0", range(13))
    b, second = read(ds, "stage05", range(13, 20))
    assert a["ids"] == b["ids"] and a["asset_seal"] == b["asset_seal"]
    assert a["ready"]["assets"] == b["ready"]["assets"]
    units = {k: v | second["units"][k] for k, v in first["units"].items()}
    names = [f"{ds[0]}{s}->{ds[0]}{t}" for s, t in DIRS]
    matrix = np.array([[[[units[f"{seed}-{d.replace('->', '-')}"][f"R{i}"][m]
                          for m in METRICS] for i in range(20)] for seed in range(3)]
                        for d in names])
    assert matrix.shape == (12, 3, 20, 3) and np.isfinite(matrix).all()
    directions = matrix.mean(axis=1)
    macro = directions.mean(axis=0)
    for ledger in (first, second):
        for arm, scores in ledger["macro"].items():
            j = int(arm[1:])
            close(macro[j], [scores[m] for m in METRICS])
            close(directions[:, j], [[ledger["directions"][d][arm][m] for m in METRICS]
                                     for d in names])
    return matrix, names, first["paired"] | second["paired"]


def contrast(matrix, label):
    if label == "(R11-R10)-(R3-R1)":
        return contrast(matrix, "R11-R10") - contrast(matrix, "R3-R1")
    i, j = (int(k[1:]) for k in label.split("-"))
    return matrix[:, :, i] - matrix[:, :, j]


def verify():
    data = {ds: merge(ds) for ds in DATASETS}
    book = load_workbook(ROOT / "reports" / "R0-R19.xlsx", read_only=True)
    assert len(book.sheetnames) == 7
    rows = list(book["三集宏指标"].values)[1:]
    assert len(rows) == 20
    for i, (arm, _, *values) in enumerate(rows):
        assert arm == f"R{i}"
        close(values, np.concatenate([data[d][0][:, :, i].mean((0, 1)) for d in DATASETS]))
    remaining = set()
    for ds, (matrix, names, _) in data.items():
        for d in names:
            for seed in range(3):
                for i in range(20):
                    remaining.add((ds, f"{seed}-{d.replace('->', '-')}", f"R{i}"))
    for ds, key, arm, *scores in list(book["单元得分"].values)[1:]:
        remaining.remove((ds, key, arm))
        seed, s, t = key.split("-")
        matrix, names, _ = data[ds]
        close(scores, matrix[names.index(s + "->" + t), int(seed), int(arm[1:])])
    assert not remaining
    for k, m in enumerate(METRICS):
        sheet = book["方向 " + m.upper()]
        labels = list(sheet.values)[0][22:]
        remaining = {(ds, d) for ds, (_, names, _) in data.items() for d in names}
        for ds, d, *scores in list(sheet.values)[1:]:
            remaining.remove((ds, d))
            matrix, names, _ = data[ds]
            j = names.index(d)
            close(scores[:20], matrix[j, :, :, k].mean(0))
            close(scores[20:], [contrast(matrix, label.replace("−", "-"))[j, :, k].mean()
                                for label in labels])
        assert not remaining
    cross = {f"R{i}-R{j}" for i in range(13, 20) for j in [0, 1, 2, 3, 5, 6, 10, 11, 12]}
    remaining = {(ds, pair, m) for ds, (_, _, pairs) in data.items()
                 for pair in (set(pairs) | cross) - {"R1-R1"} for m in METRICS}
    total = len(remaining)
    for ds, pair, metric, mean, lo, hi, dirs, units, *extras in list(book["配对区间"].values)[1:]:
        m = metric.lower()
        remaining.remove((ds, pair, m))
        matrix, names, pairs = data[ds]
        row = _paired(contrast(matrix, pair)[:, :, METRICS.index(m)], m, names, DRAW)
        if pair in pairs:
            for key in row:
                if key == "directions":
                    close([row[key][d] for d in names], [pairs[pair][m][key][d] for d in names])
                else:
                    close(row[key], pairs[pair][m][key])
        close([mean, lo, hi, *extras], [row["mean"], *row["ci"], *row["seeds"],
                                       *row["leave_one_source"]])
        for text, key in [(dirs, "direction_wtl"), (units, "unit_wtl")]:
            assert text == "/".join(map(str, row[key]))
    assert not remaining
    book.close()
    print(f"OK: 6 receipts, 2160 unit scores, 3 × 12 directions, {total} paired rows")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
