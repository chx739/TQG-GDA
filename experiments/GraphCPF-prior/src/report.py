"""Validate the historical aggregate snapshot offline and render its tables."""

import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
reports = root / "reports"


def render():
    blob = (reports / "snapshot.txt").read_bytes()
    plan = json.loads((root / "configs/plan.json").read_text())
    if hashlib.sha256(blob).hexdigest() != plan["snapshot_sha256"]:
        raise ValueError("Snapshot digest mismatch")
    scores = {}
    dirs = {}
    for line in blob.decode().splitlines():
        tag, *v = line.split()
        if tag in ("A0", "A", "OOF", "V3_g0p01_B", "BT", "V3_g0p01_C_T"):
            arm = {"A": "A_mu", "V3_g0p01_B": "B", "V3_g0p01_C_T": "C_T"}.get(tag, tag)
            scores.setdefault(arm, {})[v[0]] = dict(
                zip(
                    "mae hits d_mae lo_mae hi_mae acc d_acc lo_acc hi_acc nll d_nll lo_nll hi_nll gap_H".split(),
                    map(float, v[1:]),
                    strict=True,
                )
            )
        if tag == "DIR":
            dirs.setdefault(v[0], {})[v[1]] = dict(
                zip(
                    "prior shift acc d_acc nll d_nll".split(),
                    map(float, v[2:]),
                    strict=True,
                )
            )
    assert len(dirs) == 20 and all(len(d) == 12 for d in dirs.values())
    for method, rows in dirs.items():
        assert (
            abs(
                sum(v["acc"] for v in rows.values()) / 12 - scores["C_T"][method]["acc"]
            )
            < 1.1e-5
        )
    lines = [
        "# 先验校准评分表",
        "",
        "探索性结果。每个底座单独比较，差值为相对同底座未校准版本的配对差。ACC、MAE 和距 H 以百分数或百分点计，NLL 以 nat 计。方法代码见[实验说明](../docs/EXPERIMENT_DESIGN.md)。",
    ]
    for arm, rows in scores.items():
        lines += [
            "",
            "## " + arm,
            "",
            "|方法|MAE|同号 /12|ACC|ΔACC [95% CI]|NLL|ΔNLL|距 H|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, v in rows.items():
            lines.append(
                (
                    "|"
                    + key
                    + "|{mae:.4f}|{hits:.0f}|{acc:.5f}|{d_acc:+.5f} [{lo_acc:+.5f}, {hi_acc:+.5f}]|{nll:.5f}|{d_nll:+.5f}|{gap_H:+.5f}|"
                ).format(**v)
            )
    return {
        "results_aggregate.json": json.dumps(
            dict(macro=scores, C_T_directions=dirs), indent=2, allow_nan=False
        )
        + "\n",
        "REPORT.md": "\n".join(lines) + "\n",
    }


if __name__ == "__main__":
    for name, content in render().items():
        if sys.argv[1:] == ["--render"]:
            (reports / name).write_text(content)
        elif (reports / name).read_text() != content:
            raise ValueError(name + " differs from snapshot")
        print(name, "OK")
