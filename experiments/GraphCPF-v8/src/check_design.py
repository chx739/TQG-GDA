"""Validate preregistration metadata without importing model code or opening graph classes."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT.parent / "GraphCPF-v6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    require(h.hexdigest() == digest, f"SHA-256 mismatch: {path}")


def check_matrix(d):
    arms = d["fit_per_source"] + d["fit_per_unit"] + d["no_fit"]
    keys = set(arms)
    require(len(keys) == len(arms) == 15 and len(d["no_fit"]) == 11, "output roster")
    require(d["primary"] == "Full" and d["K"] == 0 and d["width"] == 64, "task")
    require(d["seeds"] == [0, 1, 2] and d["domain_counts"] == [1084] * 3 + [1085], "split")
    require(d["units"] == 36 and d["predictions"] == len(keys) * 36, "unit counts")
    require(12 * len(d["fit_per_source"]) + 36 * len(d["fit_per_unit"]) == 96, "fit count")
    accounts = d["accounts_left_minus_right"]
    pairs = [tuple(pair) for rows in accounts.values() for pair in rows]
    require(len(accounts) == 6 and len(set(pairs)) == len(pairs) == 28, "accounts")
    require(all(a in keys and b in keys and a != b for a, b in pairs), "unknown contrast")
    gates = d["gates_in_order"]
    require(gates == [["C", "Damp"], ["RawBound", "Shared-only"],
                      ["SourceContext", "NoContext"], ["NoContent"]], "gate order")
    require(all(("Full", b) in pairs for gate in gates for b in gate), "missing gate")
    require(d["interaction"] == {"Full+Prior-Last": 1, "Full": -1, "C-shift": -1, "C": 1},
            "prior interaction")
    require(len(set(d["external_models"])) == len(d["external_models"]) == 6
            and set(d["external_models"]) <= keys, "external arms")
    table = d["disrfm_table22"]
    require(len(table["directions"]) == 12, "public directions")
    for name, expected in table["macro_mean_pct"].items():
        mean = sum(row[name]["mean_pct"] for row in table["directions"].values()) / 12
        require(abs(mean - expected) <= 0.00005, f"public mean: {name}")


def check_assets(d, archive):
    spec = d["v6"]
    work = ROOT.parent / spec["root"]
    require(work.resolve() == work == Path(archive["work"]), "V6 root")
    for name, digest in d["pins"].items():
        base = ROOT.parents[1] if name.startswith("data/") else Path(d["raw"])
        verify(base / name, digest)
    seen = set()
    for i, s in product(d["seeds"], range(4)):
        source = spec["source_assets"].format(i=i, s=s)
        verify(work / source, archive["source_assets"][source])
        seen.add(source)
        for t in range(4):
            if s == t:
                continue
            for template in spec["files"]:
                name = template.format(i=i, s=s, t=t)
                verify(work / name, archive["files"][name])
                seen.add(name)
    require(len(seen) == 84, "D64 payload count")
    print("LOCAL ASSETS OK inputs=8 sources=12 blind_json=36 networks=36")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-assets", action="store_true")
    args = parser.parse_args()
    d = json.loads((ROOT / "configs/design.json").read_bytes())
    verify(ROOT / "docs/EXPERIMENT_DESIGN.md", d["design_sha256"])
    for name, digest in d["anchors_under_experiments"].items():
        verify(ROOT.parent / name, digest)
    plan = json.loads((V6 / "configs/plan.json").read_bytes())
    archive = json.loads((V6 / "reports/blind_manifest.json").read_bytes())
    for field in ("pins", "raw", "transport", "disrfm_table22"):
        require(d[field] == plan[field], f"V6 config: {field}")
    require(len(d["pins"]) == 8 and d["pins"] == archive["unlabeled"], "input pins")
    check_matrix(d)
    print("DESIGN OK units=36 outputs=15 predictions=540 fits=96 paired=29 gates=4")
    if args.local_assets:
        check_assets(d, archive)


if __name__ == "__main__":
    main()
