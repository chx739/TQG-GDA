"""Read-only V13 registration check. Does not open raw data or model payloads."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_score_registration(cfg):
    """Only validate the binding. Reading historical metrics belongs to score/verify."""
    expected = set()
    for track, method in (("U", "GraphCPF-v12-unified"), ("S", "GraphCPF-v12")):
        old = cfg["tracks"][track]["historical"]
        key = f"experiments/{method}/reports/{cfg['dataset']}/results_units.json"
        require(old["method"] == method and old["score_only"] == key, "score-only identity")
        expected.add(key)
    deferred = cfg["score_only_pins"]
    require(set(deferred) == expected and expected.isdisjoint(cfg["pins"]), "score-only roster")
    require(all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x)
                for x in deferred.values()), "score-only digest")


def main():
    plan = read(ROOT / "configs/plan.json")
    grid = plan["search"]["candidates"]
    axes = product([0.10, 0.25, 0.40], [0.20, 0.40, 0.60], [0, 0.5])
    expected = [dict(epsilon=e, cap=c, rank=r, l2=0.001, tau=0.05) for e, c, r in axes]
    expected.extend(dict(expected[9], l2=x) for x in [0.0001, 0.01])
    expected.extend(dict(expected[9], tau=x) for x in [0.025, 0.10])
    require(grid == {f"H{i:02}": row for i, row in enumerate(expected)}, "search grid")
    require(grid["H09"] == plan["controller"]["default"], "default policy")
    axis = [-0.4, -0.2, 0, 0.2, 0.4]
    actions = {f"G{i}{j}": [x, y] for i, x in enumerate(axis) for j, y in enumerate(axis)}
    require(actions == plan["fixed_actions"], "action grid")
    require(plan["aliases"] == {"H09": "Full", "G22": "E4"}, "aliases")
    policies = set("Full Single DomainTopo DomainPassive Passive OnlyR OnlyD Simple Matched "
                   "Soft BiProbe Constant".split())
    require(set(plan["controller"]["policies"]) == policies, "policy set")
    base = set("E1 E4 E8 E16 E28 E36 AnswerDirect E4Answer Wrong1 Wrong2 BiasOnly Centered Tuned".split())
    keys = base | policies | (set(grid) - {"H09"}) | (set(actions) - {"G22"})
    require(len(plan["keys_per_track"]) == len(keys) == 70, "key count")
    require(set(plan["keys_per_track"]) == keys, "key coverage")
    methods = keys | {"WrongAvg"}
    pairs = {("Full", k) for k in methods - {"Full"}}
    pairs |= {(k, "E4") for k in methods - {"Full", "E4"}}
    pairs |= {("Tuned", "Full"), ("E4Answer", "AnswerDirect"), ("DomainPassive", "Single")}
    require(len(plan["pairs_per_track"]) == len(pairs) == 142, "pair count")
    require(set(map(tuple, plan["pairs_per_track"])) == pairs, "pair coverage")
    budget = plan["budget"]
    require(sum(budget["phase_minutes"]) * 60 == budget["wall_seconds"] == 39600, "budget")
    require(plan["primary"] == "U/Full" and plan["baseline"] == "U/E4", "primary")
    ids = plan["dataset_order"]
    require(ids == ["NCI1", "PROTEINS", "Mutagenicity"], "dataset order")
    require(set(ids) == {p.parent.name for p in ROOT.glob("datasets/*/plan.json")}, "roster")
    n_models = 0
    for name in ids:
        cfg = read(ROOT / "datasets" / name / "plan.json")
        require(cfg["K"] == 0 and cfg["seeds"] == [0, 1, 2] and cfg["units"] == 36, name)
        require(cfg["role"] == ("primary" if name in ids[:2] else "supplement"), name)
        require(plan["track_prefixes"] == ["U/"] and cfg["active_tracks"] == ["U"], name)
        require(cfg["outputs_per_unit"] == len(keys) and cfg["predictions"] == 2520, name)
        require(cfg["acceptance"]["mode"] == "full", name)
        check_score_registration(cfg)
        for file, digest in cfg["pins"].items():
            path = REPO / file
            require(path.resolve() == path and path.is_relative_to(REPO), file)
            require(sha256(path.read_bytes()).hexdigest() == digest, file)
        for track in cfg["active_tracks"]:
            spec = cfg["tracks"][track]
            old = spec["historical"]
            prior = read(REPO / "experiments" / old["method"] / "datasets" / name / "plan.json")
            for field in ("domain_counts", "class_mapping", "public_acc_pct", "node_categories"):
                require(prior[field] == cfg[field], (name, field))
            require(spec["host"] == prior["strong_host"], "host")
            require(spec["raw_sha256"] == prior["raw_sha256"], "raw pins")
            if track == "U":
                require(not any("_edge_labels" in x for x in spec["raw_sha256"]), "U edge field")
            require(old["manifest"] in cfg["pins"], name)
            manifest = read(REPO / old["manifest"])
            require(not manifest["smoke"] and manifest["dataset"] == name, "manifest identity")
            require(old["member_keys"] == ["strong"] + [f"ensemble{j}" for j in range(35)], name)
            members = {f"model-{s}-{i}-{k}" for s, i, k in product(range(4), range(3), old["member_keys"])}
            require(len(members) == old["count"] == 432 and members <= manifest["files"].keys(), name)
            n_models += len(members)
        print(name, "36 units, 2520 outputs planned, U historical manifest checked")
    fits = len(ids) * 4 * 3
    require(plan["counts"] == dict(units_per_dataset=36, outputs_per_unit=70,
                                   outputs_per_dataset=2520, total_predictions=2520 * len(ids),
                                   new_gnn=fits * (32 + 4 + 32), reused_gnn=n_models,
                                   controllers=fits * (len(grid) * 2 + len(policies) - 1)), "totals")
    print("DESIGN OK | grid=22 | keys/track=70 | pairs/track=142 | window=660min")


if __name__ == "__main__":
    main()
