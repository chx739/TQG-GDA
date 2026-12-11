"""Generate deterministic TU-format synthetic-only test inputs."""
import numpy as np

from graphcpf_entry import data_assets, hash_bytes, json_bytes, raw_asset
from pool_adapt import synthetic_labels


def create(destination, plan):
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    (destination / "data").mkdir()
    plan["synthetic"] = True
    plan["fixture"] = str(destination)
    plan["raw"] = str(destination / "raw")
    plan["graph_count"] = 48
    plan["source_train"] = {**plan["source_train"], "epochs": 1, "batch_size": 8}
    plan["settings"] = {**plan["settings"], "epochs": 1, "batch_size": 8, "bootstrap_replicates": 25}
    (destination / "raw").mkdir()
    cols = {key: [] for key in ("A", "edge_labels", "graph_indicator", "node_labels", "graph_labels")}
    node = 1
    labels = np.tile(synthetic_labels(np.arange(12)), 4)
    for i in range(48):
        n = 3 + (i % 6)
        cols["graph_indicator"].extend(str(i + 1) for _ in range(n))
        cols["node_labels"].extend(str((i * 3 + j * 7) % 14) for j in range(n))
        cols["graph_labels"].append(str(labels[i]))
        for j in range(n - 1):
            cols["A"].append(f"{node + j}, {node + j + 1}")
            cols["edge_labels"].append(str((i + j) % 3))
        node += n
    for column, lines in cols.items():
        raw_asset(plan, column).write_text("\n".join(lines) + "\n")
    for d in plan["domains"]:
        np.save(destination / "data" / f"idx_Mutagenicity_{d}.npy", np.arange(12*d, 12*(d+1)))
    plan["pins"] = {key: hash_bytes(p.read_bytes()) for key, p in data_assets(destination, plan).items()}
    (destination / "plan.json").write_bytes(json_bytes(plan))
