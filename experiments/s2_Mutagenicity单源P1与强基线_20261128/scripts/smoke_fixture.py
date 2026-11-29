"""Create a small synthetic typed TU archive and both size-ranked domain indices."""
from pathlib import Path

import numpy as np

from cela.artifacts import digest, write_json


def make_fixture(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    raw = root / "Mutagenicity/raw"
    raw.mkdir(parents=True)
    index = root / "idx"
    index.mkdir()
    fields = {name: [] for name in ("graph_indicator", "node_labels", "A", "edge_labels", "graph_labels")}
    sizes, counts = [], []
    offset = 1
    # Build matched opposite-label pairs. Every source domain has enough graphs
    # of each class for the registered five-fold out-of-fold calibration.
    for gid in range(64):
        pair, label = divmod(gid, 2)
        label ^= pair % 2
        n = 4 + pair % 4
        edges = [(i, i + 1) for i in range(n - 1)]
        if pair % 3:
            edges.append((0, n - 1))
        if pair % 5 == 2:
            edges.append((0, 2))
        fields["graph_labels"].append(str(label))
        fields["graph_indicator"].extend([str(gid + 1)] * n)
        fields["node_labels"].extend(str((gid + i) % 3) for i in range(n))
        for i, j in edges:
            for u, v in ((i, j), (j, i)):
                fields["A"].append(f"{offset + u}, {offset + v}")
                fields["edge_labels"].append(str((i + j + label) % 2))
        sizes.append(n)
        counts.append(len(edges))
        offset += n
    for name, rows in fields.items():
        (raw / f"Mutagenicity_{name}.txt").write_text("\n".join(rows) + "\n", encoding="ascii")
    indices = {}
    for prefix, measure in (("node", sizes), ("idx", counts)):
        ranked = np.argsort(-np.array(measure), kind="stable")
        for domain, ids in enumerate(np.split(ranked, 4)):
            path = index / f"{prefix}_Mutagenicity_{domain}.npy"
            np.save(path, ids.astype(np.int64))
            indices[path.name] = digest(path)
    spec = dict(raw_dir=str(raw), raw_sha256={p.name: digest(p) for p in raw.iterdir()})
    path = root / "data.json"
    write_json(path, dict(datasets={"Mutagenicity": spec}, index_dir="idx", index_sha256=indices))
    return path
