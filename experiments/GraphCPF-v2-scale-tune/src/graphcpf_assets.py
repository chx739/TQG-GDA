"""Private source label and graph shard preparation and validation."""
from io import BytesIO
import json
import os

import numpy as np
import torch

from graphcpf_data import EdgeAttributes, Graph, GraphInputs, load_rosters
from graphcpf_entry import anchored, data_assets, hash_bytes, json_bytes, raw_asset, regular_file
from graphcpf_storage import atomic_write, sha256_file, verify_pins


def shard_paths(root, plan):
    return {domain: root / "results/source_labels" / f"M{domain}.json" for domain in plan["domains"]}


def graph_path(root, source):
    return root / "results/source_graphs" / f"M{source}" / "graphs.pt"


def graph_seal(root, source):
    return graph_path(root, source).with_suffix(".json")


def torch_bytes(value):
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def torch_read(data):
    return torch.load(BytesIO(data), map_location="cpu", weights_only=True)


def prepare_labels(root, plan, source):
    from graphcpf_label_io import read_labels

    shards = shard_paths(root, plan)
    ids_by_source = load_rosters(root.parents[1], plan)
    ids = ids_by_source[source]
    excluded = np.concatenate([other for domain, other in ids_by_source.items() if domain != source])
    path = shards[source]
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    labels = read_labels(raw_asset(plan, "graph_labels"), ids, ids, excluded, plan["graph_count"])
    atomic_write(path, json_bytes({"schema": 1, "source": source, "ids": ids.tolist(),
                                  "labels": labels.tolist()}), mode=0o600)
    print(f"SOURCE READY M{source} graphs={len(ids)}", flush=True)


def prepare_graphs(root, plan, source):
    from graphcpf_protection import allow_reads, check_denied, runtime_paths

    path = graph_path(root, source)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.resolve() != path.parent:
        raise ValueError("invalid private graph shard directory")
    if any(p.exists() or p.is_symlink() for p in (path, graph_seal(root, source))):
        raise FileExistsError(path)
    # Build the private file in a separate process with no graph-label access.
    assets = data_assets(root.parents[1], plan)
    allow_reads([*runtime_paths(), *assets.values()], [path.parent], [os.devnull])
    check_denied([raw_asset(plan, "graph_labels"), *(p for p in shard_paths(root, plan).values() if p.exists())])
    check_denied([other for d in plan["domains"] if d != source and (other := graph_path(root, d)).exists()],
                 os.O_WRONLY)
    verify_pins(root, plan)
    ids = load_rosters(root.parents[1], plan)[source]
    rows = GraphInputs(plan).graphs(ids)
    data = torch_bytes({"source": source, "ids": torch.from_numpy(ids),
                        "graphs": [(g.x, g.edge_index, g.edge_attr.discrete, g.edge_attr.continuous) for g in rows]})
    atomic_write(path, data, mode=0o600)
    atomic_write(graph_seal(root, source),
                 json_bytes({"source": source, "pins": plan["pins"], "sha256": hash_bytes(data)}))
    print(f"GRAPH READY M{source} graphs={len(rows)} sha256={hash_bytes(data)}", flush=True)


def read_graph_seal(root, plan, source):
    path = graph_seal(root, source)
    row = json.loads(regular_file(path).read_bytes())
    if row["source"] != source or row["pins"] != plan["pins"]:
        raise ValueError("source graph shard does not match the pinned inputs")
    return sha256_file(path), row["sha256"]


def load_graph_shard(root, source, ids, digest):
    data = torch_read(anchored(graph_path(root, source), digest))
    if data["source"] != source or data["ids"].tolist() != ids.tolist() or len(data["graphs"]) != len(ids):
        raise ValueError("source graph shard identity mismatch")
    return [Graph(x, edges, EdgeAttributes(discrete, continuous)) for x, edges, discrete, continuous in data["graphs"]]


def read_labels_shard(root, plan, source, ids):
    row = json.loads(regular_file(shard_paths(root, plan)[source]).read_bytes())
    labels = np.asarray(row["labels"])
    if (row["schema"] != 1 or row["source"] != source or row["ids"] != ids.tolist()
            or labels.shape != ids.shape or labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all()):
        raise ValueError("invalid source label shard")
    return labels
