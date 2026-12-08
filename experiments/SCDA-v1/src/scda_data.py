"""Read pinned, label-free TU graph features and authorized source shards."""
from dataclasses import asdict
import json
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from scda_core import Graphs, Unit, make_unit
from scda_entry import index_assets, raw_asset


def checkpoint_filename(seed, source):
    return f"seed{seed}_M{source}.pt"


def read_domains(repo, plan):
    domains = [np.load(path, allow_pickle=False) for path in index_assets(repo, plan)]
    if any(roster.ndim != 1 or roster.dtype.kind not in "iu" for roster in domains):
        raise ValueError("invalid Mutagenicity domain roster")
    if not np.array_equal(np.sort(np.concatenate(domains)), np.arange(plan["graph_count"])):
        raise ValueError("Mutagenicity domains must partition the full graph universe")
    return domains


def source_shard_path(root, source):
    return root / "results/source_labels" / f"M{source}.json"


def source_shard(path, source, roster):
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise PermissionError("source label shard must be a private regular file")
    raw = path.read_bytes()
    values = json.loads(raw)
    ids = np.asarray(values["ids"])
    labels = np.asarray(values["labels"])
    if (values["source"] != source or not np.array_equal(ids, roster)
            or labels.shape != ids.shape or labels.dtype.kind not in "iu"
            or not np.isin(labels, (0, 1)).all()):
        raise PermissionError("source label shard does not match the authorized source domain")
    return raw, dict(zip(ids.tolist(), labels.tolist()))


def read_graphs(plan, ids):
    """Construct Data objects only for the requested graph IDs."""
    groups = np.loadtxt(raw_asset(plan, "graph_indicator"), dtype=np.int64, ndmin=1) - 1
    nodes = np.loadtxt(raw_asset(plan, "node_labels"), dtype=np.int64, ndmin=1)
    edges = np.loadtxt(raw_asset(plan, "A"), dtype=np.int64, delimiter=",", ndmin=2) - 1
    bonds = np.loadtxt(raw_asset(plan, "edge_labels"), dtype=np.int64, ndmin=1)
    if (groups.shape != nodes.shape or edges.shape != (len(bonds), 2)
            or (groups < 0).any() or (groups >= plan["graph_count"]).any()
            or (nodes < 0).any() or (nodes >= 14).any()
            or (edges < 0).any() or (edges >= len(groups)).any()
            or (bonds < 0).any() or (bonds >= 3).any()):
        raise ValueError("invalid Mutagenicity graph feature arrays")

    edge_groups = groups[edges[:, 0]]
    if not np.array_equal(edge_groups, groups[edges[:, 1]]):
        raise ValueError("cross-graph edges in Mutagenicity adjacency")

    node_order, edge_order = np.argsort(groups, kind="stable"), np.argsort(edge_groups, kind="stable")
    graph_bounds = np.arange(plan["graph_count"] + 1)
    node_bound = np.searchsorted(groups[node_order], graph_bounds)
    bond_bound = np.searchsorted(edge_groups[edge_order], graph_bounds)
    graphs, sizes = {}, {}
    for i in ids:
        node_ids = node_order[node_bound[i]:node_bound[i + 1]]
        edge_ids = edge_order[bond_bound[i]:bond_bound[i + 1]]
        if not len(node_ids):
            raise ValueError(f"missing nodes for graph {i}")
        endpoints = np.searchsorted(node_ids, edges[edge_ids])
        graphs[int(i)] = Data(x=F.one_hot(torch.from_numpy(nodes[node_ids]), 14).float(),
                             edge_index=torch.from_numpy(endpoints.T.copy()),
                             edge_attr=F.one_hot(torch.from_numpy(bonds[edge_ids]), 3).float())
        # Reciprocal TU adjacency records represent one undirected bond.
        sizes[int(i)] = (len(node_ids), int((endpoints[:, 0] < endpoints[:, 1]).sum()))
    return graphs, sizes


def validate_split(plan, source, roster, fit, val):
    n_val = math.ceil(len(roster) * plan["source_train"]["val_fraction"])
    if ([len(fit), len(val)] != [len(roster) - n_val, n_val]
            or not np.array_equal(np.sort(np.concatenate((fit, val))), np.sort(roster))):
        raise ValueError(f"invalid checkpoint source split for M{source}")


def build_unit(extracted, domains, plan, identity):
    _, source, target = identity
    ids = domains[target]
    fit, val = extracted["fit"], extracted["validation"]
    if source == target or np.isin(ids, np.concatenate((fit, val))).any():
        raise PermissionError("source and target rosters overlap")
    roles = fit, val, ids
    return make_unit(tuple(extracted["h"][r] for r in roles), tuple(extracted["sizes"][r] for r in roles),
                     extracted["labels"], extracted["weight"], extracted["bias"], plan, identity,
                     tuple(extracted["native"][r] for r in roles))


def pack_unit(unit):
    return asdict(unit)


def unpack_unit(values):
    values = dict(values)
    for part in ("source", "validation", "target"):
        values[part] = Graphs(**values[part])
    return Unit(**values)
