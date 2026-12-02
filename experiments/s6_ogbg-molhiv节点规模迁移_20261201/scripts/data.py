"""Prepare the official OGB v1 CSVs in a separate process before model fitting."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
REPOSITORY = EXPERIMENT.parent.parent
sys.path.insert(0, str(REPOSITORY))
from cela.artifacts import digest
from legacy.s2_20261126.scripts.fixed_inputs import _stratified_source, _target_roles


SEED = 3405
SETTING = "molhiv_node"
SOURCE_SALT = "cela-v3-s2-source-v1"
TARGET_SALT = "cela-v3-s2-ah-v1"
ARCHIVE_URL = "https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/hiv.zip"
ARCHIVE_SHA256 = "47d747664b9e1653de5aac99bf26c015d88a3daa474f5a32f3fe5c014111375b"
RAW_SHA256 = {
    "num-node-list.csv.gz": "e26f7e29de4a3985c7f47482838c62f870c90c4d01871c57bfeae1b8d993a24b",
    "num-edge-list.csv.gz": "fa058f23514328fd69bc9c4c31fd8f5938c4ce18726855489d0c0e2dfeaddd37",
    "node-feat.csv.gz": "1e875d13c6442622d2b4f3763e7b0ef48cf2c769828b087ef0efe91c3bdb574b",
    "edge-feat.csv.gz": "a59f5bcf890de811555f5d3819a96f713b4f8b6204801f286991c197afacf836",
    "edge.csv.gz": "d279b2d408f553cdc6e8ff9712e8eb52ee8831e6f63d29431812e27bca119389",
    "graph-label.csv.gz": "88f950d08c606556cca1c1ffef05229f46d64043ad7fa617e8938a3ae9779993",
}
INDEX_SHA256 = dict(zip((f"node_molhiv_{i}.npy" for i in range(4)), (
    "d9ef6ddd362515af58d5955cc13467fac097e7e76f20b072612a7c6542e4689b",
    "91c316e1e6f3f024e9a3785be35e985eb0ecdc50f414b1c6e2cad2db6ea607ec",
    "c81ea9de06955b56002ec6a2f24ebfb440114b4ebbebfb4d9232fccc30749565",
    "a3bb21606010f066ecdaa638bb54cc4b27e9511a74b8ece93ef769d9ca27c6f8",
)))
ATOM_FIELDS = ("atomic_num", "chirality", "total_degree", "formal_charge", "num_h",
               "num_radical_e", "hybridization", "is_aromatic", "is_in_ring")
BOND_FIELDS = ("bond_type", "stereo", "is_conjugated")
ATOM_DIMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
BOND_DIMS = (5, 6, 2)
PROJECTIONS = {"without_degree": (0, 1, 3, 4, 5, 6, 7, 8), "atomic_number_only": (0,)}


def project_atoms(x, mode):
    """Read-only categorical projections for prefix-input review, columns zero based."""
    if x.ndim != 2 or x.shape[1] != len(ATOM_FIELDS):
        raise ValueError("Expected the nine original OGB atom columns")
    projected = np.take(x, PROJECTIONS[mode], axis=1)
    projected.setflags(write=False)
    return projected


def _verify_files(root, expected):
    for name, checksum in expected.items():
        if digest(root / name) != checksum:
            raise ValueError(f"SHA-256 mismatch for {root / name}")


def _columns(path, width):
    values = np.loadtxt(path, delimiter=",", dtype=np.int64, ndmin=2)
    if values.shape[1] != width:
        raise ValueError(f"Expected {width} columns in {path}")
    return values


def _field_schema(values, names, dims):
    result = []
    for column, (name, dim) in enumerate(zip(names, dims)):
        v = values[:, column]
        if v.min() < 0 or v.max() >= dim:
            raise ValueError(f"Invalid OGB category in {name}")
        counts = np.bincount(v, minlength=dim)
        result.append(dict(column=column, name=name, vocabulary_size=dim,
                           counts_by_category={str(i): int(counts[i]) for i in np.flatnonzero(counts)}))
    return result


def _graphs(raw):
    nodes = _columns(raw / "num-node-list.csv.gz", 1)[:, 0]
    bonds = _columns(raw / "num-edge-list.csv.gz", 1)[:, 0]
    x = _columns(raw / "node-feat.csv.gz", 9)
    attr = _columns(raw / "edge-feat.csv.gz", 3)
    edge = _columns(raw / "edge.csv.gz", 2)
    if (nodes.shape != bonds.shape or (nodes < 1).any() or (bonds < 0).any()
            or nodes.sum() != len(x) or bonds.sum() != len(edge) or len(attr) != len(edge)):
        raise ValueError("Raw counts and feature row counts differ")
    node_ptr = np.r_[0, np.cumsum(nodes)]
    edge_ptr = np.r_[0, 2 * np.cumsum(bonds)]
    edge_gid = np.repeat(np.arange(len(nodes)), bonds)
    if (edge < 0).any() or (edge >= nodes[edge_gid, None]).any():
        raise ValueError("A bond endpoint lies outside its graph")
    u, v = edge.T
    # Check uniqueness *within* a molecule before interpreting each raw row as one bond.
    stride = int(nodes.max())
    keys = (edge_gid * stride + np.minimum(u, v)) * stride + np.maximum(u, v)
    if (u == v).any() or len(np.unique(keys)) != len(edge):
        raise ValueError("Unexpected self-loop or duplicate undirected bond")
    start = node_ptr[edge_gid]
    degree = np.bincount(start + u, minlength=len(x)) + np.bincount(start + v, minlength=len(x))
    atom_schema = _field_schema(x, ATOM_FIELDS, ATOM_DIMS)
    bond_schema = _field_schema(attr, BOND_FIELDS, BOND_DIMS)
    # OGB read_csv_graph_raw(add_inverse_edge=True) interleaves forward and reverse.
    edge_index = np.empty((2, len(edge) * 2), dtype=np.int64)
    edge_index[:, ::2], edge_index[:, 1::2] = edge.T, edge.T[::-1]
    package = dict(x=x, edge_attr=np.repeat(attr, 2, axis=0), edge_index=edge_index,
                   node_ptr=node_ptr, edge_ptr=edge_ptr)
    return package, nodes, bonds, degree, atom_schema, bond_schema


def _stats(values):
    return dict(min=float(np.min(values)), median=float(np.median(values)),
                mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                max=float(np.max(values)))


def _domains(index_dir, numbers, nodes):
    if numbers not in ([3, 2, 1, 0], [0, 1, 2, 3]):
        raise ValueError("domain_file_numbers must list original files ascending or descending")
    original = [np.load(index_dir / f"node_molhiv_{i}.npy", allow_pickle=False) for i in range(4)]
    for i, rows in enumerate(original):
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) != (10284 if i == 3 else 10281):
            raise ValueError("Unexpected released domain IDs or size")
    all_ids = np.concatenate(original)
    if not np.array_equal(np.sort(all_ids), np.arange(len(nodes))):
        raise ValueError("Original domains must exactly partition the zero-based graph IDs")
    if np.any(np.diff(nodes[all_ids]) < 0):
        raise ValueError("Original file numbers 0..3 must follow nondecreasing node counts")
    domains = [original[i] for i in numbers]
    boundaries = []
    for i in range(3):
        left = nodes[domains[i]]
        right = nodes[domains[i + 1]]
        upward = numbers[i] < numbers[i + 1]
        a, b = (left.max(), right.min()) if upward else (left.min(), right.max())
        boundaries.append(dict(left=f"H{i}", right=f"H{i+1}", left_boundary_nodes=int(a),
                               right_boundary_nodes=int(b), shared_node_count=bool(a == b),
                               left_at_boundary=int((left == a).sum()),
                               right_at_boundary=int((right == b).sum())))
    order = dict(domain_file_numbers=numbers, direction="ascending" if numbers[0] == 0 else "descending",
                 original_files_0_to_3="ascending", within_original_file="nondecreasing",
                 disjoint=True, full_zero_based_coverage=True, boundary=boundaries,
                 equal_sizes_at_cuts="preserved original membership and roster order")
    return domains, order


def _read_source_labels(path, source_ids, graph_count):
    allowed = set(source_ids.tolist())
    source_labels = {}
    count = 0
    # Scan compressed record boundaries. Only decode records in the H1 whitelist.
    with gzip.open(path, "rb") as stream:
        for gid, record in enumerate(stream):
            count += 1
            if gid in allowed:
                value = int(record)
                if value not in (0, 1):
                    raise ValueError(f"Invalid binary source label at graph {gid}")
                source_labels[gid] = value
    if count != graph_count or set(source_labels) != allowed:
        raise ValueError("Official record count or source label coverage differs")
    return source_labels


def _roles(domains, source_labels):
    source = domains[1].tolist()
    roles, _ = _stratified_source(source, source_labels, SETTING, 1, SEED, SOURCE_SALT, 0.8)
    for index in (0, 3):
        target = _target_roles(domains[index].tolist(), SETTING, index, TARGET_SALT, 0.3)
        roles.update({f"H{index}_{r}": ids for r, ids in target.items()})
    joined = [gid for ids in roles.values() for gid in ids]
    if len(joined) != len(set(joined)) or set(roles["train"] + roles["val"]) != set(source_labels):
        raise ValueError("Prepared graph roles overlap or omit source IDs")
    for i in (0, 3):
        if set(roles[f"H{i}_A"] + roles[f"H{i}_H"]) != set(domains[i].tolist()):
            raise ValueError("Target roles must exhaust their original domain")
    return roles


def _degree_check(x, degree):
    total, hydrogens = x[:, 2], x[:, 4]
    # Misc has no numeric interpretation; exclude it from the appropriate denominator.
    valid = total != ATOM_DIMS[2] - 1
    both = valid & (hydrogens != ATOM_DIMS[4] - 1)
    same = int((total[valid] == degree[valid]).sum())
    same_with_h = int((total[both] == degree[both] + hydrogens[both]).sum())
    return dict(column=2, ordinal_column=3, ogb_value="RDKit Atom.GetTotalDegree()",
                explicit_degree="number of neighbors in full OGB adjacency",
                atoms=len(x), comparable=int(valid.sum()), equal_explicit=same,
                fraction_equal_explicit=same / int(valid.sum()), comparable_with_h=int(both.sum()),
                equal_explicit_plus_num_h=same_with_h,
                fraction_equal_explicit_plus_num_h=same_with_h / int(both.sum()))


def _tokenizer(package, train, nodes):
    graph_selected = np.zeros(len(nodes), dtype=bool)
    graph_selected[train] = True
    cat = package["x"][np.repeat(graph_selected, nodes), 0]
    counts = np.bincount(cat, minlength=ATOM_DIMS[0])
    ordered = sorted(np.flatnonzero(counts), key=lambda j: (-int(counts[j]), int(j)))
    return dict(scope="train", train_nodes=len(cat), atom_column=0, bond_column=0,
                atom_buckets="four most frequent source-training atom numbers plus OTHER",
                key="(unordered pair of endpoint atom buckets, bond type)",
                candidate_bond_type="enumerated proposal type",
                observed_bond_type="edge_attr[:,0] for a revealed bond",
                hidden_edge_access="candidate types are enumerated independently of unrevealed bond types",
                tie_break="ascending OGB category",
                top4_atoms=[dict(category_id=int(i), atomic_number=int(i) + 1 if i < 118 else None,
                                 count=int(counts[i])) for i in ordered[:4]])


def _dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _write(staging, raw, numbers):
    package, nodes, bonds, degree, atom_schema, bond_schema = _graphs(raw)
    if (len(nodes), int(nodes.sum()), int(bonds.sum())) != (41127, 1049163, 1129688):
        raise ValueError("Unexpected ogbg-molhiv graph, atom or bond totals")
    domains, order = _domains(REPOSITORY / "data", numbers, nodes)
    source_labels = _read_source_labels(raw / "graph-label.csv.gz", domains[1], len(nodes))
    roles = _roles(domains, source_labels)
    domain_audit = {}
    for i, (ids, number) in enumerate(zip(domains, numbers)):
        domain_audit[f"H{i}"] = dict(index_file=f"node_molhiv_{number}.npy", file_number=number,
            graphs=len(ids), nodes=_stats(nodes[ids]), bonds=_stats(bonds[ids]),
            mean_degree=_stats(2 * bonds[ids] / nodes[ids]))
    directory = staging / "data"
    directory.mkdir()
    np.savez_compressed(directory / "graphs.npz", **package)
    _dump(directory / "roles.json", roles)
    _dump(directory / "source_labels.json", {str(i): source_labels[i] for i in sorted(source_labels)})
    split = dict(seed=SEED, setting=SETTING, source_salt=SOURCE_SALT, target_salt=TARGET_SALT,
                 source_namespace=f"{SOURCE_SALT}|{SETTING}|M1|{SEED}",
                 target_namespace_template=f"{TARGET_SALT}|{SETTING}|M<target>",
                 training_fraction=0.8, holdout_fraction=0.3, sizes={k: len(v) for k,v in roles.items()},
                 source_positives={k: sum(source_labels[i] for i in roles[k]) for k in ("train", "val")},
                 roster_hash_encoding="SHA256 of comma-joined decimal graph IDs in file order, UTF-8",
                 roster_sha256={k: hashlib.sha256(",".join(map(str, v)).encode()).hexdigest()
                                for k, v in roles.items()})
    projections = dict(atom_columns={k: list(v) for k, v in PROJECTIONS.items()},
        full_classifier="all nine original atom and three original bond columns",
        without_degree="remaining original atom fields retain full-molecule structural information",
        atomic_number_only="conservative atom input x[:,0]",
        full_molecule_derived="H count and total degree can recover explicit degree; chirality, charge, "
             "radicals, hybridization, aromaticity, ring membership, bond type, bond stereo and "
             "conjugation may encode chemical context outside a prefix",
        g_psi="node inputs only; no edge or bond attributes",
        prefix_adjacency="revealed prefix edges only, with bond type if already revealed",
        candidate_type="enumerate possible bond categories without reading the future true edge",
        strict_degree="if used in prefix context, derive exclusively from the visible prefix")
    # Exercise both read-only projections against the real schema independently of fitting.
    projections["widths_checked"] = {k: project_atoms(package["x"][:1], k).shape[1] for k in PROJECTIONS}
    schema = dict(atom=atom_schema, bond=bond_schema, bond_count_unit="one undirected raw bond",
                  column_index_base=0, degree_check=_degree_check(package["x"], degree),
                  cela_projections=projections,
                  ogb_schema="https://github.com/snap-stanford/ogb/blob/master/ogb/utils/features.py",
                  ogb_reader="https://github.com/snap-stanford/ogb/blob/master/ogb/io/read_graph_raw.py")
    audit = dict(dataset="ogbg-molhiv", release=1, archive_url=ARCHIVE_URL, archive_sha256=ARCHIVE_SHA256,
                 raw_dir=str(raw), raw_sha256=RAW_SHA256, index_sha256=INDEX_SHA256, graph_id_base=0,
                 graphs=len(nodes), atoms=int(nodes.sum()), bonds=int(bonds.sum()),
                 directed_edges=int(2 * bonds.sum()), domain_order=order, domains=domain_audit,
                 graph_stats="Per-graph statistics; bonds count undirected edges; degree=2*bonds/nodes; p95 linear",
                 feature_schema=schema, tokenizer=_tokenizer(package, roles["train"], nodes), split=split,
                 package_sha256={p.name: digest(p) for p in sorted(directory.iterdir())})
    _dump(staging / "audit.json", audit)
    return audit


def prepare(run, raw_dir):
    raw = raw_dir.resolve(strict=True)
    numbers = json.loads((EXPERIMENT / "configs" / "phase_a.json").read_text())["domain_file_numbers"]
    if numbers not in ([0, 1, 2, 3], [3, 2, 1, 0]):
        raise ValueError("Unknown domain numbering")
    _verify_files(raw, RAW_SHA256)
    _verify_files(REPOSITORY / "data", INDEX_SHA256)
    run.mkdir(parents=True, exist_ok=True)
    fd = os.open(run, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with TemporaryDirectory(prefix=".prepare-", dir=run) as tmp:
            staging = Path(tmp)
            audit = _write(staging, raw, numbers)
            target = run / "data"
            if target.exists() and any(target.iterdir()):
                if {p.name for p in target.iterdir()} != set(audit["package_sha256"]):
                    raise ValueError("Existing package has unexpected files")
                _verify_files(target, audit["package_sha256"])
            else:
                (staging / "data").replace(target)
            report = run / "audit.json"
            if report.exists():
                if json.loads(report.read_text()) != audit:
                    raise ValueError("Audit report differs from the existing run")
            else:
                (staging / "audit.json").replace(report)
    finally:
        os.close(fd)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.run, args.raw_dir)
    print(json.dumps(dict(graphs=result["graphs"], sizes=result["split"]["sizes"],
                          domain_file_numbers=result["domain_order"]["domain_file_numbers"])))
