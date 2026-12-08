"""Source worker entry points. Target datasets contain only pinned graph inputs."""
from io import BytesIO
import json

import numpy as np
import torch

from graphcpf_core import SourceCoordinates
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_entry import json_bytes, regular_file
from graphcpf_protection import protected_paths
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, sha256_file, unit_name, verify_pins
from graphcpf_train import adapt_pair, configure_torch, make_source, train_source


def save_model_artifact(path, artifact):
    stream = BytesIO()
    torch.save(artifact, stream)
    atomic_write(path, stream.getbuffer())


def run_worker(root, stage, args, plan):
    configure_torch(args.device)
    verify_pins(root, plan)
    source = args.source
    rosters = load_rosters(root.parents[1], plan)
    source_ids = rosters[source]
    _, shards = protected_paths(root, plan)
    shard = json.loads(regular_file(shards[source]).read_bytes())
    if shard["schema"] != 1 or shard["source"] != source or shard["ids"] != source_ids.tolist():
        raise ValueError("source shard identity or graph roster mismatch")
    labels = np.asarray(shard["labels"])
    if labels.shape != source_ids.shape or labels.dtype.kind not in "iu" or not np.isin(labels, (0, 1)).all():
        raise ValueError("invalid source shard labels")
    data = GraphInputs(plan)
    source_graphs = data.graphs(source_ids)
    if args.stage == "train-source":
        for seed in plan["seeds"]:
            contents = train_source(source_graphs, labels, plan, seed, args.device)
            save_model_artifact(stage / checkpoint_name(seed, source),
                                {"schema": 1, "seed": seed, "source": source, **contents})
        return

    for target, target_ids in rosters.items():
        if target == source:
            continue
        target_graphs = data.graphs(target_ids)
        for seed in plan["seeds"]:
            path = stage / checkpoint_name(seed, source)
            checkpoint = torch.load(regular_file(path), map_location="cpu", weights_only=True)
            if (checkpoint["schema"], checkpoint["seed"], checkpoint["source"]) != (1, seed, source):
                raise ValueError("source checkpoint identity mismatch")
            model = make_source(plan).to(args.device)
            model.load_state_dict(checkpoint["model"])
            model.freeze()
            coordinates = SourceCoordinates(**checkpoint["coordinates"]).to(args.device)
            logits, diagnostics, fitted = adapt_pair(model, coordinates, source_graphs, labels, target_graphs,
                                                     plan, seed, source, target, args.device)
            identity = {"schema": 1, "seed": seed, "source": source, "target": target,
                        "checkpoint_sha256": sha256_file(path)}
            adapter = stage / adapter_name(seed, source, target)
            save_model_artifact(adapter, {**identity, **fitted})
            unit = {**identity, "ids": target_ids.tolist(), "adapter_sha256": sha256_file(adapter),
                    "logits": logits, "diagnostics": {"source_training_ce": checkpoint["source_ce"], **diagnostics}}
            atomic_write(stage / unit_name(seed, source, target), json_bytes(unit))
