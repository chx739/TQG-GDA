"""Approved S4a inputs and the transition from source selection to A-only access."""
from pathlib import Path
import platform

import numpy as np
import scipy
import torch
import torch_geometric

from cela.artifacts import digest, read_json
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, protocol as original
from legacy.s2_20261126.scripts import full_inputs
from legacy.s2_20261126.scripts.warm_run import publish


EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PLAN = EXPERIMENT / "configs/plan.json"
APPROVED_SHA = "4657c5d61b847304051f692347d0736906cacc97881f0c70370ad56ce987e003"
FORMAL = EXPERIMENT / "results/s4a-001"
S2 = original.FORMAL


def plan():
    if digest(PLAN) != APPROVED_SHA:
        raise ValueError("S4a configuration differs from the user-approved registration")
    return read_json(PLAN)


S3_SOURCE = REPO / plan()["reference"]["s3_source_root"]


def source_dir(run, setting, seed, arm):
    return Path(run) / "sources" / setting / f"seed{seed}" / arm


def target_dir(run, setting, seed, arm, target):
    return Path(run) / "targets" / setting / f"P1-P{target}" / f"seed{seed}" / arm


def references():
    """Authenticate S2 using sealed metadata. No H data, predictions or scores."""
    ref = plan()["reference"]
    checks = {original.PLAN: ref["s2_plan_sha256"], original.DATA: ref["s2_data_registry_sha256"],
              S2 / "FROZEN.json": ref["s2_frozen_metadata_sha256"]}
    for path, expected in checks.items():
        if digest(path) != expected:
            raise ValueError(f"S2 reference mismatch: {path}")
    frozen = read_json(S2 / "FROZEN.json")
    for member, field in (("config.json", "config_sha256"), ("protocol.json", "protocol_sha256"),
                          ("inputs/inputs.json", "inputs_sha256")):
        if digest(S2 / member) != frozen[field]:
            raise ValueError(f"S2 metadata mismatch: {member}")
    config = read_json(S2 / "config.json")
    if (frozen["kind"] != "p1-global-freeze" or config["profile"] != "formal"
            or config["plan_sha256"] != ref["s2_plan_sha256"] or config["data_sha256"] != ref["s2_data_registry_sha256"]):
        raise ValueError("Unrecognized S2 source and A configuration")
    return config, frozen


def registration(run, *, create=False):
    run = Path(run).resolve()
    if run != FORMAL.resolve():
        raise ValueError("Formal S4a has a fixed output directory")
    config, frozen = references()
    s2_code = original.code_hashes()
    if s2_code != read_json(S2 / "protocol.json")["code"]:
        raise ValueError("S2 production code differs from the archive")
    extra = [*sorted((EXPERIMENT / "scripts").glob("*.py")), EXPERIMENT / "run.sh",
             original.EXPERIMENT / "diagnostics/response_gradient.py",
             S3_SOURCE.parents[2] / "scripts/source_ablation.py"]
    record = dict(kind="s4a-approved-source-and-A", approved_sha256=APPROVED_SHA,
                  code={str(p.relative_to(REPO)): digest(p) for p in extra},
                  runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                               numpy=np.__version__, scipy=scipy.__version__, pyg=torch_geometric.__version__),
                  s2_protocol_sha256=frozen["protocol_sha256"], s2_scientific_protocol=config["protocol"])
    path = run / "registration.json"
    if create and not path.exists():
        if any(p.name not in {"launch.lock", "logs"} for p in run.iterdir()):
            raise ValueError("Cannot initialize an unregistered nonempty run")
        publish(path, record)
    if read_json(path) != record:
        raise ValueError("Registered S4a code, runtime or plan changed")
    return record


def _decision_receipts(run):
    p = plan()
    expected = {
        str((source_dir(run, setting, seed, arm["id"]) / "receipt.json").relative_to(run))
        for setting in p["design"]["settings"] for seed in p["design"]["seeds"] for arm in p["arms"]
    }
    receipts = read_json(run / "source-decision.json")["receipts"]
    if set(receipts) != expected:
        raise PermissionError("Incomplete source decision matrix")
    return receipts


def _release_record(run):
    return dict(source_decision_sha256=digest(run / "source-decision.json"),
                registration_sha256=digest(run / "registration.json"))


def check_source_members(run):
    receipts = _decision_receipts(run)
    p = plan()
    for setting in p["design"]["settings"]:
        for seed in p["design"]["seeds"]:
            s2_home = S2 / "sources" / setting / f"P1-seed{seed}"
            for arm in p["arms"]:
                name = arm["id"]
                home = source_dir(run, setting, seed, name)
                path = home / "receipt.json"
                if digest(path) != receipts[str(path.relative_to(run))]:
                    raise PermissionError("Source receipt changed after selection")
                receipt = read_json(path)
                if seed in arm["new_seeds"]:
                    checkpoint = home / "cela/source.pt"
                elif name == "cela_lambda0":
                    checkpoint = S3_SOURCE / setting / "cela/source.pt"
                elif name == "wl_svm":
                    checkpoint = s2_home / "wl/wl_model.json"
                elif name == "gine_meanmax":
                    checkpoint = s2_home / "gine_meanmax/source.pt"
                else:
                    checkpoint = s2_home / "cela/source.pt"
                if (receipt["checkpoint"] != str(checkpoint.resolve())
                        or digest(checkpoint) != receipt["checkpoint_sha256"]):
                    raise PermissionError("Selected checkpoint does not match the registered source arm")


def release_A(run):
    """Bind the complete, verified source decision before opening any A input."""
    check_source_members(run)
    publish(run / "A-release.json", _release_record(run))


def _checked_release(run):
    record = _release_record(run)
    if read_json(run / "A-release.json") != record:
        raise PermissionError("A inputs require the sealed source decision")
    return record


def check_source_seal(run, setting, seed, arm):
    record = _checked_release(run)
    path = source_dir(run, setting, seed, arm) / "receipt.json"
    expected = _decision_receipts(run)[str(path.relative_to(run))]
    if digest(path) != expected:
        raise PermissionError("A unit points to a different source receipt")
    return record["source_decision_sha256"]


def a_inputs(run, setting, target, *, verify_only=False):
    """Derive a target manifest whose loader can request only A graph byte spans."""
    _checked_release(run)
    config, frozen = references()
    cfg = inputs.target(S2, config, setting, target)["data"]
    manifest_path = Path(cfg["manifest"])
    original_manifest = read_json(manifest_path)
    key = f"{setting}/t{target}"
    a = frozen["A"][key]
    h = frozen["H"][key]
    if (original_manifest["roles"] != {"A": a, "H": h} or "source_labels" in original_manifest
            or len(set(a)) != plan()["design"]["A_graphs_per_setting_target"][str(target)]
            or set(a).intersection(h)):
        raise PermissionError("Target manifest differs from the A-only grant")
    directory, receipt = full_inputs._receipt(S2, S2 / "config.json")
    index_path = full_inputs._member(directory, receipt, manifest_path.parent / original_manifest["tu_index"])
    index = read_json(index_path)
    base = run / "inputs" / setting / f"P{target}"
    ids = list(map(str, a))
    projected = {base / "tu-index.json": {i: index[i] for i in ids},
                 base / "manifest.json": original_manifest | dict(roles={"A": a}, tu_index="tu-index.json")}
    for path, expected in projected.items():
        if verify_only:
            if read_json(path) != expected:
                raise PermissionError("Archived A-only view differs from the authorized graph IDs or byte spans")
        else:
            publish(path, expected)
    return cfg | dict(manifest=str(base / "manifest.json")), ids
