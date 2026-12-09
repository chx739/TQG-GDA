"""Deterministic score publication and verified Phase 1 provenance."""
from hashlib import sha256
import json

from diag_d3c import verify_pooled
from diag_verify_seal import checked_bytes
from graphcpf_entry import json_bytes, regular_file
from graphcpf_storage import atomic_write, sha256_file


E3_THRESHOLD = 0.10


def require_directory(path):
    path.mkdir(exist_ok=True)
    if path.resolve() != path:
        raise ValueError(f"expected a regular directory at {path}")
    return path


def replay_identity(context, seal_digest):
    return {"schema": 1, "seal_sha256": seal_digest, "blind_sha256": context.digest,
            "config_sha256": context.config_sha256}


def check_mode(context, summary, seal_digest, verify):
    if verify:
        manifest = json.loads(regular_file(summary.with_suffix(".replay.json")).read_bytes())
        if any(manifest[key] != value for key, value in replay_identity(context, seal_digest).items()):
            raise ValueError(f"replay manifest context mismatch for {summary.name}")
        checked_bytes(summary, manifest["summary_sha256"])
    elif summary.exists() or summary.is_symlink():
        raise FileExistsError(f"published summary already exists at {summary}; use --verify")


def score_outputs(context, summary, seal_digest, contents):
    manifest = {**replay_identity(context, seal_digest), "summary_sha256": sha256(contents).hexdigest()}
    return {summary.with_suffix(".replay.json").name: json_bytes(manifest), summary.name: contents}


def publish_or_verify(reports, outputs, verify):
    """Check every existing output first, then atomically publish each missing file."""
    pending = []
    for name, contents in outputs.items():
        path = reports / name
        if verify or path.exists() or path.is_symlink():
            if regular_file(path).read_bytes() != contents:
                raise ValueError(f"rescored {name} differs byte-for-byte")
        else:
            pending.append((path, contents))
    for path, contents in pending:
        atomic_write(path, contents)


def read_phase1_seal(context, digest):
    results = context.root / "results"
    sealed = json.loads(checked_bytes(results / "phase1_readonly.json", digest))
    if ((sealed["schema"], sealed["blind_sha256"], sealed["config_sha256"])
            != (1, context.digest, context.config_sha256)):
        raise ValueError("Phase 1 seal context mismatch")
    verify_pooled(context, sealed["pooled"], results)
    return sealed


def phase1_receipt(context, digest, summary_bytes, eta):
    return json_bytes({"schema": 1, "phase1_sha256": digest, "blind_sha256": context.digest,
                       "config_sha256": context.config_sha256, "summary_sha256": sha256(summary_bytes).hexdigest(),
                       "eta_dec": eta})


def read_verified_phase1(context, digest):
    """Check replay evidence and the blind seal without decoding label-derived outputs."""
    sealed = read_phase1_seal(context, digest)
    reports = context.root / "reports"
    receipt_path = reports / "phase1_d1_gate.json"
    if not receipt_path.exists():
        raise ValueError("Phase 1 independent --verify receipt is required")
    receipt = json.loads(regular_file(receipt_path).read_bytes())
    expected = 1, digest, context.digest, context.config_sha256
    actual = tuple(receipt[key] for key in ("schema", "phase1_sha256", "blind_sha256", "config_sha256"))
    if actual != expected:
        raise ValueError("Phase 1 independent verification receipt context mismatch")
    if sha256_file(reports / "phase1_summary.json") != receipt["summary_sha256"]:
        raise ValueError("Phase 1 summary SHA-256 mismatch after independent verification")
    eta = sealed["D1"]["eta_dec"]
    if type(eta) not in (int, float) or not 0 <= eta <= 1 or eta != receipt["eta_dec"]:
        raise ValueError("invalid D1 eta_dec or disagreement with the verified Phase 1 seal")
    if context.config["phase2_pilot"]["e3_trigger_eta_dec_threshold"] != E3_THRESHOLD:
        raise ValueError("the registered E3 threshold must equal 0.10")
    return eta, receipt
