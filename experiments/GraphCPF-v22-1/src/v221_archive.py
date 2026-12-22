"""V22.1 local verified projection and controller-only archive construction (stdlib)."""
import hashlib
import itertools
import json
from pathlib import Path
import re


def _need(valid, reason):
    if not valid:
        raise ValueError(reason)


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _sha(path):
    _need(path.resolve() == path and path.is_file(), f"missing or linked {path}")
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(chunk)
    return state.hexdigest()


def _read(path):
    _need(path.resolve() == path, f"linked {path}")
    return json.loads(path.read_bytes())


def _put(path, data):
    _need(path.resolve() == path, f"linked {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(data)


def _pin(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _snapshot(root, plan):
    """Rebuild the signed Linux map without depending on controller package versions."""
    repo = root.parents[1]
    paths = {repo / "scripts/experiment.py", root / "configs/plan.json"}
    for folder, pattern in (("src", "*.py"), ("tests", "*.py"), ("scripts", "*.sh")):
        paths.update((root / folder).rglob(pattern))
    for d in plan["datasets"]:
        path = root / "datasets" / d / "plan.json"
        paths.add(path)
        for rel, expected in _read(path)["pins"].items():
            file = repo / rel
            _need(file.is_relative_to(repo) and _sha(file) == expected, "archive snapshot pin")
            paths.add(file)
    files = {}
    for file in paths:
        files[file.relative_to(repo).as_posix()] = _sha(file)
        if file.suffix != ".npy":
            _need(b"\r" not in file.read_bytes(), "Linux LF snapshot required")
    return _digest(_encode(files))


def _approval(path, binding, plan):
    # The original protected launch credential remains external. This is evidence only.
    doc = _read(path)
    for field in ("approval_id", "snapshot", "run_id", "versions", "runner_session",
                  "coordinator_signoff", "host"):
        _need(doc[field] == binding[field], "approval mismatch " + field)
    _need(doc.get("prior_run_id") == binding.get("prior_run_id")
          and all(isinstance(doc[k], str) and doc[k].strip()
                  for k in ("user_run_auth", "synthetic_tests", "approval_id", "run_id"))
          and re.search(r"[^\s]+:\d+", doc["review_evidence"]), "approval evidence")
    _need(doc["datasets"] == plan["datasets"] and doc["primary_key"] == plan["primary_key"]
          and doc["verdict"] == "PASS" and doc["authorized"] is True
          and {"pilot", "blind", "freeze", "score", "verify", "automatic"} <= set(doc["allowed_actions"]),
          "approval scope")
    sessions = [*doc["author_sessions"], doc["runner_session"], doc["reviewer_session"],
                doc["scorer_session"], doc["coordinator_signoff"]]
    _need(doc["author_sessions"] and all(x.strip() for x in sessions)
          and len(set(x.strip().casefold() for x in sessions)) == len(sessions), "approval roles")


def _catalogs(plan, d):
    arms = list(plan["core_arms"])
    if d in plan["epoch_diagnostic"]["units"]:
        arms.extend(plan["epoch_diagnostic"]["outputs"])
    grid = plan["grid"]
    source = ("learning_rate", "weight_decay", "batch_size", "source_loss", "epoch")
    pairs = {}
    for vals in itertools.product(*grid.values()):
        cfg = dict(zip(grid, vals))
        baseline = _encode({k: cfg[k] for k in source}).decode()
        pairs[baseline] = baseline
        pairs[_encode(cfg).decode()] = baseline
    return {"core": sorted(arms), "grid": pairs}


# Only compact, prespecified aggregate score files are projected.
TABLES = {
    "results_aggregate.json": "results_aggregate.json",
    "adapt_curves.csv": "adapt_curves.csv",
    "core/directions.csv": "directions.csv",
    "core/summary.csv": "summary.csv",
    "core/paired_summary.csv": "paired_summary.csv",
    "core/paired_directions.csv": "paired_directions.csv",
    "diagnostic_manifest.json": "mechanism.json",
    "gates.csv": "gates.csv",
    "adapt_costs.csv": "adapt_costs.csv",
    "grid/distribution.json": "grid/distribution.json",
    "grid/interactions.csv": "grid/interactions.csv",
}
STATIC = {"approval.json", "release.json", "unit.json", "costs.json", "source_curves.csv",
          "freeze.json", "score_manifest.json", "score_receipt.json", "verification.json",
          "blind_manifest.json", "grid/blind_manifest.json", "verify_receipt.json",
          "grid/verify_receipt.json", "REPORT.md"}
REQUIRED = STATIC | set(TABLES.values())


def _producer(unit, plan, d, costs):
    jobs = list(itertools.product(plan["domains"], plan["seeds"]))
    fits = unit["fits"]
    _need(set(fits) == {f"{s}-{seed}" for s, seed in jobs}, "source roster")
    pins = sorted(((s, seed), fits[f"{s}-{seed}"]["sha256"]) for s, seed in jobs)
    _need(all(_pin(h) for _, h in pins) and unit["source_ready"] == _digest(_encode(pins)),
          "source ready")
    recipes = 1
    for axis in ("learning_rate", "weight_decay", "batch_size", "source_loss"):
        recipes *= len(plan["grid"][axis])
    blocks = {}
    cv = d in plan["epoch_diagnostic"]["units"]
    for (s, seed), h in pins:
        fit = fits[f"{s}-{seed}"]
        weights = fit["weights"]
        _need(fit["audit"] and set(weights) == set(map(str, range(recipes)))
              and _pin(fit["cost_sha256"]) and _pin(fit["h_sha256"])
              and fit["h_checkpoint"] == weights["0"][str(plan["defaults"]["epoch"])],
              "source checkpoint roster")
        _need((cv and fit["selected"] in plan["epoch_diagnostic"]["epochs"])
              or (not cv and fit["selected"] is None), "selection")
        for i, checkpoints in weights.items():
            epochs = set(plan["grid"]["epoch"])
            if i == "0" and cv:
                epochs.update(plan["epoch_diagnostic"]["epochs"])
            _need(set(checkpoints) == set(map(str, epochs)) and all(_pin(v) for v in checkpoints.values()),
                  "checkpoint coverage")
        for t in plan["domains"]:
            if s == t:
                continue
            name = f"{s}-{t}-{seed}.bin"
            row = unit["blocks"][name]
            _need(row["fit_sha256"] == h and _pin(row["block"]) and row["audit"]
                  and row["weights_sha256"] == _digest(_encode(weights))
                  and row["selected"] == fit["selected"] and _pin(row["receipt_sha256"])
                  and _pin(row["cost_sha256"]), "fit link")
            blocks[f"{d}/blocks/{name}"] = row["block"]
    _need(len(blocks) == len(unit["blocks"]) and unit["dataset"] == d and unit["host"] == unit["binding"]["host"]
          and unit["workers"] and unit["audit"] and unit["card"], "producer metadata")
    stages = costs["stages"]
    _need(stages["fit"]["completed"] == len(jobs) * recipes
          and stages["fold"]["completed"] == len(jobs) * plan["epoch_diagnostic"]["folds"]
          and all(not (row["failed"] or row["open"]) for row in stages.values())
          and all(k in costs["counter_units"] for row in stages.values() for k in row["counts"]),
          "incomplete cost ledger")
    _need(costs["h_fits"] == costs["stages"]["H"]["completed"] == len(jobs)
          and costs["counter_units"] and costs["first_default"] and _pin(costs["ledger_sha256"]),
          "cost coverage")
    return blocks


def _validate(folder, plan, d):
    pins = {rel: _sha(folder / rel) for rel in REQUIRED}
    unit = _read(folder / "unit.json")
    binding = unit["binding"]
    frozen = _read(folder / "freeze.json")
    release = _read(folder / "release.json")
    seals = release["freezes"]
    evidence = dict(binding, units=seals)
    _need(set(seals) == set(plan["datasets"]) and all(_pin(v) for v in seals.values())
          and len(set(seals.values())) == len(seals) and seals[d] == pins["unit.json"]
          and release["global_sha256"] == pins["freeze.json"] and frozen["binding"] == evidence
          and frozen["plan_sha256"] == _digest(_encode(plan)), "global freeze")
    for field in ("run_id", "snapshot", "approval_sha256", "coordinator_signoff"):
        _need(release[field] == binding[field], "release mismatch " + field)
    _need(binding["approval_sha256"] == pins["approval.json"] and _pin(binding["snapshot"]),
          "approval digest")
    _need(unit["costs"] == pins["costs.json"] and unit["source_curves"] == pins["source_curves.csv"],
          "producer aggregates")
    blocks = _producer(unit, plan, d, _read(folder / "costs.json"))
    score = _read(folder / "score_manifest.json")
    _need(score["freeze"] == pins["freeze.json"], "score freeze")
    for src, rel in TABLES.items():
        _need(score["files"][f"{d}/{src}"] == pins[rel], "score file " + rel)
    for name in ("summary.csv", "paired_summary.csv", "directions.csv", "paired_directions.csv",
                 "seeds.csv", "axis_pairs.csv"):
        _need(_pin(score["files"][f"{d}/grid/{name}"]), "local grid evidence")
    _need(_pin(score["files"]["grid_deltas.csv"]) and _pin(score["files"]["common_improvement.json"]),
          "joint search files")
    _need(_read(folder / "results_aggregate.json")["primary_key"] == plan["primary_key"],
          "primary method")
    manifests = frozen["manifests"]
    _need(set(manifests) == {f"{x}/{f}/blind_manifest.json" for x in plan["datasets"]
                             for f in ("core", "grid")}
          and all(_pin(v) for v in manifests.values())
          and len(set(manifests.values())) == len(manifests), "family inventory")
    catalogs = _catalogs(plan, d)
    results = []
    for rel, verified in (("score_receipt.json", False), ("verification.json", True)):
        receipt = _read(folder / rel)
        result = receipt["result"]
        _need(receipt["release_sha256"] == pins["release.json"] and receipt["audit"]
              and result["freeze"] == pins["freeze.json"] and result["rescored"] is verified
              and result["score_sha256"] == pins["score_manifest.json"]
              and set(result["families"]) == {k.replace("blind_manifest", "verify_receipt")
                                              for k in manifests}, "phase receipt " + rel)
        for relpath, pin in manifests.items():
            dataset, family, _ = relpath.split("/")
            width = len(catalogs["grid"]) if family == "grid" else len(plan["core_arms"])
            if family == "core" and dataset in plan["epoch_diagnostic"]["units"]:
                width += len(plan["epoch_diagnostic"]["outputs"])
            check = dict(dataset=dataset, family=family, primary_key=plan["primary_key"], run=evidence,
                         units=len(blocks), predictions=len(blocks) * width, blind_manifest_sha256=pin,
                         freeze=pins["freeze.json"], score_sha256=pins["score_manifest.json"],
                         rescored=verified)
            row = result["families"][relpath.replace("blind_manifest", "verify_receipt")]
            _need(_encode(row) == _encode(check), "receipt coverage " + family)
        results.append(result)
    counts = {}
    for family, keys in catalogs.items():
        prefix = "" if family == "core" else "grid/"
        name = prefix + "blind_manifest.json"
        manifest = _read(folder / name)
        expected = len(keys) * len(blocks)
        counts[family] = expected
        _need(manifests[f"{d}/{family}/blind_manifest.json"] == pins[name]
              and manifest["dataset"] == d and manifest["family"] == family
              and manifest["run"] == evidence and manifest["primary_key"] == plan["primary_key"]
              and manifest["keys_sha256"] == _digest(_encode(keys))
              and manifest["keys_per_unit"] == len(keys) and manifest["count"] == expected
              and manifest["adapt_curves_sha256"] == pins["adapt_curves.csv"]
              and {k: v["sha256"] for k, v in manifest["blocks"].items()} == blocks,
              "manifest coverage " + family)
        check = results[-1]["families"][f"{d}/{family}/verify_receipt.json"]
        _need(_encode(_read(folder / (prefix + "verify_receipt.json"))) == _encode(check),
              "independent receipt " + family)
    _approval(folder / "approval.json", binding, plan)
    return dict(dataset=d, primary_key=plan["primary_key"], binding=binding, files=pins,
                source_ready=unit["source_ready"], unit_seal=pins["unit.json"],
                freeze=pins["freeze.json"], score_sha256=pins["score_manifest.json"],
                units=len(blocks), predictions=counts["core"], grid_predictions=counts["grid"],
                blind_sha256=pins["blind_manifest.json"], grid_sha256=pins["grid/blind_manifest.json"])


def _log(diag):
    tail = f"{diag['blind_sha256']} units={diag['units']} predictions={diag['predictions']}"
    return (f"SOURCE READY {diag['source_ready']}\nUNIT SEALED {diag['dataset']} {diag['unit_seal']}\n"
            f"GLOBAL FREEZE {diag['freeze']}\nBLIND FREEZE {diag['blind_sha256']}\n"
            f"SCORED {tail}\nINDEPENDENT VERIFY {tail} rescored=True\n").encode()


def project(root, base, d, binding, release, approval_path):
    """Called inside the confined projection role after the pipeline authorizes handoff."""
    plan = _read(root / "configs/plan.json")
    _need(d in plan["datasets"], "unknown dataset")
    folder = root / "reports" / d
    producer = base / "exports" / d
    scores = base / "score/out"
    blind = base / "freeze/blind"
    score_pin = _sha(scores / "score_manifest.json")
    verified = _read(base / "verify/receipt")
    result = verified["result"]
    _need(_sha(approval_path) == binding["approval_sha256"]
          and _sha(producer / "unit.json") == release["freezes"][d]
          and _read(producer / "unit.json")["binding"] == binding
          and _sha(blind / "freeze.json") == release["global_sha256"] == result["freeze"]
          and result["rescored"] is True and result["score_sha256"] == score_pin
          and verified["release_sha256"] == _digest(_encode(release)), "verified handoff")
    _approval(approval_path, binding, plan)
    files = _read(scores / "score_manifest.json")["files"]
    sources = {"approval.json": approval_path, "unit.json": producer / "unit.json",
               "source_curves.csv": producer / "source_curves.csv", "costs.json": producer / "costs.json",
               "freeze.json": blind / "freeze.json", "score_manifest.json": scores / "score_manifest.json",
               "score_receipt.json": base / "score/receipt", "verification.json": base / "verify/receipt"}
    for family, prefix in (("core", ""), ("grid", "grid/")):
        sources[prefix + "blind_manifest.json"] = blind / d / family / "blind_manifest.json"
        sources[prefix + "verify_receipt.json"] = base / "verify" / d / family / "verify_receipt.json"
    for rel in ("grid_deltas.csv", "common_improvement.json", f"{d}/grid/summary.csv",
                f"{d}/grid/paired_summary.csv", f"{d}/grid/axis_pairs.csv"):
        _need(_sha(scores / rel) == files[rel], "local grid analysis " + rel)
    for src, rel in TABLES.items():
        path = scores / d / src
        _need(_sha(path) == files[f"{d}/{src}"], "changed projection source")
        sources[rel] = path
    for rel, path in sources.items():
        _need(path.resolve() == path, "projection link")
        _put(folder / rel, path.read_bytes())
    _put(folder / "release.json", _encode(release))
    _put(folder / "REPORT.md", (f"# {d} · development\n\nPrimary contrast C minus matched A. "
         "See results_aggregate.json, paired_summary.csv and grid/distribution.json. "
         "Stage totals in costs.json include source-only H once per fit. "
         "adapt_costs.csv attributes direction calls and reuse within these totals.\n").encode())
    diag = _validate(folder, plan, d)
    _put(folder / "diagnostic_manifest.json", _encode(diag))
    _put(root / "logs" / d / "run.log", _log(diag))
    return result


def _record(root, registration):
    plan = _read(root / "configs/plan.json")
    d = registration["dataset"]
    _need(d in plan["datasets"] and registration["primary_key"] == plan["primary_key"],
          "registration identity")
    folder = root / "reports" / d
    log = root / "logs" / d / "run.log"
    binding = _read(folder / "unit.json")["binding"]
    _need(_snapshot(root, plan) == binding["snapshot"], "stale Linux snapshot")
    diag = _validate(folder, plan, d)
    _need(diag["binding"] == binding, "changed producer binding")
    _need(_encode(_read(folder / "diagnostic_manifest.json")) == _encode(diag),
          "diagnostic inventory")
    _need(diag["units"] == registration["units"]
          and diag["predictions"] == registration["units"] * registration["outputs_per_unit"]
          and diag["grid_predictions"] == registration["evaluation"]["grid_family"]["expected_prediction_vectors"],
          "registration coverage")
    _need(log.read_bytes() == _log(diag), "milestone identity")
    analysis = folder / "ANALYSIS.md"
    _need(analysis.read_text(encoding="utf-8").strip(), "manual analysis required")
    return dict(reports=f"reports/{d}", log=f"logs/{d}/run.log", dataset=d,
                primary_key=diag["primary_key"], snapshot=binding["snapshot"], run_id=binding["run_id"],
                approval_sha256=binding["approval_sha256"], approval_id=binding["approval_id"],
                source_ready=diag["source_ready"], unit_seal=diag["unit_seal"], freeze=diag["freeze"],
                score_sha256=diag["score_sha256"], blind_sha256=diag["blind_sha256"],
                grid_sha256=diag["grid_sha256"], predictions=diag["predictions"],
                grid_predictions=diag["grid_predictions"], diagnostic_sha256=_sha(folder / "diagnostic_manifest.json"),
                files={p.relative_to(root).as_posix(): _sha(p) for p in (analysis, log)})


def create(root, dataset):
    """Controller call only after manual analysis and archive decision. Never overwrite."""
    plan = _read(root / "configs/plan.json")
    _need(dataset in plan["datasets"], "unregistered dataset")
    reg = _read(root / "datasets" / dataset / "plan.json")
    _need(reg["dataset"] == dataset, "dataset mismatch")
    record = _record(root, reg)
    _put(root / "reports" / dataset / "archive.json", _encode(record))
    return record


def check_archive(root, registration, record):
    _need(_encode(record) == _encode(_record(root, registration)), "V22.1 archive identity")
