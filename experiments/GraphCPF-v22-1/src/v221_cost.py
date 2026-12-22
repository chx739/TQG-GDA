"""Private, single-writer JSONL per attempt. Only aggregate counters leave the role."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
import time

from v221_approval import digest, encode, need

_parent = ContextVar("cost_parent", default=None)


def _path(attempt):
    name = attempt["attempt_id"]
    need(re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and name != attempt.get("prior_attempt"),
         "invalid attempt identity")
    return Path(attempt["ledger_dir"]) / (name + ".jsonl")


def _append(path, row, first=False):
    with path.open("xb" if first else "ab") as stream:
        stream.write(encode(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _event(device):
    if str(device).startswith("cuda"):
        import torch
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event


@contextmanager
def stage(attempt, name, device="cpu", **keys):
    """GPU event interval on the active stream, not busy-kernel time or device utilization."""
    counts = Counter()
    if attempt is None:
        yield counts
        return
    path = _path(attempt)
    scope = {k: attempt[k] for k in ("run_id", "dataset", "source", "seed")}
    scope.update(target=attempt.get("target"), stage=name, **keys)
    work_id = digest(encode(scope))
    parent = _parent.get()
    frame = dict(child_seconds=0.)
    row = dict(**scope, work_id=work_id, attempt_id=attempt["attempt_id"],
               prior_attempt=attempt.get("prior_attempt"), opened_ns=time.time_ns())
    # First stage claims the file exclusively. Nested or subsequent stages share it.
    _append(path, dict(row, status="open"), first=attempt.get("_started") != path)
    attempt["_started"] = path
    token = _parent.set(frame)
    start = time.monotonic()
    begin = elapsed = None
    error = None
    try:
        begin = _event(device)
        yield counts
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        try:
            if begin is not None:
                end = _event(device)
                end.synchronize()
                elapsed = begin.elapsed_time(end)
        except BaseException as exc:
            if error is None:
                error = type(exc).__name__
                raise
        finally:
            _parent.reset(token)
            wall = time.monotonic() - start
            if parent is not None:
                parent["child_seconds"] += wall
            if name == "write":
                wall -= frame["child_seconds"]
            _append(path, dict(work_id=work_id, stage=name, counts=dict(counts),
                               status="failed" if error else "completed", error=error,
                               wall_seconds=wall, gpu_stream_ms=elapsed))


def _merge(stages, name, item):
    entry = stages.setdefault(name, dict(completed=0, failed=0, open=0, wall_seconds=0.,
                                         gpu_stream_ms=None, counts={}))
    for k in ("completed", "failed", "open", "wall_seconds"):
        entry[k] += item.get(k, 0)
    if item.get("gpu_stream_ms") is not None:
        entry["gpu_stream_ms"] = (entry["gpu_stream_ms"] or 0.) + item["gpu_stream_ms"]
    for k, n in item.get("counts", {}).items():
        previous = entry["counts"].get(k, 0)
        entry["counts"][k] = max(previous, n) if k == "peak_bytes" else previous + n


def summary(attempt):
    raw = _path(attempt).read_bytes()
    stages, pending = {}, {}
    for line in raw.splitlines():
        event = json.loads(line)
        key = event["work_id"]
        if event["status"] == "open":
            pending[key] = event["stage"]
        else:
            need(pending.pop(key) == event["stage"], "unpaired stage")
            _merge(stages, event["stage"], {**event, event["status"]: 1})
    for name in pending.values():
        _merge(stages, name, {"open": 1})
    return dict(attempt_id=attempt["attempt_id"], prior_attempt=attempt.get("prior_attempt"),
                sha256=digest(raw), stages=stages)


def _unit(counter):
    if counter == "peak_bytes":
        return "maximum single-job GPU allocation in bytes"
    for suffix, unit in (("_bytes", "bytes"), ("_batches", "minibatch forwards"),
                         ("_solves", "optimizer invocations"), ("_hits", "cache hits"),
                         ("_calls", "engine calls"), ("parameters", "scalar parameters")):
        if counter.endswith(suffix):
            return unit
    return counter.replace("_", " ")


def aggregate(summaries, first_default):
    stages, manifest = {}, {}
    for item in summaries:
        key = item["attempt_id"]
        need(key not in manifest, "duplicate attempt")
        manifest[key] = [item["prior_attempt"], item["sha256"]]
        for name, totals in item["stages"].items():
            _merge(stages, name, totals)
    units = {k: _unit(k) for totals in stages.values() for k in totals["counts"]}
    units.update(completed="stages", failed="stages", open="stages", wall_seconds="seconds", gpu_stream_ms="CUDA active stream elapsed milliseconds")
    return dict(stages=stages, counter_units=units, h_fits=stages.get("H", {}).get("completed", 0),
                first_default=first_default, ledger_sha256=digest(encode(manifest)))
