"""The gzip reader and the recipient run in separate Landlock processes."""

import gzip
import hashlib
import json

import numpy as np

from inputs11 import dataset, domain_ids, label_path, regular, require


def _packet(domain, ids, y):
    return json.dumps(
        dict(dataset="molhiv", domain=domain, ids=ids.tolist(), y=y), separators=(",", ":"), allow_nan=False
    ).encode()


def trusted_records(cfg, repo, raw_root, domain):
    """Service only. Keep just one authorized roster, in original index order."""
    require(dataset(cfg) == "molhiv", "expected molhiv")
    ids = domain_ids(cfg, repo, domain)
    positions = {int(gid): i for i, gid in enumerate(ids)}
    y = [None] * len(ids)
    total = sum(cfg["domain_counts"])
    with regular(label_path(cfg, raw_root)) as raw, gzip.GzipFile(fileobj=raw, mode="rb") as stream:
        for gid in range(total):
            row = stream.readline(4)
            require(row in (b"0\n", b"1\n"), "compressed record encoding")
            if gid in positions:
                y[positions[gid]] = int(row)
        require(not stream.read(1), "extra compressed record")
    require(None not in y, "incomplete authorized roster")
    return _packet(domain, ids, y)


def accept_records(cfg, repo, domain, packet_bytes, expected_sha256):
    """Recipient only. The expected digest must come from the external service receipt."""
    require(dataset(cfg) == "molhiv", "expected molhiv")
    require(hashlib.sha256(packet_bytes).hexdigest() == expected_sha256, "service digest")
    ids = domain_ids(cfg, repo, domain)
    y = json.loads(packet_bytes)["y"]
    require(
        type(y) is list and len(y) == len(ids) and all(type(v) is int and v in (0, 1) for v in y),
        "invalid service classes",
    )
    require(packet_bytes == _packet(domain, ids, y), "service identity or order")
    return np.asarray(y, dtype=np.int64)
