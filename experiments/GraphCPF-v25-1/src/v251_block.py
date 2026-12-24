"""Only logits and blind aggregate diagnostics enter prediction blocks."""
import gzip
import json
import math

from v251_design import encode, keys, need


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return value


def save_block(path, item):
    with path.open("xb") as stream:
        stream.write(gzip.compress(encode(item), compresslevel=3, mtime=0))


def load_block(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def vectors(pred, names, n):
    need(set(pred) == set(names), "incomplete or unexpected prediction roster")
    for key, row in pred.items():
        need(isinstance(row, list) and len(row) == n
             and all(type(v) in (int, float) and math.isfinite(v) for v in row),
             f"malformed vector {key}")


def validate(block, cfg, grid, job, ids):
    need(set(block) == {"identity", "ids", "pred", "diagnostics", "curves", "source_cost", "cost"},
         "block schema")
    need(block["identity"] == job and block["ids"] == ids and len(ids) == len(set(ids)), "input order")
    names = keys(cfg, grid)
    vectors(block["pred"], names, len(ids))
    need(set(block["diagnostics"]) == set(names) and block["cost"] and block["source_cost"]
         and [r["epoch"] for r in block["curves"]] == [1, 25, 50, 75], "missing diagnostic evidence")
    encode(block)


def validate_neg(item, cfg, identity, ids, pins):
    need(set(item) == {"identity", "ids", "parents", "wrong"} and item["identity"] == identity
         and item["ids"] == ids and item["parents"] == pins, "negative control binding")
    other = {str(i) for i in cfg["domains"] if i not in (identity["s"], identity["t"])}
    need(set(item["wrong"]) == set(pins) == other and len(other) == 2, "wrong-domain coverage")
    for pred in item["wrong"].values():
        vectors(pred, cfg["wrong"], len(ids))
