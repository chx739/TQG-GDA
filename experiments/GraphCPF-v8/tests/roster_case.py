"""Synthetic only. Exercise the real Landlock sandbox in forked shard workers."""

from pathlib import Path
import sys
import workflow
from workflow import Workflow, one
from common import D, read, encode, blob, sha, require, load, digest
from geometry import fixture


def forbidden(*args, **kw):
    raise AssertionError("label reader reached")


def run(root):
    flow = Workflow(root / "receipt", "cpu")
    flow.execute("init")
    flow.execute("prepare-graphs")
    flow.restore("prepare-source")
    p = flow.receipt("prepare-graphs")
    original = p.read_bytes()
    forged = read(p)
    forged["data"]["probes"][0]["allowed"] += 1
    p.write_bytes(encode(forged))
    try:
        flow.restore("prepare-source")
    except ValueError as err:
        require(str(err) == "receipt drift prepare-graphs")
    else:
        raise AssertionError("replaced tip accepted")
    p.write_bytes(original)
    flow.restore("prepare-source")
    workflow.read_labels = forbidden
    for s in D:
        (flow.work / f"shard{s}").mkdir(mode=0o700)
        key = f"graphs{s}/graphs.pt"
        path = flow.work / key
        data = load(path)
        original = path.read_bytes()
        for kind in ["domain", "order"]:
            ids = fixture((s + 1) % 4)["ids"] if kind == "domain" else fixture(s)["ids"][::-1]
            path.write_bytes(blob(dict(data, ids=ids)))
            flow.files[key] = digest(path)
            flow.ids[s] = ids

            # Even agreeing, substituted preparation records cannot choose
            # the authorized roster. Run under the actual shard whitelist.
            def check():
                try:
                    flow.shard_job(s)
                except ValueError as err:
                    return str(err)
                raise AssertionError("accepted bad roster")

            require(one(f"reject M{s} {kind}", check) == "unregistered source graph order")
            require(not (flow.work / f"shard{s}/labels").exists())
        path.write_bytes(original)
        flow.files[key] = sha(original)
        flow.ids[s] = fixture(s)["ids"]


if __name__ == "__main__":
    run(Path(sys.argv[1]))
