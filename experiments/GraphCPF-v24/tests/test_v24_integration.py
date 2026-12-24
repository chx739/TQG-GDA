"""End-to-end synthetic production tests. Never load benchmark labels."""
import copy
import csv
import subprocess
import sys
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v24_block import endpoints, load_block, run_direction, save_block, validate
from v24_design import CFG, GRID, DATASETS, check_design, digest, encode, keys, put
from v24_evidence import compare_outputs, validate_seals


def toy(n, offset=0):
    graphs = []
    for j in range(offset, n + offset):
        v = j % 6 + 3
        edges = [(i, i+1) for i in range(v-1)]
        if j % 3:
            edges.append((0, v-1))
        graphs.append(dict(gid=j, nodes=[(j+i*i) % 5 for i in range(v)],
                           edges=edges, attr=[float(i-j%7) if j%2 else None for i in range(v)]))
    return graphs


def make_case(device="cpu", grid=GRID, schedule=(4, 2)):
    import torch
    from v24_gin import fit_source
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src, y, tgt = toy(24), np.arange(24) % 2, toy(12, 101)
    ck = fit_source(src, y, 3405, device=device, schedule=schedule)
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "model.pt"
        torch.save(ck, file)
        ck = torch.load(file, weights_only=True, map_location="cpu")
    identity = dict(dataset="fixture", seed=3405, s=0, t=1, run="toy", snapshot="test")
    return run_direction(ck, src, y, tgt, device, CFG, grid, identity)


class Integration(unittest.TestCase):
    def test_catalog(self):
        check_design(CFG, GRID)
        for idx in (0, 148, 166, 323):
            with self.assertRaises(ValueError):
                check_design(CFG, GRID[:idx]+GRID[idx+1:])
        rows = copy.deepcopy(GRID)
        rows[166]["student_alias"] = "S20"
        with self.assertRaises(ValueError):
            check_design(CFG, rows)
        rows = copy.deepcopy(GRID)
        rows[1] = rows[2]
        with self.assertRaises(ValueError):
            check_design(CFG, rows)

    def test_all_students(self):
        block = make_case()
        self.assertEqual(len(block["pred"]), 479)
        self.assertEqual(len(block["policies"]), 125)
        ids, gids = block["identity"], block["gids"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "block.gz"
            save_block(path, block)
            restored = load_block(path)
            validate(restored, CFG, GRID, ids, gids)
            # Reuse a single synthetic fixture to exercise the entire reporting
            # catalogue in two fresh interpreters, without any benchmark files.
            code = """
import sys
from pathlib import Path
import numpy as np
from v24_design import CFG, GRID
from v24_block import load_block
from v24_metrics import report
block = load_block(Path(sys.argv[1]))
cfg = dict(CFG, domains=[0,1], seeds=[3405])
cases = ((s, 1-s, 3405, (np.arange(12)+s) % 2, block) for s in (0,1))
report(Path(sys.argv[2]), cases, cfg, GRID)
"""
            for folder in ("score", "verify"):
                subprocess.run([sys.executable, "-B", "-c", code, str(path), str(path.parent / folder)],
                               check=True)
            files = compare_outputs(path.parent / "score", path.parent / "verify")
            self.assertIn("summary.csv", files)
            for name, rows in (("grid_summary", 324), ("grid_directions", 648), ("policy_summary", 108)):
                with (path.parent / "score" / (name + ".csv")).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), rows)
            for key in block["pred"]:
                self.assertEqual(restored["pred"][key].tobytes(), block["pred"][key].tobytes())
            with self.assertRaises(ValueError):
                validate(restored, CFG, GRID, ids, gids[::-1])
            with self.assertRaises(ValueError):
                validate(restored, CFG, GRID, dict(ids, s=2), gids)
            for k in ("G323", "T01:P100", "C01", "S07"):
                v = restored["pred"].pop(k)
                with self.assertRaises(ValueError):
                    validate(restored, CFG, GRID, ids, gids)
                restored["pred"][k] = v
            restored["policies"]["S01"]["w"][0] += 1
            with self.assertRaises(ValueError):
                validate(restored, CFG, GRID, ids, gids)

    @unittest.skipUnless(os.environ.get("V24_CUDA_SMOKE") == "1", "opt-in synthetic GPU check")
    def test_cuda(self):
        self.assertEqual(len(make_case("cuda:0", [GRID[0], GRID[148], GRID[166]])["pred"]), 53)

    def test_freeze(self):
        binding = dict(snapshot="a"*64, run_id="demo", approval_sha256="b"*64,
                       hosts=dict.fromkeys(DATASETS, "box"), coordinator_signoff="controller")
        recs = {"graphs.json": "0"*64}
        for s in CFG["domains"]:
            recs[f"shard-{s}.json"] = "0"*64
            for seed in CFG["seeds"]:
                recs[f"fit-{s}-{seed}.json"] = "0"*64
                for t in CFG["domains"]:
                    if t != s:
                        recs[f"block-{s}-{t}-{seed}.json"] = "0"*64
        seals = {d: dict(binding=dict(binding, host="box", dataset=d), receipts=recs, keys=28740,
                         audit=dict(denied=["x"]), inputs="c"*64, pilot_pin="d"*64)
                 for d in DATASETS}
        pins = {k: digest(encode(v)) for k, v in seals.items()}
        self.assertEqual(validate_seals(seals, pins, binding)["keys"], 172440)
        with self.assertRaises(ValueError):
            validate_seals(seals, pins, dict(binding, approval_sha256="c"*64))
        with self.assertRaises(ValueError):
            validate_seals(seals, {k: v for k, v in pins.items() if k != DATASETS[0]}, binding)
        seals[DATASETS[0]]["keys"] = 3060
        with self.assertRaises(ValueError):
            validate_seals(seals, pins, binding)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.mkdir()
            b.mkdir()
            for d in [a, b]:
                put(d/"score", {"x": 1})
            compare_outputs(a, b)
            (b/"score").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                compare_outputs(a, b)


if __name__ == "__main__":
    unittest.main()
