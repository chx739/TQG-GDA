"""Synthetic credentials in temporary directories. Never authorize a production dispatch."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from v251_archive import baseline
from v251_design import CFG, DATASETS, REG, parent, put, sha
from v251_pipeline import check_auth, frozen


class Boundaries(unittest.TestCase):
    def test_reference_headers(self):
        for reg in REG.values():
            table = baseline(reg)
            self.assertEqual(set(table), {"DisRFM-E", "DisRFM-S", "DisRFM-H"})
            for values in table.values():
                self.assertEqual(len(values), 13)

    def test_review_scope(self):
        auth, _ = parent()
        spec = dict(snapshot="synthetic-not-a-production-snapshot", datasets=DATASETS,
                    primary_key="S01", versions={"fixture": "test"})
        args = argparse.Namespace(dataset=DATASETS[0], action="pilot", snapshot=None)
        with tempfile.TemporaryDirectory(dir="/root/autodl-tmp") as tmp, patch.dict(os.environ):
            path = Path(tmp) / "synthetic.json"
            doc = dict(spec, run_id="fixture", approval_id="fixture",
                       reviewer_session="read", author_sessions=["write"],
                       runner_session="runner", scorer_session="scorer",
                       coordinator_signoff="test-controller", user_run_auth="synthetic-only",
                       synthetic_tests="fixture", review_evidence="example:123",
                       authorized=True, verdict="PASS", allowed_actions=["pilot"],
                       hardware=CFG["hardware"], freeze_host=socket.gethostname(),
                       hosts=dict.fromkeys(DATASETS, socket.gethostname()))
            os.environ.update(V251_APPROVAL=str(path), V251_SESSION="runner",
                              V251_APPROVAL_SHA256=put(path, doc))
            with self.assertRaises(ValueError):
                check_auth(auth, spec, args)
            path.chmod(0o400)
            _, binding = check_auth(auth, spec, args)
            with self.assertRaises(ValueError):
                check_auth(auth, dict(spec, snapshot="stale"), args)
            with self.assertRaises(ValueError):
                check_auth(auth, dict(spec, versions={}), args)
            with self.assertRaises(ValueError):
                auth.approved(dict(doc, author_sessions=["read"]), spec, args.dataset, "pilot", "runner")
            args.action = "score"
            with self.assertRaises(ValueError):
                check_auth(auth, spec, args)
            os.environ["V251_APPROVAL_SHA256"] = "a"*64
            with self.assertRaises(ValueError):
                check_auth(auth, spec, args)
            args.blind_sha256 = None
            os.environ.pop("V251_RELEASE", None)
            with patch("v251_pipeline.originals", return_value={"synthetic": True}):
                with self.assertRaises(KeyError):
                    frozen(auth, args, binding)
                release = Path(tmp) / "release.json"
                put(release, dict(binding, global_freeze="b"*64, score_authorized=True))
                release.chmod(0o400)
                os.environ.update(V251_RELEASE=str(release), V251_RELEASE_SHA256=sha(release))
                with self.assertRaises(ValueError):
                    frozen(auth, args, binding)


    def test_automatic_handoff(self):
        auth, _ = parent()
        with tempfile.TemporaryDirectory(dir="/root/autodl-tmp") as tmp, patch.dict(os.environ):
            folder = Path(tmp)
            binding = dict(run_id="test", snapshot="fixture",
                           approval_sha256="fake", coordinator_signoff="ctrl")
            args = argparse.Namespace(root=folder, action="automatic", blind_sha256=None)
            (folder / "test").mkdir()
            blob = dict(fixture="joint")
            pin = put(folder / "test/global.json", blob)
            path = folder / "release.json"
            os.environ.update(V251_RELEASE=str(path),
                              V251_RELEASE_SHA256=put(path, dict(binding, global_freeze=pin,
                                                                  score_authorized=True)))
            path.chmod(0o400)
            with patch("v251_pipeline.originals", return_value=blob):
                self.assertEqual(frozen(auth, args, binding), (blob, pin))
                args.blind_sha256 = "bad"
                with self.assertRaises(ValueError):
                    frozen(auth, args, binding)
                args.action, args.blind_sha256 = "score", None
                with self.assertRaises(ValueError):
                    frozen(auth, args, binding)
                args.blind_sha256 = pin
                self.assertEqual(frozen(auth, args, binding), (blob, pin))
                (folder / "test/global.json").write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    frozen(auth, args, binding)

    def test_freeze_denials(self):
        subprocess.run([sys.executable, "-B", __file__, "--freeze-child"], check=True)

    def test_seal_coverage(self):
        from v251_design import digest, encode
        from v251_evidence import validate_seals
        from copy import deepcopy
        root = dict(hosts=dict.fromkeys(DATASETS, "test"), snapshot="s",
                    approval_sha256="a", run_id="fixture", coordinator_signoff="fixture")
        seals = {}
        for name in DATASETS:
            receipts = {"graphs.json": "0"*64}
            for s in CFG["domains"]:
                receipts[f"shard-{s}.json"] = "1"*64
                for seed in CFG["seeds"]:
                    receipts[f"fit-{s}-{seed}.json"] = "2"*64
                    for t in CFG["domains"]:
                        if s != t:
                            for kind in ("block", "negative"):
                                receipts[f"{kind}-{s}-{t}-{seed}.json"] = "3"*64
            seals[name] = dict(binding=dict(root, dataset=name, host="test"),
                               inputs="4"*64, pilot_pin="5"*64, audit={"denied": ["y"]},
                               receipts=receipts, keys=10140)
        def pins(items):
            return {k: digest(encode(v)) for k, v in items.items()}
        self.assertEqual(validate_seals(seals, pins(seals), root)["keys"], 60840)
        if sys.argv[1:] == ["--freeze-child"]:
            from v251_pipeline import freeze_only
            from v251_roles import dispatch
            from v251_design import read
            auth, tu = parent()
            with tempfile.TemporaryDirectory(dir="/root/autodl-tmp") as temp:
                folder = Path(temp)
                index = folder / "index.json"
                os.environ.update(V251_ORIGINALS=str(index),
                    V251_ORIGINALS_SHA256=put(index, dict(root, units=pins(seals))))
                index.chmod(0o400)
                source = folder / "seals"
                source.mkdir()
                for name in DATASETS:
                    put(source / f"{name}.json", seals[name])
                    for domain in range(4):
                        shard = folder / name / "shards" / str(domain)
                        shard.mkdir(parents=True)
                        (shard / "y").touch()
                labels = folder / "fake_labels"
                labels.touch()
                with patch.object(tu, "label_path", return_value=labels):
                    def coordinator(card):
                        freeze_only(auth, tu, argparse.Namespace(seals=source), root, folder)
                    dispatch(coordinator, [()])
                self.assertEqual(read(folder / "global.json")["original_seals"], pins(seals))
        bad = deepcopy(seals)
        del bad[DATASETS[0]]["receipts"]["negative-0-1-3405.json"]
        with self.assertRaises(ValueError):
            validate_seals(bad, pins(bad), root)
        with self.assertRaises(ValueError):
            validate_seals(seals, pins(bad), root)


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze-child"]:
        Boundaries().test_seal_coverage()
    else:
        unittest.main()
