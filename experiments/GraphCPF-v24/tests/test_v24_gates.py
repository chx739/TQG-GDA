"""Synthetic credentials in temporary directories. Never authorize a production dispatch."""
import argparse
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from v24_archive import baseline
from v24_design import DATASETS, REG, parent, put, sha
from v24_pipeline import check_auth, frozen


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
                       hosts=dict.fromkeys(DATASETS, socket.gethostname()))
            os.environ.update(V24_APPROVAL=str(path), V24_SESSION="runner",
                              V24_APPROVAL_SHA256=put(path, doc))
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
            os.environ["V24_APPROVAL_SHA256"] = "a"*64
            with self.assertRaises(ValueError):
                check_auth(auth, spec, args)
            args.blind_sha256 = None
            os.environ.pop("V24_RELEASE", None)
            with patch("v24_pipeline.originals", return_value={"synthetic": True}):
                with self.assertRaises(KeyError):
                    frozen(auth, args, binding)
                release = Path(tmp) / "release.json"
                put(release, dict(binding, global_freeze="b"*64, score_authorized=True))
                release.chmod(0o400)
                os.environ.update(V24_RELEASE=str(release), V24_RELEASE_SHA256=sha(release))
                with self.assertRaises(ValueError):
                    frozen(auth, args, binding)


if __name__ == "__main__":
    unittest.main()
