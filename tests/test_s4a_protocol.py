from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from cela.artifacts import digest, read_json, write_json
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import protocol, runner


class ProtocolTest(unittest.TestCase):
    def test_registered_job_matrix(self):
        p = protocol.plan()
        source = list(runner.cells(p, "source"))
        target = list(runner.cells(p, "target"))
        self.assertEqual((len(set(source)), len(set(target))), (50, 90))
        weights = {arm["id"]: arm["new_seeds"] for arm in p["arms"]}
        self.assertEqual(sum(seed in weights[arm] for _, seed, arm in source), 18)
        self.assertEqual(sum(arm != "cela_lambda1" for _, _, arm, _ in target), 60)
        self.assertEqual({t for *_, t in target}, {0, 2, 3})
        self.assertEqual(p["expected"]["H_predictions"], 0)

    def test_a_views_require_complete_seal_and_drop_every_h_span(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {"design": {"settings": ["s"], "seeds": [7], "A_graphs_per_setting_target": {"2": 2}},
                    "arms": [{"id": "cela_lambda0", "new_seeds": [7]}]}
            run = root / "run"
            unit = protocol.source_dir(run, "s", 7, "cela_lambda0")
            checkpoint = unit / "cela/source.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"source checkpoint")
            receipt = unit / "receipt.json"
            write_json(receipt, {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)})
            write_json(run / "registration.json", {"test": "registered"})
            path = run / "source-decision.json"
            write_json(path, {"receipts": {str(receipt.relative_to(run)): digest(receipt)}})
            roles = {"A": [1, 3], "H": [2]}
            meta = root / "reference/target-manifest.json"
            write_json(meta, {"dataset": "fixture", "roles": roles, "tu_index": "index.json"})
            write_json(meta.parent / "index.json", {str(i): {"offset": i} for i in (1,2,3)})
            refs = ({}, {key: {"s/t2": value} for key,value in roles.items()})
            member = {"files": {"index.json": digest(meta.parent / "index.json")}}
            with (mock.patch.object(protocol, "plan", return_value=plan),
                  mock.patch.object(protocol, "references", return_value=refs),
                  mock.patch.object(protocol.inputs, "target", return_value={"data": {"manifest": str(meta)}}) as opened,
                  mock.patch.object(protocol.full_inputs, "_receipt", return_value=(meta.parent, member))):
                with self.assertRaises(FileNotFoundError):
                    protocol.a_inputs(run, "s", 2)
                opened.assert_not_called()
                protocol.release_A(run)
                self.assertEqual(protocol.check_source_seal(run, "s", 7, "cela_lambda0"), digest(path))
                cfg, ids = protocol.a_inputs(run, "s", 2)
                self.assertEqual(ids, ["1", "3"])
                view = Path(cfg["manifest"])
                self.assertEqual(read_json(view)["roles"], {"A": [1, 3]})
                self.assertEqual(set(read_json(view.parent / "tu-index.json")), set(ids))
                self.assertEqual(protocol.a_inputs(run, "s", 2), (cfg, ids))
                self.assertEqual(protocol.a_inputs(run, "s", 2, verify_only=True), (cfg, ids))
                (view.parent / "tu-index.json").write_text('{"2": {"offset": 2}}')
                with self.assertRaises(PermissionError):
                    protocol.a_inputs(run, "s", 2, verify_only=True)
                checkpoint.write_bytes(b"modified")
                with self.assertRaises(PermissionError):
                    protocol.check_source_members(run)
                path.write_text('{"receipts": {}}')
                with self.assertRaises(PermissionError):
                    protocol.a_inputs(run, "s", 2)


if __name__ == "__main__":
    unittest.main()
