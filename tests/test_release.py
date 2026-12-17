"""Portable v0.84 contracts. No private data, network or installed models needed."""

import csv
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_pipeline
from pipeline import assets
from pipeline.inputs import check_crop
from pipeline.section import publish
from pipeline.training import arrays, partitions, manual_bank
from tools.check_public_tree import inspect
from tools.strict_app2_section import save


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_aliases_dispatch_identically(self):
        with patch("pipeline.section.run_section", return_value=0) as launch:
            for alias in ["0.84", "v0.84", "0.84c"]:
                self.assertEqual(run_pipeline.main([alias, "section", "--help"]), 0)
                launch.assert_called_with(["--help"])

    def test_check_before_loading(self):
        f = self.d / "model.pt"
        f.write_bytes(b"a")
        with patch.dict(os.environ, V084_MODELS=str(self.d)), patch.object(
            assets, "CHECKS", {f.name: assets.digest(f)}
        ):
            assets.verify()
            f.write_bytes(b"b")
            with self.assertRaises(ValueError):
                assets.verify()

    def test_crop_bounds(self):
        f = self.d / "test.v3draw"
        f.write_bytes(
            b"raw_image_stack_by_hpengL"
            + struct.pack("<H4I", 1, 3, 4, 5, 1)
            + bytes(60)
        )
        row = dict(
            cell_id="1",
            soma_x=2,
            soma_y=3,
            soma_z=4,
            original_x=22,
            original_y=11,
            original_z=4,
        )
        check_crop(f, row)
        with self.assertRaises(ValueError):
            check_crop(f, dict(row, soma_x=3))

    def test_publish_strictly_above_20_and_check_tampering(self):
        folder = self.d / "production/output/final"
        (folder / "swc").mkdir(parents=True)
        rows = []
        results = []
        for key, length in [("1", 20.0), ("2", 20.01)]:
            rows.append(
                dict(
                    id=key,
                    document="example",
                    spacing_xyz=[1] * 3,
                    scale=[1] * 3,
                    seed_um=[0] * 3,
                    offset=[0] * 3,
                )
            )
            f = folder / "swc" / (key + ".swc")
            f.write_text(f"1 1 0 0 0 1 -1\n2 3 {length} 0 0 1 1\n")
            results.append(
                dict(
                    id=key,
                    nodes=2,
                    length_um=length,
                    selected=length > 20,
                    um_per_swc_xyz=[1] * 3,
                    sha256=assets.digest(f),
                )
            )
        save(self.d / "input/cells.json", rows)
        save(folder / "audit.json", dict(cells=results))
        publish(self.d)
        self.assertEqual(
            [p.name for p in (self.d / "publish_20um_swc").iterdir()], ["2.swc"]
        )
        for name, n in [("metadata.csv", 2), ("metadata_1um.csv", 1)]:
            with (self.d / name).open(encoding="utf-8-sig") as src:
                self.assertEqual(len(list(csv.DictReader(src))), n)
        f.write_text("")
        with self.assertRaises(ValueError):
            publish(self.d)

    def test_ambiguous_sites_and_split_leakage(self):
        g, m = self.d / "graph", self.d / "model"
        save(g / "inputs.json", [dict(id="1"), dict(id="2")])
        np.savez(g / "graph.npz", xyz_um=[[2, 0, 0], [2, 1, 0], [2, 2, 0]])
        slots = np.full((3, 12), -1)
        slots[:, :2] = [0, 1]
        np.savez(g / "routes.npz", ids=slots)
        for name in ("graph_view", "continuity"):
            (m / name).mkdir(parents=True)
        np.save(m / "graph_view/features.npy", np.zeros((3, 12, 18)))
        np.savez(m / "continuity/features.npz", feats=np.zeros((3, 12, 13)))
        np.save(m / "lift_features.npy", np.zeros((3, 12, 5)))
        save(m / "mask_input_policy.json", {})
        refs = []
        for k, y in enumerate([0, 2], 1):
            f = self.d / f"{k}.swc"
            f.write_text(f"1 1 0 {y} 0 1 -1\n2 3 4 {y} 0 1 1\n")
            refs.append(dict(cell_id=k, manual_um=f.name))
        with patch("pipeline.training.validate_features"):
            manual_bank(self.d, refs, self.d, self.d / "bank")
        x, mask, y, owner = arrays(self.d / "bank")
        self.assertEqual(x.shape, (2, 12, 36))
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(owner, [1, 2])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            partitions(
                dict(train=[dict(bank="bank")], val=[], test_ids=[2]), self.d, self.d
            )

    def test_public_snapshot(self):
        for name, blob in [
            ("file.pt", b"a"),
            ("config.local.json", b"{}"),
            ("test.py", b"\0"),
            ("test.md", b"http://" + b".".join([b"10"] * 4)),
            ("test.py", b"/" + b"home" + b"/someone/private"),
        ]:
            self.assertTrue(list(inspect(name, blob)), name)
        self.assertEqual(list(inspect("config.example.json", b"{}")), [])
