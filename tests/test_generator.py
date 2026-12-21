"""Geometry and plan regression tests, independent of Blender."""

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scribe.__main__ import ROOT, generate, rows
from scribe.geometry import make, reference


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = sorted((ROOT / "plans").glob("plan_??.csv"))
        cls.data = {r["seed"]: r for r in rows(cls.plans)}
        with (ROOT / "tests" / "geometry_sha256.csv").open() as stream:
            cls.hashes = dict(csv.reader(stream))

    def test_population(self):
        self.assertEqual(len(self.data), 10000)
        self.assertEqual(set(self.data), set(self.hashes))
        self.assertEqual(len(self.plans), 10)
        for plan in self.plans:
            group = list(rows([plan]))
            self.assertEqual(
                Counter(r["split"] for r in group),
                dict(train=800, validation=100, test=100),
            )
            self.assertEqual(
                Counter(int(r["bracket"]) for r in group),
                {i: 100 for i in range(1, 11)},
            )
            for target in ["0", "5000"]:
                self.assertEqual(sum(r["mean_um"] == target for r in group), 10)

    def test_controls_and_clipping(self):
        for seed, expected in [("343053", 0), ("342742", 0.06), ("348089", 5)]:
            with self.subTest(seed=seed):
                g = make(self.data[seed])
                ref = reference(g)
                self.assertEqual(ref["reference_mm"], expected)
                self.assertAlmostEqual(
                    ref["net_corrosion_mm2"], 2 * ref["length_mm"] * expected
                )
                if seed == "342742":
                    self.assertEqual(ref["length_mm"], 111.5)
                    self.assertEqual(ref["area_mm2"]["scribe"], 100.23783)
                    self.assertEqual(ref["area_mm2"]["footprint"], 113.61783)
                    self.assertGreater(ref["excluded_ends_mm2"], 0)
                if expected == 0:
                    self.assertEqual(g["footprint"], g["scribe"])

    def test_resume_and_tamper_detection(self):
        row = self.data["342742"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            generate(row, path)
            folder = path / row["seed"]
            data = (folder / "geometry.json").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), self.hashes[row["seed"]])
            self.assertEqual(generate(row, path, resume=True), "already verified")
            with self.assertRaises(FileExistsError):
                generate(row, path)
            (folder / "reference.json").write_text(json.dumps({}))
            with self.assertRaises(FileExistsError):
                generate(row, path, resume=True)

    def test_custom_plan(self):
        row = dict(
            self.data["342742"],
            seed="900001",
            mean_um="1350",
            family="broad",
            colour="custom",
        )
        self.assertEqual(reference(make(row))["reference_mm"], 1.35)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "duplicate.csv"
            with p.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows([row, row])
            with self.assertRaises(ValueError):
                list(rows([p]))
