#!/usr/bin/env python3
"""Run with python regtest/scripts/test_ksv_calibrate.py from the source root."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("ksv_calibrate",
                                            ROOT / "scripts/ksv_calibrate.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        identity = {key: "fixture" for key in (
            "chemical_signature", "hardware_signature", "runtime_signature",
            "input_sha256", "protocol")}
        def candidate(name, times):
            return dict(name=name, options={
                "BACKEND": "CPU" if name == "base" else "CUDA",
                "CERTIFICATE_SKIN": 0.2, "CERTIFICATE_RADIUS": 2.5},
                identity=identity.copy(), environment={"PLUMED_NUM_THREADS": 1},
                validation=dict(status="PASS", max_abs_cv_error=0,
                                max_abs_derivative_virial_error=0),
                trials=[dict(pair=i, ms_per_step=t)
                        for i, t in enumerate(times)])
        self.document = dict(schema=1, identity=identity, baseline="base",
                             candidates=[candidate("base", [2, 2.1, 1.9]),
                                         candidate("gpu", [1, 1.1, 0.9])])

    def test_consistent_gain(self):
        self.assertEqual(MODULE.choose(self.document)["selected"], "gpu")

    def test_noisy_gain_retains_baseline(self):
        for trial, value in zip(self.document["candidates"][1]["trials"],
                                [1.99, 2.05, 1.9]):
            trial["ms_per_step"] = value
        self.assertEqual(MODULE.choose(self.document)["selected"], "base")

    def test_reject_changed_physics_or_identity(self):
        for field in ("chemical_signature", "hardware_signature",
                      "runtime_signature", "protocol"):
            doc = copy.deepcopy(self.document)
            doc["candidates"][1]["identity"][field] = "changed"
            with self.assertRaises(ValueError):
                MODULE.choose(doc)
        self.document["candidates"][1]["options"]["KAPPA"] = 4
        with self.assertRaises(ValueError):
            MODULE.choose(self.document)

    def test_reject_invalid_numbers(self):
        for invalid in (0, -1, float("nan"), float("inf")):
            doc = copy.deepcopy(self.document)
            doc["candidates"][1]["trials"][0]["ms_per_step"] = invalid
            with self.assertRaises(ValueError):
                MODULE.choose(doc)

    def test_failed_accuracy_is_not_selected(self):
        self.document["candidates"][1]["validation"]["max_abs_cv_error"] = 1
        self.assertEqual(MODULE.choose(self.document)["selected"], "base")

    def test_matched_trials_required(self):
        self.document["candidates"][1]["trials"][0]["pair"] = 100
        with self.assertRaises(ValueError):
            MODULE.choose(self.document)

    def test_render_preserves_definition_and_comments(self):
        line = ("sa: VORONOI_COORDINATION KSV CENTERS=1 ASSIGNED=2 "
                "REFERENCE=1 KAPPA=3 BACKEND=CPU # keep\n")
        out = MODULE.render(line, {"BACKEND": "CUDA", "CERTIFICATE_SKIN": 0.2})
        self.assertIn("KAPPA=3", out)
        self.assertIn("# keep", out)
        self.assertNotIn("BACKEND=CPU", out)
        self.assertIn("BACKEND=CUDA", out)
        with self.assertRaises(ValueError):
            MODULE.render("sa: VORONOI_COORDINATION ...", {"BACKEND": "CPU"})


if __name__ == "__main__":
    unittest.main()
