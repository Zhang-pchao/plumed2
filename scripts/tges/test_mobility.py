"""Regression checks for scalar transport mobility and CLI state."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .__main__ import main
from .geometry import Mesh
from .optimize import optimize
from .target import fit_grid


class MobilityTest(unittest.TestCase):
    def test_series_solution_and_time_scaling(self):
        mesh = Mesh.build([[0, 1]], [False], np.zeros(17))
        demand = np.zeros(len(mesh.volume))
        demand[0], demand[-1] = 1, -1
        pi = np.full(len(demand), 1 / len(demand))
        mobility = np.geomspace(0.05, 1, len(mesh.edges))
        mass, flow, info = optimize(mesh, demand, pi, mobility=mobility, eta=0.01)
        resistance = 1 / (mesh.ordinary * mobility)
        score = np.r_[resistance, 0] + np.r_[0, resistance]
        expected = np.sqrt(score)
        expected /= expected.sum()
        np.testing.assert_allclose(mass, expected, rtol=1e-10)
        np.testing.assert_allclose(flow, 1, atol=1e-11)
        other, _, second = optimize(mesh, demand, pi, mobility=7 * mobility, eta=0.01)
        np.testing.assert_allclose(other, mass, atol=1e-12)
        self.assertAlmostEqual(second["resistance"] * 7, info["resistance"], places=9)

    def test_nodal_fields_and_invalid_inputs(self):
        x = np.linspace(-1, 1, 33)
        phi = 4 * (1 - x * x) ** 2
        args = (["q"], [[-1, 1]], [False], phi, 1.0)
        opts = {"source": [-0.9], "sink": [0.9]}
        old, _, _ = fit_grid(*args, **opts)
        constant, _, _ = fit_grid(*args, diffusivity=3.0, **opts)
        np.testing.assert_allclose(old.coefficients, constant.coefficients, atol=1e-10)
        mobility = np.where(x < 0, 0.1, 1.0)
        changed, info, state = fit_grid(*args, diffusivity=mobility, **opts)
        self.assertGreater(np.max(abs(changed.coefficients - old.coefficients)), 0.1)
        self.assertEqual(info["diffusivity_min"], 0.1)
        self.assertEqual(info["diffusivity_max"], 1.0)
        self.assertTrue(np.all(state["edge_diffusivity"] > 0))
        for bad in (-1.0, np.nan, np.zeros(33), np.ones(32)):
            with self.assertRaisesRegex(ValueError, "Diffusivity"):
                fit_grid(*args, diffusivity=bad, **opts)

    def test_cli_mobility_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, field, state = (
                root / "data.npz",
                root / "bias.field",
                root / "state.npz",
            )
            np.savez(
                source,
                names=["q"],
                limits=[[-1, 1]],
                periodic=[False],
                phi=np.zeros(17),
                kbt=1.0,
                diffusivity=np.linspace(0.1, 1, 17),
                source=[-0.9],
                sink=[0.9],
            )
            with patch(
                "sys.argv", ["tges", str(source), str(field), "--state", str(state)]
            ):
                main()
            meta = json.loads(Path(str(field) + ".json").read_text())
            self.assertLess(meta["diffusivity_min"], meta["diffusivity_max"])
            with np.load(state) as saved:
                np.testing.assert_array_equal(
                    saved["diffusivity"], np.linspace(0.1, 1, 17)
                )
                self.assertEqual(saved["edge_diffusivity"].shape, (15,))


if __name__ == "__main__":
    unittest.main()
