import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .field import Field
from .geometry import Mesh, triangle_fraction
from .optimize import optimize
from .target import estimate_block, fit_grid


class TransportTest(unittest.TestCase):
    def test_frozen_spline_and_periodic_seam(self):
        x = np.arange(12) * 2 * np.pi / 12
        y = np.linspace(-1, 1, 9)
        values = np.sin(x[:, None]) * (1 + y[None, :] ** 2)
        field = Field.interpolate(
            ["a", "b"], [[0, 2 * np.pi], [-1, 1]], [True, False], values
        )
        nodes = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
        np.testing.assert_allclose(field.evaluate(nodes)[0], values, atol=3e-14)
        z = np.array(
            [[0.0, 0.21], [2 * np.pi, 0.21], [1.0, -2.0], [-0.41, 1.0], [0.4, 0.25]]
        )
        en, g = field.evaluate(z)
        np.testing.assert_allclose([en[0]], [en[1]], atol=1e-14)
        for k in range(2):
            delta = np.eye(2)[k] * 1e-6
            nd = (field.evaluate(z + delta)[0] - field.evaluate(z - delta)[0]) / 2e-6
            np.testing.assert_allclose(g[:, k], nd, atol=1e-5)
        self.assertEqual(g[2, 1], 0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bias.field"
            field.write(p)
            np.testing.assert_array_equal(
                Field.read(p).coefficients, field.coefficients
            )
        # Independent 1D cardinal spline evaluation uses scipy's separate implementation.
        ref = Field.interpolate(["b"], [[-1, 1]], [False], np.cos(2 * y))
        p = np.linspace(-1, 1, 43)
        scipy_values = map_coordinates(
            np.cos(2 * y), [(p + 1) * 4], order=3, mode="mirror"
        )
        np.testing.assert_allclose(
            ref.evaluate(p[:, None])[0], scipy_values, atol=1e-13
        )

    def test_clipping_and_topology(self):
        self.assertAlmostEqual(
            float(triangle_fraction(np.array(-1.0), np.array(1.0), np.array(1.0))), 0.25
        )
        x, y = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9), indexing="ij")
        mesh = Mesh.build([[0, 1], [0, 1]], [False, False], x + y, domain=x + y - 1)
        self.assertAlmostEqual(mesh.volume.sum(), 0.5)
        md = Mesh.build(
            [[0, 1]],
            [False],
            np.zeros(9),
            domain=0.1 - np.abs(np.linspace(0, 1, 9) - 0.5),
        )
        self.assertEqual(len(np.unique(md.component)), 2)
        with self.assertRaisesRegex(ValueError, "connected"):
            md.demand([0], [1])
        ring = Mesh.build([[0, 1]], [True], np.zeros(8))
        self.assertTrue(any(set(e) == {0, 7} for e in ring.edges))
        line = Mesh.build(
            [[-1.5, 1.5]], [False], (1 - np.linspace(-1.5, 1.5, 101) ** 2) ** 2
        )
        depth, _, _, height = line.basins(0.5)[0]
        self.assertAlmostEqual(height, 1, delta=0.005)
        self.assertAlmostEqual(depth, 1, delta=0.008)

    def test_series_parallel_and_ess(self):
        line = Mesh.build([[0, 1]], [False], np.zeros(9))
        b = np.zeros(8)
        b[0] = 1
        b[-1] = -1
        pi = np.full(8, 0.125)
        m, flow, info = optimize(line, b, pi)
        expected = np.sqrt(np.r_[0.5, np.ones(6), 0.5])
        expected /= expected.sum()
        np.testing.assert_allclose(m, expected, rtol=2e-8)
        np.testing.assert_allclose(flow, 1, atol=1e-12)
        tight, _, _ = optimize(line, b, pi, eta=1.0)
        np.testing.assert_allclose(tight, pi)
        torus = Mesh.build([[0, 1]], [True], np.zeros(8))
        b[-1] = 0
        b[4] = -1
        _, flow, info = optimize(torus, b, pi)
        np.testing.assert_allclose(np.abs(flow), 0.5, atol=1e-12)
        self.assertLess(info["flow_residual"], 1e-12)

    def test_frozen_weights_and_block_gauge(self):
        rng = np.random.default_rng(71933)
        s = rng.normal(size=(300, 1))
        lw = s[:, 0] / 4
        args = (s, lw, [[-2.0, 2.0]], [23], [False])
        phi, info, counts = estimate_block(*args)
        other = estimate_block(s, lw + 137.0, *args[2:])[0]
        np.testing.assert_allclose(phi, other, atol=3e-14)
        self.assertAlmostEqual(counts["counts"].sum(), info["calibration_frames"])
        f, meta, state = fit_grid(
            ["x"], [[-2.0, 2.0]], [False], phi, 1.0, source=[-1], sink=[1]
        )
        self.assertLess(meta["flow_residual"], 1e-7)
        energy = f.evaluate(state["cell_center"])[0]
        unbiased = state["applied_mass"] * np.exp(energy)
        np.testing.assert_allclose(unbiased / unbiased.sum(), state["pi"], atol=4e-15)

    def test_unresolved_subcell_and_periodic_saddle(self):
        domain = -np.ones((5, 5))
        domain[1, 1] = 1
        domain[2, 2] = 1
        with self.assertRaisesRegex(ValueError, "Disconnected pieces"):
            Mesh.build([[0, 1], [0, 1]], [False, False], np.zeros_like(domain), domain)
        errors = []
        for n in (32, 64, 128):
            a = np.arange(n) * 2 * np.pi / n
            mesh = Mesh.build([[0, 2 * np.pi]], [True], np.sin(a) ** 2)
            depth, _, _, height = mesh.basins(0.5)[0]
            errors.append(abs(height - 1))
            self.assertAlmostEqual(depth, 1 - np.sin(2 * np.pi / n) ** 2, places=12)
            self.assertAlmostEqual(
                height, 1 - 0.5 * np.sin(2 * np.pi / n) ** 2, places=12
            )
            self.assertEqual(len(mesh.basins(0.5)), 1)
        self.assertTrue(np.all(np.diff(errors) < 0))
        self.assertLess(errors[-1], 0.002)

    def test_damped_field_gauge_and_restore(self):
        x = np.linspace(-1, 1, 31)
        limits = [[-1, 1]]
        args = (["x"], limits, [False], 4 * (1 - 2 * x * x) ** 2, 1.0)
        f0, _, _ = fit_grid(*args, mode="flat")
        f1, _, _ = fit_grid(*args, source=[-0.7], sink=[0.7])
        mix = 0.35
        f, info, state = fit_grid(
            *args, source=[-0.7], sink=[0.7], previous=f0, mix=mix
        )
        e, g = f.evaluate(x[:, None])
        e0, g0 = f0.evaluate(x[:, None])
        e1, g1 = f1.evaluate(x[:, None])
        np.testing.assert_allclose(g, (1 - mix) * g0 + mix * g1, atol=1e-10)
        np.testing.assert_allclose(
            e - e[0], (1 - mix) * (e0 - e0[0]) + mix * (e1 - e1[0]), atol=1e-12
        )
        self.assertAlmostEqual(float(state["applied_mass"].sum()), 1.0)
        self.assertEqual(info["mix"], mix)
        with self.assertRaisesRegex(ValueError, "Damping requires"):
            fit_grid(*args, mode="flat", mix=0.5)
        bad = Field(["other"], limits, [False], f0.coefficients)
        with self.assertRaisesRegex(ValueError, "axes differ"):
            fit_grid(*args, mode="flat", previous=bad, mix=0.5)

    def test_local_prior_retains_observed_rare_mass(self):
        data = np.repeat([[-0.75], [0.75]], 200, axis=0)
        logw = np.repeat([0.0, -35.0], 200)
        args = (data, logw, [[-1.0, 1.0]], [65], [False])
        global_phi = estimate_block(*args)[0]
        local_phi = estimate_block(*args, prior="local")[0]
        self.assertAlmostEqual(local_phi[56] - local_phi[8], 35.0, places=12)
        self.assertLess(global_phi[56] - global_phi[8], 10.0)
        other = estimate_block(data, logw + 70, *args[2:], prior="local")[0]
        np.testing.assert_allclose(local_phi, other, atol=1e-12)

    def test_cli_receipt_and_failures(self):
        import hashlib
        import json
        from unittest.mock import patch

        from .__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "surface.npz"
            out = root / "f.field"
            state = root / "state.npz"
            np.savez(
                inp,
                names=["s"],
                limits=[[-1, 1]],
                periodic=[False],
                phi=np.zeros(9),
                kbt=1.0,
            )
            with patch("sys.argv", ["tges", str(inp), str(out), "--state", str(state)]):
                main()
            meta = json.loads(Path(str(out) + ".json").read_text())
            for file, key in [(inp, "input"), (out, "field"), (state, "state")]:
                self.assertEqual(
                    hashlib.sha256(file.read_bytes()).hexdigest(), meta[key + "_sha256"]
                )
            with np.load(state, allow_pickle=False) as st:
                np.testing.assert_array_equal(
                    st["coefficients"], Field.read(out).coefficients
                )
            for text in (
                "TGES 7 1",
                "TGES 1 1\ns -1 1 4 0\n0\n0",
                "TGES 1 1\ns -1 1 4 0\n0\n0\n0\nnan",
            ):
                out.write_text(text + "\n")
                with self.assertRaises(ValueError):
                    Field.read(out)


if __name__ == "__main__":
    unittest.main()
