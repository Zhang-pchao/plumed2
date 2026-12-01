"""Frozen tensor-product cardinal cubic splines shared with the TGES Action."""

import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import spline_filter1d


def write_atomic(path, content):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix="." + path.name, mode="w", delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(content)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class Field:
    def __init__(self, names, limits, periodic, coefficients):
        self.names = tuple(names)
        self.limits = np.asarray(limits, dtype=float)
        self.periodic = tuple(bool(x) for x in periodic)
        self.coefficients = np.asarray(coefficients, dtype=float)
        dim = self.coefficients.ndim
        if dim not in (1, 2) or dim != len(self.names) or dim != len(self.periodic):
            raise ValueError("A field needs one or two named axes")
        if len(set(self.names)) != dim or any(
            not isinstance(n, str) or not n or any(c.isspace() for c in n)
            for n in self.names
        ):
            raise ValueError("Field axis labels must be distinct single tokens")
        if self.limits.shape != (dim, 2) or not np.all(np.isfinite(self.limits)):
            raise ValueError("Invalid field bounds")
        if min(self.coefficients.shape) < 4 or np.any(
            self.limits[:, 1] <= self.limits[:, 0]
        ):
            raise ValueError("Each axis needs four nodes and positive width")
        if not np.isfinite(self.coefficients).all():
            raise ValueError("Nonfinite field coefficients")

    @classmethod
    def interpolate(cls, names, limits, periodic, values):
        coeff = np.array(values, dtype=float, copy=True)
        for axis, wraps in enumerate(periodic):
            coeff = spline_filter1d(
                coeff, order=3, axis=axis, mode="grid-wrap" if wraps else "mirror"
            )
        return cls(names, limits, periodic, coeff)

    def write(self, path):
        lines = [f"TGES 1 {len(self.names)}"]
        for name, (lo, hi), n, per in zip(
            self.names, self.limits, self.coefficients.shape, self.periodic
        ):
            lines.append(f"{name} {lo:.17g} {hi:.17g} {n} {int(per)}")
        lines.extend(f"{x:.17g}" for x in self.coefficients.flat)
        write_atomic(path, "\n".join(lines) + "\n")

    @classmethod
    def read(cls, path):
        with Path(path).open() as f:
            head = f.readline().split()
            if len(head) != 3 or head[:2] != ["TGES", "1"] or head[2] not in ("1", "2"):
                raise ValueError("Invalid TGES field header")
            axes = [f.readline().split() for _ in range(int(head[2]))]
            if any(len(a) != 5 or a[4] not in ("0", "1") for a in axes):
                raise ValueError("Invalid TGES axis")
            coeff = np.loadtxt(f, comments=None, ndmin=2)
            if coeff.shape[1] != 1:
                raise ValueError("Expected one spline coefficient per line")
        return cls(
            [a[0] for a in axes],
            [[float(a[1]), float(a[2])] for a in axes],
            [a[4] == "1" for a in axes],
            coeff.reshape(tuple(int(a[3]) for a in axes)),
        )

    def evaluate(self, points):
        """Return energy and its CV gradient for a batch shaped (..., dimension)."""
        points = np.asarray(points, dtype=float)
        if (
            points.ndim < 1
            or points.shape[-1] != len(self.names)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Invalid collective variable array")
        shape = points.shape[:-1]
        points = points.reshape(-1, len(self.names))
        stencils = []
        for k, ((lo, hi), n, per) in enumerate(
            zip(self.limits, self.coefficients.shape, self.periodic)
        ):
            v = points[:, k]
            inv = (n if per else n - 1) / (hi - lo)
            u = (v - lo) * inv
            u = u % n if per else u.clip(0, n - 1)
            j = np.floor(u).astype(int)
            t = u - j
            h = 1 - t
            weights = (
                np.array(
                    [
                        h**3,
                        3 * t**3 - 6 * t * t + 4,
                        -3 * t**3 + 3 * t * t + 3 * t + 1,
                        t**3,
                    ]
                )
                / 6
            )
            derivative = inv * np.array(
                [-0.5 * h * h, 1.5 * t * t - 2 * t, -1.5 * t * t + t + 0.5, 0.5 * t * t]
            )
            indices = j[None, :] + np.arange(-1, 3)[:, None]
            if per:
                indices %= n
            else:
                indices = np.where(indices < 0, -indices, indices)
                indices = np.where(indices >= n, 2 * (n - 1) - indices, indices)
                derivative[:, (v <= lo) | (v >= hi)] = 0
            stencils.append((indices, weights, derivative))
        energy = np.zeros(len(points))
        grad = np.zeros_like(points)
        ix, wx, gx = stencils[0]
        if len(stencils) == 1:
            energy = np.sum(self.coefficients[ix] * wx, axis=0)
            grad[:, 0] = np.sum(self.coefficients[ix] * gx, axis=0)
        else:
            iy, wy, gy = stencils[1]
            for i in range(4):
                c = self.coefficients[ix[i], iy]
                energy += wx[i] * np.sum(c * wy, axis=0)
                grad[:, 0] += gx[i] * np.sum(c * wy, axis=0)
                grad[:, 1] += wx[i] * np.sum(c * gy, axis=0)
        return energy.reshape(shape), grad.reshape((*shape, len(self.names)))
