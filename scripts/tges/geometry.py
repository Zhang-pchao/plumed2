"""Finite volumes and sublevel openings on a rectilinear simplicial mesh."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def interval(a, b, level=0.0):
    """Parametric interval on an edge where its affine field is <= level."""
    a, b = np.asarray(a), np.asarray(b)
    t = np.divide(level - a, b - a, out=np.zeros_like(a, dtype=float), where=b != a)
    t = np.clip(t, 0, 1)
    left = np.where(a <= level, 0.0, np.where(b <= level, t, 1.0))
    right = np.where(b <= level, 1.0, np.where(a <= level, t, 0.0))
    return left, right


def triangle_fraction(x, y, z, level=0.0):
    """Area fraction below level for affine vertex values on a triangle."""
    a, b, c = np.sort(np.stack((x, y, z)), axis=0)
    lower = np.divide(
        (level - a) ** 2,
        (b - a) * (c - a),
        out=np.zeros_like(a, dtype=float),
        where=(b > a) & (c > a),
    )
    upper = np.divide(
        (c - level) ** 2,
        (c - a) * (c - b),
        out=np.zeros_like(a, dtype=float),
        where=(c > a) & (c > b),
    )
    return np.where(
        level >= c, 1.0, np.where(level < a, 0.0, np.where(level < b, lower, 1 - upper))
    )


@dataclass
class Mesh:
    limits: np.ndarray
    periodic: tuple
    node_shape: tuple
    scale: np.ndarray
    corners: tuple
    ids: np.ndarray
    center: np.ndarray
    volume: np.ndarray
    energy: np.ndarray
    edges: np.ndarray
    ordinary: np.ndarray
    geometric: np.ndarray
    component: np.ndarray

    @classmethod
    def build(
        cls,
        limits,
        periodic,
        phi,
        domain=None,
        scale=None,
        levels=(1.0, 3.0, 6.0),
        leakage=0.20,
    ):
        """phi is nodal F/kBT. domain <= 0 is accessible. levels are above the minimum."""
        phi = np.asarray(phi, dtype=float)
        shape, dim = phi.shape, phi.ndim
        limits = np.asarray(limits, dtype=float)
        periodic = tuple(periodic)
        if (
            dim not in (1, 2)
            or min(shape) < 4
            or limits.shape != (dim, 2)
            or len(periodic) != dim
        ):
            raise ValueError("Expected one or two uniform axes of at least four nodes")
        scale = np.ones(dim) if scale is None else np.asarray(scale, dtype=float)
        if (
            scale.shape != (dim,)
            or not np.all(np.isfinite(scale))
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid CV metric scale")
        if (
            not np.all(np.isfinite(limits))
            or np.any(limits[:, 1] <= limits[:, 0])
            or not np.isfinite(phi).all()
        ):
            raise ValueError("Invalid domain extent or nodal free energy")
        domain = (
            -np.ones_like(phi) if domain is None else np.asarray(domain, dtype=float)
        )
        if (
            domain.shape != shape
            or not np.isfinite(domain).all()
            or not np.any(domain <= 0)
        ):
            raise ValueError("Invalid level-set domain")
        levels = np.asarray(levels, dtype=float)
        if (
            levels.ndim != 1
            or not levels.size
            or not np.isfinite(levels).all()
            or not 0 < leakage <= 1
        ):
            raise ValueError("Provide finite sublevels and 0 < aperture leakage <= 1")
        levels = phi[domain <= 0].min() + levels
        cells = tuple(n if p else n - 1 for n, p in zip(shape, periodic))
        indices = np.indices(cells)
        steps = (limits[:, 1] - limits[:, 0]) / cells
        widths = steps / scale
        offsets = ((0,), (1,)) if dim == 1 else ((0, 0), (1, 0), (1, 1), (0, 1))
        corners = tuple(
            tuple((indices[k] + off[k]) % shape[k] for k in range(dim))
            for off in offsets
        )
        g = [domain[c] for c in corners]
        f = [phi[c] for c in corners]
        if dim == 1:
            lo, hi = interval(*g)
            fraction = np.maximum(hi - lo, 0.0)
            center_energy = 0.5 * (f[0] + f[1])
        else:
            # These two pieces meet at most at a point on the triangulation
            # diagonal. A single volume would create a false transport link.
            split = (
                (g[0] >= 0)
                & (g[2] >= 0)
                & ((g[0] > 0) | (g[2] > 0))
                & (g[1] < 0)
                & (g[3] < 0)
            )
            if np.any(split):
                raise ValueError(
                    "Disconnected pieces inside a transport cell; refine the physical domain mesh"
                )
            fraction = 0.5 * (
                triangle_fraction(g[0], g[1], g[2])
                + triangle_fraction(g[0], g[2], g[3])
            )
            center_energy = (2 * f[0] + f[1] + 2 * f[2] + f[3]) / 6
        live = fraction > 1e-12
        if not live.any():
            raise ValueError("Physical domain has zero cell volume")
        ids = np.full(cells, -1, dtype=int)
        ids[live] = np.arange(live.sum())
        center = (
            limits[:, 0] + (np.stack([v[live] for v in indices], axis=-1) + 0.5) * steps
        )
        volume = fraction[live] * np.prod(widths)
        edges, ordinary, geometric = [], [], []
        for k in range(dim):
            adjacent = np.roll(ids, -1, axis=k)
            active = live & (adjacent >= 0)
            if not periodic[k]:
                active &= indices[k] < cells[k] - 1
            if dim == 1:
                aperture = (g[1] <= 0).astype(float)
                low = np.mean([aperture * (f[1] <= h) for h in levels], axis=0)
            else:
                a, b = (1, 2) if k == 0 else (3, 2)
                ga, gb = interval(g[a], g[b])
                aperture = np.maximum(gb - ga, 0.0)
                parts = []
                for h in levels:
                    fa, fb = interval(f[a], f[b], h)
                    parts.append(
                        np.maximum(np.minimum(fb, gb) - np.maximum(fa, ga), 0.0)
                    )
                low = np.mean(parts, axis=0)
            active &= aperture > 1e-12
            factor = np.prod(widths) / widths[k] ** 2
            edges.append(np.column_stack((ids[active], adjacent[active])))
            ordinary.append(factor * aperture[active])
            geometric.append(
                factor * (leakage * aperture[active] + (1 - leakage) * low[active])
            )
        edges = np.vstack(edges)
        n = len(volume)
        graph = coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)
        )
        _, component = connected_components(graph, directed=False)
        return cls(
            limits,
            periodic,
            shape,
            scale,
            corners,
            ids,
            center,
            volume,
            center_energy[live],
            edges,
            np.concatenate(ordinary),
            np.concatenate(geometric),
            component,
        )

    def distance(self, point):
        delta = np.abs(self.center - np.asarray(point))
        for k, wraps in enumerate(self.periodic):
            if wraps:
                length = self.limits[k, 1] - self.limits[k, 0]
                dx = delta[:, k] % length
                delta[:, k] = np.minimum(dx, length - dx)
        return np.linalg.norm(delta / self.scale, axis=1)

    def basins(self, minimum_depth=1.0):
        """Elder-rule component merges on the transport cell graph (energy in kBT)."""
        n = len(self.energy)
        parent = np.arange(n)

        def root(a):
            while a != parent[a]:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        saddle = (
            self.energy[self.edges].max(axis=1) if len(self.edges) else np.array([])
        )
        births = []
        for e in np.argsort(saddle, kind="stable"):
            a, b = (root(int(i)) for i in self.edges[e])
            if a == b:
                continue
            if (self.energy[b], b) < (self.energy[a], a):
                a, b = b, a
            depth = saddle[e] - self.energy[b]
            if depth >= minimum_depth:
                births.append((float(depth), b, a, float(saddle[e])))
            parent[b] = a
        return sorted(births, reverse=True)

    def demand(self, source=None, sink=None, minimum_depth=1.0):
        """Construct unit source and sink. Auto selection requires a resolved merge."""
        if (source is None) != (sink is None):
            raise ValueError("Specify both terminals or use automatic basin discovery")
        if source is None:
            merges = self.basins(minimum_depth)
            if not merges:
                return None
            _, i, j, _ = merges[0]
        else:
            i, j = self.distance(source).argmin(), self.distance(sink).argmin()
        if i == j or self.component[i] != self.component[j]:
            raise ValueError("Terminal representatives must be distinct and connected")
        demand = np.zeros(len(self.volume))
        demand[i], demand[j] = 1.0, -1.0
        return demand
