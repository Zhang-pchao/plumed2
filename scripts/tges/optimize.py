"""Joint mass/flow optimization for a finite-volume conductance network."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def allocate_mass(score, floor):
    """Minimize sum(score_i/m_i) over normalized masses with individual floors."""
    root = np.sqrt(np.maximum(score, 0))
    if not np.any(root > 0):
        raise ValueError("The transport allocation has no positive score")
    bound = np.zeros(len(root), dtype=bool)
    while True:
        free = ~bound
        mass = floor.copy()
        mass[free] = (1 - floor[bound].sum()) * root[free] / root[free].sum()
        new = free & (mass < floor)
        if not new.any():
            return mass
        bound |= new


def constrained_mass(score, pi, floor, eta):
    score = score / score.sum()
    best = allocate_mass(pi * pi, floor)
    limit = 1 / eta
    if np.sum(pi * pi / best) > limit * (1 + 1e-12):
        raise ValueError("ESS target and mass floors are incompatible")
    m = allocate_mass(score, floor)
    if np.sum(pi * pi / m) <= limit:
        return m
    if abs(np.sum(pi * pi / best) - limit) <= 1e-12 * limit:
        return best
    lo, hi = 0.0, 1.0
    while np.sum(pi * pi / allocate_mass(score + hi * pi * pi, floor)) > limit:
        hi *= 2
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if np.sum(pi * pi / allocate_mass(score + mid * pi * pi, floor)) > limit:
            lo = mid
        else:
            hi = mid
    return allocate_mass(score + hi * pi * pi, floor)


def optimize(
    mesh,
    demand,
    pi,
    *,
    geometry=True,
    mobility=None,
    eta=0.20,
    floor_fraction=0.04,
    tolerance=1e-7,
    max_iterations=8000,
):
    """Solve Thomson's problem and the constrained mass update alternately."""
    v = mesh.volume
    k = mesh.geometric if geometry else mesh.ordinary
    if mobility is not None:
        mobility = np.asarray(mobility, dtype=float)
        if (
            mobility.shape != k.shape
            or not np.isfinite(mobility).all()
            or np.any(mobility <= 0)
        ):
            raise ValueError(
                "Edge mobility must be finite, positive and match the mesh edges"
            )
        k = k * mobility
    pi = np.asarray(pi, dtype=float)
    b = np.asarray(demand, dtype=float)
    if (
        pi.shape != v.shape
        or not np.isfinite(pi).all()
        or np.any(pi < 0)
        or not np.isclose(pi.sum(), 1)
    ):
        raise ValueError("Reference bin masses must be a probability distribution")
    if (
        b.shape != v.shape
        or not np.isfinite(b).all()
        or not np.isclose(b[b > 0].sum(), 1)
    ):
        raise ValueError("Expected a unit source-sink mass demand")
    if np.max(np.abs(np.bincount(mesh.component, weights=b))) > 1e-10:
        raise ValueError("Source and sink are disconnected")
    if not 0 < eta <= 1 or not 0 < floor_fraction < 1:
        raise ValueError("Invalid ESS or mass-floor fraction")
    floor = floor_fraction * v / v.sum()
    nx = len(v)
    i, j = mesh.edges.T
    keep = np.ones(nx, dtype=bool)
    keep[np.unique(mesh.component, return_index=True)[1]] = False
    rows = np.r_[i, j, i, j]
    cols = np.r_[i, j, j, i]

    def flow(m):
        resist = (v[i] / m[i] + v[j] / m[j]) / (2 * k)
        conduct = 1 / resist
        graph = coo_matrix(
            (np.r_[conduct, conduct, -conduct, -conduct], (rows, cols)), shape=(nx, nx)
        ).tocsr()
        potential = np.zeros(nx)
        potential[keep] = spsolve(graph[keep][:, keep], b[keep])
        curr = conduct * (potential[i] - potential[j])
        residual = np.max(
            np.abs(np.bincount(i, curr, nx) - np.bincount(j, curr, nx) - b)
        )
        if not np.isfinite(curr).all() or residual > 1e-7:
            raise ArithmeticError(f"Current conservation residual {residual:g}")
        return curr, float(np.dot(curr**2, resist)), float(residual)

    mass = allocate_mass(pi * pi, floor)
    initial = flow(mass)[1]
    for iteration in range(1, max_iterations + 1):
        curr, resistance, _ = flow(mass)
        kscore = curr**2 / (2 * k)
        score = v * (np.bincount(i, kscore, nx) + np.bincount(j, kscore, nx))
        nxt = constrained_mass(score, pi, floor, eta)
        change = float(np.sum(np.abs(nxt - mass)))
        mass = nxt
        if change < tolerance:
            break
    else:
        raise ArithmeticError(
            f"Mass allocation did not settle after {max_iterations} iterations (L1 {change:g})"
        )
    curr, resistance, residual = flow(mass)
    ess = 1 / np.sum(pi * pi / mass)
    if ess + 1e-9 < eta or resistance > initial * (1 + 1e-7):
        raise ArithmeticError("Transport objective or ESS failed its postcondition")
    return (
        mass,
        curr,
        {
            "iterations": iteration,
            "mass_change": change,
            "flow_residual": residual,
            "initial_resistance": initial,
            "resistance": resistance,
            "cell_ess_fraction": float(ess),
        },
    )
