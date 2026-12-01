"""Fit a smooth static target from a supplied FES or an equilibrated weighted block."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .field import Field
from .geometry import Mesh
from .optimize import optimize


def node_axes(limits, shape, periodic):
    return [
        np.linspace(lo, hi, n, endpoint=not p)
        for (lo, hi), n, p in zip(limits, shape, periodic)
    ]


def nearest_fill(array, valid, periodic):
    if np.all(valid):
        return array.copy()
    if not np.any(valid):
        raise ValueError("No observed domain to extend")
    tile = tuple(3 if p else 1 for p in periodic)
    padded = np.tile(valid, tile)
    indices = distance_transform_edt(
        ~padded, return_distances=False, return_indices=True
    )
    filled = np.tile(array, tile)[tuple(indices)]
    middle = tuple(
        slice(n, 2 * n) if p else slice(None) for p, n in zip(periodic, valid.shape)
    )
    return filled[middle]


def fit_grid(
    names,
    limits,
    periodic,
    phi,
    kbt,
    *,
    domain=None,
    diffusivity=None,
    scale=None,
    source=None,
    sink=None,
    demand=None,
    mode="tges",
    eta=0.2,
    floor_fraction=0.04,
    exploration=0.10,
    smooth=1.0,
    cap=None,
    levels=(1.0, 3.0, 6.0),
    leakage=0.20,
    minimum_depth=1.0,
    previous=None,
    mix=1.0,
):
    """phi and cap are expressed in kBT; the returned MD field is in energy units.

    mode='grid' retains physical boundaries but uses complete open facets.
    Optional scalar diffusivity is measured in the coordinates divided by scale.
    Supply a positive scalar or nodal grid. Harmonic edge averages multiply both
    graph choices identically. mode='flat' is a uniform-density target.
    One unresolved basin gets a regularized exploratory flattening field
    in either fitted mode.
    """
    phi = np.asarray(phi, dtype=float)
    if not np.isfinite(kbt) or kbt <= 0 or not 0 <= exploration <= 1 or smooth < 0:
        raise ValueError("Invalid thermal energy, exploration mixture or smoothing")
    if mode not in ("tges", "grid", "flat") or (
        cap is not None and (not np.isfinite(cap) or cap <= 0)
    ):
        raise ValueError("Unknown target mode or invalid bias cap")
    mesh = Mesh.build(limits, periodic, phi, domain, scale, levels, leakage)
    edge_diffusivity = np.ones(len(mesh.edges))
    if diffusivity is not None:
        nodal_diffusivity = np.asarray(diffusivity, dtype=float)
        if (
            nodal_diffusivity.shape not in ((), phi.shape)
            or not np.isfinite(nodal_diffusivity).all()
            or np.any(nodal_diffusivity <= 0)
        ):
            raise ValueError(
                "Diffusivity must be a positive scalar or a finite positive nodal grid"
            )
        nodal_diffusivity = np.broadcast_to(nodal_diffusivity, phi.shape)
        live = mesh.ids >= 0
        cell_diffusivity = np.mean(
            [
                nodal_diffusivity[tuple(axis[live] for axis in corner)]
                for corner in mesh.corners
            ],
            axis=0,
        )
        first, second = cell_diffusivity[mesh.edges].T
        edge_diffusivity = 2 / (1 / first + 1 / second)
    density = np.exp(-np.clip(mesh.energy - mesh.energy.min(), 0, 700))
    pi = mesh.volume * density
    pi /= pi.sum()
    uniform = mesh.volume / mesh.volume.sum()
    if demand is None and mode != "flat":
        demand = mesh.demand(source, sink, minimum_depth)
    curr = np.zeros(len(mesh.edges))
    if mode == "flat" or demand is None:
        mass = uniform.copy()
        info = {
            "decision": "flat" if mode == "flat" else "explore_single_basin",
            "cell_ess_fraction": float(1 / np.sum(pi * pi / mass)),
        }
    else:
        mass, curr, info = optimize(
            mesh,
            demand,
            pi,
            geometry=mode == "tges",
            mobility=edge_diffusivity,
            eta=eta,
            floor_fraction=floor_fraction,
        )
        info["decision"] = "transport"
    rho = (1 - exploration) * mass / mesh.volume + exploration / mesh.volume.sum()
    live = mesh.ids >= 0
    weight = np.zeros_like(phi)
    probability = np.zeros_like(phi)
    # Each cell distributes its mass to its vertices. Normalize the smoothed
    # numerator by the correspondingly smoothed quadrature weights at walls.
    for corner in mesh.corners:
        indices = tuple(x[live] for x in corner)
        np.add.at(weight, indices, mesh.volume)
        np.add.at(probability, indices, rho * mesh.volume)
    modes = tuple("wrap" if p else "mirror" for p in periodic)
    den = gaussian_filter(weight, smooth, mode=modes)
    num = gaussian_filter(probability, smooth, mode=modes)
    nodal = np.divide(num, den, out=np.zeros_like(phi), where=den > 0)
    nodal = nearest_fill(nodal, (den > 0) & (nodal > 0), periodic)
    norm = np.sum(nodal * weight) / weight.sum() * mesh.volume.sum()
    nodal /= norm
    # Smooth the F estimate as well, without importing out-of-domain data.
    valid = np.ones_like(phi, dtype=bool) if domain is None else np.asarray(domain) <= 0
    fext = nearest_fill(phi, valid, periodic)
    fes = gaussian_filter(fext, smooth, mode=modes)
    raw = -fes - np.log(nodal)
    origin = np.unravel_index(np.argmin(np.where(valid, phi, np.inf)), phi.shape)
    raw -= raw[origin]
    applied = raw if cap is None else cap * np.tanh(raw / cap)
    field = Field.interpolate(names, limits, periodic, kbt * applied)
    if not np.isfinite(mix) or not 0 < mix <= 1 or (mix < 1 and previous is None):
        raise ValueError("Damping requires a previous field and 0 < mix <= 1")
    if previous is not None:
        if (
            previous.names != field.names
            or previous.periodic != field.periodic
            or previous.coefficients.shape != field.coefficients.shape
            or not np.array_equal(previous.limits, field.limits)
        ):
            raise ValueError("Previous field axes differ from the new field")
        # Align both scalar gauges at the same minimum before mixing. Cubic
        # interpolation and differentiation are linear in the coefficients.
        coords = np.array(
            [a[i] for a, i in zip(node_axes(limits, phi.shape, periodic), origin)]
        )
        offset = field.evaluate(coords)[0] - previous.evaluate(coords)[0]
        coeff = (1 - mix) * (previous.coefficients + offset) + mix * field.coefficients
        field = Field(names, limits, periodic, coeff)
        nodes = np.stack(
            np.meshgrid(*node_axes(limits, phi.shape, periodic), indexing="ij"), axis=-1
        )
        applied = field.evaluate(nodes)[0] / kbt
    vcenter = field.evaluate(mesh.center)[0] / kbt
    biased = pi * np.exp(np.clip(-vcenter + vcenter.min(), -700, 0))
    biased /= biased.sum()
    info.update(
        mode=mode,
        diffusivity_min=float(edge_diffusivity.min()),
        diffusivity_max=float(edge_diffusivity.max()),
        mix=mix,
        dimension=phi.ndim,
        cells=len(pi),
        edges=len(mesh.edges),
        components=int(mesh.component.max() + 1),
        max_bias_kbt=float(np.max(np.abs(applied))),
        applied_cell_ess=float(1 / np.sum(pi * pi / np.maximum(biased, 1e-300))),
        target_mass_l1=float(np.sum(np.abs(biased - mass))),
    )
    state = {
        "phi": phi,
        "mesh_ids": mesh.ids,
        "cell_volume": mesh.volume,
        "cell_center": mesh.center,
        "edges": mesh.edges,
        "ordinary": mesh.ordinary,
        "geometric": mesh.geometric,
        "edge_diffusivity": edge_diffusivity,
        "pi": pi,
        "mass": mass,
        "applied_mass": biased,
        "flow": curr,
        "smoothed_target": nodal,
        "demand": np.zeros_like(pi) if demand is None else demand,
    }
    return field, info, state


def estimate_block(
    samples,
    logweights,
    limits,
    shape,
    periodic,
    *,
    bandwidth=1.0,
    pseudocount=0.25,
    prior="global",
):
    """Weighted nodal histogram for one frozen equilibrium window.

    Normalize weights to mean one. Cloud-in-cell deposition conserves mass.
    Finite coordinates outside the specified domain are reported and omitted.
    Mirror extension needs half the quadrature volume at finite endpoints.
    """
    data = np.asarray(samples, dtype=float)
    lw = np.asarray(logweights, dtype=float)
    shape = tuple(shape)
    if (
        data.ndim != 2
        or data.shape[1] != len(shape)
        or len(periodic) != len(shape)
        or lw.shape != (len(data),)
    ):
        raise ValueError("Samples and log weights have incompatible shapes")
    if not np.isfinite(data).all() or not np.isfinite(lw).all() or not len(data):
        raise ValueError("Nonfinite or empty calibration data")
    if min(shape) < 4 or bandwidth <= 0 or pseudocount <= 0:
        raise ValueError("Grid, bandwidth and pseudocount must be positive")
    coords = []
    inside = np.ones(len(data), dtype=bool)
    for k, ((lo, hi), n, p) in enumerate(zip(limits, shape, periodic)):
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            raise ValueError("Invalid grid extent")
        u = (data[:, k] - lo) / (hi - lo) * (n if p else n - 1)
        if p:
            u %= n
        else:
            inside &= (u >= 0) & (u <= n - 1)
            u = u.clip(0, n - 1)
        coords.append(u)
    if not inside.any():
        raise ValueError("No samples in the requested CV domain")
    lvalid = lw[inside]
    weights = np.exp(lvalid - lvalid.max())
    weights *= len(weights) / weights.sum()
    coords = np.array(coords)[:, inside]
    lower = np.floor(coords).astype(int)
    part = coords - lower
    counts = np.zeros(shape)
    raw = np.zeros(shape)
    for offsets in np.ndindex(*(2,) * len(shape)):
        idx = tuple(
            (lower[k] + v) % n if p else np.minimum(lower[k] + v, n - 1)
            for k, (v, n, p) in enumerate(zip(offsets, shape, periodic))
        )
        share = np.prod(
            [part[k] if v else 1 - part[k] for k, v in enumerate(offsets)], axis=0
        )
        np.add.at(counts, idx, weights * share)
        np.add.at(raw, idx, share)
    quad = np.ones(shape)
    for k, p in enumerate(periodic):
        if not p:
            sel = [slice(None)] * len(shape)
            sel[k] = [0, -1]
            quad[tuple(sel)] *= 0.5
    modes = tuple("wrap" if p else "mirror" for p in periodic)
    smoothed = gaussian_filter(counts / quad, bandwidth, mode=modes)
    if prior == "global":
        regularized = smoothed + pseudocount
    elif prior == "local":
        # Express a pseudo-observation in the local importance-weight scale.
        # An absolute weighted-count floor otherwise erases well-observed,
        # low-probability states when the bias spans many thermal units.
        visits = gaussian_filter(raw / quad, bandwidth, mode=modes)
        observed = (visits > 0) & (smoothed > 0)
        mean_weight = np.divide(
            smoothed, visits, out=np.zeros_like(smoothed), where=observed
        )
        regularized = (visits + pseudocount) * mean_weight
        regularized = nearest_fill(regularized, observed, periodic)
    else:
        raise ValueError("Unknown pseudocount prior")
    phi = -np.log(regularized)
    phi -= phi.min()
    return (
        phi,
        {
            "prior": prior,
            "calibration_frames": int(inside.sum()),
            "outside_frames": int((~inside).sum()),
            "calibration_kish": float(weights.sum() ** 2 / np.dot(weights, weights)),
            "occupied_nodes": int(np.count_nonzero(raw)),
        },
        {"counts": counts, "raw_counts": raw},
    )
