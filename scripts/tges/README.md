# Tropical geometry enhanced sampling

`TGES` applies a frozen one- or two-dimensional scalar bias in PLUMED. This Python companion fits that bias offline using NumPy and SciPy. From the checkout root, the following example uses a supplied free-energy grid in thermal units. The output energy unit is set by `kbt`.

```bash
python - <<'PY'
import numpy as np
x = np.linspace(-1, 1, 61)
np.savez("surface.npz", names=["q"], limits=[[-1., 1.]], periodic=[False],
         phi=5*(1-(x/.65)**2)**2, kbt=2.494339, source=[-.65], sink=[.65])
PY
PYTHONPATH=scripts python -m tges surface.npz frozen.field --state transport.npz
```

Use the same CV label, CV units, periodic domain and energy units when applying the field. For example, after defining `q` in a PLUMED input, use

```plumed
bias: TGES ARG=q FILE=frozen.field
logw: REWEIGHT_BIAS ARG=bias.bias TEMP=300
PRINT ARG=q,bias.bias,logw FILE=COLVAR
```

The default estimator takes the free energy per unit CV volume in units of (k_BT). A stationary calibration trajectory can instead supply `samples` of shape `(frames, ndim)`, dimensionless `logweights` and an integer grid `shape` in the NPZ. The input still needs `names`, `limits`, `periodic` and `kbt`. Use samples equilibrated under one fixed bias for each such fit. Preserve any physical walls intended in the ensemble. Save fresh filenames for each update and the corresponding MD checkpoint.

An optional NPZ entry `diffusivity` supplies a positive scalar or an array with the same shape as `phi`. Its units refer to CV coordinates divided by the declared metric `scale`. Cell averages and symmetric harmonic edge averages multiply the ordinary and geometric conductances identically. The saved state records both the supplied data and the resulting `edge_diffusivity`. A common positive multiplier changes the resistance time scale and preserves the optimized masses. An isotropic scalar approximation discards directional diffusion. Check displacement statistics over several lags and report uncertainty, inertia and confinement before interpreting an empirical finite-lag value as diffusivity.

The default global pseudocount sets a lower bound on weighted nodal density. For a strongly biased sample this can compress the recovered dynamic range. With `--prior local`, pseudo-observations take the local mean importance weight, and unvisited nodes inherit the nearest observed regularized density. Use raw counts to distinguish that extension from observed support. Neither choice creates statistical overlap between calibration windows.

The physical boundary is an optional nodal signed field `domain`, with the interior at nonpositive values. `scale` sets positive characteristic CV lengths for the isotropic metric. Periodic axes omit their duplicate endpoint. Finite axes include both endpoints. One or two CVs are supported. The projected graph aggregates each connected rectangular cut cell into one volume. A triangulation containing two disconnected pieces inside one cell requires finer resolution. Cell energies use vertex quadrature. One source and sink may be given in CV units, or a balanced unit `demand` may be supplied on active cells. Otherwise the builder uses a persistent basin merge. Finite calibration provides a regularized estimate with unknown regions. Inspect raw counts, empirical overlap and independent trajectories when accepting basin or transport assignments.

`--mode grid` uses the same finite-volume domain, solver, smoothing and mass constraints, with the whole physical aperture at each shared face. `--mode tges` weights that aperture by piecewise-affine energy sublevels. The default thresholds are 1, 3 and 6 thermal units above the lowest accessible node, with 20% of each physical aperture retained. `--mode flat` requests uniform CV density. When only one basin resolves, the transport modes use exploratory flattening. The current-conservation residual, mass change, reference and fitted cell masses and post-smoothing weight diagnostics expose how closely the applied field realizes the requested target.

A block update can use `--previous old.field --mix 0.5` on the same axes. This linearly mixes the two scalar splines after a common gauge alignment. Each produced field defines its own production ensemble. Re-equilibrate after changing it. For samples under one frozen field, average observables with weights proportional to `exp(logw)`. Diagnose temporal correlation and between-replica variation separately from the independent cell ESS. The companion JSON identifies the input and frozen field by SHA-256. An optional state NPZ saves the mesh, masses, flow, applied coefficients and any fitted histogram. The JSON receipt is written last.

```bash
PYTHONPATH=scripts python -m unittest tges.test_target
```
