# Canonical thermostat reference and estimator checks

This is an isolated successor to the [V2 B0 reference](../gmd-reference/README.md).
It compares ordinary Langevin, zero-field harmonic auxiliaries and a bounded
canonical GLE family on synthetic classical potentials. It is a standalone
developer experiment, not a PLUMED Action or a molecular-performance claim.

The V2 directory and its checkpoint format remain unchanged. This version adds
independent physical friction rates per Cartesian coordinate, zero physical
friction when an auxiliary bath thermalizes the system, and a general 2x2
canonical momentum GLE with positive semidefinite symmetric drift.

## Build and check

Requirements: C++17; Python with NumPy, SciPy and the
[molsimflow 0.3.2 source](https://github.com/Zhang-pchao/molsimflow/tree/1a312239d9eefb934e1e58bc9848b0a083b03977)
installed in the selected environment. The FFT and stable scalar-bias weights
are reused from that package. No GPU, private models, PLUMED installation or
molecular data are needed.

```sh
make
make check PYTHON=python3 CHECK_OUTPUT=validation
python3 reference_validation.py validation-executable
```

Use a fresh output directory each time; existing evidence is never overwritten.
The first check includes 216 candidate/model full discrete covariance oracles
with actual stiff masses/Hessians, independent force derivatives, exact
same-build restart and mismatch refusal, local saddle examples and statistical
controls. The second uses a longer harmonic trajectory to check executable
second moments and quadratic-observable variance against the discrete oracle.
These are numerical qualification checks with stated sampling tolerances;
they do not demonstrate a nonlinear sampling advantage.

## Mathematical and statistical contracts

For mass-scaled physical momentum and one auxiliary momentum,
d u = -A u dt + B dW, with stationary covariance I and B B^T = A+A^T.
The drift is A=[[gamma,omega+r],[-omega+r,gamma_s]],
r=rho*sqrt(gamma*gamma_s). Exact OU increments use
E=exp(-h A), Q=I-E E^T; material indefiniteness is rejected.
Zero gamma is one admissible choice, not a definition of an optimal GLE.

The full reference integrator uses BAOAB. matrix_oracles.py also implements
the O/2--Verlet--O/2 map used by LAMMPS fix gle, as a separate mathematical
oracle; matching thermostat coefficients alone does not match integrators.
The native engine supplies its own integration and must not be combined with
another integrator on the same group.

The scalar-bias estimator uses only exp(beta*V_removed), never auxiliary
spring energy. The empirical influence series, long batch means, Bartlett
spectral windows and independent replica checks have distinct assumptions.
Finite FFT/initial-positive-pair sums are diagnostics, not exact asymptotic
variances; a g>=1 clamp cannot represent anticorrelation gains. The synthetic
AR(1) control exposes that boundary without modifying the reusable library.
Exact OU noise coarsening requires propagator-weighted increments.

A local positive-real saddle ceiling requires positive *additional* impedance
relative to the same bare force-friction. Canonical fluctuation-dissipation
alone does not imply that condition. audit_math.py includes a counterexample
to the broader claim and checks the conditional statement separately.
Local saddle roots are not global estimator-variance or transition-rate theorems.

## Format, reproducibility and limits

The engine accepts GMD_REFERENCE_M2_V3 and writes GMD_CHECKPOINT_M2_V3.
Use reference.py to generate input and metadata. The command-line engine
interface is unchanged from V2; V2 and V3 checkpoints are intentionally distinct.
The diagonal CV-Jacobian assumption is valid only for the built-in examples.
FNV-1a is a local configuration mismatch guard; separate SHA256 receipts provide
source/input provenance. RNG engine and normal-distribution state are serialized;
exact replay is same-build only. Native LAMMPS GLE has a different restart
contract and does not serialize its RNG state.

Parameters, candidate grids and tolerances are examples for bounded synthetic
qualification, not universal best parameters. Calibration and confirmation
must remain independent. Nonlinear step bias, actual cost to requested accuracy,
host lifecycle, molecular references and compatibility need their own evidence.
No native Action, new molecular runtime or speedup is implied by these files.
