# Standalone classical B0 numerical reference

This developer experiment implements a small, same-temperature classical
auxiliary sampler and independent numerical oracles. It is **not a PLUMED
Action**, is not linked into the PLUMED kernel, and has not earned molecular
performance admission. The purpose is to make equations and failure tests
reviewable before a native integration is considered.

## Build and qualify

A C++17 compiler and Python with NumPy/SciPy are required. The original numerical
qualification used GCC 8.5, Python 3.12, NumPy 2.4.3 and SciPy 1.17.1. No GPU,
molecular model, private input or PLUMED installation is needed.

```bash
cd developer-doc/gmd-reference
make
make check PYTHON=python3 CHECK_OUTPUT=validation
```

Use a fresh `CHECK_OUTPUT` for every run. Tests refuse to overwrite an existing
output. `RESULT.json` records source/binary hashes and individual checks. This
command checks this prototype; it is not a substitute for PLUMED native tests.
The short harmonic stochastic check has a declared broad numerical tolerance;
it is not a scientific convergence or acceleration claim.

## Implemented contracts

- Physical BAOAB with one new PES evaluation per step, current spring forces
  at both kicks, and an exact conditional auxiliary Ornstein-Uhlenbeck update.
- Constant positive isotropic spring/mass/friction and two constant skew blocks.
  Toy models include a nonlinear CV and a hidden coordinate control.
- Optional frozen scalar bias on real coordinates. The atomic target removes
  only that scalar bias; auxiliary spring energy is a separate output.
- Independent physical, auxiliary and GLE random streams. Same-build restart
  serializes engines **and** normal-distribution state, configuration identity,
  committed step and explicit phase. Truncated/mismatched states are refused.
- Independent force finite differences, full discrete Lyapunov covariance,
  atomic lag-covariance equivalence, hidden-coordinate isolation and restart
  tests. The Python matrix construction is separate from the C++ trajectory loop.

The default cyclic schedule is auxiliary U(h), then physical P(h). It merges
the adjacent auxiliary half steps of U(h/2)-P(h)-U(h/2). At fixed physical
coordinates the OU semigroup composes exactly; conditional Gaussian auxiliary
initialization gives the same atomic path law. Auxiliary observations differ
because the cyclic checkpoint phase is `post_atomic`. `fused=False` retains
the symmetric schedule and its `committed` phase. Never compare or exchange
those checkpoint phases silently. The claim is distributional for atomic
paths, not bitwise equality between the two schemes.

## Files and input format

`reference.py` writes `GMD_REFERENCE_V2` configurations and metadata, defines
energy-only/reference quadrature oracles, and assembles the discrete covariance.
`reference_md.cpp` is the standalone trajectory engine. `qualify.py` exercises
the contracts. The engine interface is:

```text
reference_md CONFIG OUTPUT CHECKPOINT [RESUME|-] [STOP_AT]
reference_md --point CONFIG x y z0 z1 json
```

The file stores model/auxiliary/GLE/fused flags, scalar integration parameters,
seed/counts and precomputed OU propagator/noise matrices. Metadata identifies
all 18 native float64 output columns, units and output phase. This binary format
and standard-library RNG serialization are same-build reference facilities,
not a portable production restart format or a replacement for PLUMED state APIs.
No stochastic state advances during the point/force query.

Physical reduced temperature is one. Physical masses are one except the
specified fast toy coordinate. The analytic regression rescales the quartic
barrier and length explicitly; reduced time is not a molecular reaction clock.
No rates, diffusion coefficients or kinetics are recovered by static weights.

## Limits and next admission

Exact conditional OU does not make the full nonlinear integrator exact.
A harmonic covariance pass does not qualify nonlinear timestep error. Large
fields or ill-conditioned noise factors need independent qualification; material
indefiniteness and nonfinite state are errors, without trajectory clipping.

Constant-field B0 remains a candidate method. No qualified total-cost advantage is claimed. Native integration is deferred
pending such evidence. Claims must be evaluated against tuned
ordinary Langevin, zero-field auxiliaries and an equally informed GLE, with
independent selection/confirmation and all calibration/analysis costs. See
[the developer design](../gmd.md) for equations, prior art and host lifecycle gaps.

## Reference scope clarification

The C++ spring force assumes a diagonal CV Jacobian, as used by the built-in
models. The local FNV-1a configuration digest guards checkpoint mismatches;
SHA256 receipts separately identify provenance. See the isolated
[M2 thermostat reference](../gmd-reference-m2/README.md) for generalized
canonical GLE/friction and statistical qualification. V2 inputs and source
remain unchanged.
