# Full-coordinate lifted proposal reference and serial LAMMPS evaluator

This optional Python reference implements known-family generalized MALA and HMC
on a caller-supplied potential. It is not a native PLUMED Action, a LAMMPS
integration fix, a new-method claim, or evidence of molecular sampling advantage.
The default checks use only synthetic Gaussian targets and do not launch MD.

For a dimensionless target potential W(z), let the caller return its gradient
and an optional current c(z) with div(exp(-W)c)=0. A general construction is
c=A grad(W)-div(A), with A antisymmetric and ROW divergence
(div A)_i=sum_j partial_j A_ij. State-dependent A needs its divergence term;
periodic charts/constraints/boundary flux require explicit treatment.

The Gaussian proposal uses b_sigma=-grad(W)+sigma alpha c,
y=z+h b_sigma(z)+sqrt(2h) xi and the full-dimensional log ratio

    log R = -W(y)+W(z)+log Q_-sigma(z|y)-log Q_sigma(y|z).

Acceptance keeps the sign; rejection keeps the coordinate and flips the sign.
The opposite-sign density and rejection flip complete skew balance of
exp(-W)/2. In exact arithmetic the MH target holds for any finite drift; this
is separate from the continuum-current identity, numerical stability and mixing.
Alpha=0 reduces exactly to MALA. HMC independently refreshes a unit Gaussian
momentum and applies leapfrog with a full Hamiltonian acceptance test.
Neither algorithm's steps are physical molecular time. They do not require a
PES Hessian; explicit proposals can pay a substantial stiffness/rejection cost.

`Point` contains the complete accepted position, reduced energy, gradient,
current and arbitrary observables. `Sampler.state()` includes these quantities,
lift sign, RNG and counters. `restore(..., verify=True)` checks the requested
state against the supplied evaluator and preserves the cached accepted state.
The caller must separately pin input/source/environment identities. Cross-machine
bitwise identity is not guaranteed. Keep EVERY endpoint, including rejections,
for estimators; output only the accepted moves would change the sampled measure.

The caller's `in_domain` rejects outside proposals without evaluating them.
This supports a finite represented domain; it does not supply a wrapped-normal
proposal, periodic force implementation or constrained-manifold measure.
The caller must define the intended target and must not use a state-dependent
SCF failure as an unaccounted silent rejection. Nonfinite proposal inputs and
an unsuitable force evaluator remain the caller's qualification responsibility.

## Checks

Requirements: Python3.10+ and NumPy. No package installation, PLUMED build,
LAMMPS binary, cluster, simulation data or network access is needed.

    python checks.py --source .

Seven checks cover both kernels' checkpoint continuation and known-Gaussian
moments, exact zero-current reduction, out-of-domain rejection ownership and an
independent skew-balance identity. These do not establish molecular reference
accuracy, constrained/MPI operation or comparative efficiency.

## Optional LAMMPS C-API adapter

`LammpsEngine(library, commands, natoms, reset_commands=())` loads a caller-chosen
serial shared library through the official C API. Sorted contiguous atom IDs,
NumPy float64 coordinates, explicit units and a compatible atom map are required.
It scatters requested coordinates, executes `run 0 pre yes post no`, gathers
potential energy/forces and refuses unexpected coordinate wrapping/mutation.
One engine per process is enforced for process-global force adapters. Use the
context manager or explicitly close the handle. The user supplies all commands,
physical model settings, installed-library identity and runtime dependencies.

Repeated `run 0` may reinitialize force adapters and be much slower than native
consecutive MD steps. Measure full evaluation cost. A rejected candidate can
remain in the engine cache, but the next query explicitly scatters its requested
state. Coordinate-only purity, SCF tolerance/order dependence, restart and energy
ownership must be checked for the actual model. Optional `cold=True` runs the
provided reset commands before evaluation; no universal reset is inferred.
C-API exception support and external process failure handling depend on the
chosen LAMMPS build. This is a research reference, not a production lifecycle
contract for arbitrary plugins, constraints, adaptive bias histories or MPI.

## Primary references and reuse

- Poncet, generalized and hybrid Metropolis-Hastings overdamped Langevin
  algorithms: https://arxiv.org/abs/1701.05833
- Duncan, Lelievre and Pavliotis, continuous-time nonreversible variance theory:
  https://doi.org/10.1007/s10955-016-1491-2
- Official LAMMPS C interface: https://docs.lammps.org/Library.html
- Optional downstream analysis: https://github.com/Zhang-pchao/molsimflow

Finite-step invariance is not ergodicity, a converged FES, better total-cost
precision, an independent reference certificate or a physical-rate claim.
