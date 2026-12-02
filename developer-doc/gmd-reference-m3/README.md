# M3 exact-target proposal reference

This optional synthetic reference evaluates a changed sampler architecture for
the GMD research project. It is **not a PLUMED Action, a LAMMPS integrator, or a
new nonreversible gauge method**. The softened proposals are a deterministic
Hamiltonian/NCMC-family construction; their ancestry is explicit.

The target is atomic/configurational equilibrium estimation at fixed accuracy
per actual computational work. A sampler that crosses a barrier often can still
lose on rare-state probabilities, weighted observables, or total CPU cost.

## Algorithm

For target potential U_eta=U-eta*B, each proposal refreshes a Gaussian momentum,
chooses L or L+1 independently of state, then applies velocity Verlet at a
palindromic sequence of potentials U_eta-a_j*B, with
a_j=a*sin(pi*(j+.5)/L)^2. A final momentum flip makes the full map an involution.
Each kick and drift preserves volume. Accept with min(1,exp(-Delta H_eta)).
This energy difference includes protocol and shadow work. No thermostat acts
inside the proposal, so no stochastic heat/path-weight formula is assumed.

Only accepted/rejected endpoint states are equilibrium observations. Rejections
repeat the configuration. Intermediate proposals are not equilibrium frames.
For a=0 this is ordinary HMC. For eta>0,a=0 the physical target is recovered by
exp(-eta*B) weighting. The example also contains a BAOAB Langevin comparator,
whose finite-step target is approximate and needs its own accuracy tests.

The proposal has a canonical invariant law in real arithmetic under the stated
reversibility/volume assumptions. This is not finite-sample convergence, a
universal ergodicity theorem, or physical MD kinetics. It is a reversible
architecture change, not evidence that the old B0 construction has been fixed.

## Build and scoped checks

Requirements: C++17 compiler, Python with NumPy, SciPy and molsimflow 0.3.2.
Use a qualified environment; this directory installs no packages.

    make
    python qualify.py validation

The check directory must not exist. Tests independently check force derivatives,
reverse maps, numerical Jacobians, protocol-plus-shadow-work telescoping,
deliberately asymmetric failing controls, restart and input refusal, and
positive/negative-correlation variance controls. They do not qualify an MLIP,
a molecule, a periodic box, virial, constraints, MPI or an engine integration.

core.py holds portable synthetic inputs, quadrature and project-local
uncertainty/weight adapters. Reusable normalization, FFT and PMF operations
belong to molsimflow. pmf_check.py uses physical endpoint files from a separately
specified campaign and the historical nonlinear-CV bin contract.
Long campaign orchestration and research decisions are maintained outside this
portable test directory.

## I/O and restart

Configuration tag: GMD_M3_V1. Checkpoint tag: GMD_M3_CHECKPOINT_V1.
The binary output is native-endian float64 with eight columns:
cycle, x, y, px, py, removed_scalar_bias, cumulative_acceptances, Delta_H.
Only dimension=1/model 0 or 1 and dimension=2/model 2 or 3 are supported.
The unused second coordinate/momentum in 1D is zero.

    ./sampler CONFIG OUTPUT CHECKPOINT [RESUME|-] [STOP_CYCLE]

Use OUTPUT - for no-observation kernel timings. Cache reconstruction costs one
PES call per invocation and is reported separately; every new Verlet position
costs one full PES evaluation. Raw output serialization remains in ordinary
engine timings. Compression, analysis and calibration costs must also be
reported, separately.

Exact restart is same-build only and includes both RNG engines and the normal
distribution cache. Parameter/checkpoint identity uses FNV as a mismatch guard,
not a cryptographic provenance hash. Record source/configuration SHA256 outside
the engine. Checkpoint writes use a temporary file followed by rename; output
overwrites and incomplete/mismatched checkpoint inputs are refused.
Nonfinite MD trajectories fail; nonfinite proposal paths are explicitly counted
and rejected, with a diagnostic sentinel in Delta_H. They must not be silently
treated as successful qualification.

## Prior art

- [Neal, MCMC using Hamiltonian dynamics](https://arxiv.org/abs/1206.1901).
- [Nilmeier et al., nonequilibrium candidate Monte Carlo](https://doi.org/10.1073/pnas.1106094108).
- [OpenMMTools protocol/shadow-work facilities](https://openmmtools.readthedocs.io/en/stable/api/generated/openmmtools.integrators.ExternalPerturbationLangevinIntegrator.html).

No novelty, molecular acceleration or upstream PLUMED acceptance is asserted.
