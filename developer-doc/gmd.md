# GMD equilibrium sampling references

## Status and scope

This branch records synthetic sampler references for classical equilibrium
molecular simulation, beginning with a same-temperature nonreversible auxiliary
construction.
**A standalone classical numerical reference is available; no native GMD Action
or qualified acceleration result is available.**

The [reference source and tests](gmd-reference/README.md) cover force derivatives,
full discrete covariance, physical lag covariance, hidden-coordinate isolation
and restart identity. They are deliberately separate from a native module.
Native integration remains conditional on a confirmed atomic-estimator benefit.

The initial route, B0, perturbs harmonically coupled auxiliary dynamics and
admits either no scalar bias (GMD-I) or a frozen compatible scalar bias on real
collective variables (GMD-II). GMD is an independent sampling proposal; OPES is
an optional bias partner and practical baseline. Joint adaptive optimization
(GMD-III) is deferred.
The objective is lower total cost at a prescribed error for atomic equilibrium
observables. Physical reaction rates and path timing are outside this scope.

The source baseline is official master
`a639a8d35a0b2afd566112a72d1e17425e143b94`.
Source progress is on `feat/gmd`. Site configuration, models, trajectories and
case-specific scientific evidence are intentionally maintained outside this
portable developer note.

## Additional isolated references

The [canonical thermostat reference](gmd-reference-m2/README.md) and the
[Metropolized finite-proposal reference](gmd-reference-m3/README.md) have their
own numerical and sampling contracts. The latter uses reversible Hamiltonian
softening proposals with an exact-target acceptance correction. It is an
HMC/NCMC-family comparison, not a new gauge algorithm or a native integration.
All remain synthetic developer references. The B0 equations below describe the
historical auxiliary route and must not be applied to the later proposal map.

## Historical B0 mathematical starting point

For physical positions and momenta \(q,p\), real CVs \(s=\xi(q)\), auxiliary
coordinates and momenta \(z,r\), and \(\beta=(k_BT)^{-1}\), define

\[
H=U_0(q)+V_s(\xi(q))+
\tfrac12(z-\xi(q))^TK(z-\xi(q))+
\tfrac12p^TM^{-1}p+\tfrac12r^TM_z^{-1}r.
\]

Here \(U_0\) includes explicitly retained physical walls. \(V_s\) is a scalar
sampling bias to remove in analysis. All masses, spring and force-form friction
matrices are constant symmetric positive definite in the first version.
Let \(J_\xi=\partial\xi/\partial q\) and \(A_i(s)^T=-A_i(s)\):

\[
\begin{aligned}
dq &= M^{-1}p\,dt,\\
dp &= [-\nabla U_0-J_\xi^T\nabla V_s+
J_\xi^TK(z-s)-\Gamma_qM^{-1}p]dt+
\sqrt{2\beta^{-1}\Gamma_q}\,dW_q,\\
dz &= [M_z^{-1}r-A_1(s)K(z-s)]dt,\\
dr &= [-K(z-s)-(\Gamma_z+A_2(s))M_z^{-1}r]dt+
\sqrt{2\beta^{-1}\Gamma_z}\,dW_z.
\end{aligned}
\]

The fields may depend on physical CVs, but not on auxiliary coordinates or
momenta in B0. Their auxiliary-block divergence is then zero. For
\(z\in\mathbb R^d\) and constant \(K\), integrating out \(z\) gives a constant
factor; the atomic marginal is proportional to
\(\exp[-\beta(U_0+V_s)]\). Reweight atomic observables with
\(w=\exp(\beta V_{\rm rem})\), where \(V_{\rm rem}\) explicitly lists removable
scalar terms. Do not include the auxiliary spring in B0 weights.

Periodic domains, variable coupling, auxiliary-coordinate bias and unequal
temperatures require separate derivations. A one-dimensional antisymmetric
field vanishes and is useful only as a zero-field regression.

At fixed physical positions, \(X_a=(z-s,r)^T\) follows a linear OU process:

\[
L=
\begin{pmatrix}
-A_1K&M_z^{-1}\\
-K&-(\Gamma_z+A_2)M_z^{-1}
\end{pmatrix},\qquad
S=\beta^{-1}\operatorname{diag}(K^{-1},M_z).
\]

For step \(h\), use \(E=e^{hL}\), \(Q=S-ESE^T\), and
\(X'_a=EX_a+Q^{1/2}\eta\), \(\eta\sim\mathcal N(0,I)\).
Validate the covariance against the continuous Lyapunov identity and an
independent block-exponential calculation. Reject material negative
eigenvalues; do not conceal instability by arbitrary clipping.

Exactness of this conditional step does not establish exact sampling by its
composition with an approximate atomic integrator. Full timestep convergence
and host call ordering are independent acceptance gates.

## Qualified reference boundary

The reference implements both U(h/2)-P(h)-U(h/2) and the cyclic U(h)-P(h)
schedule. Adjacent fixed-q auxiliary updates compose by the OU semigroup.
With conditional-equilibrium auxiliary initialization the atomic path law
agrees, while stored auxiliary phase differs. Checkpoints explicitly distinguish
`committed` and `post_atomic`; force-only evaluation advances no RNG state.

The current host post-force callback is not evidence of two independent
auxiliary half-step hooks. A native implementation must qualify the split it
actually executes, including host thermostat and restart phase. This prototype
uses standalone same-build state serialization solely to audit the equations;
a future PLUMED Action must reuse the existing state machinery below.

A passed numerical reference is not evidence of lower cost at target error.
Finite-horizon cost/error scores can screen a candidate, but a speedup claim
requires nonlinear timestep resolution and predeclared time-to-precision
checkpoints with independent replicas and censored outcomes.

## Implementation plan

The proposed module is `src/gmd/`; the proposed Action name is
`GMD_EXTENDED`. Neither is currently an available input keyword.
Keep the numerical propagator independent of MD APIs, with explicit state,
field, checkpoint and analysis contracts. Follow the repository's module,
license, formatting and regression-test conventions.

1. Validate the mathematical prototype and meaningful atomic observables.
2. Establish benefit against tuned Langevin, zero-field auxiliaries and GLE
   before investing in full molecular implementation.
3. Trace the actual MD interface and implement pure force/energy evaluation
   separately from state advancement.
4. Integrate an isolated native candidate and qualify forces, timestep,
   restart, repeated calls and parallel behavior.
5. Evaluate matched reactive systems using independent references, frozen
   selection and total cost accounting.

At this baseline, `ExtendedLagrangian.cpp` already implements the core
`hasCheckpointState/writeCheckpoint/readCheckpoint` interfaces, including
auxiliary variables, cached forces and RNG. Inspect and reuse this machinery
before creating another serialization system. The historical v2.10 restart
warning must not be treated as proof that current master lacks checkpoints.

Command API 14 also provides explicit state-frozen auxiliary evaluation modes;
see [explicit-auxiliary-context.md](explicit-auxiliary-context.md).
These modes help separate evaluation from update. They do not automatically
supply host half-step hooks, a correct coupled splitting or a paired restart.

A prospective update must commit exactly once per declared accepted step or
substep. Test initialization, repeated force calls, `run 0`, adjacent runs,
state mismatch, interrupted writes and independent replica streams.
Pair physical, scalar-bias and auxiliary state at the same integration phase.
Distinguish exact auxiliary replay from a host thermostat's statistical restart.

A small LAMMPS interface is conditional on evidence that the existing lifecycle
cannot represent the chosen integrator. Avoid additional expensive physical
force evaluations where possible, and measure CV, MPI and CPU/GPU overhead.
Existing GPU potential inference does not make the auxiliary core GPU-resident.

## Scientific acceptance

Continuous invariant-measure correctness is necessary but not sufficient.
Measure the error and correlation of reweighted **atomic** observables.
Auxiliary circulation, more apparent crossings, or higher raw throughput alone
do not establish a benefit.

Use independent training, selection and confirmation trajectories. Give
baselines the same CV information, scalar bias, potential, target ensemble and
accuracy requirements. Include preparation, calibration and failures in
first-use cost; report amortization separately. A reference with unresolved
uncertainty cannot certify a speed ratio.

Constant linear auxiliaries are related to generalized Langevin methods.
The antisymmetric construction and the combination of OPES with extended
variables are established prior art. Compare their appropriate implementations
rather than claiming those ingredients as new. Retain negative outcomes.

## References

- Ma, Chen and Fox (2015),
  [A Complete Recipe for Stochastic Gradient MCMC](https://arxiv.org/abs/1506.04696):
  general dissipative/antisymmetric invariant-measure construction.
- Duncan, Nüsken and Pavliotis (2017),
  [Using Perturbed Underdamped Langevin Dynamics to Efficiently Sample from Probability Distributions](https://doi.org/10.1007/s10955-017-1906-8):
  related perturbations, Gaussian analysis and conditional efficiency results.
- Duncan, Pavliotis and Zygalakis (2017 preprint),
  [Nonreversible Langevin Samplers: Splitting Schemes, Analysis and Implementation](https://arxiv.org/abs/1701.04247):
  discretization bias and computational tradeoffs.
- Ceriotti, Bussi and Parrinello (2009),
  [Langevin Equation with Colored Noise for Constant-Temperature Molecular Dynamics Simulations](https://doi.org/10.1103/PhysRevLett.102.020601):
  a tuned GLE comparator.
- Hulm, Schiller and Ochsenfeld (2025),
  [Combining Fast Exploration with Accurate Reweighting in the OPES-eABF Hybrid Sampling Method](https://doi.org/10.1021/acs.jctc.5c00395):
  prior art and a practical competitor for OPES with extended variables.
