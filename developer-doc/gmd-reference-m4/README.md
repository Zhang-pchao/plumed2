# Two-dimensional direct-current sampling reference

This standalone synthetic reference implements generalized MALA proposals on
the standard Muller-Brown (MB) potential. It is not a PLUMED Action, a LAMMPS
integrator, a new-method claim or evidence of molecular acceleration. Its purpose
is to make invariant-measure, numerical and cost comparisons reproducible.

## Target and proposals

The physical reduced potential is U=(V_MB+146.7)/20, kBT=1. The standard four
exponential coefficients are explicit in both the C++ engine and an independent
NumPy reference. MB has an analytic energy function; its partition function and
free energies here are converged numerical quadratures, not closed-form results.
The benchmark uses W=(1-eta)U with eta=0 or .5. Every method in each stratum
receives exactly the same bias, and physical estimates use exp(-eta U).

For D=diag(d,1/d), E=[[0,1],[-1,0]] and sign sigma=+/-1, define

    b_sigma = -D grad(W) + sigma alpha g(U) E grad(W)

where g=1 or exp[-(U-5)^2/8]. The added current has zero divergence under
exp(-W). The local-linearized proposal is a Gaussian with

    M_sigma(x) = I - h Jacobian(b_sigma)(x)/2
    y = x + inverse(M_sigma(x)) [h b_sigma(x) + sqrt(2 h D) noise]

This is an explicit Gaussian, not an implicitly solved nonlinear equation.
For a quadratic target and constant g, its midpoint/Cayley covariance and
opposite-sign balance are exact. For nonlinear MB, the acceptance test uses
both actual forward and reverse Gaussian densities:

    a = min(1, exp[-W(y)+W(x)] Q_-sigma(x|y) / Q_sigma(y|x))

Accept (y,sigma); on rejection retain x and reverse sigma. The density includes
log(abs(det(M))) and the transformed Gaussian quadratic at EACH endpoint.
A deterministic endpoint-local M=I fallback is part of the proposal when its
determinant is nonfinite or has magnitude below1e-6, or an entry exceeds1e6.
It appears identically in proposal generation and density evaluation.
Nonfinite point/gradient states, NaN log ratios and positive-infinite log ratios
remain conservatively unqualified. A negative-infinite log ratio from a valid
state represents zero acceptance and is counted separately as
zero_log_acceptance_rejections. It rejects with the same RNG consumption and
sign flip; it must not be confused with an invalid proposal. This distinction
matters for calibration eligibility, while leaving the transition path unchanged.

Methods:0 MALA;1 explicit-current GMALA;2 variable-mobility MALA;3 HMC;
4 BAOAB Langevin;5 local-linearized GMALA;6 local-linearized MALA.
The formal benchmark candidate is5. Independently tuned6 and selected-setting
zero-field controls prevent Hessian/preconditioning gains from being attributed
automatically to nonreversibility. HMC includes short lengths, with an independent
L/L+1 mixture. Variable mobility includes its Ito divergence and full reverse
density. BAOAB remains an unadjusted approximate-invariant baseline.

Invariant balance is not a mixing/precision/ergodicity certificate. Local saddle
amplification and harmonic variance reduction do not prove nonlinear efficiency.
Hessian algebra is cheap for this analytic2D PES; atomistic/MLIP Hessian cost and
host integration are not qualified. MC transition counts are not physical rates.

## Build and correctness checks

Requirements: a C++17 compiler, Python with NumPy, SciPy and molsimflow0.3.2.
No package installation is performed. Use fresh output directories.

    make
    python reference.py validation-reference
    python qualify.py validation-basic
    python linearized_checks.py validation-linearized
    python contract_checks.py validation-statistics
    python infinity_checks.py validation-logratio

Checks cover independent derivatives/proposal densities, skew balance and
intentionally wrong controls, exact harmonic covariance/acceptance, HMC inverse
and volume, zero-field path equality, invalid-input/restart refusal and complete
weighted statistics across a partial-block restart. They do not qualify periodic
boxes, atom ordering, constraints, MPI, virials, molecules or a native engine.

## I/O and restart

    ./sampler CONFIG OUTPUT CHECKPOINT [STOP_CYCLE [RESTART]]

core.configure writes GMD_M4_V1 configs. GMD_M4_STATE_V3 checkpoints serialize
q/p, sign, counters (including zero-log-acceptance rejections), two RNG engines, Gaussian cache, partial weighted sums and
previous region identity. Same-build exact replay is required; cross-compiler
bit identity is not promised. Historical V2 checkpoints require their retained
original executable; V3 includes the new counter. FNV is a mismatch guard; external SHA256 supplies
provenance. Outputs are never silently overwritten.

OUTPUT is a native-endian float64 diagnostic trace with six columns:
cycle,x,y,U,sign,accepted. OUTPUT.moments contains13-column contiguous fine blocks:
count,sum(w),sum(w I_A),sum(w I_B),sum(w x),sum(w y),sum(w U),
count_A,count_B,count_C,region_changes,sum(w^2),accepted_count.
A={y>=1}, B={y<1,x>=0}, C=remainder are regions, not committor-defined basins.
Every endpoint, including rejection repeats, enters the moments. Trace thinning
never determines performance scores. Exact moment aggregation equals the
full-endpoint ratio-estimator influence variance. molsimflow owns stable weight
normalization and FFT; the project owns scoring/support/admission policy.

OUTPUT '-' suppresses file output but retains the same dynamics and sufficient
statistics. Report force calls, Hessian requirements, kernel/statistics CPU,
process/analysis/archive costs, tuning and first-use costs separately. An
expensive-force limit is a model, not a measured MLIP speedup.

## Optional benchmark harness

campaign.py and summarize.py expose a fixed synthetic comparison, not an
automatic make target. Calibration uses two independent four-replica repeats;
confirmation uses32 fresh replicas and frozen source/settings. The literal
parameter grids, seeds, observable tolerances and analysis are inspectable.
A full run is substantially more work than the correctness checks:

    python campaign.py calibrate experiment --workers 4 --production 1048576
    python campaign.py confirm experiment --workers 4 --production 8388608
    python summarize.py experiment validation-reference/REFERENCE.json

These are finite-horizon variance/cost proxies. Two biased versions of MB are
one model, not two independent scientific replications. Do not claim practical
benefit from a single favorable observable, failed support or a weak comparator.

## Primary references

- Muller & Brown, original landscape: https://doi.org/10.1007/BF00547608
- Official standard coefficients: https://hisdpackage.github.io/saddlescape/Examples/Ex_2_MullerBrownPotential
- Poncet, generalized/hybrid MALA: https://arxiv.org/abs/1701.05833
- Duncan, Lelievre & Pavliotis, nonreversible variance theory: https://doi.org/10.1007/s10955-016-1491-2
- Xifara et al., mobility conventions: https://arxiv.org/abs/1309.2983
- Reused analysis library: https://github.com/Zhang-pchao/molsimflow

This delivery makes no novelty, physical-rate, practical-speedup or upstream
PLUMED integration claim. Public examples contain only synthetic inputs.

## Scope of the archived comparison adapter

The frozen `summarize.py` policy reports composite force-work and production
CPU-plus-analysis ratios. Its individual-observable guard is expressed in
force-work units; it does not also emit the corresponding individual-observable
CPU guard. A positive total-cost qualification therefore additionally requires
that explicit CPU safeguard, together with target precision, support and window
checks. Do not treat its `practical_gate` alone as a general deployment certificate.
Numerical qualification establishes the tested contracts, not scientific benefit
or a claim of novelty, molecular transfer, or physical kinetic rates.
