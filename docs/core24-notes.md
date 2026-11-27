# Core 24: sparse LDLᵀ for QP and interior-point solvers

## What was studied (public material only)

- T. Davis, *Direct Methods for Sparse Linear Systems* (SIAM 2006): elimination trees,
  row-subtree reach, sparse triangular solves.
- J. Liu, "The role of elimination trees in sparse factorization" (SIMAX 1990): path-compressed
  elimination tree construction and column counts.
- Amestoy, Davis, Duff, "An approximate minimum degree ordering algorithm" (SIMAX 1996):
  quotient graph, approximate external degree, supervariables, element absorption,
  dense-row handling.
- George & Liu, *Computer Solution of Large Sparse Positive Definite Systems* (1981): RCM.
- R. Vanderbei, "Symmetric quasi-definite matrices" (SIOPT 1995): why no run-time
  pivoting is needed for KKT systems kept quasi-definite.
- Stellato et al., "OSQP: an operator splitting solver for quadratic programs"
  (Math. Prog. Comp. 2020) and the public OSQP / QDLDL / Clarabel / CHOLMOD docs.

Several mature open-source solvers exist for these algorithms (QDLDL, SuiteSparse AMD,
CHOLMOD, Clarabel, OSQP). The authors did not consult third-party source repositories or
proprietary binaries; the two-phase Liu (1990) path-compressed elimination tree, ascending
row-subtree numeric solve, and ADMM solver were written from textbook mathematical definitions
and published papers. This is an author attestation, not an independently verifiable property
of the code.

## The "pivoting heuristics and stabilisation constants", in plain terms

As described in the published literature on quasi-definite KKT solvers, three standard ideas apply:

1. **Order for sparsity, not for stability.** A KKT matrix `[P+σI, Aᵀ; A, −diag(1/ρ)]`
   is quasi-definite, so every symmetric permutation has an LDLᵀ factorization with
   `n` positive and `m` negative pivots. The ordering (AMD) is chosen once from the
   pattern; there is no numerical pivoting at run time.
2. **Static regularization.** A pivot smaller than `ε` (here 1e-12), or of the wrong
   sign, is replaced by `sign·δ` (here 1e-7). Typical values in the literature are
   δ between 1e-9 and 1e-7. `σ` (1e-6) on the primal block keeps P+σI definite.
   Regularization applies to finite pivots only: if an intermediate update, an `L` entry,
   or a raw pivot overflows to inf/NaN on finite input, `factor()` throws
   `std::overflow_error` and leaves the previous factor intact (the PSD check maps this to
   `Inconclusive`, `solve_qp` to `numerical_failure`).
3. **Residual-monitored iterative refinement** attempts to reduce the error introduced by
   regularization on well-posed regularized systems, rejecting non-finite or worsening
   updates (note: `pivot_eps` and `pivot_delta` are absolute thresholds, and `solve()` returns
   the **absolute** infinity-norm residual `‖K x − b‖∞`; callers solving small-magnitude or
   unscaled systems should gate on `regularized() == 0`—or scale `pivot_eps`/`pivot_delta` to
   `max|K_ij|`—and normalize the residual against problem scale, and for truly singular or
   inconsistent systems no refinement can eliminate the residual).

The constants are tunable in `LdlOptions` / `QpSettings` (in `solve_qp`, `QpSettings::rho` and
adaptive `rho` updates are clamped internally to `[1e-6, 1e6]`).

## What is implemented

- `qc/sparse.hpp`: CSC, triplet assembly, transpose, products, symmetric permutation.
- `qc/ordering.hpp`: natural, RCM, exact minimum degree, and AMD (quotient graph,
  approximate degree bound, supervariables, aggressive absorption, dense rows appended
  last in discovery order, with original degree as the tie-breaker on the non-dense heap).
- `qc/ldl.hpp`: `analyze` (ordering + etree + 64-bit column counts, deferring numeric
  factor storage allocation until `factor()`), `factor` (up-looking numeric LDLᵀ, reusable
  for new values on the same pattern), `solve` with residual-monitored refinement computed
  from the owned permuted matrix `C_`, inertia counts (`positive_pivots()`, `negative_pivots()`).
- `qc/qp_admm.hpp`: OSQP-style ADMM QP on top of the factorization, with fail-closed input
  and finiteness validation and adaptive ρ that only refactors (symbolic analysis is reused).

Tests (`tests/test_sparse.cpp` and NC-04 in `tests/test_negative_controls.cpp`) check the symbolic fill against dense structural elimination, ordering-specific RCM bandwidth and minimum-degree pivot selection, normalized residuals below `1e-12` (SPD) and `1e-11` (quasi-definite KKT), inertia of quasi-definite and mixed-sign systems, regularization plus NC-04(e) out-of-scope lifetime safety, a box QP against its closed-form solution, and full KKT primal/dual/complementarity checks on a 300-asset portfolio QP; the suite is configured to run under ASan+UBSan in CI (`.github/workflows/ci.yml`).

## Current-Revision Measurements on Apple M2 Max (single thread, `docs/bench24_current_m2max.txt`)

Measured on `2026-11-27` with the portable Release build (`-DCMAKE_BUILD_TYPE=Release -DQC_WERROR=ON -DQC_NATIVE=OFF`, Apple clang 21.0.0, `libc++`), with source and `CMakeLists.txt` SHA-256 provenance configured to be checked 1-to-1 in `.github/workflows/ci.yml`. Note: `analyze ms` covers full `Ldl::analyze()` (ordering + permutation + entry map + symbolic column counts), not ordering alone.

| Matrix | n | natural nnz(L) | RCM nnz(L) | AMD nnz(L) | AMD analyze + factor |
|--------|---|----------------|------------|------------|----------------------|
| 2D grid 200×200 | 40,000 | 7.96M | 5.35M | 0.98M | 37.6 + 40.26 ms |
| 2D grid 400×400 | 160,000 | 63.8M | 42.7M | 5.04M | 167.3 + 318.31 ms |
| Portfolio KKT, 2,000 assets × 20 factors | 4,041 | 2.09M | 44,230 | 44,230 | 2.6 + 1.03 ms |
| Portfolio KKT, 50,000 assets × 100 factors | 100,201 | 1.26B | 5.11M | 5.11M | 310.1 + 256.52 ms |

- Writing the risk model as `xᵀDx + ‖t‖²` with `t = Fᵀx` keeps the KKT matrix sparse.
  One factorization of the 4,041×4,041 sparse KKT matrix (2,000 assets × 20 factors) takes
  `1.03 ms` (vs `1,182 ms` for a naive triple-loop dense Cholesky of an asset-count-matched
  synthetic 2,000×2,000 SPD matrix).
- Setting dense rows (the budget row and factor rows) aside and using original degree as
  the non-dense heap tie-breaker gives `310.1 ms` for full symbolic analysis (including AMD)
  and `5,105,150` nonzeros in `L` on the 50,000-asset KKT system — matching RCM's
  measured fill vs `1.26B` nonzeros for natural order.

End-to-end ADMM portfolio QP (long-only, fully invested, per-name cap; AMD + adaptive ρ):

| Assets × factors | Iterations | Time | Objective (`kkt=ok`) |
|------------------|------------|------|----------------------|
| 2,000 × 20 | 1,740 | 0.48 s | -0.144997 (343 names) |
| 10,000 × 50 | 3,620 | 9.7 s | -0.172258 (2,918 names) |
| 50,000 × 100 | 9,470 | 254.2 s (fixed ρ: 258.3 s) | -0.198349 (10,418 names) |

The ADMM layer is a demo: without problem scaling it needs thousands of iterations.

## Historical v0 Reference (`docs/bench24_m2max.txt`)

The raw stdout in `docs/bench24_m2max.txt` is preserved unmodified from the initial v0
baseline run (not in this repository's history; prior to adding the CSC structural validator,
3-way PSD Hessian check, portable `splitmix64`/Box-Muller portfolio fixture, dense factor
reconstruction check, `-ffp-contract=off`, and renaming the `order ms` column header to
`analyze ms`). That archived v0 run reported `0.39 ms` factor on 4,041×4,041 KKT (vs `807 ms`
naive dense Cholesky), `0.35 s` analyze + `0.24 s` factor on 100,201×100,201 KKT, and
`libc++`-specific ADMM times (`0.14 s` / `4.0 s` / `88 s`).

## Next steps for core 24

- Ruiz equilibration of P and A (reported in the OSQP paper to reduce iteration counts
  substantially), then solution polishing.
- Supernodal LDLᵀ with dense BLAS-3 blocks (Apple Accelerate / OpenBLAS) for large
  fill, and parallel factorization over the elimination tree.
- Interior-point driver (Mehrotra predictor–corrector) reusing the same KKT symbolic
  analysis, as described in the interior-point QP literature.
