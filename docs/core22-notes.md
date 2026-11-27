# Core 22: AAD tape engine

## What was studied (public material only)

- Griewank & Walther, *Evaluating Derivatives* (SIAM 2008): reverse mode, tapes,
  checkpointing.
- Giles & Glasserman, "Smoking adjoints: fast Monte Carlo Greeks" (Risk, 2006):
  pathwise adjoints in Monte Carlo.
- R. Hogan, "Fast reverse-mode automatic differentiation using expression templates in
  C++" (ACM TOMS 2014), the paper behind Adept: statement-level recording.
- A. Savine, *Modern Computational Finance: AAD and Parallel Simulations* (Wiley 2018):
  tape design, per-path rewinding, multi-threaded AAD.
- Public documentation of CppAD, Adept and XAD. The authors did not consult third-party
  source repositories; algorithms were written from published papers, public documentation,
  and published algorithmic descriptions in the cited references (an author attestation).

## Design

- **Flat tape, structure of arrays.** Per node: one `uint32_t` `end` offset, one `uint64_t`
  process-wide handle identity (`ids_`), and one `double` adjoint slot (lazily resized on
  sweep). Per dependency: an `int32_t` argument index and a `double` partial. Reverse sweep
  is one tight loop. `std::vector` keeps its capacity after a rewind, so once the maximum
  path shape is reached there are no further tape backing-vector allocations on the ordinary path
  (for both `AD` and `naive::Var`, backing buffers can grow once when a deeper branch such as an
  in-the-money, near-tie ATM, or cancellation-recovery path is first encountered; cold
  extreme-observation and taped near-tie recovery paths also allocate per-path scratch vectors
  outside the tape whose footprint scales with the step count `m` and multi-bucket `ExactSum`
  expansion storage—including `m`-element 12-bucket `ExactSum` suffix/prefix arrays—so neither
  reported tape-byte figure (`peak live logical tape` nor `alloc`) bounds total worker memory). `Tape` is non-copyable and non-movable.
  On the destroying thread, `~Tape()` clears `Tape::active()` if the tape is active and
  nulls the saved previous-tape pointer of every live `UseTape` guard that shadows it
  (guards form a thread-local intrusive chain), so a nested guard can never restore a
  destroyed tape on scope exit. A tape must not be destroyed while it is active or shadowed
  on a *different* thread.
- **Identities and epochs.** Every tape and every node carries a process-wide 64-bit identity drawn from
  an exhaustion-checked counter (each tape reserves disjoint 65,536-ID blocks via `next_uid_block_checked`
  so multi-threaded workers never contend on a shared atomic per node): it issues `1..UINT64_MAX` and then throws
  `std::overflow_error` forever, so it never wraps, never issues the reserved value `0`, and
  never reissues an identity. Likewise, `Tape::clear()` increments its per-tape `uint64_t`
  `clear_epoch_` through an exhaustion-checked helper BEFORE clearing any backing vectors,
  throwing `std::overflow_error` if saturated so pre-clear empty marks can never become valid
  again by epoch wrap. Handle identity is therefore enforced wherever a handle is
  *used through a checked entry point*: `AD::adjoint()`, `naive::Var::adjoint()`,
  `Tape::adjoint(Node, id)`, every recording operation (arithmetic on `AD` / `naive::Var`),
  and opaque `Mark` validation in `rewind()` / `propagate_to()`. Through those entry points
  a handle or mark cannot alias across tapes, rewinds, clears, or destroyed-tape address
  reuse (`std::logic_error`). The raw index accessor `Tape::adjoint(Node)` is deliberately
  bounds-checked only (`std::out_of_range`): it takes a bare index, carries no identity, and
  will address whatever node currently occupies that slot.
- **Statement-level compression ("operator graph compression").** `AD y = expr;` builds a
  compile-time expression tree, evaluates it once and records a single node. Its partials
  are the chain-rule products along each leaf-to-root path, computed at record time.
  Intermediate results never reach the tape.
- **Passive values are free.** Plain doubles and AD values that do not depend on any input
  record nothing.
- **No active tape.** Operations that do not touch a tape stay legal without one: reading a
  handle's cached `value()`, copying a handle, comparing handles (`<`, `>` compare cached
  values), and passive arithmetic. Operations that need a tape fail closed with
  `std::logic_error` when none is active: materializing an arithmetic expression that has a
  tape-attached operand (`AD y = x * x;`, `x += 1.0`, any `naive::Var` operation on an
  active operand), `make_input()`, and reading adjoints through the handle methods
  (`AD::adjoint()`, `naive::Var::adjoint()`). An active operand is never silently demoted
  to a passive value.
- **Path-wise rewinding.** Inputs and path-independent setup (per-step drift, diffusion,
  remaining-rate suffix discounts) are recorded once, then `mark()`. For each path: record,
  seed the payoff adjoint with `1.0` on the fast path, sweep down to the mark, `rewind`.
  Setup adjoints accumulate across paths per worker (retaining raw worker sums rather than
  per-worker rounded means, so subnormal sensitivities down to `denorm_min()` never underflow
  under pre-division by `paths` and cross-worker reduction avoids per-worker division rounding);
  if any reported sensitivity component (`spot`, `vol`, or `rate`) is non-finite after the worker's
  unscaled pass, that worker replays once with an exact power-of-two seed shift (`2^-512`) into a
  separate shifted raw-sum buffer while retaining all finite unscaled raw sums; cross-worker
  reduction then selects per `(worker, component)` (keeping each worker's finite unscaled raw sum
  at binary exponent `0` and using the shifted raw-sum buffer at `+512` only for workers whose
  unscaled raw sum for that component is non-finite), accumulates raw sums in `ExactSum`, and
  divides once by total `paths` via `exact_div_u64_pair`. Peak
  live logical tape payload stays at one path: in the archived v0 layout (before per-node
  64-bit `ids_` and suffix-rate discounted payoff evaluation were added), that was 54.5 KB per
  worker; in the current layout (`bytes()` counting `end_`, `ids_`, `arg_`, `partial_`, and
  `adj_`), `docs/bench22_current_m2max.txt` (`./build/bench_aad 1000 252`) records a 1,000-path
  single-worker observed maximum of 513 nodes / 1,765 entries per path and 71.8 KB live logical
  payload (102.0 KB `std::vector` capacity under `libc++` on Apple M2 Max), which corresponds by
  derivation to a 1,261-node / 1,259-entry setup prefix (505 inputs, 252 diffusion scales, 252
  variance drifts, 251 remaining-rate suffixes, 1 total rate) plus one path of 513 nodes / 1,765
  entries: 1,774 nodes x 20 B (`end_` + `ids_` + `adj_`) + 3,024 entries x 12 B = 71,768 B. On the
  larger 100,000-path run (`./build/bench_aad 100000 252`), the independently tracked single-worker
  observed maxima are 2,729 nodes / 6,249 entries per path and 169.9 KB live logical payload
  (node, entry, and byte maxima are recorded independently without branch tagging). `allocated_bytes()` depends on the standard library's
  `std::vector` growth policy.
- **Overflow-, underflow-, and cancellation-safe scaling.** Both `sqrt(dt)` and `rate[k] * dt`
  use exponent-safe power-of-two scaling (`std::frexp` / `std::ldexp`) so tiny maturities down
  to `denorm_min()` with `m > 1` never round `dt` to zero. At setup time (`make_setup`), suffix
  and total rate sums of the per-step `rate[k] * q_dt * 2^e_dt` products (where `q_dt` is the
  rounded binary64 significand ratio of `maturity / m`) are accumulated unconditionally with a
  12-bucket Shewchuk exact non-overlapping expansion (`detail::ExactSum`, shifts `-3072, -2560,
  -2048, -1536, -1024, -512, 0, 512, 1024, 1536, 2048, 2560` spanning `[-4000, +3500]` with exact
  IEEE-754 round-to-nearest-even extraction). At path-evaluation time (`path_payoff`), ordinary
  paths accumulate rounded per-step diffusion increments directly in binary64 `cum` (1
  statement-tape node per step), while paths whose prepass detects large steps/rates (`> 16`),
  cancellation, or extreme exponents switch conditionally to exact 12-bucket `ExactSum`
  cumulative-log and suffix-rate recovery so low-order contributions survive arbitrarily large
  cancellations (e.g. `{-2^60, 2^60, 1}`, `{-DBL_MAX, -DBL_MAX, DBL_MAX, DBL_MAX}`,
  unrounded suffix rates `{0, 2^60, 1}`, `±V^2` steps above `2^2000`, `-0.5*m_lo^2` TwoProd
  residuals, and cross-bucket fixtures at `H=2^511` and `H=2^-513`) across `double`, `aad::AD`, and
  `aad::naive::Var`. The variance drift is formed from the diffusion scale `vol * sqrt(dt)` as
  `(-0.5 * scale) * scale` (never from `vol * vol`). Per-step log increments use the inline
  recurrence (1 statement-tape node per step on ordinary and exact-product factored steps) and
  switch to the factored form `diff * (z - 0.5 * diff)` when private `make_setup` provenance
  proves `vdrift` and `diff` are coupled (`vdrift = (-0.5 * diff) * diff`) and separate products
  overflow or fall in the Sterbenz cancellation window `0.25 * diff <= z <= diff` (manual or
  mutated setups without verified coupling evaluate and differentiate `vdrift + diff * z`
  separately); when a finite coupled diffusion carries a
  nonzero TwoProd residual `diff_lo`, the active corrected increment is materialized in a temporary
  before accumulating onto `cum` (adding 1 extra statement-tape node on that rare step). When `|total_rate| > 700` or the discounted strike is near/in subnormal range,
  `strike * exp(-total_rate)` is evaluated in log space via a high/low split
  `ln(strike) - total_rate` (combining strike, discount, and full timestep scale `q_dt * 2^e_dt`
  before rounding rate sensitivity for both negative and non-negative `e_dt`, and carrying a
  zero-primal centered rate adjoint bridge so representable rho survives for both underflowing
  discounted strikes and primal-omitted observations without any fixed timestep cutoff). On
  non-extreme paths, in-path observation growth factors use a Welford incremental mean
  (`mean += (x - mean) / k`); on extreme-exponent paths (`extreme_obs`), observations are instead
  reduced via an exponent-aligned sum at `p_max` (paired with a separate zero-primal bridged
  contribution on taped types for primal-omitted observations). Independently, across paths, each
  worker retains an unrounded `ExactMeanAcc` accumulator (compensated sum on normal payoffs,
  promoting automatically to `ExactSum` before any subnormal `< 2^-500`, extreme `> 2^900`, or
  third-order residual bit can be lost),
  merged across workers via `merge_from` and rounded to binary64 once at the end via exact 64-bit
  integer count division (`exact_div_u64_pair`, shared with `merge_mean`), preserving constant
  values bit-for-bit at both `denorm_min()` and `DBL_MAX`, exact multi-path subnormal sequences
  (`{d, 2*d} -> 2*d`, `{d, d, 2*d, 2*d, 2*d} -> 2*d`), 4-value third-order midpoints
  (`{1, 2^-53, 2^-110, 0} -> nextafter(0.25, 1)`), and exact 64-bit count midpoint decisions
  (`merge_mean(d, 2^53+1, 2*d, 2^53) == d`) across any `m`, path count, or worker count.
  Any sensitivity that remains non-finite after final normalization is rejected with
  `std::overflow_error`. Likewise, if a path's certified payoff interval in `try_direct_unit_diff`
  (enclosing in-window Taylor/product truncation remainders for `|g| < 2^-40`, 106-bit
  double-double `exp` bounds for `|g| >= 2^-40`, and any uncertified below-`-3400`-exponent tail)
  has finite lower and upper endpoints that round to distinct binary64 values—establishing that
  the interval crosses a binary64 rounding boundary—`path_payoff` fails closed with
  `std::overflow_error` (`"mc_asian: payoff rounding could not be certified at a binary64 midpoint"`);
  separately, the shared near-ATM / scaled-rate / extreme-observation moneyness helper
  (`certify_moneyness_sign`, covering `|delta_i| <= 1.0`) classifies exercise into `CertifiedITM`,
  `CertifiedNonExercise` (zero or negative -> passive `0.0`), `Inconclusive` (fails closed with
  `std::overflow_error("mc_asian: payoff exercise sign could not be certified")`), or `NotApplicable`
  (outside `|delta_i| <= 1.0` or intermediate bounds, where the branch's non-certified fallback decides
  exercise); when `CertifiedITM` holds (and `try_direct_unit_diff` does not take precedence in the
  extreme-observation branch), the primal payoff is rounded from the helper's exact `8!`-scaled sum
  with a libm-evaluated discount (sign certified, payoff value not interval-certified).
  When `try_direct_unit_diff` cannot be applied (e.g. `m > 2^37` or non-finite intermediate bounds),
  the ordinarily rounded binary64 result is returned without interval certification.
  On public `path_payoff` calls for taped types, an RAII rollback guard rewinds the active tape
  to its pre-path mark on both returned failure statuses and exceptions thrown during path
  recording (`price_and_greeks` discards its worker-local tape on failure). In the near-tie rate
  recovery path (`ExtremeNearTie`, gated on rate metadata independently of optional `Setup::vol`),
  per-prefix truncation, rounding, and fallback/omitted-observation error bounds (`bk_errs`,
  `bk_tail_exp_ub`, `bk_uncert`) adaptively refine the tiny-delta Taylor degree (`4 -> 8 -> 12 -> 16`)
  when prefix cancellation exposes the remainder, and fail closed with
  `std::overflow_error("mc_asian: rate sensitivity could not be certified")` if any representable rate
  sensitivity remains uncertified after refinement. All recovered-vega paths differentiate the exact
  implemented step diffusion `sdt * (z_k - vol_k * sdt)` (`sdt = fl(sqrt(dt))`, requiring normalized
  `0.5 <= sdt_man < 1.0` whenever `Setup::vol` is populated) so primal and derivative share one
  consistent coefficient definition. `make_setup` validates shape, finite domains, AND live tape
  identities of every attached handle (`spot`, `vol`, `rate`) before recording onto the active tape,
  and public `path_payoff` validates non-empty equal-length `Setup` curves (including conditional
  scaled and centered rate-curve invariants, zero primal values across `total_rate_centered` and all
  `rem_rate_centered` entries when `has_rate_centered` is set, normalized `q_dt` in `(0.5, 2.0)`
  whenever `vol` or `rate` is populated, normalized `sdt_man` in `[0.5, 1.0)` when `vol` is
  populated, and rejection of nonzero or tape-active terminal entries of `rem_rate`,
  `rem_rate_scaled`, and `rem_rate_centered`), exact-length `std::span<const double>` (`z.size() == m`)
  finite `z` draws, and finite non-negative
  `strike` with `std::invalid_argument` before touching the tape. `TapeStats` tracks separate
  per-path node/entry extrema (`min_nodes_per_path`/`nodes_per_path`,
  `min_entries_per_path`/`entries_per_path`), a per-path live logical byte minimum
  (`min_peak_bytes`), and worker-wide byte maxima (`peak_bytes` and `peak_allocated_bytes`) across
  per-path evaluation, post-rewind setup propagation, and shifted replay.
- **Threads.** One tape per thread (`thread_local` active-tape pointer), deterministic
  counter-based per-path random numbers, and per-(worker, component) raw-sum sensitivity
  reduction (`detail::merge_worker_component`): every multi-worker component preserves each
  worker's finite unscaled raw adjoint sum at binary exponent `0` (using the `2^-512` shifted
  replay raw sum at exponent `+512` only for workers whose unscaled raw sum for that component is
  non-finite), accumulates raw sums in `ExactSum`, and divides once by total `paths` via
  `exact_div_u64_pair`. Because
  floating-point summation grouping varies with thread partitioning, outputs agree to
  floating-point rounding tolerance (tested: `< 1e-12` across 1 vs 4 threads in tests;
  `3.86e-15` max `|vega_i|` difference across tapes/threads (1 and 12 threads) in the v0 log
  `docs/bench22_m2max.txt`, and `1.61e-15` (1,000 paths) / `1.74e-13` (100,000 paths) max
  `|price/greek|` difference in the current log `docs/bench22_current_m2max.txt`).

## Historical v0 Baseline on Apple M2 Max

Arithmetic Asian call, Black-Scholes with a vol and a rate per step, 252 steps,
100,000 paths, 505 inputs (`docs/bench22_m2max.txt`, preserved unmodified from the v0
baseline run before per-node 64-bit `ids_`, `allocated_bytes()` reporting, suffix-rate
discounted payoff evaluation, overflow-safe means, and dynamic `P`-input formatting were
added; the v0 code is not part of this repository, so these timings are historical).

| Method | 1 thread | 12 threads |
|--------|----------|------------|
| Price only | 313.5 ms | 45.1 ms |
| Price + all 505 Greeks, statement tape | 1,047.5 ms (3.3x 1-thread price) | 140.4 ms (3.1x 12-thread price) |
| Price + all 505 Greeks, operation tape | 1,288.2 ms (4.1x 1-thread price) | — |
| Bump and revalue (estimated, 506x 1-thread price) | ~158.6 s | — |

- Single-thread comparison: all 505 sensitivities take 1,047.5 ms (3.3x single-thread
  price) vs ~158.6 s estimated single-thread one-sided bumping (~151x speedup; ratio grows
  with input count).
- 12-thread comparison: 140.4 ms vs 45.1 ms price-only (3.1x 12-thread price).
- In the archived v0 layout (before per-node 64-bit `ids_`), statement-level recording used
  60% fewer tape nodes and 40% less live logical payload than one node per operation, and
  took ~19% less wall time (1.23x faster end to end: 1,047.5 ms vs 1,288.2 ms).

Tests check analytic derivatives of a mixed expression to scaled `1e-13`, `pow(0, 0)`
derivative `0.0`, rewind accumulation against exact analytic derivatives, closed-form
Black-Scholes price differentiated by AAD against central finite differences (`1e-7` to
`1e-8`), MC AAD against CRN central finite differences (`1e-5`), single-step MC price,
delta and vega against closed-form European Black-Scholes, and statement vs operation tape
parity to scaled `<= 1e-11` (`tests/test_aad.cpp`); negative controls check foreign-tape
rejection on nested tapes, no-active-tape rejection, outer-tape destruction under a nested
guard, stale/address-reused handles through every identity-checked accessor, identity-counter
exhaustion, wired capacity limits, direct `make_setup` and `Setup` exponent-bound
(`±1200`/`±1201`, `±700`/`±701`), normalized `q_dt` (`(0.5, 2.0)`) and `sdt_man` (`[0.5, 1.0)`), terminal zero/passive rate-suffix, zero-primal centered rate,
and 1-step/2-step non-finite `z` validation (all verifying unchanged `TapeSnap`), explicit
`(spot, MoneynessBranch, ObsLoopKind)` degree-4 OTM tuples, `CertifiedITM` active delta and
cancelling prefix rate-bracket controls (including `ln(1.5)`, sub-`denorm_min()` `-2^-1075` ->
exact `+2^-53`, non-power-of-two `d=(1+2^-27)*2^-31` quadratic-residual `drate[4]`, degree-6
adaptive `59*d^6/360` `drate[7]`, degree-12 adaptive `drate[13]`, degree-16 tiny-delta and
`dd_exp` `UncertifiedRateGreek` fail-closed logical-`TapeSnap` rollback
with per-vector backing capacities and buffer addresses unchanged across `rewind` and retry
(`RewindCapProbe`, test-hook build only: `after == before` across all five backing vectors,
seeded nonzero prefix adjoints, and repeat-throw snapshot equality `sa2 == sa`), per-prefix
omitted-observation bound enclosure and direct `detail::certify_rate_prefix` omitted-tail
relative/absolute/non-finite threshold controls, empty-`Setup::vol` ordinary, overflowing
cancelling (`T=4, vol=z=DBL_MAX`), factored-step (both `direct_unit_ok == true` 2-step and
`direct_unit_ok == false` 3-step scaled-fallback `vdrift=-inf`, exact `dvol[1] == -2^512`),
underflowing-observation (`vol=sqrt(1492)` and `T=2^100, spot=denorm_min() -> 2^-1026`), manual
independent `(vdrift=-0.5, diff=1.0) -> (W, 0)`, manual/mutated factored-window
`(vdrift=-1.0, diff=1.0, z=0.5) -> exp(-0.5)`, same-value new-handle `vdrift` ID & bridged `effective_vol_ptr` gate, shared-vol bridged `5d/4 -> d` (vs 4 independent zeros), and unified cross-role bridged rounding (shared rate+vol `-1.125d -> -d` vs distinct `-2d, 0`,
mixed uncentered+centered `-0.75d -> -d`, and aliased spot+diff common-denominator `h=3d -> exact 1.0`)
controls, empty-`Setup::rate` near-tie (`spot=2, strike=1, rate={2^-60,0}`), mutated `rem_rate`/`rate`
provenance gating (`(1+exp(-17))/2`), stale scaled-rate sign-flip gating (`total_rate = -2^-600`
passive zero vs `+2*2^-600` active ITM), and 2-step partial-stale scaled-rate preservation (`rem_rate[0] = -d`
retaining valid scaled total `d/2 -> 2^-51` and sensitivity `-2^1022`), `ExactScaledPos::add_from(self)`
carry-propagation & pure-`2^63` limb-erasure, `INT64_MIN`-shift quotient (`add(2, INT64_MAX) -> 1.0`),
aliased `subtract_signed` (larger- and smaller-operand aliases, finite and non-finite), wide-gap
(`2^(64*10^12) - 1`) gap-free `div_signed_diff_u128_pow2_to_double` rounding, single-rounding
limb-quotient midpoint (`2d*(1+exp(-64))/4 -> -d` vs exact `-d/2 -> 0`),
consistent manual-centered distinct-handle differentiation across `Ordinary`/`ExactCum`/`ExtremeObs`
loops, and probe-verified 4-step subnormal curve rho controls
(`PublicRate` / `OriginalRate` independent `-d` & shared-handle `-2d`, manual independent
`ManualSuffix` `(0,0,0)` at `spot=d`, `(-d,-d,-d)` uncentered / `(-2d,-2d,-2d)` centered with
separate handles & `e_dt=1` at `spot=4d`, and aliased `ManualSuffix` `-> -d`), and all-passive worker `TapeStats::min_peak_bytes`/`peak_bytes`), bridged-vega
`sdt*(z - vol*sdt)` zero-crossing & adjacent draws, extreme-rate/huge-vol/
`DBL_MAX`-spot/overflow MC boundaries (including overflowing local vega `V=2^1023 -> -2V/3`,
sub-`denorm_min()` local vega `-2^-53`, cum+suffix cancellation `drate[1]=-2`, ATM convexity
at both unit and `denorm_min()` spot, single-step `denorm_min()` rounding, finite `ExactSum`
`-2^1025` tail tie-breaking, and deep `-1400` subnormal survival), and 1-thread vs 4-thread
parity across spot and all vol/rate sensitivities to absolute `< 1e-12`
(`tests/test_negative_controls.cpp`).

## Next steps for core 22

- Vector (multi-adjoint) mode for several payoffs at once (a book of trades).
- Checkpointing for long paths (store states every k steps, re-record on the way back).
- Smoothed payoffs (digitals, barriers) so pathwise Greeks stay valid.
- Hooks for hand-written adjoints of hot kernels (e.g. a calibrated local-vol surface).
