// SPDX-License-Identifier: MIT OR Apache-2.0
// Benchmarks for core 24: fill and time of LDL' under each ordering on PDE-like
// grids and on portfolio KKT systems, plus end-to-end portfolio QP solves.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "qc/qp_admm.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using namespace qc::sp;
using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static std::vector<Triplet> laplacian2d_triplets(idx k) {
  std::vector<Triplet> t;
  auto id = [k](idx r, idx c) { return r * k + c; };
  for (idx r = 0; r < k; ++r)
    for (idx c = 0; c < k; ++c) {
      t.push_back({id(r, c), id(r, c), 4.0});
      if (c + 1 < k) t.push_back({id(r, c), id(r, c + 1), -1.0});
      if (r + 1 < k) t.push_back({id(r, c), id(r + 1, c), -1.0});
    }
  return t;
}

// Independent symmetric upper-triangle matvec directly from raw fixture triplets (does not
// reuse qc::sp::symv_upper or Csc storage when verifying Ldl::solve() or solve_qp()).
static void symv_upper_triplets(idx n, const std::vector<Triplet>& tris, const double* x, double* y) {
  std::fill(y, y + n, 0.0);
  for (const auto& t : tris) {
    if (t.r == t.c) {
      y[t.r] += t.v * x[t.c];
    } else {
      y[t.r] += t.v * x[t.c];
      y[t.c] += t.v * x[t.r];
    }
  }
}

struct Portfolio {
  Csc P, A;
  std::vector<Triplet> tp, ta;
  std::vector<double> q, l, u;
  idx n, kf;
};

// Reproducible splitmix64 integer stream + explicit Box-Muller transform so portfolio
// benchmark fixtures avoid libc++/libstdc++ std::normal_distribution algorithm divergence
// (transcendentals std::log/std::cos follow the host libm).
static double bench_normal(uint64_t& state) {
  auto next_u64 = [&]() -> uint64_t {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  constexpr double kTwoPi = 2.0 * 3.1415926535897932384626433832795;
  const double u1 = (double(next_u64() >> 11) + 0.5) * 0x1.0p-53;
  const double u2 = double(next_u64() >> 11) * 0x1.0p-53;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}

// Long-only, fully invested, per-name cap; risk = x'Dx + ||F'x||^2 via t = F'x.
static Portfolio make_portfolio(idx n, idx kf, std::mt19937_64& rng) {
  uint64_t st = rng();
  auto N = [&]() { return bench_normal(st); };
  Portfolio pf;
  pf.n = n; pf.kf = kf;
  std::vector<Triplet> tp, ta;
  pf.q.assign(n + kf, 0.0);
  const double gamma = 5.0;  // risk aversion
  for (idx j = 0; j < n; ++j) {
    tp.push_back({j, j, gamma * (0.01 + 0.04 * std::fabs(N()))});
    pf.q[j] = -(0.03 + 0.05 * N());
  }
  for (idx f = 0; f < kf; ++f) tp.push_back({n + f, n + f, gamma});
  idx row = 0;
  for (idx f = 0; f < kf; ++f, ++row) {
    for (idx j = 0; j < n; ++j) ta.push_back({row, j, -0.2 * N()});
    ta.push_back({row, n + f, 1.0});
    pf.l.push_back(0); pf.u.push_back(0);
  }
  for (idx j = 0; j < n; ++j) ta.push_back({row, j, 1.0});
  pf.l.push_back(1); pf.u.push_back(1); ++row;
  const double cap = std::max(0.02, 5.0 / n);
  for (idx j = 0; j < n; ++j, ++row) { ta.push_back({row, j, 1.0}); pf.l.push_back(0); pf.u.push_back(cap); }
  pf.tp = tp;
  pf.ta = ta;
  pf.P = from_triplets(n + kf, n + kf, std::move(tp));
  pf.A = from_triplets(row, n + kf, std::move(ta));
  return pf;
}

static const char* name(Ordering o) {
  switch (o) {
    case Ordering::Natural: return "natural";
    case Ordering::Rcm: return "RCM";
    case Ordering::MinDegree: return "min-degree";
    default: return "AMD";
  }
}

// Every ordering that is not skipped runs a full factor + solve + independent residual check.
// A matrix passes only if (1) no completed check failed, (2) at least one check completed
// (all-skipped is a failure, not a pass), and (3) the AMD ordering, which the reference
// figures advertise, completed its check. `analyze ms` is a single-shot measurement;
// `factor ms` and `solve ms` are best-of-`reps`.
static bool bench_factor(const char* label, const Csc& K, const std::vector<Triplet>& K_triplets,
                         const std::vector<double>& signs, int reps) {
  std::printf("\n[%s]  n = %d, nnz(upper) = %d (analyze: single-shot; factor/solve: best of %d)\n",
              label, K.n, K.nnz(), reps);
  std::printf("  %-11s %12s %10s %11s %10s %9s\n", "ordering", "nnz(L)", "analyze ms", "factor ms", "solve ms", "resid");
  bool ok = true;
  int checks_completed = 0;
  bool amd_completed = false;
  for (Ordering o : {Ordering::Natural, Ordering::Rcm, Ordering::MinDegree, Ordering::Amd}) {
    if (o == Ordering::MinDegree && K.n > 20000) {
      std::printf("  %-11s  (skipped: explicit elimination graph too slow at this size)\n", name(o));
      continue;
    }
    LdlOptions opt;
    opt.ordering = o;
    Ldl f;
    auto t0 = clk::now();
    f.analyze(K, opt);
    const double ta = ms_since(t0);
    if (f.nnz_L() > 20'000'000) {
      std::printf("  %-11s %12zu %10.1f   (factor skipped: too much fill)\n", name(o), f.nnz_L(), ta);
      continue;
    }
    double tf = 1e30, ts = 1e30, last_ret = 0.0;
    std::vector<double> b(K.n, 1.0), x;
    for (int r = 0; r < reps; ++r) {
      t0 = clk::now(); f.factor(K, signs); tf = std::min(tf, ms_since(t0));
      x = b;
      t0 = clk::now(); last_ret = f.solve(x); ts = std::min(ts, ms_since(t0));
    }
    std::vector<double> kx(K.n, 0.0);
    symv_upper_triplets(K.n, K_triplets, x.data(), kx.data());
    double res = 0;
    bool finite_ok = std::isfinite(last_ret);
    for (idx i = 0; i < K.n; ++i) {
      const double d = kx[i] - b[i];
      if (!std::isfinite(x[i]) || !std::isfinite(kx[i]) || !std::isfinite(d)) { finite_ok = false; break; }
      res = std::max(res, std::fabs(d));
    }
    if (!finite_ok || res > 1e-6) {
      std::fprintf(stderr, "  ERROR: non-finite or large residual on %s (%s): res=%.3e ret=%.3e\n",
                   label, name(o), finite_ok ? res : std::numeric_limits<double>::quiet_NaN(), last_ret);
      ok = false;
    } else {
      ++checks_completed;
      if (o == Ordering::Amd) amd_completed = true;
    }
    std::printf("  %-11s %12zu %10.1f %11.2f %10.3f %9.1e\n", name(o), f.nnz_L(), ta, tf, ts, finite_ok ? res : std::numeric_limits<double>::quiet_NaN());
  }
  if (checks_completed == 0) {
    std::fprintf(stderr, "  ERROR: no factor/solve/residual check completed on %s (every ordering skipped or failed)\n", label);
    ok = false;
  }
  if (!amd_completed) {
    std::fprintf(stderr, "  ERROR: AMD factor/solve/residual check did not complete on %s\n", label);
    ok = false;
  }
  std::printf("  checks completed: %d of 4 orderings (AMD %s)\n", checks_completed, amd_completed ? "ok" : "MISSING");
  return ok;
}

// Dimension-matched synthetic SPD dense Cholesky timing reference (not the exact portfolio covariance).
// Plain triple loop, column-oriented. Outside the timed loop it verifies a positive finite
// diagonal, sampled diagonal entries of L L^T, EVERY entry of column 0 of L L^T, sampled
// interior off-diagonal entries, and the residual of L (L^T v) against orig * v for a fixed
// vector v. The off-diagonal and residual checks are sign-sensitive (a negated strict lower
// triangle leaves sums of squares unchanged but fails them).
static volatile double g_dense_sink = 0.0;
static double dense_cholesky_ms(idx n, std::mt19937_64& rng, bool& ok_out) {
  std::normal_distribution<double> N(0, 1);
  std::vector<double> orig(size_t(n) * n);
  for (idx i = 0; i < n; ++i)
    for (idx j = 0; j <= i; ++j) orig[size_t(i) * n + j] = orig[size_t(j) * n + i] = (i == j ? n : 0.0) + 0.01 * N(rng);
  std::vector<double> A = orig;
  auto t0 = clk::now();
  for (idx k = 0; k < n; ++k) {
    double* rk = &A[size_t(k) * n];
    rk[k] = std::sqrt(rk[k]);
    for (idx i = k + 1; i < n; ++i) A[size_t(i) * n + k] /= rk[k];
    for (idx i = k + 1; i < n; ++i) {
      const double lik = A[size_t(i) * n + k];
      double* ri = &A[size_t(i) * n];
      for (idx j = k + 1; j <= i; ++j) ri[j] -= lik * A[size_t(j) * n + k];
    }
  }
  const double elapsed = ms_since(t0);
  // Outside timed region: verify finite diagonal checksum and sampled reconstruction (L L^T)_{i,j} == orig_{i,j}.
  double diag_sum = 0.0;
  bool ok = true;
  for (idx i = 0; i < n; ++i) {
    const double d = A[size_t(i) * n + i];
    if (!(d > 0.0) || !std::isfinite(d)) { ok = false; break; }
    diag_sum += d;
  }
  for (idx i : {idx(0), idx(n / 2), idx(n - 1)}) {
    double dot = 0.0;
    for (idx k = 0; k <= i; ++k) dot += A[size_t(i) * n + k] * A[size_t(i) * n + k];
    if (!std::isfinite(dot) || std::fabs(dot - orig[size_t(i) * n + i]) > 1e-8 * double(n)) ok = false;
  }
  if (ok) {
    const double tol = 1e-8 * double(n);
    // (L L^T)_{i,j} for j <= i is sum_{k <= j} L_ik L_jk; orig keeps the input matrix.
    auto recon = [&](idx i, idx j) {
      double dot = 0.0;
      for (idx k = 0; k <= j; ++k) dot += A[size_t(i) * n + k] * A[size_t(j) * n + k];
      return dot;
    };
    auto entry_ok = [&](idx i, idx j) {
      const double dot = recon(i, j);
      return std::isfinite(dot) && std::fabs(dot - orig[size_t(i) * n + j]) <= tol;
    };
    // Whole column 0, which must contain sign-sensitive nonzero off-diagonal entries.
    idx col0_nonzero = 0;
    for (idx i = 1; i < n; ++i) {
      if (orig[size_t(i) * n] != 0.0) ++col0_nonzero;
      if (!entry_ok(i, 0)) ok = false;
    }
    if (n > 1 && col0_nonzero == 0) ok = false;
    // Sampled interior off-diagonal entries.
    for (idx i : {idx(n / 3), idx(n / 2), idx(n - 1)})
      for (idx j : {idx(1), idx(n / 4), idx(i - 1)})
        if (j >= 0 && j < i && !entry_ok(i, j)) ok = false;
    // Independent residual: || L (L^T v) - orig v ||_inf for a fixed non-constant vector v.
    std::vector<double> v(static_cast<size_t>(n)), ltv(static_cast<size_t>(n), 0.0);
    for (idx i = 0; i < n; ++i) v[size_t(i)] = 1.0 + double(i % 7) * 0.25 - double(i % 3) * 0.5;
    for (idx k = 0; k < n; ++k) {
      double acc = 0.0;
      for (idx i = k; i < n; ++i) acc += A[size_t(i) * n + k] * v[size_t(i)];
      ltv[size_t(k)] = acc;
    }
    double max_res = 0.0, max_ref = 0.0;
    for (idx i = 0; i < n && ok; ++i) {
      double llv = 0.0, ov = 0.0;
      for (idx k = 0; k <= i; ++k) llv += A[size_t(i) * n + k] * ltv[size_t(k)];
      for (idx j = 0; j < n; ++j) ov += orig[size_t(i) * n + j] * v[size_t(j)];
      if (!std::isfinite(llv) || !std::isfinite(ov)) { ok = false; break; }
      max_res = std::max(max_res, std::fabs(llv - ov));
      max_ref = std::max(max_ref, std::fabs(ov));
    }
    if (!(max_res <= 1e-9 * std::max(1.0, max_ref))) ok = false;
  }
  g_dense_sink = diag_sum;
  ok_out = ok;
  return elapsed;
}

struct QpGateResult {
  bool ok = false;
  bool status_ok = false;
  bool shape_ok = false;
  bool inputs_finite = false;
  bool arithmetic_finite = false;
  bool obj_ok = false;
  bool prim_ok = false;
  bool budget_ok = false;
  bool factor_ok = false;
  bool bound_ok = false;
  bool dual_ok = false;
  bool comp_ok = false;
  bool reported_nonneg_ok = false;
  bool reported_res_ok = false;
  bool reported_tol_ok = false;
  double max_comp_err = std::numeric_limits<double>::quiet_NaN();
  double comp_tol = std::numeric_limits<double>::quiet_NaN();
};

// Independent solution gate for portfolio QP runs: validates ALL public status flags (incl.
// objective_failure), vector shapes BEFORE indexing, finiteness of all primal/dual/objective/
// reported-residual values AND every derived reference product, residual, and tolerance,
// independent raw-triplet-derived Px, Ax, A'y and objective 0.5*x'Px + q'x, reported-vs-
// recomputed residual parity, budget equality, factor equalities, box bounds, primal residual
// ||Ax - z||_inf, dual stationarity ||Px + q + A'y||_inf, and box normal-cone complementarity.
static QpGateResult verify_portfolio_qp(const char* label, const Portfolio& pf, const QpResult& r,
                                        const QpSettings& s, double& sum_out, int& held_out,
                                        bool quiet = false) {
  QpGateResult gr;
  sum_out = 0.0;
  held_out = 0;
  const idx nv = pf.P.n;
  const idx m = pf.A.m;
  if (!r.converged || r.numerical_failure || r.objective_failure || r.nonconvex || r.psd_inconclusive) {
    if (!quiet)
      std::fprintf(stderr, "ERROR: %s solver status failed (conv=%d numfail=%d objfail=%d nonconvex=%d inc=%d)\n",
                   label, int(r.converged), int(r.numerical_failure), int(r.objective_failure),
                   int(r.nonconvex), int(r.psd_inconclusive));
    return gr;
  }
  gr.status_ok = true;
  if (r.x.size() != size_t(nv) || r.z.size() != size_t(m) || r.y.size() != size_t(m)) {
    if (!quiet)
      std::fprintf(stderr, "ERROR: %s result shape mismatch (x=%zu z=%zu y=%zu, want nv=%d m=%d)\n",
                   label, r.x.size(), r.z.size(), r.y.size(), int(nv), int(m));
    return gr;
  }
  gr.shape_ok = true;
  if (!std::isfinite(r.obj) || !std::isfinite(r.prim_res) || !std::isfinite(r.dual_res)) {
    if (!quiet) std::fprintf(stderr, "ERROR: %s non-finite reported objective or residuals\n", label);
    return gr;
  }
  for (double v : r.x) if (!std::isfinite(v)) { if (!quiet) std::fprintf(stderr, "ERROR: %s non-finite x\n", label); return gr; }
  for (double v : r.z) if (!std::isfinite(v)) { if (!quiet) std::fprintf(stderr, "ERROR: %s non-finite z\n", label); return gr; }
  for (double v : r.y) if (!std::isfinite(v)) { if (!quiet) std::fprintf(stderr, "ERROR: %s non-finite y\n", label); return gr; }
  gr.inputs_finite = true;
  if (!(r.prim_res >= 0.0) || !(r.dual_res >= 0.0)) {
    if (!quiet) std::fprintf(stderr, "ERROR: %s negative reported residual norm (prim=%.3e dual=%.3e)\n",
                             label, r.prim_res, r.dual_res);
    return gr;
  }
  gr.reported_nonneg_ok = true;

  for (idx j = 0; j < pf.n; ++j) {
    sum_out += r.x[size_t(j)];
    held_out += r.x[size_t(j)] > 1e-6;
  }

  // Independent Px, Ax, A'y directly from raw fixture triplets (never converted pf.P / pf.A).
  std::vector<double> px(size_t(nv), 0.0);
  symv_upper_triplets(nv, pf.tp, r.x.data(), px.data());
  std::vector<double> ax(size_t(m), 0.0);
  std::vector<double> aty(size_t(nv), 0.0);
  for (const auto& t : pf.ta) {
    ax[size_t(t.r)] += t.v * r.x[size_t(t.c)];
    aty[size_t(t.c)] += t.v * r.y[size_t(t.r)];
  }

  bool arith_ok = std::isfinite(sum_out);
  for (double v : px) if (!std::isfinite(v)) { arith_ok = false; break; }
  if (arith_ok) for (double v : ax) if (!std::isfinite(v)) { arith_ok = false; break; }
  if (arith_ok) for (double v : aty) if (!std::isfinite(v)) { arith_ok = false; break; }

  double xpx = 0.0, qx = 0.0;
  for (idx j = 0; j < nv && arith_ok; ++j) {
    xpx += r.x[size_t(j)] * px[size_t(j)];
    qx += pf.q[size_t(j)] * r.x[size_t(j)];
  }
  const double ref_obj = 0.5 * xpx + qx;
  if (!std::isfinite(xpx) || !std::isfinite(qx) || !std::isfinite(ref_obj)) arith_ok = false;

  double norm_ax = 0.0, norm_z = 0.0, prim_res = 0.0;
  double max_factor_err = 0.0, max_bound_viol = 0.0, max_comp_err = 0.0;
  for (idx i = 0; i < m && arith_ok; ++i) {
    const double zi = r.z[size_t(i)];
    const double yi = r.y[size_t(i)];
    const double pr = std::fabs(ax[size_t(i)] - zi);
    const double z_plus_y = zi + yi;
    if (!std::isfinite(pr) || !std::isfinite(z_plus_y)) { arith_ok = false; break; }
    norm_ax = std::max(norm_ax, std::fabs(ax[size_t(i)]));
    norm_z = std::max(norm_z, std::fabs(zi));
    prim_res = std::max(prim_res, pr);
    const double z_proj = std::clamp(z_plus_y, pf.l[size_t(i)], pf.u[size_t(i)]);
    const double ce = std::fabs(zi - z_proj);
    if (!std::isfinite(ce)) { arith_ok = false; break; }
    max_comp_err = std::max(max_comp_err, ce);
    if (i < pf.kf) {
      max_factor_err = std::max(max_factor_err, std::fabs(ax[size_t(i)]));
    } else if (i > pf.kf) {
      const double lo_v = std::max(0.0, pf.l[size_t(i)] - ax[size_t(i)]);
      const double hi_v = std::max(0.0, ax[size_t(i)] - pf.u[size_t(i)]);
      max_bound_viol = std::max(max_bound_viol, std::max(lo_v, hi_v));
    }
  }
  const double budget_err = std::fabs(sum_out - 1.0);
  const double eps_prim = s.eps_abs + s.eps_rel * std::max(norm_ax, norm_z);
  const double res_match_tol_p = 1e-9 * std::max({1.0, norm_ax, norm_z});
  const double eps_norm_slack_p = (s.eps_rel * 1e-12 + 1e-13) * std::max({1.0, norm_ax, norm_z});
  const double feas_tol = eps_prim + eps_norm_slack_p;

  double norm_px = 0.0, norm_q = 0.0, norm_aty = 0.0, dual_res = 0.0;
  for (idx j = 0; j < nv && arith_ok; ++j) {
    const double dr = std::fabs(px[size_t(j)] + pf.q[size_t(j)] + aty[size_t(j)]);
    if (!std::isfinite(dr)) { arith_ok = false; break; }
    norm_px = std::max(norm_px, std::fabs(px[size_t(j)]));
    norm_q = std::max(norm_q, std::fabs(pf.q[size_t(j)]));
    norm_aty = std::max(norm_aty, std::fabs(aty[size_t(j)]));
    dual_res = std::max(dual_res, dr);
  }
  const double eps_dual = s.eps_abs + s.eps_rel * std::max({norm_px, norm_q, norm_aty});
  const double res_match_tol_d = 1e-9 * std::max({1.0, norm_px, norm_q, norm_aty});
  const double eps_norm_slack_d = (s.eps_rel * 1e-12 + 1e-13) * std::max({1.0, norm_px, norm_q, norm_aty});
  const double dual_tol = eps_dual + eps_norm_slack_d;
  const double comp_tol = std::max(feas_tol, dual_tol);
  if (!std::isfinite(budget_err) || !std::isfinite(eps_prim) || !std::isfinite(feas_tol) ||
      !std::isfinite(eps_dual) || !std::isfinite(dual_tol) || !std::isfinite(comp_tol) ||
      !std::isfinite(prim_res) || !std::isfinite(dual_res) || !std::isfinite(max_comp_err) ||
      !std::isfinite(max_factor_err) || !std::isfinite(max_bound_viol)) {
    arith_ok = false;
  }
  gr.arithmetic_finite = arith_ok;
  if (!arith_ok) {
    if (!quiet)
      std::fprintf(stderr, "ERROR: %s non-finite stationarity/residual/tolerance arithmetic\n", label);
    return gr;
  }

  gr.max_comp_err = max_comp_err;
  gr.comp_tol = comp_tol;
  gr.reported_res_ok = (std::fabs(r.prim_res - prim_res) <= res_match_tol_p) &&
                       (std::fabs(r.dual_res - dual_res) <= res_match_tol_d);
  // Check both reported and recomputed residuals against the configured stopping thresholds
  // with only the justified floating-point norm-rounding slack; report parity is checked separately.
  gr.reported_tol_ok = (r.prim_res <= eps_prim + eps_norm_slack_p) &&
                       (r.dual_res <= eps_dual + eps_norm_slack_d);
  gr.obj_ok = (std::fabs(ref_obj - r.obj) <= 1e-6 * std::max(1.0, std::fabs(ref_obj)));
  gr.prim_ok = (prim_res <= feas_tol);
  gr.budget_ok = (budget_err <= feas_tol);
  gr.factor_ok = (max_factor_err <= feas_tol);
  gr.bound_ok = (max_bound_viol <= feas_tol);
  gr.dual_ok = (dual_res <= dual_tol);
  gr.comp_ok = (max_comp_err <= comp_tol);
  gr.ok = gr.obj_ok && gr.prim_ok && gr.budget_ok && gr.factor_ok && gr.bound_ok &&
          gr.dual_ok && gr.comp_ok && gr.reported_nonneg_ok && gr.reported_res_ok && gr.reported_tol_ok;
  if (!gr.ok && !quiet) {
    std::fprintf(stderr,
                 "ERROR: %s independent KKT gate failed (obj_ok=%d rep_res_ok=%d rep_tol_ok=%d prim=%.3e (rep %.3e eps %.3e) budget=%.3e factor=%.3e bound=%.3e tol=%.3e; dual=%.3e (rep %.3e eps %.3e) dtol=%.3e; comp=%.3e ctol=%.3e)\n",
                 label, int(gr.obj_ok), int(gr.reported_res_ok), int(gr.reported_tol_ok),
                 prim_res, r.prim_res, eps_prim, budget_err,
                 max_factor_err, max_bound_viol, feas_tol, dual_res, r.dual_res, eps_dual,
                 dual_tol, max_comp_err, comp_tol);
  }
  return gr;
}

// Self-check negative controls for verify_portfolio_qp:
//   1. Non-complementary interior forge: feasible interior weights (x[j]=1/n), self-consistent
//      objective and reported residuals, and stationarity-cancelling box multipliers. Asserts EVERY
//      check passes EXCEPT complementarity, with finite max_comp_err strictly above finite comp_tol.
//   2. Finite-multiplier stationarity overflow: takes a passing primal solution and sets budget
//      and box multipliers to DBL_MAX (factor multipliers 0), overflowing A'y. Asserts rejection
//      specifically for non-finite derived arithmetic (`inputs_finite && !arithmetic_finite`).
//   3. Contradictory failure flag & reported-residual tampering: mutates objective_failure=true,
//      prim_res=NaN, dual_res=NaN, and discrepant reported residuals separately on the passing result.
//   4. Truthful over-tolerance residuals strictly between eps and 2*eps (both primal and dual):
//      matching reported and recomputed residuals in (eps, 2*eps) must fail the gate.
static bool check_portfolio_gate_controls(const char* label, const Portfolio& pf,
                                          const QpResult& passing_r, const QpSettings& s) {
  const idx nv = pf.P.n, m = pf.A.m;
  QpResult forged;
  forged.converged = true;
  forged.x.assign(size_t(nv), 0.0);
  for (idx j = 0; j < pf.n; ++j) forged.x[size_t(j)] = 1.0 / double(pf.n);
  for (const auto& t : pf.ta)
    if (t.c < pf.n && t.r < pf.kf)
      forged.x[size_t(pf.n + t.r)] -= t.v * forged.x[size_t(t.c)];
  forged.z.assign(size_t(m), 0.0);
  for (const auto& t : pf.ta)
    forged.z[size_t(t.r)] += t.v * forged.x[size_t(t.c)];
  std::vector<double> px(size_t(nv), 0.0);
  symv_upper_triplets(nv, pf.tp, forged.x.data(), px.data());
  double xpx = 0.0, qx = 0.0;
  for (idx j = 0; j < nv; ++j) {
    xpx += forged.x[size_t(j)] * px[size_t(j)];
    qx += pf.q[size_t(j)] * forged.x[size_t(j)];
  }
  forged.obj = 0.5 * xpx + qx;
  forged.y.assign(size_t(m), 0.0);
  for (idx f = 0; f < pf.kf; ++f) forged.y[size_t(f)] = -(px[size_t(pf.n + f)] + pf.q[size_t(pf.n + f)]);
  std::vector<double> aty_f(size_t(nv), 0.0);
  for (const auto& t : pf.ta)
    if (t.r < pf.kf)
      aty_f[size_t(t.c)] += t.v * forged.y[size_t(t.r)];
  for (idx j = 0; j < pf.n; ++j)
    forged.y[size_t(pf.kf + 1 + j)] = -(px[size_t(j)] + pf.q[size_t(j)] + aty_f[size_t(j)]);
  forged.prim_res = 0.0;
  forged.dual_res = 0.0;
  double sum_tmp = 0.0;
  int held_tmp = 0;
  const QpGateResult g1 = verify_portfolio_qp(label, pf, forged, s, sum_tmp, held_tmp, true);
  if (g1.ok || !g1.status_ok || !g1.shape_ok || !g1.inputs_finite || !g1.arithmetic_finite ||
      !g1.obj_ok || !g1.prim_ok || !g1.budget_ok || !g1.factor_ok || !g1.bound_ok || !g1.dual_ok ||
      !g1.reported_res_ok || !g1.reported_tol_ok || g1.comp_ok || !std::isfinite(g1.max_comp_err) ||
      !std::isfinite(g1.comp_tol) || !(g1.max_comp_err > g1.comp_tol)) {
    std::fprintf(stderr, "ERROR: %s non-complementary control did not isolate complementarity failure\n", label);
    return false;
  }

  // Control 2: finite DBL_MAX budget + box multipliers overflowing A'y and tolerance arithmetic.
  QpResult ovf = passing_r;
  ovf.y.assign(size_t(m), 0.0);
  ovf.y[size_t(pf.kf)] = std::numeric_limits<double>::max();
  for (idx j = 0; j < pf.n; ++j) ovf.y[size_t(pf.kf + 1 + j)] = std::numeric_limits<double>::max();
  const QpGateResult g2 = verify_portfolio_qp(label, pf, ovf, s, sum_tmp, held_tmp, true);
  if (g2.ok || !g2.status_ok || !g2.shape_ok || !g2.inputs_finite || g2.arithmetic_finite) {
    std::fprintf(stderr, "ERROR: %s finite-multiplier A'y overflow was not rejected for non-finite arithmetic\n", label);
    return false;
  }

  // Control 3: contradictory objective_failure flag & NaN/discrepant reported residuals.
  QpResult bad_of = passing_r;
  bad_of.objective_failure = true;
  const QpGateResult g_of = verify_portfolio_qp(label, pf, bad_of, s, sum_tmp, held_tmp, true);
  if (g_of.ok || g_of.status_ok) {
    std::fprintf(stderr, "ERROR: %s gate accepted objective_failure=true\n", label);
    return false;
  }
  QpResult bad_pnan = passing_r;
  bad_pnan.prim_res = std::numeric_limits<double>::quiet_NaN();
  const QpGateResult g_pnan = verify_portfolio_qp(label, pf, bad_pnan, s, sum_tmp, held_tmp, true);
  if (g_pnan.ok || !g_pnan.status_ok || !g_pnan.shape_ok || g_pnan.inputs_finite) {
    std::fprintf(stderr, "ERROR: %s gate did not reject prim_res=NaN at finiteness stage\n", label);
    return false;
  }
  QpResult bad_dnan = passing_r;
  bad_dnan.dual_res = std::numeric_limits<double>::quiet_NaN();
  const QpGateResult g_dnan = verify_portfolio_qp(label, pf, bad_dnan, s, sum_tmp, held_tmp, true);
  if (g_dnan.ok || !g_dnan.status_ok || !g_dnan.shape_ok || g_dnan.inputs_finite) {
    std::fprintf(stderr, "ERROR: %s gate did not reject dual_res=NaN at finiteness stage\n", label);
    return false;
  }
  QpResult bad_prep = passing_r;
  bad_prep.prim_res = passing_r.prim_res + 1.0;
  const QpGateResult g_prep = verify_portfolio_qp(label, pf, bad_prep, s, sum_tmp, held_tmp, true);
  if (g_prep.ok || !g_prep.prim_ok || g_prep.reported_res_ok) {
    std::fprintf(stderr, "ERROR: %s gate did not reject discrepant reported prim_res\n", label);
    return false;
  }
  QpResult bad_drep = passing_r;
  bad_drep.dual_res = passing_r.dual_res + 1.0;
  const QpGateResult g_drep = verify_portfolio_qp(label, pf, bad_drep, s, sum_tmp, held_tmp, true);
  if (g_drep.ok || !g_drep.dual_ok || g_drep.reported_res_ok) {
    std::fprintf(stderr, "ERROR: %s gate did not reject discrepant reported dual_res\n", label);
    return false;
  }

  // Control 4: deterministic 2-asset, 1-factor portfolio with exact zero-residual interior KKT
  // solution (w=[0.5,0.5], t=[0.5], box [0, 0.8], y=[-1, -1.5, 0, 0], obj=0.75) — completely
  // independent of std::normal_distribution / C++ stdlib sequences — tests:
  //   4a. Negative reported residual norms (-1e-12, inside the 1e-9 parity allowance around 0.0)
  //       rejected separately for prim_res and dual_res BEFORE tolerance comparisons.
  //   4b. Truthful over-tolerance primal residual strictly in (eps_p, 2*eps_p) on the guaranteed
  //       interior box row 2 (z[2] = 0.5 + 1.5*eps_p in [0, 0.8], y[2] = 0) failing ONLY prim_ok
  //       and reported_tol_ok.
  //   4c. Truthful over-tolerance dual residual strictly in (eps_d, 2*eps_d) via exact bisection
  //       along equality multiplier y[0] failing ONLY dual_ok and reported_tol_ok.
  {
    Portfolio pf_det;
    pf_det.n = 2;
    pf_det.kf = 1;
    pf_det.q = {0.0, 0.0, 0.0};
    pf_det.tp = {{0, 0, 2.0}, {1, 1, 2.0}, {2, 2, 2.0}};
    pf_det.ta = {
        {0, 0, -0.5}, {0, 1, -0.5}, {0, 2, 1.0},  // factor 0: t0 - 0.5*w0 - 0.5*w1 = 0
        {1, 0, 1.0},  {1, 1, 1.0},                // budget: w0 + w1 = 1
        {2, 0, 1.0},                              // box 0: 0 <= w0 <= 0.8
        {3, 1, 1.0},                              // box 1: 0 <= w1 <= 0.8
    };
    pf_det.l = {0.0, 1.0, 0.0, 0.0};
    pf_det.u = {0.0, 1.0, 0.8, 0.8};
    pf_det.P = from_triplets(3, 3, pf_det.tp);
    pf_det.A = from_triplets(4, 3, pf_det.ta);

    QpResult det_r;
    det_r.converged = true;
    det_r.x = {0.5, 0.5, 0.5};
    det_r.z = {0.0, 1.0, 0.5, 0.5};
    det_r.y = {-1.0, -1.5, 0.0, 0.0};
    det_r.obj = 0.75;
    det_r.prim_res = 0.0;
    det_r.dual_res = 0.0;
    const QpGateResult g_det_base = verify_portfolio_qp(label, pf_det, det_r, s, sum_tmp, held_tmp, true);
    if (!g_det_base.ok) {
      std::fprintf(stderr, "ERROR: %s deterministic interior KKT fixture did not pass baseline gate\n", label);
      return false;
    }

    // 4a: negative reported residual norms within parity allowance around recomputed 0.0.
    QpResult bad_pneg = det_r;
    bad_pneg.prim_res = -1e-12;
    const QpGateResult g_pneg = verify_portfolio_qp(label, pf_det, bad_pneg, s, sum_tmp, held_tmp, true);
    if (g_pneg.ok || !g_pneg.inputs_finite || g_pneg.reported_nonneg_ok) {
      std::fprintf(stderr, "ERROR: %s gate accepted negative reported prim_res=-1e-12\n", label);
      return false;
    }
    QpResult bad_dneg = det_r;
    bad_dneg.dual_res = -1e-12;
    const QpGateResult g_dneg = verify_portfolio_qp(label, pf_det, bad_dneg, s, sum_tmp, held_tmp, true);
    if (g_dneg.ok || !g_dneg.inputs_finite || g_dneg.reported_nonneg_ok) {
      std::fprintf(stderr, "ERROR: %s gate accepted negative reported dual_res=-1e-12\n", label);
      return false;
    }

    // 4b: truthful primal residual strictly in (eps_p, 2*eps_p) on guaranteed interior row 2.
    const double eps_p = s.eps_abs + s.eps_rel * 1.0;  // max(||Ax||_inf, ||z||_inf) = 1.0 (~2e-5)
    QpResult over_p = det_r;
    over_p.z[2] = 0.5 + 1.5 * eps_p;  // well inside [0.0, 0.8] since eps_p ~ 2e-5
    over_p.prim_res = std::fabs(0.5 - over_p.z[2]);
    const QpGateResult g_op = verify_portfolio_qp(label, pf_det, over_p, s, sum_tmp, held_tmp, true);
    if (!(over_p.prim_res > eps_p && over_p.prim_res < 2.0 * eps_p) || g_op.ok ||
        !g_op.status_ok || !g_op.shape_ok || !g_op.inputs_finite || !g_op.arithmetic_finite ||
        !g_op.reported_nonneg_ok || !g_op.reported_res_ok || g_op.reported_tol_ok ||
        !g_op.obj_ok || g_op.prim_ok || !g_op.budget_ok || !g_op.factor_ok || !g_op.bound_ok ||
        !g_op.dual_ok || !g_op.comp_ok) {
      std::fprintf(stderr, "ERROR: %s gate failed exact primal-only isolation in (eps, 2*eps)\n", label);
      return false;
    }

    // 4c: truthful dual residual strictly in (eps_d, 2*eps_d) via exact bisection along y[0].
    auto eval_dual_shift = [&](double dt, double& dr_out, double& eps_out) {
      // Px + q = [1, 1, 1]; A'(y + dt*e0) = [-1 - 0.5*dt, -1 - 0.5*dt, -1 + dt].
      const double a0 = std::fabs(-1.0 - 0.5 * dt);
      const double a2 = std::fabs(-1.0 + dt);
      const double na = std::max(a0, a2);
      dr_out = std::fabs(dt);
      eps_out = s.eps_abs + s.eps_rel * std::max(1.0, na);
    };
    const double eps_d0 = s.eps_abs + s.eps_rel * 1.0;
    double lo_t = 0.0, hi_t = 3.0 * eps_d0;
    double dr_hi = 0.0, eps_hi = 0.0;
    eval_dual_shift(hi_t, dr_hi, eps_hi);
    for (int grow = 0; grow < 16 && dr_hi < 1.5 * eps_hi; ++grow) {
      hi_t *= 2.0;
      eval_dual_shift(hi_t, dr_hi, eps_hi);
    }
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo_t + hi_t);
      double dr_m = 0.0, eps_m = 0.0;
      eval_dual_shift(mid, dr_m, eps_m);
      if (dr_m < 1.5 * eps_m) lo_t = mid;
      else hi_t = mid;
    }
    QpResult over_d = det_r;
    over_d.y[0] += hi_t;
    double dr_over = 0.0, eps_d_od = 0.0;
    eval_dual_shift(hi_t, dr_over, eps_d_od);
    over_d.dual_res = dr_over;
    const QpGateResult g_od = verify_portfolio_qp(label, pf_det, over_d, s, sum_tmp, held_tmp, true);
    if (!(dr_over > eps_d_od && dr_over < 2.0 * eps_d_od) || g_od.ok ||
        !g_od.status_ok || !g_od.shape_ok || !g_od.inputs_finite || !g_od.arithmetic_finite ||
        !g_od.reported_nonneg_ok || !g_od.reported_res_ok || g_od.reported_tol_ok ||
        !g_od.obj_ok || !g_od.prim_ok || !g_od.budget_ok || !g_od.factor_ok || !g_od.bound_ok ||
        g_od.dual_ok || !g_od.comp_ok) {
      std::fprintf(stderr, "ERROR: %s gate failed exact dual-only isolation in (eps, 2*eps)\n", label);
      return false;
    }

    // 4d/4e: isolate reported_res_ok alone: report a positive residual above the 1e-9 parity
    // allowance yet strictly below the stopping threshold (~2e-5) on the zero-residual fixture.
    // Every predicate other than reported_res_ok (and final ok) MUST remain true.
    {
      QpResult bad_p_par = det_r;
      bad_p_par.prim_res = 1e-7;
      const QpGateResult g_pp = verify_portfolio_qp(label, pf_det, bad_p_par, s, sum_tmp, held_tmp, true);
      if (g_pp.ok || !g_pp.status_ok || !g_pp.shape_ok || !g_pp.inputs_finite || !g_pp.arithmetic_finite ||
          !g_pp.reported_nonneg_ok || g_pp.reported_res_ok || !g_pp.reported_tol_ok ||
          !g_pp.obj_ok || !g_pp.prim_ok || !g_pp.budget_ok || !g_pp.factor_ok || !g_pp.bound_ok ||
          !g_pp.dual_ok || !g_pp.comp_ok) {
        std::fprintf(stderr, "ERROR: %s gate did not isolate reported_res_ok failure on prim_res=1e-7\n", label);
        return false;
      }
      // 4f/4g: isolate reported_tol_ok alone (both primal and dual): recomputed residual passes
      // (eps - 4e-10 <= eps) while reported residual exceeds eps + eps_norm_slack yet lies within
      // the 1e-9 parity allowance of the recomputed value (reported_res_ok == true). Every predicate
      // other than reported_tol_ok (and final ok) MUST remain true.
      {
        QpResult bad_ptol = det_r;
        bad_ptol.z[2] = 0.5 + (eps_p - 4e-10);
        bad_ptol.prim_res = eps_p + 4e-10;
        const QpGateResult g_pt = verify_portfolio_qp(label, pf_det, bad_ptol, s, sum_tmp, held_tmp, true);
        if (g_pt.ok || !g_pt.status_ok || !g_pt.shape_ok || !g_pt.inputs_finite || !g_pt.arithmetic_finite ||
            !g_pt.reported_nonneg_ok || !g_pt.reported_res_ok || g_pt.reported_tol_ok ||
            !g_pt.obj_ok || !g_pt.prim_ok || !g_pt.budget_ok || !g_pt.factor_ok || !g_pt.bound_ok ||
            !g_pt.dual_ok || !g_pt.comp_ok) {
          std::fprintf(stderr, "ERROR: %s gate did not isolate primal reported_tol_ok failure\n", label);
          return false;
        }
        double lo_u = 0.0, hi_u = hi_t;
        for (int it = 0; it < 60; ++it) {
          const double mid = 0.5 * (lo_u + hi_u);
          double dr_m = 0.0, eps_m = 0.0;
          eval_dual_shift(mid, dr_m, eps_m);
          if (dr_m < eps_m - 4e-10) lo_u = mid;
          else hi_u = mid;
        }
        double dr_u = 0.0, eps_u = 0.0;
        eval_dual_shift(lo_u, dr_u, eps_u);
        QpResult bad_dtol = det_r;
        bad_dtol.y[0] += lo_u;
        bad_dtol.dual_res = eps_u + 4e-10;
        const QpGateResult g_dt = verify_portfolio_qp(label, pf_det, bad_dtol, s, sum_tmp, held_tmp, true);
        if (g_dt.ok || !g_dt.status_ok || !g_dt.shape_ok || !g_dt.inputs_finite || !g_dt.arithmetic_finite ||
            !g_dt.reported_nonneg_ok || !g_dt.reported_res_ok || g_dt.reported_tol_ok ||
            !g_dt.obj_ok || !g_dt.prim_ok || !g_dt.budget_ok || !g_dt.factor_ok || !g_dt.bound_ok ||
            !g_dt.dual_ok || !g_dt.comp_ok) {
          std::fprintf(stderr, "ERROR: %s gate did not isolate dual reported_tol_ok failure\n", label);
          return false;
        }
        // 4h/4i: reverse direction — understated report below threshold while recomputed residual
        // exceeds eps + slack (within the 1e-9 parity allowance): prim_ok / dual_ok MUST fail
        // while reported_res_ok and reported_tol_ok remain true.
        QpResult bad_punder = det_r;
        bad_punder.z[2] = 0.5 + (eps_p + 4e-10);
        bad_punder.prim_res = eps_p - 4e-10;
        const QpGateResult g_pu = verify_portfolio_qp(label, pf_det, bad_punder, s, sum_tmp, held_tmp, true);
        if (g_pu.ok || !g_pu.status_ok || !g_pu.shape_ok || !g_pu.inputs_finite || !g_pu.arithmetic_finite ||
            !g_pu.reported_nonneg_ok || !g_pu.reported_res_ok || !g_pu.reported_tol_ok ||
            !g_pu.obj_ok || g_pu.prim_ok || !g_pu.budget_ok || !g_pu.factor_ok || !g_pu.bound_ok ||
            !g_pu.dual_ok || !g_pu.comp_ok) {
          std::fprintf(stderr, "ERROR: %s gate did not isolate understated primal report failure\n", label);
          return false;
        }
        double lo_o = 0.0, hi_o = hi_t;
        for (int it = 0; it < 60; ++it) {
          const double mid = 0.5 * (lo_o + hi_o);
          double dr_m = 0.0, eps_m = 0.0;
          eval_dual_shift(mid, dr_m, eps_m);
          if (dr_m < eps_m + 4e-10) lo_o = mid;
          else hi_o = mid;
        }
        double dr_o = 0.0, eps_o = 0.0;
        eval_dual_shift(hi_o, dr_o, eps_o);
        QpResult bad_dunder = det_r;
        bad_dunder.y[0] += hi_o;
        bad_dunder.dual_res = eps_o - 4e-10;
        const QpGateResult g_du = verify_portfolio_qp(label, pf_det, bad_dunder, s, sum_tmp, held_tmp, true);
        if (g_du.ok || !g_du.status_ok || !g_du.shape_ok || !g_du.inputs_finite || !g_du.arithmetic_finite ||
            !g_du.reported_nonneg_ok || !g_du.reported_res_ok || !g_du.reported_tol_ok ||
            !g_du.obj_ok || !g_du.prim_ok || !g_du.budget_ok || !g_du.factor_ok || !g_du.bound_ok ||
            g_du.dual_ok || !g_du.comp_ok) {
          std::fprintf(stderr, "ERROR: %s gate did not isolate understated dual report failure\n", label);
          return false;
        }
      }
      QpResult bad_d_par = det_r;
      bad_d_par.dual_res = 1e-7;
      const QpGateResult g_dp = verify_portfolio_qp(label, pf_det, bad_d_par, s, sum_tmp, held_tmp, true);
      if (g_dp.ok || !g_dp.status_ok || !g_dp.shape_ok || !g_dp.inputs_finite || !g_dp.arithmetic_finite ||
          !g_dp.reported_nonneg_ok || g_dp.reported_res_ok || !g_dp.reported_tol_ok ||
          !g_dp.obj_ok || !g_dp.prim_ok || !g_dp.budget_ok || !g_dp.factor_ok || !g_dp.bound_ok ||
          !g_dp.dual_ok || !g_dp.comp_ok) {
        std::fprintf(stderr, "ERROR: %s gate did not isolate reported_res_ok failure on dual_res=1e-7\n", label);
        return false;
      }
    }
  }
  return true;
}

// Full sweep (default, minutes) or --quick smoke run (seconds): the two smallest Laplacians,
// the 2,000-asset x 20-factor KKT system with both ADMM QP solves, and a reduced-size dense
// Cholesky check, each timed once. Both modes run the same self-checks and exit nonzero on
// any failure.
static int run_bench(bool quick) {
  std::mt19937_64 rng(11);
  bool all_ok = true;
  const std::vector<idx> grids = quick ? std::vector<idx>{50, 100} : std::vector<idx>{50, 100, 200, 400};
  const std::vector<std::pair<idx, idx>> books =
      quick ? std::vector<std::pair<idx, idx>>{{2000, 20}}
            : std::vector<std::pair<idx, idx>>{{2000, 20}, {10000, 50}, {50000, 100}};
  const int reps = quick ? 1 : 3;            // best-of-3 timings in the full sweep
  const idx dense_n = quick ? 1000 : 2000;   // full sweep: dimension-matched to the 2,000-asset book
  if (quick) std::printf("bench_sparse --quick: reduced smoke sweep, single repetition (timings are not reference figures)\n");
  for (idx k : grids) {
    char label[64];
    std::snprintf(label, sizeof label, "2D Laplacian %dx%d", k, k);
    auto t_lap = laplacian2d_triplets(k);
    const Csc K_lap = from_triplets(k * k, k * k, t_lap);
    if (!bench_factor(label, K_lap, t_lap, {}, reps)) all_ok = false;
  }

  for (auto [n, kf] : books) {
    Portfolio pf = make_portfolio(n, kf, rng);
    const idx nv = pf.P.n, m = pf.A.m;
    std::vector<Triplet> t;
    for (idx j = 0; j < nv; ++j) {
      for (idx k = pf.P.p[j]; k < pf.P.p[j + 1]; ++k) t.push_back({pf.P.i[k], j, pf.P.x[k]});
      t.push_back({j, j, 1e-6});
    }
    for (idx j = 0; j < nv; ++j)
      for (idx k = pf.A.p[j]; k < pf.A.p[j + 1]; ++k) t.push_back({j, nv + pf.A.i[k], pf.A.x[k]});
    for (idx i = 0; i < m; ++i) t.push_back({nv + i, nv + i, pf.l[i] == pf.u[i] ? -1e-2 : -10.0});
    const Csc K = from_triplets(nv + m, nv + m, t);
    std::vector<double> signs(nv + m, 1.0);
    for (idx i = 0; i < m; ++i) signs[nv + i] = -1;
    char label[96];
    std::snprintf(label, sizeof label, "portfolio KKT, %d assets x %d factors", n, kf);
    if (!bench_factor(label, K, t, signs, reps)) all_ok = false;

    QpSettings s;
    s.eps_abs = s.eps_rel = 1e-5;
    auto t0 = clk::now();
    auto r = solve_qp(pf.P, pf.q, pf.A, pf.l, pf.u, s);
    const double tq = ms_since(t0);
    double sum = 0.0;
    int held = 0;
    const bool r_ok = verify_portfolio_qp("ADMM QP (adaptive rho)", pf, r, s, sum, held).ok &&
                      check_portfolio_gate_controls("ADMM QP (adaptive rho)", pf, r, s);
    std::printf("  ADMM QP (AMD, adaptive rho): %s in %d iters, %d refactors, %.1f ms, objective %.6f, sum(x)=%.6f, %d names held (kkt=%s)\n",
                r.converged ? "converged" : "NOT converged", r.iters, r.refactors, tq, r.obj, sum, held,
                r_ok ? "ok" : "FAIL");
    if (!r_ok) all_ok = false;
    s.adaptive_rho = false;
    t0 = clk::now();
    auto r2 = solve_qp(pf.P, pf.q, pf.A, pf.l, pf.u, s);
    const double tq2 = ms_since(t0);
    double sum2 = 0.0;
    int held2 = 0;
    const bool r2_ok = verify_portfolio_qp("ADMM QP (fixed rho)", pf, r2, s, sum2, held2).ok &&
                       check_portfolio_gate_controls("ADMM QP (fixed rho)", pf, r2, s);
    std::printf("  ADMM QP (fixed rho):         %s in %d iters, %.1f ms, objective %.6f, sum(x)=%.6f, %d names held (kkt=%s)\n",
                r2.converged ? "converged" : "NOT converged", r2.iters, tq2, r2.obj, sum2, held2,
                r2_ok ? "ok" : "FAIL");
    if (!r2_ok) all_ok = false;
  }
  bool dense_ok = false;
  const double dense_ms = dense_cholesky_ms(dense_n, rng, dense_ok);
  std::printf("\n[dense reference] Cholesky of a %s synthetic %dx%d SPD matrix: %.0f ms (naive loops, verified=%s)\n",
              quick ? "reduced-size" : "asset-count-matched", dense_n, dense_n, dense_ms, dense_ok ? "ok" : "FAIL");
  if (!dense_ok) all_ok = false;
  if (!all_ok) std::fprintf(stderr, "ERROR: bench_sparse self-checks FAILED\n");
  return all_ok ? 0 : 1;
}

int main(int argc, char** argv) {
  bool quick = false;
  if (argc == 2 && std::strcmp(argv[1], "--quick") == 0) {
    quick = true;
  } else if (argc != 1) {
    std::fprintf(stderr,
                 "usage: bench_sparse [--quick]\n"
                 "  --quick: seconds-scale smoke sweep (50x50 and 100x100 Laplacians, 2,000-asset x 20-factor\n"
                 "           KKT, ADMM QP, reduced dense Cholesky check) instead of the multi-minute full sweep\n"
                 "ERROR: unrecognized argument '%s'\n",
                 argv[argc == 2 ? 1 : 2]);
    return 2;
  }
  try {
    return run_bench(quick);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: benchmark aborted: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "ERROR: benchmark aborted: unknown exception\n");
    return 1;
  }
}
