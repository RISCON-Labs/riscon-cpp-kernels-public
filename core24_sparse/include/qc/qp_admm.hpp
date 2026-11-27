// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/qp_admm.hpp - convex operator-splitting QP solver on top of qc::sp::Ldl.
//
//   minimize  1/2 x'Px + q'x   subject to  l <= A x <= u
//   Precondition: P is symmetric positive semidefinite (PSD); sigma > 0 keeps the
//   primal KKT block strictly positive definite.
//
// Three-way PSD Hessian tolerance contract (`check_hessian_psd`):
//   1. `PsdStatus::Indefinite`: returned ONLY when negative curvature is
//      mathematically demonstrated (negative diagonal P_jj < 0, zero diagonal
//      with nonzero off-diagonal, or a constructed witness x directly verified
//      on P_upper to satisfy x'Px < -64 * eps * sum |P_ij||x_i||x_j| < 0).
//   2. `PsdStatus::Psd`: returned for empty (n=0) or nonnegative diagonal P
//      (exact, zero rounding error), or when unshifted LDL' of P completes with
//      zero regularization and every raw pivot >= max(min_normal,
//      rel_tol * max_abs, 64 * eps * n * max_abs).
//   3. `PsdStatus::Inconclusive`: returned for singular/rank-deficient non-diagonal
//      or numerically borderline Hessians where neither strict PD certification
//      nor a verified negative-curvature witness holds. `solve_qp` reports
//      `psd_inconclusive = true` with `converged = false` and `nonconvex = false`
//      (never false convergence and never false nonconvexity).
//
// ADMM iteration as published for OSQP (Stellato, Banjac, Goulart, Bemporad,
// Boyd, Math. Prog. Comp. 2020). Fail-closed validation rejects malformed CSC
// structures, incompatible dimensions, reversed/NaN bounds, invalid settings,
// nonconvex/inconclusive Hessians, and non-finite iterates or objectives.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/qp_admm.hpp requires IEEE-754 NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "qc/ldl.hpp"

namespace qc::sp {

enum class PsdStatus { Psd, Indefinite, Inconclusive };

struct QpSettings {
  double rho = 0.1;           // initial ADMM penalty; clamped to [1e-6, 1e6] internally
  double sigma = 1e-6, alpha = 1.6;
  double eps_abs = 1e-5, eps_rel = 1e-5;
  double psd_rel_tol = 1e-9;
  int max_iter = 20000;
  bool adaptive_rho = true;   // OSQP rule: rho *= sqrt(primal ratio / dual ratio)
  int adapt_every = 50;
  Ordering ordering = Ordering::Amd;
};

struct QpResult {
  std::vector<double> x, y, z;
  int iters = 0, refactors = 0;
  bool converged = false;
  bool numerical_failure = false;
  bool objective_failure = false;
  bool nonconvex = false;
  bool psd_inconclusive = false;
  double prim_res = 0, dual_res = 0, obj = 0;
  size_t kkt_n = 0, kkt_nnz = 0, L_nnz = 0;
};

// Three-way PSD check on symmetric upper-triangle CSC matrix P_upper.
// Validates CSC structure, ordering, tolerance, and finiteness at the boundary.
inline PsdStatus check_hessian_psd(const Csc& P_upper, Ordering ordering = Ordering::Amd,
                                   double rel_tol = 1e-9) {
  validate_csc(P_upper, true);
  validate_ordering(ordering);
  if (!std::isfinite(rel_tol) || rel_tol < 0.0)
    throw std::invalid_argument("qp: psd rel_tol must be finite and non-negative");
  for (double v : P_upper.x) {
    if (!std::isfinite(v)) throw std::invalid_argument("qp: Hessian contains non-finite values");
  }
  const idx n = P_upper.n;
  if (n == 0) return PsdStatus::Psd;

  std::vector<double> diag(size_t(n), 0.0);
  std::vector<char> has_offdiag(size_t(n), 0);
  bool any_offdiag = false;
  double max_abs = 0.0;
  for (idx j = 0; j < n; ++j) {
    for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
      const idx i = P_upper.i[size_t(k)];
      const double v = P_upper.x[size_t(k)];
      const double av = std::fabs(v);
      if (av > max_abs) max_abs = av;
      if (i == j) {
        diag[size_t(j)] = v;
      } else if (v != 0.0) {
        has_offdiag[size_t(i)] = 1;
        has_offdiag[size_t(j)] = 1;
        any_offdiag = true;
      }
    }
  }
  // Exact principal-minor checks (zero floating-point rounding):
  // P_jj < 0 => e_j' P e_j < 0; P_jj == 0 with P_ij != 0 => det([[0, P_ij],[P_ij, P_ii]]) = -P_ij^2 < 0.
  for (idx j = 0; j < n; ++j) {
    if (diag[size_t(j)] < 0.0) return PsdStatus::Indefinite;
    if (diag[size_t(j)] == 0.0 && has_offdiag[size_t(j)]) return PsdStatus::Indefinite;
  }
  // Non-negative diagonal matrix (including P == 0) is exact PSD.
  if (!any_offdiag) return PsdStatus::Psd;

  const double eps = std::numeric_limits<double>::epsilon();
  const double floor_eps = 64.0 * eps * double(n) * max_abs;
  const double req_eps = rel_tol * max_abs;
  const double eff_eps = std::max({std::numeric_limits<double>::min(), req_eps, floor_eps});
  const double eff_delta = std::max(eff_eps, 1e-7 * max_abs);
  if (!std::isfinite(eff_eps) || !std::isfinite(eff_delta)) return PsdStatus::Inconclusive;

  LdlOptions opt;
  opt.ordering = ordering;
  opt.pivot_eps = eff_eps;
  opt.pivot_delta = eff_delta;
  opt.refine_steps = 0;
  Ldl chk;
  chk.analyze(P_upper, opt);
  try {
    chk.factor(P_upper);
  } catch (const std::overflow_error&) {
    // Numeric breakdown on finite input (overflowing L entry or pivot): neither strict PD
    // certification nor a verified negative-curvature witness is available.
    return PsdStatus::Inconclusive;
  }

  if (chk.regularized() == 0 && std::isfinite(chk.min_raw_pivot()) && chk.min_raw_pivot() >= eff_eps)
    return PsdStatus::Psd;

  // Attempt constructive proof of negative curvature x'Px < 0 directly on P_upper.
  std::vector<double> x;
  for (idx k : chk.negative_raw_pivots()) {
    if (!chk.solve_unit_upper_transpose_prefix(k, x)) continue;
    // Evaluated entirely in IEEE double with compensated summation (never long double, whose
    // width differs between x86_64 and arm64). Each product is formed in its own statement,
    // and the shipped CMake targets compile with -ffp-contract=off so no compiler may fuse
    // a product into the following add. The Indefinite verdict does not depend on that flag:
    // the witness must clear a 64 * eps * sum|term| margin, far above any contraction effect.
    double sum = 0.0, comp = 0.0, abs_sum = 0.0;
    bool finite_ok = true;
    auto add_term = [&](double term, double aterm) {
      if (!std::isfinite(term) || !std::isfinite(aterm)) { finite_ok = false; return; }
      const double t = sum + term;
      if (std::fabs(sum) >= std::fabs(term)) comp += (sum - t) + term;
      else comp += (term - t) + sum;
      sum = t;
      abs_sum += aterm;
    };
    for (idx j = 0; j < n && finite_ok; ++j) {
      const double xj = x[size_t(j)];
      for (idx p = P_upper.p[size_t(j)]; p < P_upper.p[size_t(j) + 1] && finite_ok; ++p) {
        const idx i = P_upper.i[size_t(p)];
        const double v = P_upper.x[size_t(p)];
        const double xi = x[size_t(i)];
        const double mult = (i == j) ? 1.0 : 2.0;
        const double vx = (mult * v) * xi;
        const double term = vx * xj;
        const double aterm = std::fabs(term);
        add_term(term, aterm);
      }
    }
    const double quad = sum + comp;
    const double margin = 64.0 * eps * abs_sum;
    if (finite_ok && std::isfinite(quad) && std::isfinite(abs_sum) && abs_sum > 0.0 && quad < -margin)
      return PsdStatus::Indefinite;
  }
  return PsdStatus::Inconclusive;
}

inline QpResult solve_qp(const Csc& P_upper, const std::vector<double>& q, const Csc& A,
                         const std::vector<double>& l, const std::vector<double>& u,
                         const QpSettings& s = {}) {
  validate_csc(P_upper, true);
  validate_csc(A, false);
  validate_ordering(s.ordering);
  const idx n = P_upper.n, m = A.m;
  if (A.n != n) throw std::invalid_argument("qp: A column count != P dimension");
  if (!size_matches_idx(q.size(), n)) throw std::invalid_argument("qp: q size != P dimension");
  if (!size_matches_idx(l.size(), m) || !size_matches_idx(u.size(), m))
    throw std::invalid_argument("qp: l/u size != A row count");
  if (int64_t(n) + int64_t(m) > int64_t(std::numeric_limits<idx>::max()))
    throw std::overflow_error("qp: KKT dimension n + m exceeds idx capacity");
  if (!(s.rho > 0.0) || !std::isfinite(s.rho))
    throw std::invalid_argument("qp: rho must be finite and positive");
  if (!(s.sigma > 0.0) || !std::isfinite(s.sigma))
    throw std::invalid_argument("qp: sigma must be finite and strictly positive");
  if (!(s.alpha > 0.0 && s.alpha < 2.0) || !std::isfinite(s.alpha))
    throw std::invalid_argument("qp: alpha must be in (0, 2)");
  if (!(s.eps_abs >= 0.0) || !std::isfinite(s.eps_abs) || !(s.eps_rel >= 0.0) || !std::isfinite(s.eps_rel))
    throw std::invalid_argument("qp: tolerances must be finite and non-negative");
  if (!std::isfinite(s.psd_rel_tol) || s.psd_rel_tol < 0.0)
    throw std::invalid_argument("qp: psd_rel_tol must be finite and non-negative");
  if (s.max_iter < 1) throw std::invalid_argument("qp: max_iter must be >= 1");
  if (s.adaptive_rho && s.adapt_every < 1)
    throw std::invalid_argument("qp: adapt_every must be >= 1 when adaptive_rho is enabled");
  for (idx i = 0; i < m; ++i) {
    if (std::isnan(l[size_t(i)]) || std::isnan(u[size_t(i)]) || l[size_t(i)] > u[size_t(i)])
      throw std::invalid_argument("qp: invalid row bounds (NaN or l[i] > u[i])");
  }

  QpResult r;
  std::vector<double> x(size_t(n), 0.0), z(size_t(m), 0.0), y(size_t(m), 0.0);

  auto fail_numerical = [&](int it) {
    r.converged = false;
    r.numerical_failure = true;
    r.iters = it;
    r.prim_res = std::numeric_limits<double>::quiet_NaN();
    r.dual_res = std::numeric_limits<double>::quiet_NaN();
    r.obj = std::numeric_limits<double>::quiet_NaN();
  };
  auto fail_objective = [&](int it) {
    r.converged = false;
    r.numerical_failure = true;
    r.objective_failure = true;
    r.iters = it;
    r.obj = std::numeric_limits<double>::quiet_NaN();
  };

  for (idx j = 0; j < n; ++j) {
    if (!std::isfinite(q[size_t(j)])) {
      fail_numerical(0);
      r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
      return r;
    }
  }
  for (double v : P_upper.x) {
    if (!std::isfinite(v)) {
      fail_numerical(0);
      r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
      return r;
    }
  }
  for (double v : A.x) {
    if (!std::isfinite(v)) {
      fail_numerical(0);
      r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
      return r;
    }
  }

  // Enforce convexity precondition via 3-way PSD check: never report convergence
  // or proven nonconvexity on an inconclusive numerical factorization.
  const PsdStatus psd = check_hessian_psd(P_upper, s.ordering, s.psd_rel_tol);
  if (psd != PsdStatus::Psd) {
    r.converged = false;
    r.nonconvex = (psd == PsdStatus::Indefinite);
    r.psd_inconclusive = (psd == PsdStatus::Inconclusive);
    r.iters = 0;
    r.prim_res = std::numeric_limits<double>::quiet_NaN();
    r.dual_res = std::numeric_limits<double>::quiet_NaN();
    r.obj = std::numeric_limits<double>::quiet_NaN();
    r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
    return r;
  }

  std::vector<double> rho(static_cast<size_t>(m), 0.0);
  double rho0 = s.rho;
  auto set_rho = [&](double r0) {
    rho0 = std::clamp(r0, 1e-6, 1e6);
    for (idx i = 0; i < m; ++i) rho[size_t(i)] = (l[size_t(i)] == u[size_t(i)]) ? rho0 * 1e3 : rho0;
  };
  set_rho(s.rho);

  // Assemble KKT upper triangle: [P + sigma I, A'; 0, -1/rho] with checked wide reservation.
  const idx kkt_n = idx(int64_t(n) + int64_t(m));
  const size_t est_triplets = size_t(P_upper.nnz()) + size_t(A.nnz()) + size_t(n) + size_t(m);
  std::vector<Triplet> t;
  t.reserve(est_triplets);
  for (idx j = 0; j < n; ++j) {
    for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k)
      t.push_back({P_upper.i[size_t(k)], j, P_upper.x[size_t(k)]});
    t.push_back({j, j, s.sigma});
  }
  for (idx j = 0; j < n; ++j)
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k)
      t.push_back({j, n + A.i[size_t(k)], A.x[size_t(k)]});
  for (idx i = 0; i < m; ++i) t.push_back({n + i, n + i, -1.0 / rho[size_t(i)]});
  Csc K = from_triplets(kkt_n, kkt_n, std::move(t));
  for (double v : K.x) {
    if (!std::isfinite(v)) {  // e.g. P_jj + sigma overflowed double during duplicate summation
      fail_numerical(0);
      r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
      return r;
    }
  }
  std::vector<idx> rho_pos(static_cast<size_t>(m), 0);
  for (idx i = 0; i < m; ++i) rho_pos[size_t(i)] = K.p[size_t(n + i) + 1] - 1;

  std::vector<double> signs(size_t(kkt_n), 1.0);
  for (idx i = 0; i < m; ++i) signs[size_t(n + i)] = -1.0;
  LdlOptions lo;
  lo.ordering = s.ordering;
  Ldl ldl;
  ldl.analyze(K, lo);
  try {
    ldl.factor(K, signs);
  } catch (const std::overflow_error&) {  // numeric breakdown of the KKT factor on finite input
    fail_numerical(0);
    r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
    return r;
  }

  r.kkt_n = size_t(kkt_n); r.kkt_nnz = size_t(K.nnz()); r.L_nnz = ldl.nnz_L();
  std::vector<double> rhs(static_cast<size_t>(kkt_n), 0.0), zt(static_cast<size_t>(m), 0.0), zprev(static_cast<size_t>(m), 0.0);
  std::vector<double> Ax(static_cast<size_t>(m), 0.0), Px(static_cast<size_t>(n), 0.0), Aty(static_cast<size_t>(n), 0.0);

  // Objective 1/2 x'Px + q'x, evaluated entirely in IEEE double so that the finite/overflow
  // verdict is identical on every platform (long double is 80-bit on Linux x86_64 but 64-bit
  // on macOS arm64). Every per-coordinate term (1/2 x_j (Px)_j and q_j x_j) must have exact
  // mathematical magnitude <= numeric_limits<double>::max() (checked via decomposed significands
  // and exponents BEFORE forming the rounded product, so products in the interval
  // (DBL_MAX, DBL_MAX + 0.5*ULP) are also rejected as objective_failure); terms are never allowed
  // to exceed the double range and cancel in a wider intermediate. The sum is Neumaier-compensated.
  auto exact_mul_exceeds_dbl_max = [](double a, double b) -> bool {
    const double aa = std::fabs(a), ab = std::fabs(b);
    if (!std::isfinite(aa) || !std::isfinite(ab)) return true;
    if (aa == 0.0 || ab == 0.0) return false;
    int ea = 0, eb = 0;
    const uint64_t ma = static_cast<uint64_t>(std::ldexp(std::frexp(aa, &ea), 53));
    const uint64_t mb = static_cast<uint64_t>(std::ldexp(std::frexp(ab, &eb), 53));
    const int e_prod = ea + eb;
    if (e_prod > 1025) return true;
    if (e_prod < 1024) return false;
    const uint64_t a_hi = ma >> 32, a_lo = ma & 0xffffffffull;
    const uint64_t b_hi = mb >> 32, b_lo = mb & 0xffffffffull;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffull) + (p2 & 0xffffffffull);
    const uint64_t p_lo = (p0 & 0xffffffffull) | (mid << 32);
    const uint64_t p_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    const unsigned shift = (e_prod == 1024) ? 53u : 52u;
    constexpr uint64_t kMaxSig = (1ull << 53) - 1ull;
    const uint64_t lim_hi = kMaxSig >> (64u - shift);
    const uint64_t lim_lo = kMaxSig << shift;
    return (p_hi > lim_hi) || (p_hi == lim_hi && p_lo > lim_lo);
  };
  auto eval_finite_objective = [&](const std::vector<double>& xv, const std::vector<double>& Pxv, double& out_obj) -> bool {
    constexpr double kMax = std::numeric_limits<double>::max();
    double sum = 0.0, comp = 0.0;
    auto add = [&](double term) -> bool {
      if (!(std::fabs(term) <= kMax)) return false;  // rejects +-inf and NaN
      const double t = sum + term;
      if (!(std::fabs(t) <= kMax)) return false;
      if (std::fabs(sum) >= std::fabs(term)) comp += (sum - t) + term;
      else comp += (term - t) + sum;
      sum = t;
      return true;
    };
    for (idx j = 0; j < n; ++j) {
      const double half_x = 0.5 * xv[size_t(j)];
      if (exact_mul_exceeds_dbl_max(half_x, Pxv[size_t(j)]) ||
          exact_mul_exceeds_dbl_max(q[size_t(j)], xv[size_t(j)])) {
        return false;
      }
      const double t1 = half_x * Pxv[size_t(j)];
      const double t2 = q[size_t(j)] * xv[size_t(j)];
      if (!add(t1) || !add(t2)) return false;
    }
    const double d = sum + comp;
    if (!(std::fabs(d) <= kMax)) return false;
    out_obj = d;
    return true;
  };

  for (int64_t it64 = 1; it64 <= int64_t(s.max_iter); ++it64) {
    const int it = static_cast<int>(it64);
    for (idx j = 0; j < n; ++j) rhs[size_t(j)] = s.sigma * x[size_t(j)] - q[size_t(j)];
    for (idx i = 0; i < m; ++i) rhs[size_t(n + i)] = z[size_t(i)] - y[size_t(i)] / rho[size_t(i)];
    const double kkt_res = ldl.solve(rhs);
    if (!std::isfinite(kkt_res)) {
      fail_numerical(it);
      break;
    }
    zprev = z;
    bool all_finite = true;
    for (idx i = 0; i < m; ++i) {
      zt[size_t(i)] = z[size_t(i)] + (rhs[size_t(n + i)] - y[size_t(i)]) / rho[size_t(i)];
      if (!std::isfinite(zt[size_t(i)])) all_finite = false;
    }
    for (idx j = 0; j < n; ++j) {
      x[size_t(j)] = s.alpha * rhs[size_t(j)] + (1.0 - s.alpha) * x[size_t(j)];
      if (!std::isfinite(x[size_t(j)])) all_finite = false;
    }
    for (idx i = 0; i < m; ++i) {
      const double zr = s.alpha * zt[size_t(i)] + (1.0 - s.alpha) * zprev[size_t(i)];
      z[size_t(i)] = std::clamp(zr + y[size_t(i)] / rho[size_t(i)], l[size_t(i)], u[size_t(i)]);
      y[size_t(i)] += rho[size_t(i)] * (zr - z[size_t(i)]);
      if (!std::isfinite(z[size_t(i)]) || !std::isfinite(y[size_t(i)])) all_finite = false;
    }
    if (!all_finite) {
      fail_numerical(it);
      break;
    }

    const bool adapt_now = s.adaptive_rho && it % s.adapt_every == 0;
    if (it % 10 == 0 || it == s.max_iter || adapt_now) {
      std::fill(Ax.begin(), Ax.end(), 0.0);
      std::fill(Px.begin(), Px.end(), 0.0);
      std::fill(Aty.begin(), Aty.end(), 0.0);
      gaxpy(A, x.data(), Ax.data());
      symv_upper(P_upper, x.data(), Px.data());
      gatxpy(A, y.data(), Aty.data());
      double rp = 0, nAx = 0, nz = 0, rd = 0, nPx = 0, nAty = 0, nq = 0;
      bool res_finite = true;
      for (idx i = 0; i < m; ++i) {
        const double d = Ax[size_t(i)] - z[size_t(i)];
        if (!std::isfinite(Ax[size_t(i)]) || !std::isfinite(z[size_t(i)]) || !std::isfinite(d)) { res_finite = false; break; }
        rp = std::max(rp, std::fabs(d));
        nAx = std::max(nAx, std::fabs(Ax[size_t(i)]));
        nz = std::max(nz, std::fabs(z[size_t(i)]));
      }
      if (res_finite) {
        for (idx j = 0; j < n; ++j) {
          const double d = Px[size_t(j)] + q[size_t(j)] + Aty[size_t(j)];
          if (!std::isfinite(Px[size_t(j)]) || !std::isfinite(Aty[size_t(j)]) || !std::isfinite(d)) { res_finite = false; break; }
          rd = std::max(rd, std::fabs(d));
          nPx = std::max(nPx, std::fabs(Px[size_t(j)]));
          nAty = std::max(nAty, std::fabs(Aty[size_t(j)]));
          nq = std::max(nq, std::fabs(q[size_t(j)]));
        }
      }
      if (!res_finite || !std::isfinite(rp) || !std::isfinite(rd)) {
        fail_numerical(it);
        break;
      }
      r.prim_res = rp; r.dual_res = rd; r.iters = it;
      if (rp <= s.eps_abs + s.eps_rel * std::max(nAx, nz) &&
          rd <= s.eps_abs + s.eps_rel * std::max({nPx, nAty, nq})) {
        double obj = 0.0;
        if (!eval_finite_objective(x, Px, obj)) {
          fail_objective(it);
          break;
        }
        r.obj = obj;
        r.converged = true;
        break;
      }
      if (adapt_now) {
        const double pr = rp / std::max(std::max(nAx, nz), 1e-12);
        const double dr = rd / std::max(std::max({nPx, nAty, nq}), 1e-12);
        const double scale = std::sqrt(pr / std::max(dr, 1e-12));
        if (std::isfinite(scale) && (scale > 5.0 || scale < 0.2)) {
          set_rho(rho0 * scale);
          for (idx i = 0; i < m; ++i) K.x[size_t(rho_pos[size_t(i)])] = -1.0 / rho[size_t(i)];
          try {
            ldl.factor(K, signs);
          } catch (const std::overflow_error&) {  // refactor broke down: previous factor intact, stop
            fail_numerical(it);
            break;
          }
          ++r.refactors;
        }
      }
    }
  }

  if (!r.numerical_failure && !r.converged) {
    std::fill(Px.begin(), Px.end(), 0.0);
    symv_upper(P_upper, x.data(), Px.data());
    double obj = 0.0;
    if (!eval_finite_objective(x, Px, obj)) fail_objective(r.iters);
    else r.obj = obj;
  }
  r.x = std::move(x); r.y = std::move(y); r.z = std::move(z);
  return r;
}

}  // namespace qc::sp
