// SPDX-License-Identifier: MIT OR Apache-2.0
// Correctness tests for core 24: orderings, symbolic analysis, LDL' on SPD and
// quasi-definite matrices, regularization, and the ADMM QP solver.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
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
static int g_fail = 0;

// Portable splitmix64 integer stream + explicit uniform/Box-Muller helpers so every CI leg
// draws the same integer stream and transform without libc++/libstdc++ distribution divergence
// (transcendentals std::log/std::cos follow host libm; tests verify tolerance-based bounds).
struct PortableRng {
  uint64_t state;
  explicit PortableRng(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double u01() { return double(next_u64() >> 11) * 0x1.0p-53; }
  double uniform(double lo, double hi) { return lo + (hi - lo) * u01(); }
  idx uniform_idx(idx hi_excl) { return idx(next_u64() % uint64_t(hi_excl)); }
  double normal() {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const double u1 = (double(next_u64() >> 11) + 0.5) * 0x1.0p-53;
    const double u2 = double(next_u64() >> 11) * 0x1.0p-53;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
  }
};
#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      ++g_fail;                                                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);            \
      std::printf(__VA_ARGS__);                                   \
      std::printf("\n");                                          \
      if (g_fail > 20) std::exit(1);                              \
    }                                                             \
  } while (0)

#define REQUIRE(cond, ...)                                        \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FATAL %s:%d: ", __FILE__, __LINE__);           \
      std::printf(__VA_ARGS__);                                   \
      std::printf("\n");                                          \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

static void require_valid_perm(const std::vector<idx>& perm, idx n, const char* what) {
  REQUIRE(n >= 0 && qc::sp::size_matches_idx(perm.size(), n), "%s permutation size %zu != %d", what, perm.size(), n);
  std::vector<int> seen(size_t(n), 0);
  for (idx v : perm) {
    REQUIRE(v >= 0 && v < n, "%s permutation entry %d out of range [0,%d)", what, v, n);
    REQUIRE(++seen[size_t(v)] == 1, "%s duplicate permutation entry %d (n=%d)", what, v, n);
  }
}

static Csc random_spd(idx n, double density, PortableRng& rng) {
  std::vector<Triplet> t;
  std::vector<double> rowsum(n, 0.0);
  for (idx j = 0; j < n; ++j)
    for (idx i = 0; i < j; ++i)
      if (rng.u01() < density) {
        const double v = rng.uniform(-1.0, 1.0);
        t.push_back({i, j, v});
        rowsum[i] += std::fabs(v); rowsum[j] += std::fabs(v);
      }
  for (idx j = 0; j < n; ++j) t.push_back({j, j, rowsum[j] + 1.0 + rng.u01()});  // diagonally dominant
  return from_triplets(n, n, std::move(t));
}

static double residual(const Csc& K, const std::vector<double>& x, const std::vector<double>& b) {
  std::vector<double> r(b.size(), 0.0);
  for (double v : x) if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
  symv_upper(K, x.data(), r.data());
  double m = 0, nb = 0;
  for (size_t i = 0; i < b.size(); ++i) {
    const double d = r[i] - b[i];
    if (!std::isfinite(r[i]) || !std::isfinite(d)) return std::numeric_limits<double>::infinity();
    m = std::max(m, std::fabs(d));
    nb = std::max(nb, std::fabs(b[i]));
  }
  return m / std::max(1.0, nb);
}

// nnz of strict L by dense structural elimination: the ground truth for symbolic().
static size_t dense_fill(const Csc& K, const std::vector<idx>& perm) {
  const idx n = K.n;
  std::vector<idx> pinv(n);
  for (idx k = 0; k < n; ++k) pinv[perm[k]] = k;
  std::vector<std::vector<char>> S(n, std::vector<char>(n, 0));
  for (idx j = 0; j < n; ++j)
    for (idx k = K.p[j]; k < K.p[j + 1]; ++k) { idx a = pinv[K.i[k]], b = pinv[j]; S[a][b] = S[b][a] = 1; }
  size_t cnt = 0;
  for (idx k = 0; k < n; ++k)
    for (idx i = k + 1; i < n; ++i)
      if (S[i][k]) {
        ++cnt;
        for (idx j = k + 1; j < n; ++j) if (S[j][k]) S[i][j] = 1;
      }
  return cnt;
}

static void test_spd(PortableRng& rng) {
  for (idx n : {1, 2, 5, 30, 120}) {
    for (double dens : {0.02, 0.1, 0.4}) {
      Csc K = random_spd(n, dens, rng);
      for (Ordering o : {Ordering::Natural, Ordering::Rcm, Ordering::MinDegree, Ordering::Amd}) {
        Ldl f;
        LdlOptions opt;
        opt.ordering = o;
        f.analyze(K, opt);
        f.factor(K);
        require_valid_perm(f.perm(), n, "test_spd");
        CHECK(f.nnz_L() == dense_fill(K, f.perm()), "fill n=%d dens=%.2f ord=%d %zu vs %zu", n, dens, int(o),
              f.nnz_L(), dense_fill(K, f.perm()));
        CHECK(f.regularized() == 0 && f.positive_pivots() == n, "pivots n=%d", n);
        std::vector<double> b(n);
        for (auto& v : b) v = rng.uniform(-1.0, 1.0);
        std::vector<double> x = b;
        const double ret = f.solve(x);
        CHECK(std::isfinite(ret) && ret < 1e-12, "spd solve() returned residual %.3e (n=%d ord=%d)", ret, n, int(o));
        CHECK(residual(K, x, b) < 1e-12, "spd residual n=%d ord=%d %.3e", n, int(o), residual(K, x, b));
        // Refactor with new values on the same pattern.
        Csc K2 = K;
        for (auto& v : K2.x) v *= 2.0;
        f.factor(K2);
        x = b;
        const double ret2 = f.solve(x);
        CHECK(std::isfinite(ret2) && ret2 < 1e-12, "refactor solve() returned residual %.3e (n=%d)", ret2, n);
        CHECK(residual(K2, x, b) < 1e-12, "refactor residual n=%d", n);
      }
    }
  }
}

// Arrow matrix plus a path: vertex 0 is a dense row that AMD must order last.
static void test_dense_row() {
  const idx n = 400;
  std::vector<Triplet> t;
  for (idx j = 0; j < n; ++j) t.push_back({j, j, 1000.0});
  for (idx j = 1; j < n; ++j) t.push_back({0, j, 1.0});
  for (idx j = 2; j < n; ++j) t.push_back({j - 1, j, -1.0});
  Csc K = from_triplets(n, n, std::move(t));
  Ldl f;
  f.analyze(K);
  f.factor(K);
  require_valid_perm(f.perm(), n, "test_dense_row");
  CHECK(f.perm().back() == 0, "dense row should be ordered last");
  CHECK(f.nnz_L() == dense_fill(K, f.perm()), "dense-row fill");
  CHECK(f.nnz_L() <= size_t(2 * n), "dense-row fill too high: %zu", f.nnz_L());
  std::vector<double> b(n, 1.0), x = b;
  const double ret = f.solve(x);
  CHECK(std::isfinite(ret) && ret < 1e-12, "dense-row solve() returned residual %.3e", ret);
  CHECK(residual(K, x, b) < 1e-12, "dense-row residual");
}

static void test_quasidefinite(PortableRng& rng) {
  const idx n = 60, m = 40;
  Csc H = random_spd(n, 0.1, rng);
  std::vector<Triplet> t;
  for (idx j = 0; j < n; ++j)
    for (idx k = H.p[j]; k < H.p[j + 1]; ++k) t.push_back({H.i[k], j, H.x[k]});
  for (idx r = 0; r < m; ++r)
    for (idx c = 0; c < n; ++c)
      if (rng.u01() < 0.1) t.push_back({c, n + r, rng.uniform(-1.0, 1.0)});
  for (idx r = 0; r < m; ++r) t.push_back({n + r, n + r, -0.5 - rng.u01()});
  Csc K = from_triplets(n + m, n + m, std::move(t));
  std::vector<double> signs(n + m, 1.0);
  for (idx r = 0; r < m; ++r) signs[n + r] = -1;
  for (Ordering o : {Ordering::Natural, Ordering::Rcm, Ordering::MinDegree, Ordering::Amd}) {
    Ldl f;
    LdlOptions opt;
    opt.ordering = o;
    f.analyze(K, opt);
    f.factor(K, signs);
    CHECK(f.regularized() == 0, "quasi-definite needs no regularization (ord=%d)", int(o));
    CHECK(f.positive_pivots() == n, "inertia (+%d expected %d)", f.positive_pivots(), n);
    std::vector<double> b(n + m);
    for (auto& v : b) v = rng.uniform(-1.0, 1.0);
    auto x = b;
    const double ret = f.solve(x);
    CHECK(std::isfinite(ret) && ret < 1e-11, "kkt solve() returned residual %.3e (ord=%d)", ret, int(o));
    CHECK(residual(K, x, b) < 1e-11, "kkt residual ord=%d %.3e", int(o), residual(K, x, b));
  }
}

static void test_regularization() {
  // [1 1; 1 0]: second pivot is -1 (fine) but [0 1; 1 0] in natural order has a
  // zero first pivot. With signs {+,-} it is regularized and refinement fixes it.
  Csc K = from_triplets(2, 2, {{0, 0, 0.0}, {0, 1, 1.0}, {1, 1, 0.0}});
  Ldl f;
  LdlOptions opt;
  opt.ordering = Ordering::Natural;
  opt.refine_steps = 10;
  f.analyze(K, opt);
  f.factor(K, {1.0, -1.0});
  CHECK(f.regularized() >= 1, "expected a regularized pivot");
  std::vector<double> b{3.0, 2.0}, x = b;
  const double ret = f.solve(x);
  CHECK(std::isfinite(ret) && ret < 1e-6, "regularized solve() returned residual %.3e", ret);
  CHECK(std::fabs(x[0] - 2.0) < 1e-6 && std::fabs(x[1] - 3.0) < 1e-6, "regularized solve %g %g", x[0], x[1]);
}

static void test_qp_box(PortableRng& rng) {
  // min 1/2 sum p_j x_j^2 + q'x, l <= x <= u  =>  x_j = clamp(-q_j/p_j, l_j, u_j)
  const idx n = 200;
  std::vector<Triplet> tp, ta;
  std::vector<double> q(n), l(n), u(n), want(n);
  for (idx j = 0; j < n; ++j) {
    const double p = rng.uniform(0.5, 2.0);
    tp.push_back({j, j, p});
    ta.push_back({j, j, 1.0});
    q[j] = rng.uniform(-1.0, 1.0); l[j] = -0.3; u[j] = 0.4;
    want[j] = std::clamp(-q[j] / p, l[j], u[j]);
  }
  QpSettings s;
  s.eps_abs = s.eps_rel = 1e-8;
  auto r = solve_qp(from_triplets(n, n, tp), q, from_triplets(n, n, ta), l, u, s);
  if (r.x.size() != size_t(n) || r.y.size() != size_t(n) || r.z.size() != size_t(n)) {
    CHECK(false, "box QP output shape mismatch (%zu/%zu/%zu)", r.x.size(), r.y.size(), r.z.size());
    return;
  }
  double err = 0;
  bool finite_x = true;
  for (idx j = 0; j < n; ++j) {
    if (!std::isfinite(r.x[j])) finite_x = false;
    else err = std::max(err, std::fabs(r.x[j] - want[j]));
  }
  CHECK(r.converged && !r.numerical_failure && finite_x && err < 1e-6,
        "box QP err %.3e converged=%d finite=%d iters=%d", err, r.converged, finite_x, r.iters);
}

static void test_qp_portfolio(PortableRng& rng) {
  // Long-only, fully invested, factor-model variance; check KKT conditions.
  const idx n = 300, kf = 5;
  std::vector<Triplet> tp, ta;
  std::vector<double> q(n + kf, 0.0), l, u;
  for (idx j = 0; j < n; ++j) { tp.push_back({j, j, 0.05 + 0.1 * std::fabs(rng.normal())}); q[j] = -0.05 * rng.normal(); }
  // Known active inequalities by construction: names [0, kUp) carry an overwhelming expected
  // return (q = -1, far above any marginal risk, which is O(0.1)), so they sit AT the cap;
  // names [kUp, kUp + kLo) carry an overwhelming penalty (q = +1), so they sit AT zero.
  const idx kUp = 5, kLo = 5;
  const double cap = 0.05;
  for (idx j = 0; j < kUp; ++j) q[j] = -1.0;
  for (idx j = kUp; j < kUp + kLo; ++j) q[j] = 1.0;
  for (idx f = 0; f < kf; ++f) tp.push_back({n + f, n + f, 1.0});
  idx row = 0;
  for (idx f = 0; f < kf; ++f, ++row) {  // t_f - sum_j F_jf x_j = 0
    for (idx j = 0; j < n; ++j) ta.push_back({row, j, -0.3 * rng.normal()});
    ta.push_back({row, n + f, 1.0});
    l.push_back(0); u.push_back(0);
  }
  for (idx j = 0; j < n; ++j) ta.push_back({row, j, 1.0});  // budget
  l.push_back(1); u.push_back(1); ++row;
  const idx n_eq = row;  // rows [0, n_eq) are equalities (factor definitions + budget)
  for (idx j = 0; j < n; ++j, ++row) { ta.push_back({row, j, 1.0}); l.push_back(0); u.push_back(cap); }
  const Csc P = from_triplets(n + kf, n + kf, tp), A = from_triplets(row, n + kf, ta);
  QpSettings s;
  s.eps_abs = s.eps_rel = 1e-7;
  auto r = solve_qp(P, q, A, l, u, s);
  if (r.x.size() != size_t(n + kf) || r.y.size() != size_t(row) || r.z.size() != size_t(row)) {
    CHECK(false, "portfolio QP output shape mismatch (%zu/%zu/%zu)", r.x.size(), r.y.size(), r.z.size());
    return;
  }
  double sum = 0, lo = 1, hi = 0;
  for (idx j = 0; j < n; ++j) { sum += r.x[j]; lo = std::min(lo, r.x[j]); hi = std::max(hi, r.x[j]); }
  CHECK(r.converged, "portfolio QP did not converge (iters %d, rp %.2e, rd %.2e)", r.iters, r.prim_res, r.dual_res);
  CHECK(std::fabs(sum - 1) < 1e-5 && lo > -1e-5 && hi < 0.05 + 1e-5, "portfolio constraints sum=%g lo=%g hi=%g", sum, lo, hi);
  // Independent full KKT verification: primal feasibility of every row (factors + budget + bounds),
  // projected slack `z` bounds + `||Ax - z||_inf` vs `r.prim_res`, dual stationarity `||Px + q + A'y||_inf`
  // vs `r.dual_res`, and bound complementarity. Reference products P x, A x, and A'y are accumulated
  // directly from the fixture TRIPLETS (`tp`, `ta`), not through CSC conversion or qc::sp matvecs.
  auto verify_portfolio_kkt = [&](const QpResult& cand, std::string* err_out) -> bool {
    if (!cand.converged || cand.nonconvex || cand.psd_inconclusive ||
        cand.numerical_failure || cand.objective_failure) {
      if (err_out) *err_out = "invalid solver status flags";
      return false;
    }
    if (cand.x.size() != size_t(n + kf) || cand.y.size() != size_t(row) || cand.z.size() != size_t(row)) {
      if (err_out) *err_out = "shape mismatch";
      return false;
    }
    if (!std::isfinite(cand.prim_res) || !std::isfinite(cand.dual_res) || !std::isfinite(cand.obj)) {
      if (err_out) *err_out = "non-finite reported residual or objective";
      return false;
    }
    std::vector<double> Ax(row, 0.0), Px(n + kf, 0.0), Aty(n + kf, 0.0);
    for (const Triplet& e : tp) {
      Px[e.r] += e.v * cand.x[e.c];
      if (e.r != e.c) Px[e.c] += e.v * cand.x[e.r];
    }
    for (const Triplet& e : ta) {
      Ax[e.r] += e.v * cand.x[e.c];
      Aty[e.c] += e.v * cand.y[e.r];
    }
    double max_primal_viol = 0.0, max_ax_z = 0.0, max_dual_res = 0.0, max_abs_y_eq = 0.0;
    double norm_ax = 0.0, norm_z = 0.0, norm_px = 0.0, norm_q = 0.0, norm_aty = 0.0;
    int bad = 0;
    for (idx i = 0; i < row; ++i) {
      if (!std::isfinite(Ax[i]) || !std::isfinite(cand.y[i]) || !std::isfinite(cand.z[i])) {
        if (err_out) *err_out = "non-finite Ax/y/z";
        return false;
      }
      if (cand.z[i] < l[i] - 1e-12 || cand.z[i] > u[i] + 1e-12) {
        if (err_out) *err_out = "z violates row bounds";
        return false;
      }
      norm_ax = std::max(norm_ax, std::fabs(Ax[i]));
      norm_z = std::max(norm_z, std::fabs(cand.z[i]));
      max_ax_z = std::max(max_ax_z, std::fabs(Ax[i] - cand.z[i]));
      if (Ax[i] < l[i]) max_primal_viol = std::max(max_primal_viol, l[i] - Ax[i]);
      if (Ax[i] > u[i]) max_primal_viol = std::max(max_primal_viol, Ax[i] - u[i]);
      if (i < n_eq) max_abs_y_eq = std::max(max_abs_y_eq, std::fabs(cand.y[i]));
      // Normal-cone complementarity checked on BOTH z (exact slack projection) and Ax.
      if (cand.y[i] > 1e-4 && (std::fabs(cand.z[i] - u[i]) > 1e-4 || std::fabs(Ax[i] - u[i]) > 1e-4)) ++bad;
      if (cand.y[i] < -1e-4 && (std::fabs(cand.z[i] - l[i]) > 1e-4 || std::fabs(Ax[i] - l[i]) > 1e-4)) ++bad;
    }
    double ref_obj = 0.0;
    for (idx j = 0; j < n + kf; ++j) {
      const double d = Px[j] + q[j] + Aty[j];
      if (!std::isfinite(d) || !std::isfinite(cand.x[j])) {
        if (err_out) *err_out = "non-finite dual residual";
        return false;
      }
      ref_obj += 0.5 * cand.x[j] * Px[j] + q[j] * cand.x[j];
      norm_px = std::max(norm_px, std::fabs(Px[j]));
      norm_q = std::max(norm_q, std::fabs(q[j]));
      norm_aty = std::max(norm_aty, std::fabs(Aty[j]));
      max_dual_res = std::max(max_dual_res, std::fabs(d));
    }
    if (!std::isfinite(ref_obj) || std::fabs(cand.obj - ref_obj) > 1e-9 * (1.0 + std::fabs(ref_obj))) {
      if (err_out) *err_out = "reported objective disagrees with 0.5*x'Px + q'x";
      return false;
    }
    const double eps_prim = s.eps_abs + s.eps_rel * std::max(norm_ax, norm_z);
    const double eps_dual = s.eps_abs + s.eps_rel * std::max({norm_px, norm_q, norm_aty});
    const double prim_slack = 1e-10 * std::max({1.0, norm_ax, norm_z});
    const double dual_slack = 1e-10 * std::max({1.0, norm_px, norm_q, norm_aty});
    if (std::fabs(cand.prim_res - max_ax_z) > prim_slack) {
      if (err_out) *err_out = "reported prim_res disagrees with ||Ax - z||_inf";
      return false;
    }
    if (std::fabs(cand.dual_res - max_dual_res) > dual_slack) {
      if (err_out) *err_out = "reported dual_res disagrees with ||Px + q + A'y||_inf";
      return false;
    }
    if (!(max_ax_z <= eps_prim + prim_slack) || !(max_dual_res <= eps_dual + dual_slack) ||
        !(max_primal_viol < 1e-4) || !(max_dual_res < 1e-4) || !(max_abs_y_eq > 1e-4)) {
      if (err_out) *err_out = "KKT residual or feasibility tolerance check failed";
      return false;
    }
    if (bad != 0) {
      if (err_out) *err_out = "complementarity check failed";
      return false;
    }
    return true;
  };

  std::string kkt_err;
  CHECK(verify_portfolio_kkt(r, &kkt_err), "portfolio KKT verification failed: %s", kkt_err.c_str());
  // Negative self-checks on the verifier itself: corrupting status flags, objective, z, prim_res,
  // dual_res, paired (z, prim_res), AND an isolated complementarity-only candidate MUST fail with
  // specific diagnostics.
  {
    std::string e;
    {
      QpResult bad_conv = r; bad_conv.converged = false;
      e = "<sentinel-conv>";
      CHECK(!verify_portfolio_kkt(bad_conv, &e) && e == "invalid solver status flags",
            "portfolio KKT verifier did not reject converged=false (err='%s')", e.c_str());
      QpResult bad_ncvx = r; bad_ncvx.nonconvex = true;
      e = "<sentinel-ncvx>";
      CHECK(!verify_portfolio_kkt(bad_ncvx, &e) && e == "invalid solver status flags",
            "portfolio KKT verifier did not reject nonconvex=true (err='%s')", e.c_str());
      QpResult bad_psd = r; bad_psd.psd_inconclusive = true;
      e = "<sentinel-psd>";
      CHECK(!verify_portfolio_kkt(bad_psd, &e) && e == "invalid solver status flags",
            "portfolio KKT verifier did not reject psd_inconclusive=true (err='%s')", e.c_str());
      QpResult bad_num = r; bad_num.numerical_failure = true;
      e = "<sentinel-num>";
      CHECK(!verify_portfolio_kkt(bad_num, &e) && e == "invalid solver status flags",
            "portfolio KKT verifier did not reject numerical_failure=true (err='%s')", e.c_str());
      QpResult bad_of = r; bad_of.objective_failure = true;
      e = "<sentinel-of>";
      CHECK(!verify_portfolio_kkt(bad_of, &e) && e == "invalid solver status flags",
            "portfolio KKT verifier did not reject objective_failure=true (err='%s')", e.c_str());
      QpResult bad_obj = r; bad_obj.obj = r.obj + 1e-3;
      e = "<sentinel-obj>";
      CHECK(!verify_portfolio_kkt(bad_obj, &e) && e == "reported objective disagrees with 0.5*x'Px + q'x",
            "portfolio KKT verifier did not isolate forged finite objective (err='%s')", e.c_str());
    }
    QpResult bad_z_nan = r;
    bad_z_nan.z[0] = std::numeric_limits<double>::quiet_NaN();
    e = "<sentinel-znan>";
    CHECK(!verify_portfolio_kkt(bad_z_nan, &e) && e == "non-finite Ax/y/z",
          "portfolio KKT verifier did not isolate NaN z (err='%s')", e.c_str());
    QpResult bad_z_oob = r;
    bad_z_oob.z[n_eq] = cap + 0.1;
    e = "<sentinel-zoob>";
    CHECK(!verify_portfolio_kkt(bad_z_oob, &e) && e == "z violates row bounds",
          "portfolio KKT verifier did not isolate out-of-bounds z (err='%s')", e.c_str());
    QpResult bad_rp = r;
    bad_rp.prim_res = r.prim_res + 1e-3;
    e = "<sentinel-rp>";
    CHECK(!verify_portfolio_kkt(bad_rp, &e) && e == "reported prim_res disagrees with ||Ax - z||_inf",
          "portfolio KKT verifier did not isolate corrupted prim_res (err='%s')", e.c_str());
    QpResult bad_rd = r;
    bad_rd.dual_res = std::numeric_limits<double>::quiet_NaN();
    CHECK(!verify_portfolio_kkt(bad_rd, &e) && e == "non-finite reported residual or objective",
          "portfolio KKT verifier did not isolate NaN dual_res (err='%s')", e.c_str());
    // Paired mutation: zero an upper-active row's slack z (stays in bounds [0, cap]) AND update
    // prim_res to exact ||Ax - z||_inf; fails primal stopping threshold.
    QpResult bad_z_pair = r;
    bad_z_pair.z[n_eq] = 0.0;
    std::vector<double> ax_ref(row, 0.0);
    for (const Triplet& te : ta) ax_ref[te.r] += te.v * bad_z_pair.x[te.c];
    double pair_pr = 0.0;
    for (idx i = 0; i < row; ++i) pair_pr = std::max(pair_pr, std::fabs(ax_ref[i] - bad_z_pair.z[i]));
    bad_z_pair.prim_res = pair_pr;
    CHECK(!verify_portfolio_kkt(bad_z_pair, &e) && e == "KKT residual or feasibility tolerance check failed",
          "portfolio KKT verifier did not reject paired (z=0, recomputed prim_res) mutation (err='%s')", e.c_str());
    // Isolated complementarity-only forge: interior feasible weights x[j]=1/n with exact z=Ax
    // (prim_res=0), recomputed exact objective, and exact stationarity-cancelling y (dual_res=0,
    // non-trivial equality multiplier), so EVERY status, objective, feasibility, residual,
    // tolerance, and stationarity gate passes EXCEPT complementarity!
    QpResult bad_comp = r;
    bad_comp.x.assign(n + kf, 0.0);
    for (idx j = 0; j < n; ++j) bad_comp.x[j] = 1.0 / double(n);
    for (const Triplet& te : ta) {
      if (te.r < kf && te.c < n) bad_comp.x[n + te.r] -= te.v * bad_comp.x[te.c];
    }
    bad_comp.z.assign(row, 0.0);
    for (const Triplet& te : ta) bad_comp.z[te.r] += te.v * bad_comp.x[te.c];
    std::vector<double> px_c(n + kf, 0.0);
    for (const Triplet& te : tp) {
      px_c[te.r] += te.v * bad_comp.x[te.c];
      if (te.r != te.c) px_c[te.c] += te.v * bad_comp.x[te.r];
    }
    double c_obj = 0.0;
    for (idx j = 0; j < n + kf; ++j) c_obj += 0.5 * bad_comp.x[j] * px_c[j] + q[j] * bad_comp.x[j];
    bad_comp.obj = c_obj;
    bad_comp.y.assign(row, 0.0);
    for (idx f = 0; f < kf; ++f) bad_comp.y[f] = -(px_c[n + f] + q[n + f]);
    bad_comp.y[kf] = 1.0;  // non-trivial budget equality multiplier (max_abs_y_eq >= 1.0 > 1e-4)
    std::vector<double> aty_eq(n + kf, 0.0);
    for (const Triplet& te : ta) {
      if (te.r < n_eq) aty_eq[te.c] += te.v * bad_comp.y[te.r];
    }
    for (idx j = 0; j < n; ++j) bad_comp.y[n_eq + j] = -(px_c[j] + q[j] + aty_eq[j]);
    double c_pr = 0.0, c_dr = 0.0;
    std::vector<double> aty_all(n + kf, 0.0);
    for (const Triplet& te : ta) aty_all[te.c] += te.v * bad_comp.y[te.r];
    for (idx j = 0; j < n + kf; ++j) c_dr = std::max(c_dr, std::fabs(px_c[j] + q[j] + aty_all[j]));
    bad_comp.prim_res = c_pr;
    bad_comp.dual_res = c_dr;
    CHECK(!verify_portfolio_kkt(bad_comp, &e) && e == "complementarity check failed",
          "portfolio KKT verifier did not isolate complementarity failure (err='%s')", e.c_str());
  }
  // Inequality rows only (separately from the equality multipliers): both complementarity
  // branches must be exercised. Sign convention (stationarity P x + q + A'y = 0): an active
  // UPPER bound carries y > 0, an active LOWER bound carries y < 0, an inactive row y = 0.
  int upper_active = 0, lower_active = 0, interior = 0;
  for (idx j = 0; j < n; ++j) {
    const double xj = r.x[j], yj = r.y[n_eq + j];
    if (std::fabs(xj - cap) < 1e-5 && yj > 1e-4) ++upper_active;
    else if (std::fabs(xj) < 1e-5 && yj < -1e-4) ++lower_active;
    else if (xj > 1e-4 && xj < cap - 1e-4 && std::fabs(yj) < 1e-4) ++interior;
  }
  for (idx j = 0; j < kUp; ++j)
    CHECK(std::fabs(r.x[j] - cap) < 1e-5 && r.y[n_eq + j] > 0.1,
          "known upper-active name %d: x=%.9g (cap %.3g) y=%.6g (want x at cap, y > 0)", j, r.x[j], cap, r.y[n_eq + j]);
  for (idx j = kUp; j < kUp + kLo; ++j)
    CHECK(std::fabs(r.x[j]) < 1e-5 && r.y[n_eq + j] < -0.1,
          "known lower-active name %d: x=%.9g y=%.6g (want x at 0, y < 0)", j, r.x[j], r.y[n_eq + j]);
  CHECK(upper_active >= kUp && lower_active >= kLo && interior >= 1,
        "portfolio inequality multipliers: upper-active %d (want >= %d), lower-active %d (want >= %d), interior %d (want >= 1)",
        upper_active, kUp, lower_active, kLo, interior);
}

// Ordering-specific graph properties independent of factorization (distinguishing RCM and
// MinDegree from identity ordering):
//   1. MinDegree: K_5 on {0..4} plus pendant leaf 5 attached only to 4 (unique degree-1 vertex,
//      not vertex 0) -> MinDegree MUST pick vertex 5 first.
//   2. RCM: 10-vertex path adversarially numbered (natural bandwidth >= 5) -> RCM MUST achieve
//      exact path bandwidth 1.
static void test_ordering_properties() {
  {
    const idx n = 6;
    std::vector<Triplet> t;
    for (idx j = 0; j < n; ++j) t.push_back({j, j, 20.0});
    for (idx i = 0; i < 5; ++i)
      for (idx j = i + 1; j < 5; ++j) t.push_back({i, j, 1.0});
    t.push_back({4, 5, 1.0});  // vertex 5 has unique minimum degree 1
    Csc K = from_triplets(n, n, std::move(t));
    Ldl f;
    LdlOptions opt;
    opt.ordering = Ordering::MinDegree;
    f.analyze(K, opt);
    require_valid_perm(f.perm(), n, "test_ordering_properties(MinDegree)");
    CHECK(f.perm()[0] == 5, "MinDegree did not eliminate unique degree-1 vertex 5 first (got %d)", f.perm()[0]);
  }
  {
    const idx n = 10;
    const idx path[10] = {5, 0, 8, 2, 7, 1, 9, 4, 6, 3};
    std::vector<Triplet> t;
    for (idx j = 0; j < n; ++j) t.push_back({j, j, 10.0});
    idx nat_bw = 0;
    for (int k = 0; k + 1 < 10; ++k) {
      const idx u = std::min(path[k], path[k + 1]);
      const idx v = std::max(path[k], path[k + 1]);
      t.push_back({u, v, -1.0});
      nat_bw = std::max(nat_bw, v - u);
    }
    REQUIRE(nat_bw >= 5, "adversarial path natural bandwidth unexpected (%d)", nat_bw);
    Csc K = from_triplets(n, n, std::move(t));
    Ldl f;
    LdlOptions opt;
    opt.ordering = Ordering::Rcm;
    f.analyze(K, opt);
    require_valid_perm(f.perm(), n, "test_ordering_properties(Rcm)");
    std::vector<idx> pinv(size_t(n), -1);
    for (idx k = 0; k < n; ++k) pinv[size_t(f.perm()[size_t(k)])] = k;
    idx rcm_bw = 0;
    for (int k = 0; k + 1 < 10; ++k)
      rcm_bw = std::max(rcm_bw, std::abs(pinv[size_t(path[k])] - pinv[size_t(path[k + 1])]));
    CHECK(rcm_bw == 1, "RCM did not reduce scrambled path bandwidth to 1 (nat=%d rcm=%d)", nat_bw, rcm_bw);
  }
}

static void test_transpose(PortableRng& rng) {
  // Rectangular random CSC: m=37, n=53 with repeated/unsorted triplets -> canonicalized by from_triplets.
  const idx m = 37, n = 53;
  std::vector<Triplet> ts;
  for (int k = 0; k < 240; ++k) ts.push_back({rng.uniform_idx(m), rng.uniform_idx(n), rng.uniform(-2.0, 2.0)});
  const std::vector<Triplet> ts_ref = ts;
  Csc A = from_triplets(m, n, std::move(ts));
  Csc At = transpose(A);
  Csc Att = transpose(At);
  CHECK(At.m == n && At.n == m && At.nnz() == A.nnz(), "transpose shape/nnz mismatch");
  CHECK(Att.m == A.m && Att.n == A.n && Att.p == A.p && Att.i == A.i && Att.x == A.x,
        "transpose(transpose(A)) != A");
  // Verify gaxpy(A^T, y), gatxpy(A, y), and symv_upper(S, x) independently against triplet
  // products starting from NONZERO, NONUNIFORM destinations so accumulation (`+=`) is
  // strictly distinguished from overwrite (`=`).
  std::vector<double> y(static_cast<size_t>(m)), init_n(static_cast<size_t>(n));
  for (double& v : y) v = rng.uniform(-2.0, 2.0);
  for (size_t j = 0; j < size_t(n); ++j) init_n[j] = 3.25 - 0.17 * double(j);
  std::vector<double> ref = init_n, r1 = init_n, r2 = init_n;
  double max_prod = 0.0;
  for (const Triplet& e : ts_ref) ref[static_cast<size_t>(e.c)] += e.v * y[static_cast<size_t>(e.r)];
  for (size_t j = 0; j < size_t(n); ++j) max_prod = std::max(max_prod, std::fabs(ref[j] - init_n[j]));
  REQUIRE(std::isfinite(max_prod) && max_prod > 1e-3, "transpose reference product unexpectedly tiny (%g)", max_prod);
  gaxpy(At, y.data(), r1.data());
  gatxpy(A, y.data(), r2.data());
  for (size_t j = 0; j < size_t(n); ++j) {
    CHECK(std::isfinite(r1[j]) && std::isfinite(r2[j]) &&
          std::fabs(r1[j] - ref[j]) <= 1e-13 * (1.0 + std::fabs(ref[j])) &&
          std::fabs(r2[j] - ref[j]) <= 1e-13 * (1.0 + std::fabs(ref[j])),
          "transpose matvec accumulate mismatch at %zu (r1=%.17g r2=%.17g ref=%.17g init=%.17g)",
          j, r1[j], r2[j], ref[j], init_n[j]);
  }
  // Symmetric upper-triangle matvec accumulation check (`y += S * x` with nonzero initial y).
  {
    const idx k = 29;
    std::vector<Triplet> sts;
    for (int t = 0; t < 110; ++t) {
      idx r = rng.uniform_idx(k), c = rng.uniform_idx(k);
      if (r > c) std::swap(r, c);
      sts.push_back({r, c, rng.uniform(-2.0, 2.0)});
    }
    const auto sts_ref = sts;
    Csc S = from_triplets(k, k, std::move(sts));
    std::vector<double> xs(static_cast<size_t>(k)), init_k(static_cast<size_t>(k));
    for (size_t j = 0; j < size_t(k); ++j) {
      xs[j] = rng.uniform(-2.0, 2.0);
      init_k[j] = -1.75 + 0.23 * double(j);
    }
    std::vector<double> ref_s = init_k, got_s = init_k;
    for (const Triplet& e : sts_ref) {
      ref_s[static_cast<size_t>(e.r)] += e.v * xs[static_cast<size_t>(e.c)];
      if (e.r != e.c) ref_s[static_cast<size_t>(e.c)] += e.v * xs[static_cast<size_t>(e.r)];
    }
    symv_upper(S, xs.data(), got_s.data());
    for (size_t j = 0; j < size_t(k); ++j) {
      CHECK(std::isfinite(got_s[j]) && std::fabs(got_s[j] - ref_s[j]) <= 1e-13 * (1.0 + std::fabs(ref_s[j])),
            "symv_upper accumulate mismatch at %zu (got=%.17g ref=%.17g init=%.17g)",
            j, got_s[j], ref_s[j], init_k[j]);
    }
  }
  // Empty matrix transpose stays valid 0x0.
  Csc empty = from_triplets(0, 0, {});
  Csc et = transpose(empty);
  CHECK(et.m == 0 && et.n == 0 && et.p.size() == 1 && et.p[0] == 0 && et.i.empty() && et.x.empty(),
        "empty transpose failed");
  // Malformed CSC throws std::invalid_argument.
  Csc bad = A;
  bad.p.pop_back();
  bool threw = false;
  try { (void)transpose(bad); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw, "transpose accepted malformed CSC");
}

int main() {
  PortableRng rng(2026);
  test_transpose(rng);
  test_spd(rng);
  test_dense_row();
  test_ordering_properties();
  test_quasidefinite(rng);
  test_regularization();
  test_qp_box(rng);
  test_qp_portfolio(rng);
  if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
  std::printf("core24 sparse: all tests passed\n");
  return 0;
}
