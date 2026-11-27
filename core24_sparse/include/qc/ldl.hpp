// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/ldl.hpp - sparse LDL' factorization for symmetric (quasi-)definite systems.
//
//   P K P' = L D L',  L unit lower triangular (strict part stored by columns).
//
// Pipeline:
//   1. ordering   (qc/ordering.hpp) chooses P to reduce fill.
//   2. symbolic   builds the elimination tree and 64-bit column counts of L
//                 without allocating numeric storage yet.
//   3. numeric    up-looking factorization into local buffers, committed to the
//                 members only on success (strong exception safety in factor()).
//   4. solve      L, D, L' substitutions with residual-monitored iterative refinement
//                 computed directly from the owned permuted matrix C_ = P K P'
//                 (zero dangling pointers to caller matrices).
//
// References: Liu 1990; Davis 2006; Vanderbei 1995; Stellato et al. 2020 (OSQP).
// Independent implementation.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/ldl.hpp requires IEEE-754 NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qc/ordering.hpp"
#include "qc/sparse.hpp"

namespace qc::sp {

enum class Ordering { Natural, Rcm, MinDegree, Amd };

inline void validate_ordering(Ordering o) {
  switch (o) {
    case Ordering::Natural:
    case Ordering::Rcm:
    case Ordering::MinDegree:
    case Ordering::Amd:
      return;
  }
  throw std::invalid_argument("ldl: unrecognized Ordering value");
}

struct LdlOptions {
  Ordering ordering = Ordering::Amd;
  double pivot_eps = 1e-12;   // absolute threshold: signed pivot below this is regularized
  double pivot_delta = 1e-7;  // absolute replacement magnitude (scale-sensitive on tiny matrices; check regularized() == 0)
  int refine_steps = 3;       // max residual-monitored iterative refinement steps in solve()
};

class Ldl {
 public:
  Ldl() = default;
  // Move-only: avoids accidental multi-megabyte factor copies and eliminates partial-copy
  // state corruption on allocation failure during cross-dimension assignment.
  Ldl(const Ldl&) = delete;
  Ldl& operator=(const Ldl&) = delete;
  Ldl(Ldl&& o) noexcept
      : opt_(o.opt_),
        n_(std::exchange(o.n_, 0)),
        perm_(std::move(o.perm_)),
        pinv_(std::move(o.pinv_)),
        parent_(std::move(o.parent_)),
        map_(std::move(o.map_)),
        analyzed_p_(std::move(o.analyzed_p_)),
        analyzed_i_(std::move(o.analyzed_i_)),
        C_(std::move(o.C_)),
        Lp_(std::move(o.Lp_)),
        Li_(std::move(o.Li_)),
        Lx_(std::move(o.Lx_)),
        D_(std::move(o.D_)),
        sign_(std::move(o.sign_)),
        neg_raw_pivots_(std::move(o.neg_raw_pivots_)),
        regularized_(std::exchange(o.regularized_, 0)),
        min_raw_pivot_(std::exchange(o.min_raw_pivot_, std::numeric_limits<double>::infinity())),
        factored_(std::exchange(o.factored_, false)) {
    o.reset_empty();
  }
  Ldl& operator=(Ldl&& o) noexcept {
    if (this == &o) return *this;
    opt_ = o.opt_;
    n_ = std::exchange(o.n_, 0);
    perm_ = std::move(o.perm_);
    pinv_ = std::move(o.pinv_);
    parent_ = std::move(o.parent_);
    map_ = std::move(o.map_);
    analyzed_p_ = std::move(o.analyzed_p_);
    analyzed_i_ = std::move(o.analyzed_i_);
    C_ = std::move(o.C_);
    Lp_ = std::move(o.Lp_);
    Li_ = std::move(o.Li_);
    Lx_ = std::move(o.Lx_);
    D_ = std::move(o.D_);
    sign_ = std::move(o.sign_);
    neg_raw_pivots_ = std::move(o.neg_raw_pivots_);
    regularized_ = std::exchange(o.regularized_, 0);
    min_raw_pivot_ = std::exchange(o.min_raw_pivot_, std::numeric_limits<double>::infinity());
    factored_ = std::exchange(o.factored_, false);
    o.reset_empty();
    return *this;
  }

  // K: symmetric matrix as upper triangle.
  void analyze(const Csc& K, const LdlOptions& opt = {}) {
    validate_csc(K, true);
    if (!(opt.pivot_eps > 0.0) || !std::isfinite(opt.pivot_eps))
      throw std::invalid_argument("ldl: pivot_eps must be finite and positive");
    if (!(opt.pivot_delta > 0.0) || !std::isfinite(opt.pivot_delta))
      throw std::invalid_argument("ldl: pivot_delta must be finite and positive");
    if (opt.refine_steps < 0)
      throw std::invalid_argument("ldl: refine_steps must be non-negative");
    validate_ordering(opt.ordering);
    Ldl next;
    next.opt_ = opt;
    next.n_ = K.n;
    switch (opt.ordering) {
      case Ordering::Natural: next.perm_ = natural_order(K.n); break;
      case Ordering::Rcm: next.perm_ = rcm_order(K); break;
      case Ordering::MinDegree: next.perm_ = min_degree_order(K); break;
      case Ordering::Amd: next.perm_ = amd_order(K); break;
    }
    if (!size_matches_idx(next.perm_.size(), next.n_))
      throw std::runtime_error("ldl: ordering returned wrong permutation size");
    next.pinv_.assign(size_t(next.n_), -1);
    for (idx k = 0; k < next.n_; ++k) {
      const idx v = next.perm_[size_t(k)];
      if (v < 0 || v >= next.n_ || next.pinv_[size_t(v)] != -1)
        throw std::runtime_error("ldl: ordering returned invalid permutation");
      next.pinv_[size_t(v)] = k;
    }
    next.C_ = permute_upper(K, next.perm_);
    next.map_ = next.entry_map(K);
    next.analyzed_p_ = K.p;
    next.analyzed_i_ = K.i;
    next.symbolic();
    // Strong exception safety: commit only after all allocations and symbolic analysis succeed.
    *this = std::move(next);
  }

  // Shared size_t -> idx boundary validators used by factor() and solve() (callable directly
  // by wrap-boundary controls with 64-bit size_t lengths such as n + 2^32).
  static void validate_signs_size(size_t signs_len, idx n) {
    if (signs_len != 0 && !size_matches_idx(signs_len, n))
      throw std::invalid_argument("ldl: signs vector size mismatch");
  }
  static void validate_rhs_size(size_t rhs_len, idx n) {
    if (!size_matches_idx(rhs_len, n))
      throw std::invalid_argument("ldl: rhs vector size mismatch");
  }

  // Numeric factorization. K must have the exact same CSC sparsity pattern as in analyze().
  // Non-finite matrix values (and NaN signs) are rejected with std::invalid_argument before
  // any state is touched. Numeric breakdown on FINITE input (an intermediate update, an L
  // entry, or a raw pivot that overflows to inf/NaN) is reported as a distinct
  // std::overflow_error: a non-finite coefficient is never stored, never "regularized" into a
  // usable-looking factor, and never committed. Strong exception safety: the new factor is
  // computed entirely into local buffers and committed with non-throwing swaps only after
  // numeric() succeeds, so any throw (validation, numeric breakdown, or allocation failure)
  // leaves the previous factorization intact (at the cost of transiently holding two copies
  // of the factor during a refactor).
  void factor(const Csc& K, const std::vector<double>& signs = {}) {
    validate_csc(K, true);
    if (K.m != n_ || K.n != n_ || K.p != analyzed_p_ || K.i != analyzed_i_)
      throw std::runtime_error("ldl: matrix dimensions or sparsity pattern changed");
    validate_signs_size(signs.size(), n_);
    for (double v : K.x)
      if (!std::isfinite(v)) throw std::invalid_argument("ldl: matrix contains non-finite values");
    for (double v : signs)
      if (std::isnan(v)) throw std::invalid_argument("ldl: signs vector contains NaN");

    std::vector<double> Cx(C_.x.size(), 0.0);
    for (idx k = 0; k < K.nnz(); ++k) Cx[size_t(map_[size_t(k)])] = K.x[size_t(k)];
    std::vector<double> sign(size_t(n_), 1.0);
    if (!signs.empty())
      for (idx k = 0; k < n_; ++k) sign[size_t(k)] = signs[size_t(perm_[size_t(k)])] < 0 ? -1.0 : 1.0;
    const size_t nnz_l = nnz_L();
    std::vector<idx> Li(nnz_l, 0);
    std::vector<double> Lx(nnz_l, 0.0), D(size_t(n_), 0.0);
    std::vector<idx> neg_raw_pivots;
    int regularized = 0;
    double min_raw_pivot = std::numeric_limits<double>::infinity();
    numeric(Cx, sign, Li, Lx, D, neg_raw_pivots, regularized, min_raw_pivot);

    // Commit: nothing below can throw.
    C_.x.swap(Cx);
    sign_.swap(sign);
    Li_.swap(Li);
    Lx_.swap(Lx);
    D_.swap(D);
    neg_raw_pivots_.swap(neg_raw_pivots);
    regularized_ = regularized;
    min_raw_pivot_ = min_raw_pivot;
    factored_ = true;
  }

  // Solve K x = b in place (x holds b on entry).
  // Uses owned permuted matrix C_ = P K P' for residual-monitored refinement.
  // Returns the final ABSOLUTE infinity-norm residual ||K x - b||_inf (or NaN if non-finite).
  // Callers solving unscaled/small-magnitude systems should gate on regularized() == 0 (or scale
  // pivot_eps/pivot_delta to max|K_ij|) and normalize the returned residual by ||b||_inf + ||K||*||x||.
  double solve(std::vector<double>& x) const {
    if (!factored_) throw std::runtime_error("ldl: solve() called before factor()");
    validate_rhs_size(x.size(), n_);
    std::vector<double> wb(n_);
    for (idx k = 0; k < n_; ++k) wb[k] = x[perm_[k]];
    std::vector<double> wx = wb;
    solve_permuted(wx);

    auto calc_res = [&](const std::vector<double>& cand, std::vector<double>& r_out) -> double {
      std::vector<double> cw(n_, 0.0);
      symv_upper(C_, cand.data(), cw.data());
      double max_r = 0.0;
      for (idx k = 0; k < n_; ++k) {
        if (!std::isfinite(cand[k]) || !std::isfinite(cw[k])) return std::numeric_limits<double>::quiet_NaN();
        r_out[k] = wb[k] - cw[k];
        if (!std::isfinite(r_out[k])) return std::numeric_limits<double>::quiet_NaN();
        const double ar = std::fabs(r_out[k]);
        if (ar > max_r) max_r = ar;
      }
      return max_r;
    };

    std::vector<double> r(n_);
    double cur_res = calc_res(wx, r);
    if (opt_.refine_steps > 0 && regularized_ > 0 && std::isfinite(cur_res) && cur_res > 0.0) {
      std::vector<double> trial(n_), next_r(n_);
      for (int it = 0; it < opt_.refine_steps; ++it) {
        std::vector<double> dx = r;
        solve_permuted(dx);
        bool finite_ok = true;
        for (idx k = 0; k < n_; ++k) {
          trial[k] = wx[k] + dx[k];
          if (!std::isfinite(trial[k])) { finite_ok = false; break; }
        }
        if (!finite_ok) break;
        const double next_res = calc_res(trial, next_r);
        if (!std::isfinite(next_res) || next_res >= cur_res) break;
        wx.swap(trial);
        r.swap(next_r);
        cur_res = next_res;
        if (cur_res == 0.0) break;
      }
    }
    for (idx k = 0; k < n_; ++k) x[perm_[k]] = wx[k];
    return cur_res;
  }

  idx n() const { return n_; }
  bool factored() const { return factored_; }
  size_t nnz_L() const { return Lp_.empty() ? 0 : Lp_[size_t(n_)]; }
  int regularized() const { return regularized_; }
  int positive_pivots() const { int c = 0; for (double d : D_) c += d > 0; return c; }
  int negative_pivots() const { int c = 0; for (double d : D_) c += d < 0; return c; }
  double min_raw_pivot() const { return min_raw_pivot_; }
  const std::vector<idx>& negative_raw_pivots() const { return neg_raw_pivots_; }
  // Solve L_{0..k, 0..k}^T w = e_k in the permuted basis and return unpermuted x_out.
  bool solve_unit_upper_transpose_prefix(idx k, std::vector<double>& x_out) const {
    if (!factored_ || k < 0 || k >= n_) return false;
    std::vector<double> w(size_t(n_), 0.0);
    w[size_t(k)] = 1.0;
    for (idx j = k - 1; j >= 0; --j) {
      double s = 0.0;
      for (size_t p = Lp_[size_t(j)]; p < Lp_[size_t(j) + 1]; ++p) {
        const idx row = Li_[p];
        if (row <= k) s += Lx_[p] * w[size_t(row)];
      }
      w[size_t(j)] = -s;
      if (!std::isfinite(w[size_t(j)])) return false;
    }
    x_out.assign(size_t(n_), 0.0);
    for (idx j = 0; j < n_; ++j) x_out[size_t(perm_[size_t(j)])] = w[size_t(j)];
    return true;
  }
  const std::vector<idx>& perm() const { return perm_; }
  const std::vector<idx>& etree() const { return parent_; }

 private:
  std::vector<idx> entry_map(const Csc& K) const {
    std::vector<idx> m(K.nnz());
    for (idx j = 0; j < K.n; ++j)
      for (idx k = K.p[j]; k < K.p[j + 1]; ++k) {
        idx a = pinv_[K.i[k]], b = pinv_[j];
        if (a > b) std::swap(a, b);
        const auto* beg = C_.i.data() + C_.p[b];
        const auto* end = C_.i.data() + C_.p[b + 1];
        m[k] = idx(std::lower_bound(beg, end, a) - C_.i.data());
      }
    return m;
  }

  // Two-phase symbolic analysis:
  //   1. Path-compressed elimination tree construction (Liu 1990).
  //   2. Row-subtree traversal with per-row visit stamps to tally exact column counts of L
  //      and assemble 64-bit column offsets Lp_ with overflow checking.
  void symbolic() {
    const size_t nu = size_t(n_);
    parent_.assign(nu, -1);
    std::vector<idx> ancestor(nu, -1);
    for (idx k = 0; k < n_; ++k) {
      for (idx p = C_.p[size_t(k)]; p < C_.p[size_t(k) + 1]; ++p) {
        idx node = C_.i[size_t(p)];
        while (node != -1 && node < k) {
          const idx next = ancestor[size_t(node)];
          ancestor[size_t(node)] = k;
          if (next == -1) parent_[size_t(node)] = k;
          node = next;
        }
      }
    }

    std::vector<idx> visited(nu, -1);
    std::vector<size_t> col_counts(nu, 0);
    for (idx row = 0; row < n_; ++row) {
      visited[size_t(row)] = row;
      for (idx p = C_.p[size_t(row)]; p < C_.p[size_t(row) + 1]; ++p) {
        for (idx col = C_.i[size_t(p)]; col < row && visited[size_t(col)] != row; col = parent_[size_t(col)]) {
          visited[size_t(col)] = row;
          ++col_counts[size_t(col)];
        }
      }
    }

    Lp_.assign(nu + 1, 0);
    for (size_t col = 0; col < nu; ++col) {
      if (col_counts[col] > std::numeric_limits<size_t>::max() - Lp_[col])
        throw std::overflow_error("ldl: symbolic fill count overflow");
      Lp_[col + 1] = Lp_[col] + col_counts[col];
    }
  }

  // Row-by-row sparse LDL' numeric factorization into caller-provided buffers.
  // For each row k, collects the row-subtree nonzero indices via parent_ walks, orders them
  // ascending (guaranteed topological order because parent_[c] > c), solves the sparse
  // lower-triangular row system against previously finalized columns, and updates the pivot.
  // Reads only symbolic state and options; throws std::overflow_error immediately on any
  // non-finite intermediate value, L entry, or pivot without committing partial state.
  void numeric(const std::vector<double>& Cx, const std::vector<double>& sign,
               std::vector<idx>& Li, std::vector<double>& Lx, std::vector<double>& D,
               std::vector<idx>& neg_raw_pivots, int& regularized, double& min_raw_pivot) const {
    const size_t nu = size_t(n_);
    std::vector<double> acc(nu, 0.0);
    std::vector<idx> visited(nu, -1);
    std::vector<size_t> write_pos = Lp_;
    std::vector<idx> row_pattern;
    row_pattern.reserve(64);
    regularized = 0;
    min_raw_pivot = std::numeric_limits<double>::infinity();
    neg_raw_pivots.clear();

    for (idx row = 0; row < n_; ++row) {
      row_pattern.clear();
      visited[size_t(row)] = row;
      double diag = 0.0;
      for (idx p = C_.p[size_t(row)]; p < C_.p[size_t(row) + 1]; ++p) {
        const idx r = C_.i[size_t(p)];
        if (r == row) {
          diag += Cx[size_t(p)];
          continue;
        }
        acc[size_t(r)] += Cx[size_t(p)];
        for (idx col = r; col < row && visited[size_t(col)] != row; col = parent_[size_t(col)]) {
          visited[size_t(col)] = row;
          row_pattern.push_back(col);
        }
      }
      // Every etree edge satisfies col < parent_[col], so ascending order is topological order.
      std::sort(row_pattern.begin(), row_pattern.end());

      for (const idx col : row_pattern) {
        const double rhs = acc[size_t(col)];
        acc[size_t(col)] = 0.0;
        if (!std::isfinite(rhs))
          throw std::overflow_error("ldl: non-finite intermediate value in numeric factorization");
        const size_t beg = Lp_[size_t(col)];
        const size_t end = write_pos[size_t(col)];
        for (size_t pos = beg; pos < end; ++pos) acc[size_t(Li[pos])] -= Lx[pos] * rhs;
        const double factor_val = rhs / D[size_t(col)];
        if (!std::isfinite(factor_val))
          throw std::overflow_error("ldl: non-finite L entry in numeric factorization");
        diag -= factor_val * rhs;
        Li[end] = row;
        Lx[end] = factor_val;
        write_pos[size_t(col)] = end + 1;
      }

      if (!std::isfinite(diag))
        throw std::overflow_error("ldl: non-finite pivot in numeric factorization");
      const double signed_diag = sign[size_t(row)] * diag;
      if (signed_diag < min_raw_pivot) min_raw_pivot = signed_diag;
      if (signed_diag < 0.0) neg_raw_pivots.push_back(row);
      if (signed_diag < opt_.pivot_eps) {
        diag = sign[size_t(row)] * opt_.pivot_delta;
        ++regularized;
      }
      D[size_t(row)] = diag;
    }
  }

  void solve_permuted(std::vector<double>& w) const {
    for (idx j = 0; j < n_; ++j)
      for (size_t p = Lp_[size_t(j)]; p < Lp_[size_t(j) + 1]; ++p) w[Li_[p]] -= Lx_[p] * w[j];
    for (idx j = 0; j < n_; ++j) w[j] /= D_[j];
    for (idx j = n_ - 1; j >= 0; --j) {
      double s = w[j];
      for (size_t p = Lp_[size_t(j)]; p < Lp_[size_t(j) + 1]; ++p) s -= Lx_[p] * w[Li_[p]];
      w[j] = s;
    }
  }

  void reset_empty() noexcept {
    n_ = 0;
    perm_.clear();
    pinv_.clear();
    parent_.clear();
    map_.clear();
    analyzed_p_.clear();
    analyzed_i_.clear();
    C_ = Csc{};
    Lp_.clear();
    Li_.clear();
    Lx_.clear();
    D_.clear();
    sign_.clear();
    neg_raw_pivots_.clear();
    regularized_ = 0;
    min_raw_pivot_ = std::numeric_limits<double>::infinity();
    factored_ = false;
  }

  LdlOptions opt_;
  idx n_ = 0;
  std::vector<idx> perm_, pinv_, parent_, map_, analyzed_p_, analyzed_i_;
  Csc C_;
  std::vector<size_t> Lp_;
  std::vector<idx> Li_;
  std::vector<double> Lx_, D_, sign_;
  std::vector<idx> neg_raw_pivots_;
  int regularized_ = 0;
  double min_raw_pivot_ = std::numeric_limits<double>::infinity();
  bool factored_ = false;
};

}  // namespace qc::sp
