// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/mc_asian.hpp - Monte Carlo pricing of an arithmetic-average Asian call
// under Black-Scholes with a piecewise-constant vol and rate per time step.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/mc_asian.hpp requires IEEE-754 exact-rounding and NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "qc/aad.hpp"

namespace qc::mc {

static_assert(FLT_EVAL_METHOD == 0 || FLT_EVAL_METHOD == 16,
              "qc/mc_asian.hpp requires binary64 double evaluation (FLT_EVAL_METHOD == 0 or 16, no x87 extended precision)");

using std::int32_t;
using std::int64_t;
using std::int8_t;
using std::size_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

struct AsianMarket {
  double spot = 100, strike = 100, maturity = 1.0;
  std::vector<double> vol, rate;  // one per step
  size_t steps() const { return vol.size(); }
};

struct Greeks {
  double price = 0, dspot = 0;
  std::vector<double> dvol, drate;
};

// Overflow-free half-open partition [p0, p1) of [0, paths) across `workers` threads.
inline std::pair<uint64_t, uint64_t> path_partition(uint64_t paths, unsigned workers, unsigned t) {
  if (workers == 0) throw std::invalid_argument("mc_asian: workers must be positive");
  if (t >= workers) throw std::out_of_range("mc_asian: worker index t >= workers");
  const uint64_t w = uint64_t(workers);
  const uint64_t q = paths / w;
  const uint64_t rem = paths % w;
  const uint64_t tu = uint64_t(t);
  const uint64_t p0 = tu * q + (tu < rem ? tu : rem);
  const uint64_t p1 = p0 + q + (tu < rem ? 1ull : 0ull);
  return {p0, p1};
}

namespace detail {

struct ThreadJoinGuard {
  std::vector<std::thread>& threads;
  ~ThreadJoinGuard() {
    for (auto& x : threads)
      if (x.joinable()) x.join();
  }
};

inline uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

}  // namespace detail

inline void validate_workload(const AsianMarket& mk, uint64_t paths, unsigned threads) {
  if (mk.vol.empty() || mk.vol.size() != mk.rate.size())
    throw std::invalid_argument("mc_asian: vol and rate curves must be non-empty and equal length");
  if (paths == 0) throw std::invalid_argument("mc_asian: paths must be positive");
  if (threads == 0) throw std::invalid_argument("mc_asian: threads must be positive");
  if (!(mk.spot > 0.0) || !std::isfinite(mk.spot))
    throw std::invalid_argument("mc_asian: spot must be finite and positive");
  if (!(mk.maturity > 0.0) || !std::isfinite(mk.maturity))
    throw std::invalid_argument("mc_asian: maturity must be finite and positive");
  if (!std::isfinite(mk.strike) || mk.strike < 0.0)
    throw std::invalid_argument("mc_asian: strike must be finite and non-negative");
  for (double v : mk.vol)
    if (!std::isfinite(v) || v < 0.0) throw std::invalid_argument("mc_asian: vol must be finite and non-negative");
  for (double r : mk.rate)
    if (!std::isfinite(r)) throw std::invalid_argument("mc_asian: rate must be finite");
}

// Overflow-safe Box-Muller normal pair generation for arbitrary size_t m.
inline void normals(uint64_t path, size_t m, double* z) {
  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  const size_t pairs = m / 2;
  for (size_t pair = 0; pair < pairs; ++pair) {
    const size_t i = pair * 2;
    const uint64_t a = detail::splitmix(path * 0x100000001B3ull + uint64_t(i));
    const uint64_t b = detail::splitmix(a);
    const double u1 = (double(a >> 11) + 0.5) * 0x1.0p-53, u2 = double(b >> 11) * 0x1.0p-53;
    const double r = std::sqrt(-2.0 * std::log(u1)), th = kTwoPi * u2;
    z[i] = r * std::cos(th);
    z[i + 1] = r * std::sin(th);
  }
  if (m & 1u) {
    const size_t i = m - 1;
    const uint64_t a = detail::splitmix(path * 0x100000001B3ull + uint64_t(i));
    const uint64_t b = detail::splitmix(a);
    const double u1 = (double(a >> 11) + 0.5) * 0x1.0p-53, u2 = double(b >> 11) * 0x1.0p-53;
    const double r = std::sqrt(-2.0 * std::log(u1)), th = kTwoPi * u2;
    z[i] = r * std::cos(th);
  }
}

template <class T>
struct Setup;

template <class T>
Setup<T> make_setup(const T& spot, const std::vector<T>& vol, const std::vector<T>& rate, double maturity);

namespace detail {
struct SetupProvAccess;
}

template <class T>
struct Setup {
  T spot = 0.0;
  std::vector<T> vol;       // input volatility handles (zero extra tape nodes; enables scaled underflow vega bridge)
  std::vector<T> rate;      // input rate handles (zero extra tape nodes; enables prefix-summed underflow rho bridge)
  std::vector<T> vdrift;    // -0.5 * diff[i]^2 = -0.5 * vol[i]^2 * dt  (rate-free part of the log drift)
  std::vector<T> diff;      // vol[i] * sqrt(dt)
  std::vector<T> rem_rate;  // sum_{k=i+1..m-1} rate[k] * dt; exactly empty (passive 0.0) at i = m-1
  T total_rate = 0.0;       // sum_{k=0..m-1} rate[k] * dt (discounts the strike)
  int e_dt = 0;             // binary exponent of dt = q_dt * 2^e_dt
  double q_dt = 0.0;        // significand ratio in (0.5, 2.0)
  double sdt_man = 0.0;     // significand of sqrt(dt) = sdt_man * 2^sdt_exp
  int sdt_exp = 0;
  int rate_shift = 0;       // when < 0, rem_rate_scaled / total_rate_scaled hold sums * 2^-rate_shift
  std::vector<T> rem_rate_scaled;
  T total_rate_scaled = 0.0;
  bool has_rate_centered = false;
  std::vector<T> rem_rate_centered;  // zero-primal suffix sums of (rate[k] - value(rate[k])) * q_dt (e_dt >= 0)
  T total_rate_centered = 0.0;       // zero-primal total sum of (rate[k] - value(rate[k])) * q_dt

 private:
  // Private construction-proven provenance writable ONLY by make_setup; binds every retained
  // vol/rate handle and derived curve to its construction node ID and primal value so clearing
  // public Setup::vol or Setup::rate preserves exact primal classification and exponent-carry
  // bridges without allowing callers to forge provenance or guess tape dependencies.
  struct Prov {
    bool constructed = false;
    std::vector<T> vol;
    std::vector<uint64_t> vol_id;
    std::vector<double> vol_val;
    std::vector<uint64_t> diff_id;
    std::vector<uint64_t> vdrift_id;
    std::vector<double> diff_val;
    std::vector<double> vdrift_val;
    double sdt_man = 0.0;
    int sdt_exp = 0;
    std::vector<T> rate;
    std::vector<uint64_t> rate_id;
    std::vector<double> rate_val;
    std::vector<uint64_t> rem_rate_id;
    std::vector<double> rem_rate_val;
    uint64_t total_rate_id = 0;
    double total_rate_val = 0.0;
    std::vector<uint64_t> rem_rate_centered_id;
    uint64_t total_rate_centered_id = 0;
    std::vector<uint64_t> rem_rate_scaled_id;
    std::vector<double> rem_rate_scaled_val;
    uint64_t total_rate_scaled_id = 0;
    double total_rate_scaled_val = 0.0;
    int rate_shift = 0;
    bool has_rate_centered = false;
    double q_dt = 0.0;
    int e_dt = 0;
  } prov_;

  friend struct detail::SetupProvAccess;
  template <class U>
  friend Setup<U> make_setup(const U& spot, const std::vector<U>& vol, const std::vector<U>& rate, double maturity);
};

namespace detail {

// Single Shewchuk non-overlapping exact floating-point expansion used by ExactSum buckets.
struct ShewchukExp {
  std::vector<double> e;

  void add(double b) {
    if (b == 0.0) return;
    double q = b;
    std::vector<double> out;
    out.reserve(e.size() + 1);
    for (double a : e) {
      const double s = q + a;
      const double bv = s - q;
      const double err = (q - (s - bv)) + (a - bv);
      if (err != 0.0) out.push_back(err);
      q = s;
    }
    if (q != 0.0) out.push_back(q);
    e.swap(out);
  }

  std::vector<double> compress() const {
    const size_t n = e.size();
    if (n == 0) return {};
    std::vector<double> h(e);
    if (h.size() != n) return {};
    double q = h[n - 1];
    size_t bottom = n - 1;
    for (size_t i = n - 1; i > 0; --i) {
      const double a = h[i - 1];
      const double s = q + a;
      const double bv = s - q;
      const double err = (q - (s - bv)) + (a - bv);
      if (err != 0.0) {
        h[bottom--] = s;
        q = err;
      } else {
        q = s;
      }
    }
    h[bottom] = q;
    size_t top = 0;
    for (size_t i = bottom + 1; i < n; ++i) {
      const double a = h[i];
      const double s = a + q;
      const double bv = s - a;
      const double err = (a - (s - bv)) + (q - bv);
      if (err != 0.0) h[top++] = err;
      q = s;
    }
    h[top++] = q;
    h.resize(top);
    return h;
  }

  double compress_value() const {
    const auto h = compress();
    const size_t m = h.size();
    return m == 0 ? 0.0 : h[m - 1];
  }
};

// 12-bucket Shewchuk exact non-overlapping floating-point expansion spanning the full
// binary64 diffusion-square and product exponent range [-4000, +3500] (from below denorm_min()^3
// up through DBL_MAX^2 * DBL_MAX). Finite signed products never prematurely underflow to 0 or
// turn into infinities before cancellation; overflow (+/-inf) and exact IEEE-754
// round-to-nearest-even rounding are applied once when extracting an observation or suffix.
struct ExactSum {
  static constexpr size_t kNumBuckets = 12;
  // Bucket b stores values scaled by 2^(-kShifts[b]), so magnitudes near 2^kShifts[b] sit at O(1).
  static constexpr std::array<int, kNumBuckets> kShifts = {
      -3072, -2560, -2048, -1536, -1024, -512, 0, 512, 1024, 1536, 2048, 2560};
  std::array<ShewchukExp, kNumBuckets> buckets;
  bool has_pos_inf = false;
  bool has_neg_inf = false;
  bool indeterminate = false;

  struct ExactExpansion {
    std::vector<double> comp;
    int shift = 0;
    int lower_sign = 0;     // exact sign (-1, 0, +1) of comp[0..ccn-3] + remaining lower buckets
    int below_hi_sign = 0;  // exact sign (-1, 0, +1) of EVERYTHING strictly below hi (lo + tail + lower buckets)
    double special = 0.0;
    bool is_special = false;
  };

  static size_t bucket_for_exp(int exp_tot) {
    if (exp_tot <= -3072) return 0;
    if (exp_tot >= 2560) return kNumBuckets - 1;
    return static_cast<size_t>((exp_tot + 3072) / 512);
  }

  void add(double b) {
    if (indeterminate || std::isnan(b)) { indeterminate = true; return; }
    if (std::isinf(b)) {
      if (b > 0.0) has_pos_inf = true;
      else has_neg_inf = true;
      return;
    }
    if (b == 0.0) return;
    int e_b = 0;
    (void)std::frexp(b, &e_b);
    const size_t idx = bucket_for_exp(e_b);
    buckets[idx].add(std::ldexp(b, -kShifts[idx]));
  }

  void merge_from(const ExactSum& o) {
    if (indeterminate || o.indeterminate) { indeterminate = true; return; }
    has_pos_inf = has_pos_inf || o.has_pos_inf;
    has_neg_inf = has_neg_inf || o.has_neg_inf;
    if (this == &o) {
      for (size_t b = 0; b < kNumBuckets; ++b) {
        const std::vector<double> snap = buckets[b].e;
        for (double v : snap) {
          if (v != 0.0) buckets[b].add(v);
        }
      }
      return;
    }
    for (size_t b = 0; b < kNumBuckets; ++b) {
      for (double v : o.buckets[b].e) {
        if (v != 0.0) buckets[b].add(v);
      }
    }
  }

  // Exact 64-bit integer weighted addition `m * c` using 32-bit high/low split so all 64 count
  // bits are retained without rounding `c` to binary64.
  void add_weighted_u64(double m, uint64_t c) {
    if (m == 0.0 || c == 0) return;
    const uint64_t hi = c >> 32;
    const uint64_t lo = c & 0xffffffffull;
    if (hi != 0) add_scaled_product(m, double(hi), 32);
    if (lo != 0) add_scaled_product(m, double(lo), 0);
  }

  // Feed r * (q_dt * 2^e_dt) directly into the exponent bin covering e_r + e_q + e_dt with full
  // 106-bit TwoProd precision on normalized mantissas, avoiding both subnormal rounding loss and
  // premature overflow regardless of the individual scales of `r` and `q_dt`.
  void add_scaled_product(double r, double q_dt, int e_dt) {
    if (indeterminate || std::isnan(r) || std::isnan(q_dt)) { indeterminate = true; return; }
    if (!std::isfinite(r) || !std::isfinite(q_dt)) { add(r * q_dt); return; }
    if (r == 0.0 || q_dt == 0.0) return;
    int e_r = 0, e_q = 0;
    const double m_r = std::frexp(r, &e_r);
    const double m_q = std::frexp(q_dt, &e_q);
    double p_hi = m_r * m_q;
    double p_lo = std::fma(m_r, m_q, -p_hi);
    int64_t exp_tot64 = int64_t(e_r) + int64_t(e_q) + int64_t(e_dt);
    if (std::fabs(p_hi) < 0.5) {
      p_hi *= 2.0;
      p_lo *= 2.0;
      --exp_tot64;
    }
    if (exp_tot64 > 3560) {
      add(std::copysign(std::numeric_limits<double>::infinity(), p_hi));
      return;
    }
    if (exp_tot64 < -4146) return;
    const size_t idx = bucket_for_exp(static_cast<int>(exp_tot64));
    const int rel_exp = static_cast<int>(exp_tot64 - int64_t(kShifts[idx]));
    const double s_hi = std::ldexp(p_hi, rel_exp);
    if (!std::isfinite(s_hi)) {
      add(s_hi);
      return;
    }
    if (s_hi != 0.0) buckets[idx].add(s_hi);
    if (p_lo != 0.0) {
      const double s_lo = std::ldexp(p_lo, rel_exp);
      if (s_lo != 0.0) {
        if (!std::isfinite(s_lo)) { add(s_lo); return; }
        buckets[idx].add(s_lo);
      }
    }
  }

  static void canonicalize_comp(std::vector<double>& comp) {
    for (size_t pass = 0; pass < 4 && comp.size() >= 2; ++pass) {
      const size_t cn = comp.size();
      if (comp[cn - 1] + comp[cn - 2] == comp[cn - 1]) break;
      ShewchukExp tmp;
      tmp.e = std::move(comp);
      comp = tmp.compress();
    }
  }

  // Exact sign (-1, 0, +1) of (init_comp at init_shift) + buckets[0..top_b], preserving
  // arbitrary cancellations between retained tail components and lower buckets when
  // exact_expansion() stops early on a large exponent gap.
  int exact_sign_from(size_t top_b, const double* init_comp, size_t init_n, int init_shift) const {
    ShewchukExp cur;
    int cur_shift = init_shift;
    for (size_t i = 0; i < init_n; ++i) cur.add(init_comp[i]);
    for (size_t step = 0; step <= top_b; ++step) {
      const size_t b = top_b - step;
      if (!cur.e.empty()) {
        const auto comp = cur.compress();
        const size_t cn = comp.size();
        const int delta = cur_shift - kShifts[b];
        if (cn > 0) {
          int et = 0;
          (void)std::frexp(comp[cn - 1], &et);
          if (et + delta > 900) return comp[cn - 1] > 0.0 ? 1 : -1;
          cur.e.clear();
          for (size_t i = 0; i < cn; ++i) cur.add(std::ldexp(comp[i], delta));
        }
      }
      cur_shift = kShifts[b];
      const auto bc = buckets[b].compress();
      for (double c : bc) cur.add(c);
    }
    const auto comp = cur.compress();
    if (comp.empty() || comp.back() == 0.0) return 0;
    return comp.back() > 0.0 ? 1 : -1;
  }

  // Merge buckets from highest to lowest without premature inter-bucket rounding, stopping early
  // only when the surviving high magnitude exceeds every lower bucket by > 2^380 while still
  // computing the exact sign of both the retained tail (comp[0..ccn-3]) + lower buckets and
  // the full remainder below hi (comp[0..ccn-2] + lower buckets, for subnormal midpoints).
  ExactExpansion exact_expansion() const {
    if (indeterminate || (has_pos_inf && has_neg_inf))
      return {{}, 0, 0, 0, std::numeric_limits<double>::quiet_NaN(), true};
    if (has_pos_inf) return {{}, 0, 0, 0, std::numeric_limits<double>::infinity(), true};
    if (has_neg_inf) return {{}, 0, 0, 0, -std::numeric_limits<double>::infinity(), true};
    ShewchukExp cur;
    int cur_shift = kShifts[kNumBuckets - 1];
    for (size_t step = 0; step < kNumBuckets; ++step) {
      const size_t b = (kNumBuckets - 1) - step;
      if (step > 0) {
        auto comp = cur.compress();
        const size_t cn = comp.size();
        const int delta = cur_shift - kShifts[b];
        if (cn > 0) {
          int et = 0;
          (void)std::frexp(comp[cn - 1], &et);
          if (et + delta > 900) {
            canonicalize_comp(comp);
            const size_t ccn = comp.size();
            const size_t tail_n = (ccn >= 2) ? (ccn - 2) : 0;
            const size_t below_n = (ccn >= 1) ? (ccn - 1) : 0;
            const int rem_sign = exact_sign_from(b, comp.data(), tail_n, cur_shift);
            const int below_hi = exact_sign_from(b, comp.data(), below_n, cur_shift);
            std::vector<double> top;
            if (ccn >= 2) {
              top.push_back(comp[ccn - 2]);
              top.push_back(comp[ccn - 1]);
            } else if (ccn == 1) {
              top.push_back(comp[0]);
            }
            return {std::move(top), cur_shift, rem_sign, below_hi, 0.0, false};
          }
          cur.e.clear();
          for (size_t i = 0; i < cn; ++i) cur.add(std::ldexp(comp[i], delta));
        }
        cur_shift = kShifts[b];
      }
      const auto bc = buckets[b].compress();
      for (double c : bc) cur.add(c);
    }
    auto comp = cur.compress();
    canonicalize_comp(comp);
    const size_t ccn = comp.size();
    const int below_hi = (ccn >= 2 && comp[ccn - 2] != 0.0) ? (comp[ccn - 2] > 0.0 ? 1 : -1) : 0;
    return {std::move(comp), cur_shift, 0, below_hi, 0.0, false};
  }

  // Round the complete exact expansion once to IEEE-754 binary64 (round-to-nearest-even) at
  // `target_shift`, handling normal, subnormal, DBL_MIN, signed-zero underflow, and overflow.
  // Optional `extra_tail_sign` (-1, 0, +1) represents an infinitesimal omitted tail strictly
  // smaller than every retained bucket bit, breaking exact midpoints without perturbing any
  // non-zero lower residual.
  double value_at_shift(int64_t target_shift, int extra_tail_sign = 0) const {
    const ExactExpansion ex = exact_expansion();
    if (ex.is_special) return ex.special;
    const size_t cn = ex.comp.size();
    if (cn == 0 || ex.comp[cn - 1] == 0.0) return 0.0;
    const double hi = ex.comp[cn - 1];
    const double lo = (cn >= 2) ? ex.comp[cn - 2] : 0.0;
    const int base_tail_sign = (cn >= 3 && ex.comp[cn - 3] != 0.0)
                                   ? (ex.comp[cn - 3] > 0.0 ? 1 : -1)
                                   : ex.lower_sign;
    const int tail_sign = (base_tail_sign != 0) ? base_tail_sign : extra_tail_sign;
    const int below_hi_sign = (ex.below_hi_sign != 0) ? ex.below_hi_sign : extra_tail_sign;
    int e_hi = 0;
    (void)std::frexp(hi, &e_hi);
    const int64_t lead_exp = int64_t(ex.shift) + int64_t(e_hi);
    if (target_shift < lead_exp - 1025) return std::copysign(std::numeric_limits<double>::infinity(), hi);
    if (target_shift > lead_exp + 1074) return std::copysign(0.0, hi);
    const int64_t shift_diff64 = int64_t(ex.shift) - target_shift;
    const int64_t out_exp64 = lead_exp - target_shift;
    const int shift_diff = static_cast<int>(shift_diff64);
    const int out_exp = static_cast<int>(out_exp64);
    if (out_exp <= -1021) {
      // Every binary64 value with |x| < 2^-1021 is an exact integer multiple of denorm_min() = 2^-1074.
      const int s = shift_diff + 1074;
      const double hi_u = std::ldexp(hi, s);
      const double ip = std::trunc(hi_u);
      const double frac = hi_u - ip;
      const double sgn = (hi_u > 0.0) ? 1.0 : -1.0;
      double rounded_int = ip;
      if (std::fabs(hi_u) < 0x1.0p52) {
        const double afrac = std::fabs(frac);
        if (afrac > 0.5) {
          rounded_int = ip + sgn;
        } else if (afrac == 0.5) {
          const int rem_sign = below_hi_sign;
          if (rem_sign != 0) {
            if ((rem_sign > 0) == (hi_u > 0.0)) rounded_int = ip + sgn;
          } else if (std::fmod(std::fabs(ip), 2.0) != 0.0) {
            rounded_int = ip + sgn;
          }
        }
      } else {
        const double lo_u = (cn >= 2) ? std::ldexp(lo, s) : 0.0;
        if (std::fabs(lo_u) == 0.5 && tail_sign != 0 && ((lo_u > 0.0) == (tail_sign > 0))) {
          rounded_int = ip + (lo_u > 0.0 ? 1.0 : -1.0);
        }
      }
      return (rounded_int == 0.0) ? std::copysign(0.0, hi) : std::ldexp(rounded_int, -1074);
    }
    double rounded = hi;
    if (lo != 0.0) {
      const double step_to = std::nextafter(
          hi, lo > 0.0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
      const double half_ulp = 0.5 * (step_to - hi);
      if (lo == half_ulp && tail_sign != 0 && ((lo > 0.0) == (tail_sign > 0))) rounded = step_to;
    }
    return std::ldexp(rounded, shift_diff);
  }

  double value() const { return value_at_shift(0); }

  // Exact sign (-1, 0, +1) of the expansion (returns 0 on zero or NaN/indeterminate; caller checks is_special).
  int exact_sign() const {
    const ExactExpansion ex = exact_expansion();
    if (ex.is_special) {
      if (std::isnan(ex.special)) return 0;
      return ex.special > 0.0 ? 1 : (ex.special < 0.0 ? -1 : 0);
    }
    if (ex.comp.empty() || ex.comp.back() == 0.0) return 0;
    return ex.comp.back() > 0.0 ? 1 : -1;
  }
};

enum class PayoffStatus : uint8_t {
  Ok = 0,
  NonFiniteAvg = 1,
  NonFiniteStrike = 2,
  UncertifiedRounding = 3,
  UncertifiedMoneyness = 4,
  UncertifiedRateGreek = 5,
};

[[noreturn]] inline void throw_payoff_status(PayoffStatus st) {
  if (st == PayoffStatus::NonFiniteAvg)
    throw std::overflow_error("mc_asian: non-finite discounted average");
  if (st == PayoffStatus::UncertifiedRounding)
    throw std::overflow_error("mc_asian: payoff rounding could not be certified at a binary64 midpoint");
  if (st == PayoffStatus::UncertifiedMoneyness)
    throw std::overflow_error("mc_asian: payoff exercise sign could not be certified");
  if (st == PayoffStatus::UncertifiedRateGreek)
    throw std::overflow_error("mc_asian: rate sensitivity could not be certified");
  throw std::overflow_error("mc_asian: non-finite discounted strike");
}

struct SetupProvAccess {
  template <class T>
  static const auto& get(const Setup<T>& s) { return s.prov_; }
};

// True iff step k's vdrift[k] and diff[k] are proven by private make_setup provenance to be
// coupled via vdrift[k] = (-0.5 * diff[k]) * diff[k] with unchanged construction IDs and primals.
template <class T>
inline bool vdrift_diff_coupled(const Setup<T>& s, size_t k) {
  using aad::value;
  const auto& p = SetupProvAccess::get(s);
  if (!p.constructed || k >= s.diff.size() || k >= s.vdrift.size() ||
      k >= p.diff_id.size() || k >= p.vdrift_id.size() ||
      k >= p.diff_val.size() || k >= p.vdrift_val.size())
    return false;
  if (aad::handle_id(s.diff[k]) != p.diff_id[k] || aad::handle_id(s.vdrift[k]) != p.vdrift_id[k])
    return false;
  if (value(s.diff[k]) != p.diff_val[k] || value(s.vdrift[k]) != p.vdrift_val[k]) return false;
  return true;
}

// True iff step k's diff[k] and vdrift[k] are proven by private make_setup provenance (matching
// construction node IDs, primal values, and sdt metadata) to be derived from prov.vol[k].
template <class T>
inline bool orig_vol_coupled(const Setup<T>& s, size_t k) {
  using aad::value;
  const auto& p = SetupProvAccess::get(s);
  if (!vdrift_diff_coupled(s, k) || k >= p.vol.size() || k >= p.vol_id.size() || k >= p.vol_val.size())
    return false;
  if (!(s.sdt_man >= 0.5) || !(s.sdt_man < 1.0) || !std::isfinite(s.sdt_man)) return false;
  if (s.sdt_man != p.sdt_man || s.sdt_exp != p.sdt_exp) return false;
  if (aad::handle_id(p.vol[k]) != p.vol_id[k] || value(p.vol[k]) != p.vol_val[k]) return false;
  return aad::is_live_on_active(p.vol[k]);
}

// Resolve effective volatility handle for step k from public Setup::vol or verified make_setup provenance.
template <class T>
inline const T* effective_vol_ptr(const Setup<T>& s, size_t k) {
  using aad::value;
  if (!(s.sdt_man >= 0.5) || !(s.sdt_man < 1.0) || !std::isfinite(s.sdt_man)) return nullptr;
  if (k < s.vol.size()) {
    if (!vdrift_diff_coupled(s, k)) return nullptr;
    const auto& p = SetupProvAccess::get(s);
    if (k >= p.vol_id.size() || k >= p.vol_val.size() ||
        s.sdt_man != p.sdt_man || s.sdt_exp != p.sdt_exp ||
        aad::handle_id(s.vol[k]) != p.vol_id[k] || value(s.vol[k]) != p.vol_val[k])
      return nullptr;
    return &s.vol[k];
  }
  if (s.vol.empty() && orig_vol_coupled(s, k)) return &SetupProvAccess::get(s).vol[k];
  return nullptr;
}

// True iff s.rem_rate, s.total_rate (and centered/scaled curves when enabled) are proven by private
// make_setup provenance to be derived from prov.rate with unchanged construction IDs, primals, and dt.
template <class T>
inline bool orig_rate_coupled(const Setup<T>& s, size_t m) {
  using aad::value;
  const auto& p = SetupProvAccess::get(s);
  if (!p.constructed || p.rate.size() != m || p.rate_id.size() != m || p.rate_val.size() != m ||
      p.rem_rate_id.size() != m || p.rem_rate_val.size() != m)
    return false;
  if (!(s.q_dt > 0.5) || !(s.q_dt < 2.0) || !std::isfinite(s.q_dt)) return false;
  if (s.q_dt != p.q_dt || s.e_dt != p.e_dt || s.rate_shift != p.rate_shift ||
      s.has_rate_centered != p.has_rate_centered)
    return false;
  if (aad::handle_id(s.total_rate) != p.total_rate_id || value(s.total_rate) != p.total_rate_val)
    return false;
  if (s.has_rate_centered) {
    if (s.rem_rate_centered.size() != m || p.rem_rate_centered_id.size() != m) return false;
    if (aad::handle_id(s.total_rate_centered) != p.total_rate_centered_id) return false;
  }
  if (s.rate_shift < 0) {
    if (s.rem_rate_scaled.size() != m || p.rem_rate_scaled_id.size() != m ||
        p.rem_rate_scaled_val.size() != m)
      return false;
    if (aad::handle_id(s.total_rate_scaled) != p.total_rate_scaled_id ||
        value(s.total_rate_scaled) != p.total_rate_scaled_val)
      return false;
  }
  for (size_t i = 0; i < m; ++i) {
    if (aad::handle_id(s.rem_rate[i]) != p.rem_rate_id[i] || value(s.rem_rate[i]) != p.rem_rate_val[i])
      return false;
    if (s.has_rate_centered && aad::handle_id(s.rem_rate_centered[i]) != p.rem_rate_centered_id[i])
      return false;
    if (s.rate_shift < 0 &&
        (aad::handle_id(s.rem_rate_scaled[i]) != p.rem_rate_scaled_id[i] ||
         value(s.rem_rate_scaled[i]) != p.rem_rate_scaled_val[i]))
      return false;
    if (aad::handle_id(p.rate[i]) != p.rate_id[i] || value(p.rate[i]) != p.rate_val[i])
      return false;
    if (!aad::is_live_on_active(p.rate[i])) return false;
  }
  return true;
}

// Resolve effective rate curve from public Setup::rate or verified make_setup provenance.
template <class T>
inline const std::vector<T>* effective_rate_vec(const Setup<T>& s, size_t m) {
  using aad::value;
  if (s.rate.size() == m && s.q_dt > 0.0) {
    if (!orig_rate_coupled(s, m)) return nullptr;
    const auto& p = SetupProvAccess::get(s);
    for (size_t i = 0; i < m; ++i) {
      if (aad::handle_id(s.rate[i]) != p.rate_id[i] || value(s.rate[i]) != p.rate_val[i])
        return nullptr;
    }
    return &s.rate;
  }
  if (s.rate.empty() && orig_rate_coupled(s, m)) return &SetupProvAccess::get(s).rate;
  return nullptr;
}

// Classify an overflowing diffusion step (`diff = vol * sqrt(dt)` overflows to +inf) by
// comparing `zi` against the UNROUNDED exact TwoProd `0.5 * (mv * s.sdt_man) * 2^(ev + sdt_exp)`
// using `std::fma` for the residual (`p_lo = fma(mv, s.sdt_man, -p_hi)`), shared between BOTH
// the prepass and evaluation branches so rounding of `mv * s.sdt_man` can NEVER misclassify a
// rounded-up or rounded-down product as exact cancellation:
//   - sign == -1: `z < 0.5 * diff` -> exact increment is `-inf` (zero payoff & zero derivative),
//   - sign == +1: `z > 0.5 * diff` -> exact increment is `+inf` (fails closed as NonFiniteAvg),
//   - sign ==  0: `z == 0.5 * diff` (mathematically exact cancellation, e.g. T=4, vol=z=DBL_MAX).
template <class T>
inline bool classify_overflowing_diff(const Setup<T>& s, size_t i, double zi, int& sign_out,
                                      double& m_hi_out, int& e_df_out) {
  using aad::value;
  if (std::isfinite(value(s.diff[i]))) return false;
  const T* const vp = effective_vol_ptr(s, i);
  if (!std::isfinite(zi) || vp == nullptr) return false;
  const double vv = value(*vp);
  if (!std::isfinite(vv) || !(vv > 0.0)) return false;
  int ev = 0;
  const double mv = std::frexp(vv, &ev);
  const double p_hi = mv * s.sdt_man;                   // in [0.25, 1)
  const double p_lo = std::fma(mv, s.sdt_man, -p_hi);   // exact residual: p_hi + p_lo == mv * s.sdt_man
  int em = 0;
  const double m_hi = std::frexp(p_hi, &em);            // in [0.5, 1)
  const double m_lo = std::ldexp(p_lo, -em);            // exact power-of-two shift
  const int e_df = ev + s.sdt_exp + em;                 // >= 1024 because diff overflowed
  m_hi_out = m_hi;
  e_df_out = e_df;
  if (zi <= 0.0) { sign_out = -1; return true; }
  int ez = 0;
  (void)std::frexp(zi, &ez);
  if (ez < e_df - 4) { sign_out = -1; return true; }
  if (ez > e_df + 4) { sign_out = 1; return true; }
  const double z_s = std::ldexp(zi, -e_df);             // exact power-of-two shift
  if (z_s < 0.25 * m_hi) { sign_out = -1; return true; }
  if (z_s > m_hi) { sign_out = 1; return true; }
  // Sterbenz window [0.25 * m_hi, m_hi]: `z_s - 0.5 * m_hi` is exact in IEEE-754 binary64,
  // so comparing it against `0.5 * m_lo` yields the mathematically exact sign of z - 0.5 * diff.
  const double diff_hi = z_s - 0.5 * m_hi;
  const double half_lo = 0.5 * m_lo;
  if (diff_hi < half_lo) sign_out = -1;
  else if (diff_hi > half_lo) sign_out = 1;
  else sign_out = 0;
  return true;
}

template <class T>
inline bool eval_overflowing_diff_step(const Setup<T>& s, size_t i, double zi, T& inc_out) {
  using aad::value;
  int sign = 0;
  double m_df = 0.0;
  int e_df = 0;
  if (!classify_overflowing_diff(s, i, zi, sign, m_df, e_df)) return false;
  if (sign == 0) {
    if constexpr (std::is_same_v<T, double>) {
      inc_out = 0.0;
    } else {
      const T* const vp = effective_vol_ptr(s, i);
      const double vv = value(*vp);
      int eg = 0;
      const double mg = std::frexp(-0.5 * m_df * s.sdt_man, &eg);
      const int g_exp = e_df + s.sdt_exp + eg;
      const T vc = *vp - vv;  // exact primal 0.0, d/d(vol[i]) == 1.0
      if (g_exp <= 1000 && g_exp >= -1000) {
        inc_out = vc * std::ldexp(mg, g_exp);
      } else {
        const int shift = (g_exp > 1000) ? (g_exp - 900) : (g_exp + 900);
        T acc = vc * std::ldexp(mg, g_exp - shift);
        int rem = shift;
        while (rem > 512) { acc = acc * std::ldexp(1.0, 512); rem -= 512; }
        while (rem < -512) { acc = acc * std::ldexp(1.0, -512); rem += 512; }
        if (rem != 0) acc = acc * std::ldexp(1.0, rem);
        inc_out = acc;
      }
    }
    return true;
  }
  inc_out = (sign < 0) ? -std::numeric_limits<double>::infinity()
                       : std::numeric_limits<double>::infinity();
  return true;
}

template <class T>
inline bool classify_overflowing_diff_step(const Setup<T>& s, size_t i, double zi, double& inc_out) {
  int sign = 0;
  double m_df = 0.0;
  int e_df = 0;
  if (!classify_overflowing_diff(s, i, zi, sign, m_df, e_df)) return false;
  if (sign == 0) inc_out = 0.0;
  else inc_out = (sign < 0) ? -std::numeric_limits<double>::infinity()
                            : std::numeric_limits<double>::infinity();
  return true;
}

// Per-step log increment `-0.5 * diff^2 + diff * z`: selects the factored form
// `diff * (z - 0.5 * diff)` whenever separate products overflow OR lie in the Sterbenz
// near-cancellation window `0.25 * diff <= z <= diff` (where `z - 0.5 * diff` is exact in
// IEEE-754 binary64, eliminating catastrophic cancellation such as `vol = 1.5*2^30,
// z = nextafter(vol/2, +inf) -> exact 192` instead of `256`). Callers inline both expressions
// directly into `cum = cum + (...)` with explicit per-step grouping so statement-tape counts
// remain 1 node per step and match the value prepass grouping exactly.
template <class T>
inline bool use_factored_step(const Setup<T>& s, size_t i, double zi) {
  using aad::value;
  if (!vdrift_diff_coupled(s, i)) return false;
  const double df = value(s.diff[i]);
  if (!std::isfinite(df) || !std::isfinite(zi)) return false;
  const double vd = value(s.vdrift[i]);
  const double dz = df * zi;
  if (!std::isfinite(vd) || !std::isfinite(dz)) return true;
  return (df > 0.0 && zi >= 0.25 * df && zi <= df);
}

// Materialize <= 512-bit power-of-two inner hops and apply normalized `mant * 2^rem` outermost
// so reverse adjoints multiply by `mant * 2^rem` first and stay finite (without underflowing to
// zero or producing infinite local partials) whenever the weighted sensitivity is representable.
template <class T>
inline T scale_pow2_t(T base, double mant, int exp2) {
  if constexpr (std::is_same_v<T, double>) {
    return base * std::ldexp(mant, exp2);
  } else {
    if (mant == 0.0) return T(0.0);
    if (exp2 >= -900 && exp2 <= 900) {
      return T(base * std::ldexp(mant, exp2));
    }
    T acc = base;
    int rem = exp2;
    while (rem > 512) {
      acc = acc * std::ldexp(1.0, 512);
      rem -= 512;
    }
    while (rem < -512) {
      acc = acc * std::ldexp(1.0, -512);
      rem += 512;
    }
    return T(acc * std::ldexp(mant, rem));
  }
}

// Forward declaration for exact round-to-nearest-even division by integer counts in
// `scale_exact_sum_exp_div(..., log_scale == 0.0, m, extra_exp, extra_tail_sign)`.
inline double exact_div_u64_pair(const ExactSum& num, uint64_t c1, uint64_t c2, int extra_tail_sign = 0);

// Portable 106-bit double-double evaluation of `exp(d_ex) = (out_hi + out_lo) * 2^out_exp2`
// for `|d_ex| <= 5000`, using 164-bit 3-word `ln(2)` range reduction and Taylor accumulation
// with explicit `std::fma` TwoProd residuals. Used to resolve the exact sign of omitted sub-range
// positive observations vs an omitted negative strike term on the same log scale.
inline bool dd_exp_exact_sum(const ExactSum& d_ex, double& out_hi, double& out_lo, int& out_exp2) {
  auto two_sum = [](double a, double b, double& s, double& e) {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
  };
  auto dd_add = [&](double ah, double al, double bh, double bl, double& rh, double& rl) {
    double s1 = 0.0, e1 = 0.0;
    two_sum(ah, bh, s1, e1);
    double s2 = 0.0, e2 = 0.0;
    two_sum(al, bl, s2, e2);
    e1 += s2;
    double t1 = 0.0, t2 = 0.0;
    two_sum(s1, e1, t1, t2);
    t2 += e2;
    two_sum(t1, t2, rh, rl);
  };
  auto dd_mul = [&](double ah, double al, double bh, double bl, double& rh, double& rl) {
    const double p = ah * bh;
    const double e = std::fma(ah, bh, -p) + (ah * bl + al * bh);
    two_sum(p, e, rh, rl);
  };
  auto dd_div_d = [&](double ah, double al, double b, double& rh, double& rl) {
    const double q1 = ah / b;
    const double p = q1 * b;
    const double e = std::fma(q1, b, -p);
    const double q2 = ((ah - p) - e + al) / b;
    two_sum(q1, q2, rh, rl);
  };
  const double dh = d_ex.value();
  if (!std::isfinite(dh) || std::fabs(dh) > 5000.0) return false;
  if (dh == 0.0) { out_hi = 1.0; out_lo = 0.0; out_exp2 = 0; return true; }
  ExactSum rem_d = d_ex;
  rem_d.add(-dh);
  const double dl = rem_d.value();
  if (!std::isfinite(dl)) return false;
  // 164-bit 3-word ln(2) = kLn2_0 + kLn2_1 + kLn2_2 (residual -3.582e-50):
  constexpr double kLn2_0 = 0x1.62e42fefa39efp-1;
  constexpr double kLn2_1 = 0x1.abc9e3b39803fp-56;
  constexpr double kLn2_2 = 0x1.7b57a079a1934p-111;
  const int k = static_cast<int>(std::rint(dh / std::numbers::ln2));
  const double kf = static_cast<double>(k);
  double r_hi = dh, r_lo = dl;
  if (k != 0) {
    const double p0 = kf * kLn2_0;
    const double e0 = std::fma(kf, kLn2_0, -p0);
    const double p1 = kf * kLn2_1;
    const double e1 = std::fma(kf, kLn2_1, -p1);
    const double p2 = kf * kLn2_2;
    double kh = 0.0, kl = 0.0;
    dd_add(p0, e0, p1, e1 + p2, kh, kl);
    dd_add(dh, dl, -kh, -kl, r_hi, r_lo);
  }
  double sum_h = 1.0, sum_l = 0.0;
  double term_h = 1.0, term_l = 0.0;
  for (int n = 1; n <= 24; ++n) {
    double th = 0.0, tl = 0.0;
    dd_mul(term_h, term_l, r_hi, r_lo, th, tl);
    dd_div_d(th, tl, double(n), term_h, term_l);
    double sh = 0.0, sl = 0.0;
    dd_add(sum_h, sum_l, term_h, term_l, sh, sl);
    sum_h = sh;
    sum_l = sl;
    if (std::fabs(term_h) < 0x1.0p-115) break;
  }
  out_hi = sum_h;
  out_lo = sum_l;
  out_exp2 = k;
  return std::isfinite(out_hi) && std::isfinite(out_lo);
}

inline int ceil_log2_size(size_t n) {
  return (n <= 1) ? 0 : static_cast<int>(std::bit_width(n - 1));
}

// Certified binary exponent upper bound `e` such that `40320 * m_sp0 * (eh + el) * 2^sh_tot < 2^e`
// for a discarded `dd_exp_exact_sum` term with `m_sp0 in [0.5, 1.0)` and `|eh + el| < 1.5`
// (`40320 * 1.0 * 1.5 = 60480 < 2^16`, so `sh_tot + 18` gives >= 2 bits of safety margin).
inline int64_t discarded_dd_exp_err_exp_ub(int64_t sh_tot) {
  return sh_tot + 18;
}

// Certified binary exponent upper bound `e` such that the absolute error of
// `40320 * m_sp0 * (eh + el) * 2^sh_tot` from `dd_exp_exact_sum(d_ex)` (for `|d_v| <= 5000`)
// is strictly `< 40320 * m_sp0 * 2^e`. Accounts for `(dh, dl)` truncation (`<= 2^(ed - 105)`),
// 3-word `ln(2)` range reduction + 24-term double-double Taylor rounding, and `|eh + el| < 1.42`.
inline int64_t dd_exp_err_exp_ub(int64_t sh_tot, double abs_d_v) {
  int ed = 0;
  if (abs_d_v > 1.0 && std::isfinite(abs_d_v)) (void)std::frexp(abs_d_v, &ed);
  return sh_tot - 90 + int64_t(ed);
}

enum class MoneynessCert : uint8_t {
  NotApplicable = 0,
  CertifiedITM = 1,
  CertifiedNonExercise = 2,
  Inconclusive = 3,
};

enum class MoneynessBranch : uint8_t {
  None = 0,
  ScaledRate = 1,
  SmallDelta = 2,
  ExtremeNearTie = 3,
};

// Internal test-only probes; if defined, QC_MC_INTERNAL_TEST_HOOKS must be defined identically
// in every translation unit of a program to avoid ODR violations.
#ifdef QC_MC_INTERNAL_TEST_HOOKS
enum class ObsLoopKind : uint8_t { None = 0, Ordinary = 1, ExactCum = 2, ExtremeObs = 3 };
enum class DroppedRateBridgeKind : uint8_t { None = 0, PublicRate = 1, OriginalRate = 2, ManualSuffix = 3 };
inline thread_local ObsLoopKind* obs_loop_probe = nullptr;
inline thread_local bool* strict_itm_probe = nullptr;
inline thread_local MoneynessCert* moneyness_cert_probe = nullptr;
inline thread_local MoneynessBranch* moneyness_branch_probe = nullptr;
inline thread_local int* tie_taylor_deg_probe = nullptr;
inline thread_local std::vector<int64_t>* bk_tail_exp_ub_probe = nullptr;
inline thread_local bool* tie_direct_unit_probe = nullptr;
inline thread_local DroppedRateBridgeKind* dropped_rate_bridge_probe = nullptr;
#endif

// Exact arbitrary-depth base-2^64 unsigned big-integer accumulator for strictly positive scaled
// values `(bm * 2^bp)` across the entire `int64_t` binary exponent domain: stores canonical
// non-zero 64-bit limbs `limbs[k] * 2^(64 * k)` with exact integer carry propagation on every
// insertion (zero floating-point bit loss at any depth or within a single slab), latches any
// non-finite input (`has_nonfinite = true`), and extracts exact IEEE-754 round-to-nearest-even
// `(out_m, out_e)` directly from the top two limbs plus O(1) lower-limb sticky detection.
// Returns `false` from `to_mant_exp` if empty, non-finite, or if `out_e` cannot fit in `int64_t`.
struct ExactScaledPos {
  struct ExpW {
    int8_t hi = 0;  // value = hi * 2^64 + lo (signed 66-bit two's complement, zero UB)
    uint64_t lo = 0;

    static ExpW from_i64(int64_t x) {
      return ExpW{static_cast<int8_t>(x < 0 ? -1 : 0), static_cast<uint64_t>(x)};
    }
    static ExpW add(ExpW a, ExpW b) {
      const uint64_t s = a.lo + b.lo;
      const int carry = (s < a.lo) ? 1 : 0;
      return ExpW{static_cast<int8_t>(int(a.hi) + int(b.hi) + carry), s};
    }
    static ExpW sub(ExpW a, ExpW b) {
      const uint64_t d = a.lo - b.lo;
      const int borrow = (a.lo < b.lo) ? 1 : 0;
      return ExpW{static_cast<int8_t>(int(a.hi) - int(b.hi) - borrow), d};
    }
    static ExpW add_i64(ExpW a, int64_t b) { return add(a, from_i64(b)); }
    static bool fits_i64(ExpW a, int64_t& out) {
      if (a.hi == 0 && a.lo <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        out = static_cast<int64_t>(a.lo);
        return true;
      }
      if (a.hi == -1 && a.lo >= static_cast<uint64_t>(std::numeric_limits<int64_t>::min())) {
        out = static_cast<int64_t>(a.lo);
        return true;
      }
      return false;
    }
    // Exact Euclidean floor division by 64 (`e = 64 * limb + bit`, `bit in [0, 63]`):
    static void floor_div_64(ExpW e, int64_t& limb_out, int& bit_out) {
      const uint64_t hi_u = static_cast<uint64_t>(static_cast<int64_t>(e.hi));
      limb_out = static_cast<int64_t>((hi_u << 58) | (e.lo >> 6));
      bit_out = static_cast<int>(e.lo & 63ull);
    }
    // Exact inverse `limb * 64` in 66-bit two's complement:
    static ExpW mul_64(int64_t limb) {
      const uint64_t lu = static_cast<uint64_t>(limb);
      const uint64_t lo = lu << 6;
      const int8_t hi = (limb < 0) ? static_cast<int8_t>(~((~lu) >> 58)) : static_cast<int8_t>(lu >> 58);
      return ExpW{hi, lo};
    }
  };

  std::map<int64_t, uint64_t> limbs;  // canonical non-zero 64-bit limbs
  bool has_nonfinite = false;

  void add_limb_val(int64_t k, uint64_t v) {
    uint64_t carry = v;
    while (carry != 0ull) {
      auto it = limbs.find(k);
      if (it == limbs.end()) {
        limbs.emplace(k, carry);
        break;
      }
      const uint64_t prev = it->second;
      const uint64_t sum = prev + carry;
      if (sum == 0ull) limbs.erase(it);
      else it->second = sum;
      carry = (sum < prev) ? 1ull : 0ull;
      ++k;
    }
  }

  void add(double bm, int64_t bp) {
    if (!std::isfinite(bm)) {
      has_nonfinite = true;
      return;
    }
    if (!(bm > 0.0)) return;
    int eb = 0;
    const double mn = std::frexp(bm, &eb);  // mn in [0.5, 1.0), exact 53-bit significand
    const uint64_t sig = static_cast<uint64_t>(std::ldexp(mn, 53));  // in [2^52, 2^53)
    const ExpW e_lsb = ExpW::add_i64(ExpW::from_i64(bp), int64_t(eb) - 53);
    int64_t limb_id = 0;
    int bit_off = 0;
    ExpW::floor_div_64(e_lsb, limb_id, bit_off);
    const uint64_t lo_add = sig << bit_off;
    const uint64_t hi_add = (bit_off == 0) ? 0ull : (sig >> (64 - bit_off));
    if (lo_add != 0ull) add_limb_val(limb_id, lo_add);
    if (hi_add != 0ull) add_limb_val(limb_id + 1, hi_add);
  }

  static void mul64_u128(uint64_t a, uint64_t b, uint64_t& hi_out, uint64_t& lo_out) {
    const uint64_t a0 = a & 0xffffffffull;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffull;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo_out = (p00 & 0xffffffffull) | (mid << 32);
    hi_out = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
  }

  static void div192_by_128(uint64_t n2, uint64_t n1, uint64_t n0,
                            uint64_t d1, uint64_t d0,
                            uint64_t& q_out, bool& rem_nz_out) {
    uint64_t r1 = n2, r0 = n1;
    uint64_t q = 0ull;
    for (int bit = 63; bit >= 0; --bit) {
      const bool carry = (r1 >> 63) != 0ull;
      const uint64_t r0_hi = r0 >> 63;
      r1 = (r1 << 1) | r0_hi;
      r0 = (r0 << 1) | ((n0 >> bit) & 1ull);
      q <<= 1;
      if (carry || r1 > d1 || (r1 == d1 && r0 >= d0)) {
        const uint64_t borrow = (r0 < d0) ? 1ull : 0ull;
        r0 -= d0;
        r1 -= d1 + borrow;
        q |= 1ull;
      }
    }
    q_out = q;
    rem_nz_out = (r1 != 0ull || r0 != 0ull);
  }

  static uint64_t limb_of(const ExactScaledPos& x, int64_t k) {
    auto it = x.limbs.find(k);
    return (it != x.limbs.end()) ? it->second : 0ull;
  }

  // Exact O(#limbs) lexicographic comparison of `(a mod 2^(64*k))` vs `(b mod 2^(64*k))` in O(1) space.
  static int compare_below(const ExactScaledPos& a, const ExactScaledPos& b, int64_t k) {
    auto ia = a.limbs.lower_bound(k);
    auto ib = b.limbs.lower_bound(k);
    while (ia != a.limbs.begin() || ib != b.limbs.begin()) {
      if (ib == b.limbs.begin()) return 1;
      if (ia == a.limbs.begin()) return -1;
      auto pa = std::prev(ia);
      auto pb = std::prev(ib);
      if (pa->first != pb->first) return (pa->first > pb->first) ? 1 : -1;
      if (pa->second != pb->second) return (pa->second > pb->second) ? 1 : -1;
      ia = pa;
      ib = pb;
    }
    return 0;
  }

  // Exact single-pass O(#limbs), O(1)-space highest non-zero limb of `big - sml` for strictly
  // `big > sml`, merging both ordered limb streams once without per-limb searches or empty-gap
  // materialization.
  static void diff_top_limb(const ExactScaledPos& big, const ExactScaledPos& sml,
                            int64_t& top_k_out, uint64_t& top_w_out) {
    auto ib = big.limbs.begin();
    auto is = sml.limbs.begin();
    uint64_t borrow = 0ull;
    int64_t top_k = 0;
    uint64_t top_w = 0ull;
    bool has_prev = false;
    int64_t prev_k = 0;
    while (ib != big.limbs.end() || is != sml.limbs.end()) {
      int64_t k = 0;
      if (is == sml.limbs.end()) k = ib->first;
      else if (ib == big.limbs.end()) k = is->first;
      else k = (ib->first < is->first) ? ib->first : is->first;
      // An active borrow crossing an unpopulated run `[prev_k + 1, k - 1]` fills every gap limb
      // with `0 - 0 - 1 = UINT64_MAX` and preserves `borrow == 1` into `k`.
      if (borrow != 0ull && has_prev && prev_k < k - 1) {
        top_k = k - 1;
        top_w = ~uint64_t(0);
      }
      uint64_t bv = 0ull;
      if (ib != big.limbs.end() && ib->first == k) {
        bv = ib->second;
        ++ib;
      }
      uint64_t sv = 0ull;
      if (is != sml.limbs.end() && is->first == k) {
        sv = is->second;
        ++is;
      }
      const uint64_t t = bv - sv;
      const uint64_t b1 = (bv < sv) ? 1ull : 0ull;
      const uint64_t w = t - borrow;
      const uint64_t b2 = (t < borrow) ? 1ull : 0ull;
      borrow = b1 | b2;
      if (w != 0ull) {
        top_k = k;
        top_w = w;
      }
      prev_k = k;
      has_prev = true;
    }
    top_k_out = top_k;
    top_w_out = top_w;
  }

  // Exact single-rounding IEEE-754 binary64 evaluation of `rn((|pos - neg| * 2^shift_e) / (d_hi*2^64 + d_lo))`
  // directly from the sparse limb maps of `pos` and `neg` in O(#limbs) time and O(1) space, without
  // materializing any empty limbs across arbitrarily wide int64_t exponent gaps.
  static bool div_signed_diff_u128_pow2_to_double(const ExactScaledPos& pos, const ExactScaledPos& neg,
                                                  uint64_t d_hi, uint64_t d_lo, int64_t shift_e,
                                                  int& sign_out, double& out) {
    out = 0.0;
    sign_out = 0;
    if (pos.has_nonfinite || neg.has_nonfinite || (d_hi == 0ull && d_lo == 0ull)) return false;
    auto ip = pos.limbs.rbegin();
    auto in = neg.limbs.rbegin();
    int cmp = 0;
    while (ip != pos.limbs.rend() || in != neg.limbs.rend()) {
      if (in == neg.limbs.rend()) { cmp = 1; break; }
      if (ip == pos.limbs.rend()) { cmp = -1; break; }
      if (ip->first != in->first) { cmp = (ip->first > in->first) ? 1 : -1; break; }
      if (ip->second != in->second) { cmp = (ip->second > in->second) ? 1 : -1; break; }
      ++ip;
      ++in;
    }
    sign_out = cmp;
    if (cmp == 0) return true;
    const ExactScaledPos& big = (cmp > 0) ? pos : neg;
    const ExactScaledPos& sml = (cmp > 0) ? neg : pos;
    int64_t top_k = 0;
    uint64_t top_w = 0ull;
    diff_top_limb(big, sml, top_k, top_w);
    const int top_bit = static_cast<int>(std::bit_width(top_w)) - 1;
    const ExpW e_p_w = ExpW::add(ExpW::add_i64(ExpW::mul_64(top_k), top_bit), ExpW::from_i64(shift_e));
    const int bm = (d_hi != 0ull) ? (64 + static_cast<int>(std::bit_width(d_hi)) - 1)
                                  : (static_cast<int>(std::bit_width(d_lo)) - 1);
    const ExpW e_try_w = ExpW::add_i64(e_p_w, -bm);
    int64_t e_try = 0;
    if (!ExpW::fits_i64(e_try_w, e_try)) {
      if (e_try_w.hi < 0) { out = 0.0; return true; }
      return false;
    }
    if (e_try > 1025) return false;
    if (e_try < -1076) { out = 0.0; return true; }
    auto extract_at = [&](int64_t target_lsb, uint64_t& q_out, uint64_t& half_out,
                          bool& rem_nz_out, bool& sticky_out) -> bool {
      const ExpW lsb_p = ExpW::sub(ExpW::from_i64(target_lsb - 1), ExpW::from_i64(shift_e));
      int64_t k_lsb = 0;
      int b_lsb = 0;
      ExpW::floor_div_64(lsb_p, k_lsb, b_lsb);
      if (top_k > k_lsb + 3) return false;
      const int cb = compare_below(big, sml, k_lsb);
      const bool lower_nz = (cb != 0);
      uint64_t brw = (cb < 0) ? 1ull : 0ull;
      auto step_limb = [&](int64_t k) -> uint64_t {
        const uint64_t bv = limb_of(big, k);
        const uint64_t sv = limb_of(sml, k);
        const uint64_t t = bv - sv;
        const uint64_t b1 = (bv < sv) ? 1ull : 0ull;
        const uint64_t w = t - brw;
        const uint64_t b2 = (t < brw) ? 1ull : 0ull;
        brw = b1 | b2;
        return w;
      };
      const uint64_t l0 = step_limb(k_lsb);
      const uint64_t l1 = step_limb(k_lsb + 1);
      const uint64_t l2 = step_limb(k_lsb + 2);
      const uint64_t l3 = step_limb(k_lsb + 3);
      const uint64_t n0 = (b_lsb == 0) ? l0 : ((l0 >> b_lsb) | (l1 << (64 - b_lsb)));
      const uint64_t n1 = (b_lsb == 0) ? l1 : ((l1 >> b_lsb) | (l2 << (64 - b_lsb)));
      const uint64_t n2 = (b_lsb == 0) ? l2 : ((l2 >> b_lsb) | (l3 << (64 - b_lsb)));
      const uint64_t n3 = (b_lsb == 0) ? l3 : (l3 >> b_lsb);
      if (n3 != 0ull) return false;
      if (n2 > d_hi || (n2 == d_hi && n1 >= d_lo)) return false;
      sticky_out = lower_nz || (b_lsb > 0 && (l0 & ((1ull << b_lsb) - 1ull)) != 0ull);
      uint64_t q2 = 0ull;
      div192_by_128(n2, n1, n0, d_hi, d_lo, q2, rem_nz_out);
      q_out = q2 >> 1;
      half_out = q2 & 1ull;
      return true;
    };
    int64_t target_lsb = std::max<int64_t>(-1074, e_try - 52);
    uint64_t q = 0ull, half = 0ull;
    bool rem_nz = false, sticky = false, settled = false;
    for (int iter = 0; iter < 4; ++iter) {
      if (!extract_at(target_lsb, q, half, rem_nz, sticky) || q >= (1ull << 53)) {
        ++target_lsb;
        continue;
      }
      if (q < (1ull << 52) && target_lsb > -1074) {
        --target_lsb;
        continue;
      }
      settled = true;
      break;
    }
    if (!settled) return false;
    if (half != 0ull && (rem_nz || sticky || (q & 1ull) != 0ull)) {
      ++q;
    }
    if (q == (1ull << 53)) {
      q >>= 1;
      ++target_lsb;
    }
    if (q != 0ull && target_lsb + static_cast<int64_t>(std::bit_width(q)) - 1 > 1023) return false;
    out = (q == 0ull) ? 0.0 : std::ldexp(static_cast<double>(q), static_cast<int>(target_lsb));
    return std::isfinite(out);
  }

  static void div128_by_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& q_out, uint64_t& r_out) {
    uint64_t rem = hi;
    uint64_t q = 0ull;
    for (int bit = 63; bit >= 0; --bit) {
      const bool top_carry = (rem >> 63) != 0ull;
      rem = (rem << 1) | ((lo >> bit) & 1ull);
      q <<= 1;
      if (top_carry || rem >= d) {
        rem -= d;
        q |= 1ull;
      }
    }
    q_out = q;
    r_out = rem;
  }

  void add_from(const ExactScaledPos& other) {
    if (other.has_nonfinite) {
      has_nonfinite = true;
      return;
    }
    if (this == &other) {
      std::vector<std::pair<int64_t, uint64_t>> snap(limbs.begin(), limbs.end());
      for (const auto& kv : snap) {
        if (kv.second != 0ull) add_limb_val(kv.first, kv.second);
      }
      return;
    }
    for (const auto& kv : other.limbs) {
      if (kv.second != 0ull) add_limb_val(kv.first, kv.second);
    }
  }

  // Exact unrounded accumulation `this += other * scale_pos * 2^shift_e` for finite `scale_pos > 0`.
  // Safe even when `this == &other`.
  void add_scaled_from(const ExactScaledPos& other, double scale_pos, int64_t shift_e) {
    if (other.has_nonfinite || !std::isfinite(scale_pos)) {
      has_nonfinite = true;
      return;
    }
    if (!(scale_pos > 0.0) || other.limbs.empty()) return;
    int es = 0;
    const double mn = std::frexp(scale_pos, &es);
    const uint64_t sig = static_cast<uint64_t>(std::ldexp(mn, 53));
    const ExpW bit_sh = ExpW::add_i64(ExpW::from_i64(shift_e), int64_t(es) - 53);
    int64_t limb_sh = 0;
    int bit_off = 0;
    ExpW::floor_div_64(bit_sh, limb_sh, bit_off);
    auto apply_entries = [&](const auto& entries) {
      for (const auto& kv : entries) {
        if (kv.second == 0ull) continue;
        int64_t base_k = 0;
        if (!ExpW::fits_i64(ExpW::add(ExpW::from_i64(kv.first), ExpW::from_i64(limb_sh)), base_k) ||
            base_k > std::numeric_limits<int64_t>::max() - 2) {
          has_nonfinite = true;
          return;
        }
        uint64_t p_hi = 0ull, p_lo = 0ull;
        mul64_u128(kv.second, sig, p_hi, p_lo);
        const uint64_t w0 = p_lo << bit_off;
        const uint64_t w1 = (bit_off == 0) ? p_hi : ((p_lo >> (64 - bit_off)) | (p_hi << bit_off));
        const uint64_t w2 = (bit_off == 0) ? 0ull : (p_hi >> (64 - bit_off));
        if (w0 != 0ull) add_limb_val(base_k, w0);
        if (w1 != 0ull) add_limb_val(base_k + 1, w1);
        if (w2 != 0ull) add_limb_val(base_k + 2, w2);
      }
    };
    if (this == &other) {
      std::vector<std::pair<int64_t, uint64_t>> snap(limbs.begin(), limbs.end());
      apply_entries(snap);
    } else {
      apply_entries(other.limbs);
    }
  }

  enum class SubtractStatus : uint8_t { Ok = 0, NonFinite = 1, BorrowSpanExceeded = 2 };
  static constexpr int64_t kMaxSubtractBorrowSpan = 4096;

  // Exact signed difference `pos - neg` into a materialized `ExactScaledPos` magnitude `mag_out`:
  //   - `SubtractStatus::Ok`: both operands are finite and all borrows finish within
  //     `kMaxSubtractBorrowSpan` (4096) limb positions; sets `sign_out` (-1, 0, +1) and exact `mag_out`.
  //   - `SubtractStatus::NonFinite`: either operand has `has_nonfinite`; sets `sign_out = 0` and
  //     `mag_out.has_nonfinite = true`.
  //   - `SubtractStatus::BorrowSpanExceeded`: both operands are finite, but materializing a borrow
  //     chain would cross more than `kMaxSubtractBorrowSpan` limb positions; sets `sign_out = 0` and
  //     clears `mag_out` with `has_nonfinite = false` (callers handling arbitrarily wide exponent
  //     gaps should use `div_signed_diff_u128_pow2_to_double` without materializing gap limbs).
  // Safe even if `mag_out` aliases `pos` or `neg`.
  static SubtractStatus subtract_signed(const ExactScaledPos& pos, const ExactScaledPos& neg,
                                        int& sign_out, ExactScaledPos& mag_out) {
    ExactScaledPos res;
    if (pos.has_nonfinite || neg.has_nonfinite) {
      res.has_nonfinite = true;
      sign_out = 0;
      mag_out = std::move(res);
      return SubtractStatus::NonFinite;
    }
    auto ip = pos.limbs.rbegin();
    auto in = neg.limbs.rbegin();
    int cmp = 0;
    while (ip != pos.limbs.rend() || in != neg.limbs.rend()) {
      if (in == neg.limbs.rend()) { cmp = 1; break; }
      if (ip == pos.limbs.rend()) { cmp = -1; break; }
      if (ip->first != in->first) { cmp = (ip->first > in->first) ? 1 : -1; break; }
      if (ip->second != in->second) { cmp = (ip->second > in->second) ? 1 : -1; break; }
      ++ip;
      ++in;
    }
    sign_out = cmp;
    if (cmp == 0) {
      mag_out = std::move(res);
      return SubtractStatus::Ok;
    }
    const ExactScaledPos& big = (cmp > 0) ? pos : neg;
    const ExactScaledPos& sml = (cmp > 0) ? neg : pos;
    res.limbs = big.limbs;
    for (const auto& kv : sml.limbs) {
      if (kv.second == 0ull) continue;
      int64_t k = kv.first;
      int64_t span = 0;
      uint64_t sub = kv.second;
      while (sub != 0ull) {
        if (span > kMaxSubtractBorrowSpan) {
          res.limbs.clear();
          res.has_nonfinite = false;
          sign_out = 0;
          mag_out = std::move(res);
          return SubtractStatus::BorrowSpanExceeded;
        }
        auto it = res.limbs.find(k);
        if (it == res.limbs.end()) {
          res.limbs.emplace(k, uint64_t(0ull) - sub);
          sub = 1ull;
        } else {
          const uint64_t prev = it->second;
          const uint64_t diff = prev - sub;
          if (diff == 0ull) res.limbs.erase(it);
          else it->second = diff;
          sub = (prev < sub) ? 1ull : 0ull;
        }
        if (sub != 0ull) {
          if (k == std::numeric_limits<int64_t>::max()) {
            res.limbs.clear();
            res.has_nonfinite = false;
            sign_out = 0;
            mag_out = std::move(res);
            return SubtractStatus::BorrowSpanExceeded;
          }
          ++k;
          ++span;
        }
      }
    }
    mag_out = std::move(res);
    return SubtractStatus::Ok;
  }

  // Exact single-rounding IEEE-754 binary64 evaluation of `rn((this * scale_pos * 2^shift_e) / divisor)`.
  // Retains all lower limbs through the exact midpoint decision (no intermediate 53-bit truncation).
  // Returns `false` on non-finite input, zero divisor, or overflow (>= 2^1024).
  bool div_u64_pow2_to_double(uint64_t divisor, double scale_pos, int64_t shift_e, double& out) const {
    out = 0.0;
    if (has_nonfinite || divisor == 0ull || !std::isfinite(scale_pos) || scale_pos < 0.0) return false;
    if (limbs.empty() || scale_pos == 0.0) return true;
    ExactScaledPos prod_storage;
    const ExactScaledPos* P = this;
    if (scale_pos != 1.0) {
      prod_storage.add_scaled_from(*this, scale_pos, 0);
      P = &prod_storage;
    }
    if (P->has_nonfinite) return false;
    if (P->limbs.empty()) return true;
    const auto top_it = P->limbs.rbegin();
    const int64_t top_k = top_it->first;
    const uint64_t top_w = top_it->second;
    if (top_w == 0ull) return false;
    const int top_bit = static_cast<int>(std::bit_width(top_w)) - 1;
    const ExpW e_p_w = ExpW::add(ExpW::add_i64(ExpW::mul_64(top_k), top_bit), ExpW::from_i64(shift_e));
    const int bm = static_cast<int>(std::bit_width(divisor)) - 1;
    const ExpW e_try_w = ExpW::add_i64(e_p_w, -bm);
    int64_t e_try = 0;
    if (!ExpW::fits_i64(e_try_w, e_try)) {
      if (e_try_w.hi < 0) { out = 0.0; return true; }
      return false;
    }
    if (e_try > 1025) return false;
    if (e_try < -1076) { out = 0.0; return true; }
    auto limb_at = [&](int64_t k) -> uint64_t {
      auto it = P->limbs.find(k);
      return (it != P->limbs.end()) ? it->second : 0ull;
    };
    const int64_t min_k = P->limbs.begin()->first;
    auto extract_at = [&](int64_t target_lsb, uint64_t& q_out, uint64_t& half_out,
                          uint64_t& r2_out, bool& sticky_out) -> bool {
      const ExpW lsb_p = ExpW::sub(ExpW::from_i64(target_lsb - 1), ExpW::from_i64(shift_e));
      int64_t k_lsb = 0;
      int b_lsb = 0;
      ExpW::floor_div_64(lsb_p, k_lsb, b_lsb);
      if (top_k > k_lsb + 2) return false;
      const uint64_t l0 = limb_at(k_lsb);
      const uint64_t l1 = limb_at(k_lsb + 1);
      const uint64_t l2 = limb_at(k_lsb + 2);
      const uint64_t lo64 = (b_lsb == 0) ? l0 : ((l0 >> b_lsb) | (l1 << (64 - b_lsb)));
      const uint64_t hi64 = (b_lsb == 0) ? l1 : ((l1 >> b_lsb) | (l2 << (64 - b_lsb)));
      if (b_lsb != 0 && (l2 >> b_lsb) != 0ull) return false;
      if (hi64 >= divisor) return false;
      sticky_out = (min_k < k_lsb) || (b_lsb > 0 && (l0 & ((1ull << b_lsb) - 1ull)) != 0ull);
      uint64_t q2 = 0ull;
      div128_by_64(hi64, lo64, divisor, q2, r2_out);
      q_out = q2 >> 1;
      half_out = q2 & 1ull;
      return true;
    };
    int64_t target_lsb = std::max<int64_t>(-1074, e_try - 52);
    uint64_t q = 0ull, half = 0ull, r2 = 0ull;
    bool sticky = false;
    bool settled = false;
    for (int iter = 0; iter < 4; ++iter) {
      if (!extract_at(target_lsb, q, half, r2, sticky) || q >= (1ull << 53)) {
        ++target_lsb;
        continue;
      }
      if (q < (1ull << 52) && target_lsb > -1074) {
        --target_lsb;
        continue;
      }
      settled = true;
      break;
    }
    if (!settled) return false;
    if (half != 0ull && (r2 != 0ull || sticky || (q & 1ull) != 0ull)) {
      ++q;
    }
    if (q == (1ull << 53)) {
      q >>= 1;
      ++target_lsb;
    }
    if (q != 0ull && target_lsb + static_cast<int64_t>(std::bit_width(q)) - 1 > 1023) return false;
    out = (q == 0ull) ? 0.0 : std::ldexp(static_cast<double>(q), static_cast<int>(target_lsb));
    return std::isfinite(out);
  }

  bool empty() const { return !has_nonfinite && limbs.empty(); }

  // Extract exact IEEE-754 round-to-nearest-even `(out_m, out_e)` with `out_m in [0.5, 1.0)`.
  // Returns `false` if empty, non-finite, or if the normalized exponent cannot fit in `int64_t`.
  bool to_mant_exp(double& out_m, int64_t& out_e) const {
    if (has_nonfinite || limbs.empty()) return false;
    const auto top_it = limbs.rbegin();
    const int64_t top_k = top_it->first;
    const uint64_t w0 = top_it->second;
    if (w0 == 0ull) return false;
    const int top_bit = static_cast<int>(std::bit_width(w0)) - 1;  // in [0, 63]
    const auto it1 = limbs.find(top_k - 1);
    const uint64_t w1 = (it1 != limbs.end()) ? it1->second : 0ull;
    // All stored limbs are strictly non-zero, so minimum key < top_k - 1 detects any lower bit in O(1).
    const bool has_lower_limbs = (limbs.begin()->first < top_k - 1);
    uint64_t mant53 = 0ull;
    bool round_bit = false;
    bool sticky = false;
    if (top_bit >= 53) {
      const int sh = top_bit - 52;  // in [1, 11]
      mant53 = w0 >> sh;
      round_bit = ((w0 >> (sh - 1)) & 1ull) != 0ull;
      const uint64_t rem_mask = (sh == 1) ? 0ull : ((1ull << (sh - 1)) - 1ull);
      sticky = ((w0 & rem_mask) != 0ull) || (w1 != 0ull) || has_lower_limbs;
    } else if (top_bit == 52) {
      mant53 = w0;
      round_bit = (w1 >> 63) != 0ull;
      sticky = ((w1 & ((1ull << 63) - 1ull)) != 0ull) || has_lower_limbs;
    } else {
      const int need_lo = 52 - top_bit;  // in [1, 52]
      mant53 = (w0 << need_lo) | (w1 >> (64 - need_lo));
      const int rpos = 63 - need_lo;  // in [11, 62]
      round_bit = ((w1 >> rpos) & 1ull) != 0ull;
      sticky = ((w1 & ((1ull << rpos) - 1ull)) != 0ull) || has_lower_limbs;
    }
    int carry_exp = 0;
    if (round_bit && (sticky || (mant53 & 1ull))) {
      ++mant53;
      if (mant53 == (1ull << 53)) {
        mant53 >>= 1;
        carry_exp = 1;
      }
    }
    const ExpW final_e = ExpW::add_i64(ExpW::mul_64(top_k), int64_t(top_bit) + 1 + int64_t(carry_exp));
    int64_t e_i64 = 0;
    if (!ExpW::fits_i64(final_e, e_i64)) return false;
    out_m = std::ldexp(static_cast<double>(mant53), -53);
    out_e = e_i64;
    return true;
  }
};

// Extract up to `max_terms` globally largest non-zero `(val, shift)` components from `s` across
// all buckets (sorted by exact global magnitude so cancellation in a higher bucket never hides
// larger components in a lower bucket) and report a certified upper bound `2^dropped_exp_ub`
// strictly enclosing the sum of ALL discarded components.
inline void extract_top_exact_terms(const ExactSum& s, size_t max_terms,
                                    std::vector<std::pair<double, int>>& out_terms,
                                    bool& has_dropped, int64_t& dropped_exp_ub) {
  struct ScaledComp {
    double v;
    int sh;
    int64_t exp;
    double amant;
  };
  out_terms.clear();
  has_dropped = false;
  dropped_exp_ub = -10000;
  std::vector<ScaledComp> all;
  for (size_t b = 0; b < ExactSum::kNumBuckets; ++b) {
    const auto bc = s.buckets[b].compress();
    const int sh = ExactSum::kShifts[b];
    for (double v : bc) {
      if (v == 0.0) continue;
      int ev = 0;
      const double mv = std::frexp(v, &ev);
      all.push_back(ScaledComp{v, sh, int64_t(sh) + int64_t(ev), std::fabs(mv)});
    }
  }
  if (all.empty()) return;
  std::sort(all.begin(), all.end(), [](const ScaledComp& x, const ScaledComp& y) {
    return (x.exp != y.exp) ? (x.exp > y.exp) : (x.amant > y.amant);
  });
  const size_t keep = std::min(max_terms, all.size());
  out_terms.reserve(keep);
  for (size_t i = 0; i < keep; ++i) {
    out_terms.emplace_back(all[i].v, all[i].sh);
  }
  if (all.size() > keep) {
    const size_t drop_cnt = all.size() - keep;
    const int64_t max_drop_e = all[keep].exp;
    has_dropped = true;
    dropped_exp_ub = max_drop_e + int64_t(ceil_log2_size(drop_cnt)) + 1;
  }
}

// Multiply two finite `ExactSum`s using their globally largest `max_terms` components (8 terms
// span > 420 bits), accumulating every in-range exact TwoProd into `prod_out` and recording a
// rigorous upper bound `2^err_exp_ub` strictly enclosing the sum of ALL dropped truncation and
// out-of-range product terms into `err_exp_ub` (`has_err`). Classifies every product by its
// normalized total exponent BEFORE insertion so unrepresentable products (e.g. 2^3360 * 2^400)
// never insert infinity into `prod_out` and always set `has_err = true`; handles `max_terms == 0`
// on non-zero operands by bounding the entire discarded product.
inline void exact_sum_mul_bounded(const ExactSum& a, const ExactSum& b, size_t max_terms,
                                  ExactSum& prod_out, bool& has_err, int64_t& err_exp_ub) {
  prod_out = ExactSum{};
  has_err = false;
  err_exp_ub = -10000;
  std::vector<std::pair<double, int>> ta, tb;
  bool da = false, db = false;
  int64_t dea = -10000, deb = -10000;
  extract_top_exact_terms(a, max_terms, ta, da, dea);
  extract_top_exact_terms(b, max_terms, tb, db, deb);
  const bool a_zero = ta.empty() && !da;
  const bool b_zero = tb.empty() && !db;
  if (a_zero || b_zero) return;
  size_t err_sources = 0;
  auto bump_err = [&](int64_t e) {
    ++err_sources;
    if (!has_err || e > err_exp_ub) { err_exp_ub = e; has_err = true; }
  };
  if (ta.empty() || tb.empty()) {
    // max_terms == 0 dropped all components of at least one non-zero operand: bound |a| * |b|.
    int64_t bound_a = dea;
    if (!ta.empty()) {
      int ea0 = 0;
      (void)std::frexp(ta[0].first, &ea0);
      const int64_t sum_a_ub = int64_t(ta[0].second) + int64_t(ea0) + int64_t(ceil_log2_size(ta.size()));
      bound_a = da ? (std::max(sum_a_ub, dea) + 1) : sum_a_ub;
    }
    int64_t bound_b = deb;
    if (!tb.empty()) {
      int eb0 = 0;
      (void)std::frexp(tb[0].first, &eb0);
      const int64_t sum_b_ub = int64_t(tb[0].second) + int64_t(eb0) + int64_t(ceil_log2_size(tb.size()));
      bound_b = db ? (std::max(sum_b_ub, deb) + 1) : sum_b_ub;
    }
    bump_err(bound_a + bound_b);
    err_exp_ub += 1;
    return;
  }
  int ea0 = 0, eb0 = 0;
  (void)std::frexp(ta[0].first, &ea0);
  (void)std::frexp(tb[0].first, &eb0);
  const int64_t lead_a = int64_t(ta[0].second) + int64_t(ea0);
  const int64_t lead_b = int64_t(tb[0].second) + int64_t(eb0);
  const int64_t sum_a_ub = lead_a + int64_t(ceil_log2_size(ta.size()));
  const int64_t sum_b_ub = lead_b + int64_t(ceil_log2_size(tb.size()));
  if (da) bump_err(dea + sum_b_ub);
  if (db) bump_err(deb + sum_a_ub);
  if (da && db) bump_err(dea + deb);
  for (const auto& [va, sa] : ta) {
    for (const auto& [vb, sb] : tb) {
      int eva = 0, evb = 0;
      const double ma = std::frexp(va, &eva);
      const double mb = std::frexp(vb, &evb);
      const int64_t tot = int64_t(sa) + int64_t(sb) + int64_t(eva) + int64_t(evb);
      if (tot < -3400 || tot > 2500) {
        bump_err(tot);
      } else {
        prod_out.add_scaled_product(ma, mb, static_cast<int>(tot));
      }
    }
  }
  if (has_err) {
    err_exp_ub += int64_t(ceil_log2_size(err_sources)) + 1;
  }
}

// Extract normalized `(out_mant, out_exp)` with `|out_mant| in [0.5, 1.0)` representing
// `(exp(log_scale) * sum / m) * extra_mul * 2^extra_exp` without premature overflow or underflow.
inline bool exact_sum_exp_div_to_mant_exp(const ExactSum& sum, double log_scale, size_t m,
                                          int extra_exp, double extra_mul,
                                          double& out_mant, int& out_exp) {
  constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
  constexpr double kLn2Mid = 0x1.abc9e3b39803fp-56;
  if (!std::isfinite(log_scale) || !std::isfinite(extra_mul) || extra_mul == 0.0 || m == 0) return false;
  const auto ex = sum.exact_expansion();
  if (ex.is_special || ex.comp.empty() || ex.comp.back() == 0.0) return false;
  int e_m = 0;
  const double m_m = std::frexp(double(m), &e_m);
  int eh = 0;
  (void)std::frexp(ex.comp.back(), &eh);
  const int64_t total_e = int64_t(ex.shift) + int64_t(eh);
  const double norm_val = sum.value_at_shift(total_e);
  if (!std::isfinite(norm_val) || norm_val == 0.0) return false;
  int e_x = 0;
  const double m_x = std::frexp(extra_mul, &e_x);
  int64_t p_d = 0;
  double r_d = 0.0;
  if (log_scale != 0.0) {
    // Any |log_scale| > 4e9 exceeds 5.7e9 * ln(2), beyond any possible cancellation with int extra_exp.
    if (std::fabs(log_scale) > 4e9) return false;
    const double p_est = log_scale / std::numbers::ln2;
    const double comb_est = double(total_e) + p_est - double(e_m) + double(e_x) + double(extra_exp);
    if (!std::isfinite(p_est) || !std::isfinite(comb_est) ||
        comb_est < -10000.0 || comb_est > 10000.0) {
      return false;
    }
    p_d = static_cast<int64_t>(std::floor(p_est));
    const double p_f = static_cast<double>(p_d);
    const double hi_prod = p_f * kLn2Hi;
    const double hi_err = std::fma(p_f, kLn2Hi, -hi_prod);
    r_d = ((log_scale - hi_prod) - hi_err) - p_f * kLn2Mid;
  }
  const double q = ((std::exp(r_d) * norm_val) / m_m) * m_x;
  if (!std::isfinite(q) || q == 0.0) return false;
  int eq = 0;
  out_mant = std::frexp(q, &eq);
  const int64_t out_e64 = total_e + p_d - int64_t(e_m) + int64_t(e_x) + int64_t(extra_exp) + int64_t(eq);
  if (out_e64 < -10000 || out_e64 > 10000) return false;
  out_exp = static_cast<int>(out_e64);
  return std::isfinite(out_mant) && out_mant != 0.0;
}

inline bool bk_exceeds_rel_err(const ExactSum& val, const ExactSum& err, int rel_bits) {
  if (err.exact_sign() <= 0) return false;
  const auto ex_e = err.exact_expansion();
  const auto ex_v = val.exact_expansion();
  if (ex_e.is_special || ex_v.is_special) return true;
  if (ex_e.comp.empty() || ex_e.comp.back() == 0.0) return false;
  if (ex_v.comp.empty() || ex_v.comp.back() == 0.0) return true;
  int eh_e = 0, eh_v = 0;
  (void)std::frexp(ex_e.comp.back(), &eh_e);
  (void)std::frexp(ex_v.comp.back(), &eh_v);
  const int64_t e_err = int64_t(ex_e.shift) + int64_t(eh_e);
  const int64_t e_val = int64_t(ex_v.shift) + int64_t(eh_v);
  if (e_err > e_val - int64_t(rel_bits) + 1) return true;
  if (e_err < e_val - int64_t(rel_bits) - 1) return false;
  const double me = err.value_at_shift(e_err);
  const double mv = std::fabs(val.value_at_shift(e_val));
  return std::ldexp(me, static_cast<int>(e_err - (e_val - int64_t(rel_bits)))) > mv;
}

inline PayoffStatus certify_rate_prefix(const ExactSum& bk_sum, const ExactSum& bk_err,
                                        uint8_t bk_uncert, int64_t bk_tail_exp_ub,
                                        int e_bk_scale, int e_m_bits, size_t m,
                                        int e_k_disc, int e_dt, double q_dt,
                                        double bk_scale, double neg_tr_tie) {
  if (bk_uncert != 0u) return PayoffStatus::UncertifiedRateGreek;
  if (bk_tail_exp_ub != std::numeric_limits<int64_t>::min()) {
    bool tail_exceeds_rel = false;
    const auto ex_v = bk_sum.exact_expansion();
    if (ex_v.is_special || ex_v.comp.empty() || ex_v.comp.back() == 0.0) {
      tail_exceeds_rel = true;
    } else {
      int eh_v = 0;
      (void)std::frexp(ex_v.comp.back(), &eh_v);
      const int64_t e_val_unscaled = int64_t(ex_v.shift) + int64_t(eh_v) - int64_t(e_bk_scale);
      if (bk_tail_exp_ub + int64_t(e_m_bits) > e_val_unscaled - 24) tail_exceeds_rel = true;
    }
    if (tail_exceeds_rel) {
      int e_q = 0;
      (void)std::frexp(q_dt, &e_q);
      const double abs_tail_e = double(bk_tail_exp_ub) + double(e_k_disc) + double(e_dt) +
                                double(e_q) + neg_tr_tie / std::numbers::ln2 + 2.0;
      if (!std::isfinite(abs_tail_e) || abs_tail_e >= -1075.0) {
        return PayoffStatus::UncertifiedRateGreek;
      }
    }
  }
  if (bk_exceeds_rel_err(bk_sum, bk_err, 24)) {
    double m_err_rk = 0.0;
    int e_err_rk = 0;
    if (!exact_sum_exp_div_to_mant_exp(bk_err, neg_tr_tie, m, e_k_disc + e_dt, q_dt / bk_scale, m_err_rk, e_err_rk) ||
        e_err_rk >= -1075) {
      return PayoffStatus::UncertifiedRateGreek;
    }
  }
  return PayoffStatus::Ok;
}

// Compute `2^extra_exp * exp(log_scale) * sum / m` without premature subnormal rounding before
// dividing by `m` and without converting exact integer power-of-two shifts into `extra_exp * ln(2)`:
// for `log_scale == 0` and power-of-two `m`, delegates directly to single-rounding ExactSum
// shift extraction; for `log_scale == 0` and non-power-of-two `m`, applies the exact binary shift
// and delegates to `exact_div_u64_pair` for exact IEEE-754 round-to-nearest-even midpoint rounding;
// otherwise classifies combined-exponent saturation, reduces `log_scale` with 106-bit TwoProd
// precision (`std::fma`), normalizes `sum` into [0.5, 1.0), applies `exp(r_d) / m_m`, and
// performs one final `std::ldexp`.
inline double scale_exact_sum_exp_div(const ExactSum& sum, double log_scale, size_t m,
                                      int extra_exp = 0, int extra_tail_sign = 0) {
  constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
  constexpr double kLn2Mid = 0x1.abc9e3b39803fp-56;
  if (m == 0) return std::numeric_limits<double>::quiet_NaN();
  const auto ex = sum.exact_expansion();
  if (ex.is_special) return ex.special;
  if (ex.comp.empty() || ex.comp.back() == 0.0) return 0.0;
  if (!std::isfinite(log_scale)) {
    if (std::isnan(log_scale)) return log_scale;
    return (log_scale < 0.0) ? std::copysign(0.0, ex.comp.back())
                             : std::copysign(std::numeric_limits<double>::infinity(), ex.comp.back());
  }
  int e_m = 0;
  const double m_m = std::frexp(double(m), &e_m);
  if (log_scale == 0.0 && (m & (m - 1u)) == 0u) {
    return sum.value_at_shift(int64_t(e_m - 1) - int64_t(extra_exp), extra_tail_sign);
  }
  int eh = 0;
  (void)std::frexp(ex.comp.back(), &eh);
  const int64_t total_e = int64_t(ex.shift) + int64_t(eh);
  const double norm_val = sum.value_at_shift(total_e);
  if (log_scale == 0.0) {
    if (extra_exp == 0) return exact_div_u64_pair(sum, static_cast<uint64_t>(m), 0ull, extra_tail_sign);
    const int64_t q_e64 = total_e + int64_t(extra_exp) - int64_t(e_m);
    if (q_e64 < -1150) return std::copysign(0.0, norm_val);
    if (q_e64 > 1150) return std::copysign(std::numeric_limits<double>::infinity(), norm_val);
    ExactSum shifted;
    bool exact_shift_ok = true;
    int eff_tail_sign = extra_tail_sign;
    for (size_t step = 0; step < ExactSum::kNumBuckets; ++step) {
      const size_t b = ExactSum::kNumBuckets - 1 - step;
      const auto bc = sum.buckets[b].compress();
      if (bc.empty()) continue;
      const int64_t b_sh = int64_t(ExactSum::kShifts[b]) + int64_t(extra_exp);
      if (b_sh < -3072) {
        const int tail_s = sum.exact_sign_from(b, nullptr, 0, ExactSum::kShifts[b]);
        if (tail_s != 0) eff_tail_sign = tail_s;
        break;
      }
      if (b_sh > 2560) {
        exact_shift_ok = false;
        break;
      }
      for (double v : bc) {
        if (v != 0.0) shifted.add_scaled_product(v, 1.0, static_cast<int>(b_sh));
      }
    }
    if (exact_shift_ok) return exact_div_u64_pair(shifted, static_cast<uint64_t>(m), 0ull, eff_tail_sign);
    return std::ldexp(norm_val / m_m, static_cast<int>(q_e64));
  }
  // Classify finite log scales beyond any possible int extra_exp cancellation before dividing by ln(2)
  // so log_scale = +/-DBL_MAX preserves exact signed zero / signed infinity instead of returning NaN.
  if (log_scale < -4e9) return std::copysign(0.0, norm_val);
  if (log_scale > 4e9) return std::copysign(std::numeric_limits<double>::infinity(), norm_val);
  const double p_est = log_scale / std::numbers::ln2;
  const double comb_est = double(total_e) + p_est - double(e_m) + double(extra_exp);
  if (!std::isfinite(p_est) || !std::isfinite(comb_est)) return std::numeric_limits<double>::quiet_NaN();
  if (comb_est < -2000.0) return std::copysign(0.0, norm_val);
  if (comb_est > 2000.0) return std::copysign(std::numeric_limits<double>::infinity(), norm_val);
  const int64_t p_d = static_cast<int64_t>(std::floor(p_est));
  const double p_f = static_cast<double>(p_d);
  const double hi_prod = p_f * kLn2Hi;
  const double hi_err = std::fma(p_f, kLn2Hi, -hi_prod);
  const double r_d = ((log_scale - hi_prod) - hi_err) - p_f * kLn2Mid;
  const double q = (std::exp(r_d) * norm_val) / m_m;
  const int64_t sh64 = total_e + p_d - int64_t(e_m) + int64_t(extra_exp);
  if (sh64 < -2000) return std::copysign(0.0, q);
  if (sh64 > 2000) return std::copysign(std::numeric_limits<double>::infinity(), q);
  return std::ldexp(q, static_cast<int>(sh64));
}

// Exact unrounded local vega derivative `sdt * (z_k - vol_k * sdt) = z_k * sdt - vol_k * sdt^2`,
// matching the implemented primal step increment `(vol_k * sdt) * z_k - 0.5 * (vol_k * sdt)^2`
// where `sdt = sdt_man * 2^sdt_exp` (exact TwoProd for `sdt_man^2` with zero rounding error).
inline void add_exact_local_vega_deriv_val(double vk, double sdt_man, int sdt_exp, double zk, ExactSum& dv_acc) {
  if (zk != 0.0) dv_acc.add_scaled_product(zk, sdt_man, sdt_exp);
  if (vk != 0.0) {
    const double s2_hi = sdt_man * sdt_man;
    const double s2_lo = std::fma(sdt_man, sdt_man, -s2_hi);
    const int e2 = 2 * sdt_exp;
    dv_acc.add_scaled_product(-vk, s2_hi, e2);
    if (s2_lo != 0.0) dv_acc.add_scaled_product(-vk, s2_lo, e2);
  }
}

// Unified exact step handler for three edge regimes where the rounded binary64 product
// `s.diff[i] = vol[i] * sqrt(dt)` loses information:
//   1. Overflowing diffusion (`!isfinite(diff)`): exact TwoProd comparison via `classify_overflowing_diff`.
//   2. Underflowing or subnormal diffusion (`0 <= diff < DBL_MIN` with `vol > 0`): carries exact
//      normalized `(m_hi + m_lo) * 2^e_df` through multiplication by `z` so small-vol steps (e.g.
//      `T=0.25, vol=denorm_min(), z=4 -> 2*denorm_min()`) never underflow to 0 before multiplying by `z`.
//   3. Finite normal diffusion inside `use_factored_step` with nonzero TwoProd residual `diff_lo`:
//      retains exact `diff_lo` in `(z - 0.5*df) - 0.5*diff_lo` and `fma(df, dz, diff_lo*dz)` so
//      a finite rounded diffusion product (e.g. `T=9, vol=nextafter(2^30,+inf), z=0.5*fl(3*vol)`)
//      cannot erase a non-trivial log increment (`> 384`).
template <class T>
inline bool eval_special_diff_step(const Setup<T>& s, size_t i, double zi, T& inc_out) {
  using aad::value;
  if (eval_overflowing_diff_step(s, i, zi, inc_out)) return true;
  const T* const vp = effective_vol_ptr(s, i);
  if (!std::isfinite(zi) || vp == nullptr) return false;
  const double df = value(s.diff[i]);
  const double vv = value(*vp);
  if (!std::isfinite(df) || !std::isfinite(vv) || !(vv > 0.0)) return false;

  // Regime 2: underflowing or subnormal diffusion (diff < DBL_MIN with positive vol).
  if (df < std::numeric_limits<double>::min()) {
    int ev = 0;
    const double mv = std::frexp(vv, &ev);
    const double p_hi = mv * s.sdt_man;
    const double p_lo = std::fma(mv, s.sdt_man, -p_hi);
    int em = 0;
    const double m_hi = std::frexp(p_hi, &em);
    const double m_lo = std::ldexp(p_lo, -em);
    const int e_df = ev + s.sdt_exp + em;  // <= -1021

    double q_val = 0.0;
    int ez = 0;
    double mz = 0.0;
    if (zi != 0.0) {
      mz = std::frexp(zi, &ez);
      if (!(zi > 0.0 && ez <= e_df + 4)) {
        const double q_hi = m_hi * mz;
        const double q_lo = std::fma(m_hi, mz, -q_hi) + m_lo * mz;
        q_val = std::ldexp(q_hi + q_lo, e_df + ez);
      }
    }
    if constexpr (std::is_same_v<T, double>) {
      inc_out = q_val;
    } else {
      // Carry the centered volatility dependency `sdt * (z_i - vol_i * sdt)` in
      // exponent-separated form so sub-denorm_min() local derivatives (e.g. -denorm_min()*0.25)
      // survive until weighted by large spot (e.g. spot=2^1023 -> vega=-2^-53).
      detail::ExactSum dv_acc;
      add_exact_local_vega_deriv_val(vv, s.sdt_man, s.sdt_exp, zi, dv_acc);
      const auto ex_dv = dv_acc.exact_expansion();
      if (!ex_dv.is_special && !ex_dv.comp.empty() && ex_dv.comp.back() != 0.0) {
        int eh = 0;
        (void)std::frexp(ex_dv.comp.back(), &eh);
        const int total_exp = ex_dv.shift + eh;
        const double m_dv = dv_acc.value_at_shift(total_exp);
        if (m_dv != 0.0 && total_exp >= -3500 && total_exp <= 3500) {
          inc_out = q_val + scale_pow2_t<T>(T(*vp - vv), m_dv, total_exp);
        } else {
          inc_out = T(q_val);
        }
      } else {
        inc_out = T(q_val);
      }
    }
    return true;
  }

  // Regime 3: finite normal diffusion inside factored near-cancellation window with nonzero residual.
  if (use_factored_step(s, i, zi)) {
    int ev = 0;
    const double mv = std::frexp(vv, &ev);
    const double p_hi = mv * s.sdt_man;
    const double p_lo = std::fma(mv, s.sdt_man, -p_hi);
    if (p_lo != 0.0) {
      int em = 0;
      (void)std::frexp(p_hi, &em);
      const double m_lo = std::ldexp(p_lo, -em);
      const int e_df = ev + s.sdt_exp + em;
      const double diff_lo = std::ldexp(m_lo, e_df);
      if (diff_lo != 0.0) {
        const double z_minus_half = (zi - 0.5 * df) - 0.5 * diff_lo;
        const double inc_val = std::isfinite(z_minus_half)
                                   ? std::fma(df, z_minus_half, diff_lo * z_minus_half)
                                   : (df * (zi - 0.5 * df));
        if constexpr (std::is_same_v<T, double>) {
          inc_out = inc_val;
        } else if (!std::isfinite(inc_val)) {
          inc_out = inc_val;
        } else {
          const double d_diff = (zi - df) - diff_lo;
          if (std::isfinite(d_diff)) {
            inc_out = (s.diff[i] - df) * d_diff + inc_val;
          } else {
            inc_out = inc_val;
          }
        }
        return true;
      }
    }
  }
  return false;
}

template <class T>
inline bool eval_special_diff_val(const Setup<T>& s, size_t i, double zi, double& inc_out) {
  using aad::value;
  if (classify_overflowing_diff_step(s, i, zi, inc_out)) return true;
  const T* const vp = effective_vol_ptr(s, i);
  if (!std::isfinite(zi) || vp == nullptr) return false;
  const double df = value(s.diff[i]);
  const double vv = value(*vp);
  if (!std::isfinite(df) || !std::isfinite(vv) || !(vv > 0.0)) return false;
  if (df < std::numeric_limits<double>::min()) {
    int ev = 0;
    const double mv = std::frexp(vv, &ev);
    const double p_hi = mv * s.sdt_man;
    const double p_lo = std::fma(mv, s.sdt_man, -p_hi);
    int em = 0;
    const double m_hi = std::frexp(p_hi, &em);
    const double m_lo = std::ldexp(p_lo, -em);
    const int e_df = ev + s.sdt_exp + em;
    if (zi == 0.0) { inc_out = 0.0; return true; }
    int ez = 0;
    const double mz = std::frexp(zi, &ez);
    if (zi > 0.0 && ez <= e_df + 4) { inc_out = 0.0; return true; }
    const double q_hi = m_hi * mz;
    const double q_lo = std::fma(m_hi, mz, -q_hi) + m_lo * mz;
    inc_out = std::ldexp(q_hi + q_lo, e_df + ez);
    return true;
  }
  if (use_factored_step(s, i, zi)) {
    int ev = 0;
    const double mv = std::frexp(vv, &ev);
    const double p_hi = mv * s.sdt_man;
    const double p_lo = std::fma(mv, s.sdt_man, -p_hi);
    if (p_lo != 0.0) {
      int em = 0;
      (void)std::frexp(p_hi, &em);
      const double m_lo = std::ldexp(p_lo, -em);
      const int e_df = ev + s.sdt_exp + em;
      const double diff_lo = std::ldexp(m_lo, e_df);
      if (diff_lo != 0.0) {
        const double z_minus_half = (zi - 0.5 * df) - 0.5 * diff_lo;
        inc_out = std::isfinite(z_minus_half)
                      ? std::fma(df, z_minus_half, diff_lo * z_minus_half)
                      : (df * (zi - 0.5 * df));
        return true;
      }
    }
  }
  return false;
}

template <class T>
inline double step_inc_val(const Setup<T>& s, size_t i, double zi) {
  using aad::value;
  double sp_inc = 0.0;
  if (eval_special_diff_val(s, i, zi, sp_inc)) return sp_inc;
  const double df = value(s.diff[i]);
  if (use_factored_step(s, i, zi)) return df * (zi - 0.5 * df);
  return value(s.vdrift[i]) + df * zi;
}

// Feed the exact unrounded per-step log increment `diff * zi - 0.5 * diff^2` into `acc` using
// ALL exact TwoProd components of `diff = (m_hi + m_lo) * 2^e_df` — including `m_lo * mz`,
// `-m_hi * m_lo`, and `-0.5 * m_lo * m_lo` — across the full 12-bucket ExactSum exponent range
// [-4000, +3500] with zero premature overflow/underflow. Returns false iff the step is non-finite.
template <class T>
inline bool add_step_inc_exact(const Setup<T>& s, size_t i, double zi, detail::ExactSum& acc) {
  using aad::value;
  const T* const vp = effective_vol_ptr(s, i);
  if (!std::isfinite(zi) || vp == nullptr) {
    const double v = step_inc_val(s, i, zi);
    acc.add(v);
    return std::isfinite(v);
  }
  const double vv = value(*vp);
  if (!std::isfinite(vv)) {
    const double v = step_inc_val(s, i, zi);
    acc.add(v);
    return std::isfinite(v);
  }
  if (vv == 0.0) return true;
  int ev = 0;
  const double mv = std::frexp(vv, &ev);
  const double p_hi = mv * s.sdt_man;
  const double p_lo = std::fma(mv, s.sdt_man, -p_hi);
  int em = 0;
  const double m_hi = std::frexp(p_hi, &em);
  const double m_lo = std::ldexp(p_lo, -em);
  const int e_df = ev + s.sdt_exp + em;  // exact diff = (m_hi + m_lo) * 2^e_df

  // Exact `-0.5 * diff^2 = (-0.5*m_hi*m_hi - m_hi*m_lo - 0.5*m_lo*m_lo) * 2^(2*e_df)`.
  const int e2 = 2 * e_df;
  acc.add_scaled_product(-0.5 * m_hi, m_hi, e2);
  if (m_lo != 0.0) {
    acc.add_scaled_product(-m_hi, m_lo, e2);
    acc.add_scaled_product(-0.5 * m_lo, m_lo, e2);
  }
  // Exact `+diff * zi = (m_hi * mz + m_lo * mz) * 2^(e_df + ez)`.
  if (zi != 0.0) {
    int ez = 0;
    const double mz = std::frexp(zi, &ez);
    const int e1 = e_df + ez;
    acc.add_scaled_product(m_hi, mz, e1);
    if (m_lo != 0.0) acc.add_scaled_product(m_lo, mz, e1);
  }
  return true;
}

// Discounted path payoff (validated-input kernel, status-returning so worker threads never
// unwind across pthread stacks on domain overflow; callers throw the exact std::overflow_error
// on the calling thread). Observation i discounted to time zero is
//   spot * exp( sum_{k<=i} (vdrift[k] + diff[k] * z[k])  -  sum_{k>i} rate[k] * dt ),
// built from the cumulative diffusion/variance term and the REMAINING integrated rates, so
// the terminal observation is never recovered by cancelling the full rate sum. On normal paths
// (`|cum - rem_rate[i]| <= 700` for every step), spot is applied once to the Welford running
// mean of growth factors, preserving DBL_MAX and denorm_min() spots bit-for-bit across any m
// (including m = 9 where repeated addition sum_{k=1..9} (1.0/9.0) > 1 in binary64). Whenever
// any observation exponent exceeds 700 in magnitude, spot is normalized via two safe power-of-two
// halves, each observation is carried in mantissa-exponent form `(q_i, p_i)` (with exact power-of-two
// scaling for `|ex| <= 16` and floor-reduced `q_i in [8, 16)` otherwise), aligned at `p_max`,
// averaged with the normalized step count, and unscaled in <= 512-bit steps. Likewise, when
// |total_rate| > 700, strike * exp(-total_rate) is evaluated via high/low split ln(strike) - total_rate
// (carrying a zero-primal centered rate adjoint bridge for both negative and non-negative `e_dt`
// so representable rho survives even when the discounted strike or an omitted observation underflows to zero). Near-tie ATM
// payoffs use an `expm1`-based cancellation-safe difference with separate significand/exponent scaling
// for below-subnormal rates.
template <class T>
PayoffStatus path_payoff_eval(const Setup<T>& s, const double* z, double strike, T& out) {
  using std::exp; using std::expm1; using std::max;
  using aad::value;
  constexpr double kLn2Hi = 0x1.62e42fefa3800p-1;   // exact top 43 bits of ln(2)
  constexpr double kLn2Lo = 0x1.ef35793c76730p-45;  // residual of ln(2)
  const size_t m = s.vdrift.size();
  const std::vector<T>* const eff_rate = detail::effective_rate_vec(s, m);
  const bool have_exact_rates = (eff_rate != nullptr);
  const auto& p_rate = detail::SetupProvAccess::get(s);
  auto suffix_uses_centered = [&](size_t i) -> bool {
    if (have_exact_rates || !s.has_rate_centered || i >= s.rem_rate_centered.size()) return false;
    if (!p_rate.constructed) return true;
    if (i < p_rate.rem_rate_id.size() && i < p_rate.rem_rate_centered_id.size() &&
        (aad::handle_id(s.rem_rate[i]) != p_rate.rem_rate_id[i] || value(s.rem_rate[i]) != p_rate.rem_rate_val[i]) &&
        aad::handle_id(s.rem_rate_centered[i]) == p_rate.rem_rate_centered_id[i]) {
      return false;
    }
    return true;
  };
  auto total_uses_centered = [&]() -> bool {
    if (have_exact_rates || !s.has_rate_centered) return false;
    if (!p_rate.constructed) return true;
    if ((aad::handle_id(s.total_rate) != p_rate.total_rate_id || value(s.total_rate) != p_rate.total_rate_val) &&
        aad::handle_id(s.total_rate_centered) == p_rate.total_rate_centered_id) {
      return false;
    }
    return true;
  };
  auto suffix_uses_scaled = [&](size_t i) -> bool {
    if (have_exact_rates || !(s.rate_shift < -500) || i >= s.rem_rate_scaled.size()) return false;
    if (!p_rate.constructed) return true;
    if (i < p_rate.rem_rate_id.size() && i < p_rate.rem_rate_scaled_id.size() &&
        i < p_rate.rem_rate_scaled_val.size() &&
        (aad::handle_id(s.rem_rate[i]) != p_rate.rem_rate_id[i] || value(s.rem_rate[i]) != p_rate.rem_rate_val[i]) &&
        aad::handle_id(s.rem_rate_scaled[i]) == p_rate.rem_rate_scaled_id[i] &&
        value(s.rem_rate_scaled[i]) == p_rate.rem_rate_scaled_val[i]) {
      return false;
    }
    return true;
  };
  auto total_uses_scaled = [&]() -> bool {
    if (have_exact_rates || !(s.rate_shift < -500) || s.rem_rate_scaled.size() != m) return false;
    if (!p_rate.constructed) return true;
    if ((aad::handle_id(s.total_rate) != p_rate.total_rate_id || value(s.total_rate) != p_rate.total_rate_val) &&
        aad::handle_id(s.total_rate_scaled) == p_rate.total_rate_scaled_id &&
        value(s.total_rate_scaled) == p_rate.total_rate_scaled_val) {
      return false;
    }
    return true;
  };
  const bool all_scaled_valid = [&]() -> bool {
    if (!(s.rate_shift < -500) || s.rem_rate_scaled.size() != m) return false;
    if (have_exact_rates) return true;
    if (!total_uses_scaled()) return false;
    for (size_t i = 0; i < m; ++i) {
      if (!suffix_uses_scaled(i)) return false;
    }
    return true;
  }();
  auto add_step_rate_delta_exact = [&](size_t i, bool allow_scaled, detail::ExactSum& acc) -> bool {
    if (have_exact_rates) {
      acc.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
      return true;
    }
    const bool prev_sc =
        allow_scaled && ((i == 0) ? total_uses_scaled() : suffix_uses_scaled(i - 1));
    const bool cur_sc = allow_scaled && suffix_uses_scaled(i);
    if ((prev_sc || cur_sc) && (s.rate_shift < -3400 || s.rate_shift > 2400)) return false;
    if (prev_sc) {
      const double prev_sr = (i == 0) ? value(s.total_rate_scaled) : value(s.rem_rate_scaled[i - 1]);
      acc.add_scaled_product(prev_sr, 1.0, s.rate_shift);
    } else {
      const double prev_rem = (i == 0) ? value(s.total_rate) : value(s.rem_rate[i - 1]);
      acc.add(prev_rem);
    }
    if (cur_sc) {
      acc.add_scaled_product(-value(s.rem_rate_scaled[i]), 1.0, s.rate_shift);
    } else {
      acc.add(-value(s.rem_rate[i]));
    }
    return true;
  };
  const bool any_manual_rate_aux =
      (!have_exact_rates &&
       ((s.has_rate_centered && s.rem_rate_centered.size() == m) ||
        (s.rate_shift < -500 && s.rem_rate_scaled.size() == m)));
  auto make_neg_total_rate_sum = [&]() -> detail::ExactSum {
    detail::ExactSum acc;
    if (have_exact_rates) {
      for (size_t k = 0; k < m; ++k) acc.add_scaled_product(-value((*eff_rate)[k]), s.q_dt, s.e_dt);
    }
    return acc;
  };
  [[maybe_unused]] auto suffix_rate_centered = [&](size_t i) -> T {
    if constexpr (std::is_same_v<T, double>) {
      return 0.0;
    } else if (suffix_uses_scaled(i)) {
      const double srv = value(s.rem_rate_scaled[i]);
      return std::isfinite(srv)
                 ? detail::scale_pow2_t(T(s.rem_rate_scaled[i] - srv), 1.0, s.rate_shift)
                 : T(0.0);
    } else if (s.has_rate_centered && i < s.rem_rate_centered.size() &&
               (have_exact_rates || suffix_uses_centered(i))) {
      return detail::scale_pow2_t(s.rem_rate_centered[i], 1.0, s.e_dt);
    } else if (have_exact_rates) {
      T u = 0.0;
      for (size_t k = i + 1; k < m; ++k) u = u + ((*eff_rate)[k] - value((*eff_rate)[k]));
      return detail::scale_pow2_t(u, s.q_dt, s.e_dt);
    }
    return T(0.0);
  };
  [[maybe_unused]] auto suffix_rate_t = [&](size_t i) -> T {
    if constexpr (std::is_same_v<T, double>) {
      return suffix_uses_scaled(i) ? std::ldexp(s.rem_rate_scaled[i], s.rate_shift) : s.rem_rate[i];
    } else if (suffix_uses_scaled(i)) {
      return detail::scale_pow2_t(s.rem_rate_scaled[i], 1.0, s.rate_shift);
    } else if (suffix_uses_centered(i)) {
      return value(s.rem_rate[i]) + detail::scale_pow2_t(s.rem_rate_centered[i], 1.0, s.e_dt);
    } else {
      return s.rem_rate[i];
    }
  };
  [[maybe_unused]] auto total_rate_t = [&]() -> T {
    if constexpr (std::is_same_v<T, double>) {
      return total_uses_scaled() ? std::ldexp(s.total_rate_scaled, s.rate_shift) : s.total_rate;
    } else if (total_uses_scaled()) {
      return detail::scale_pow2_t(s.total_rate_scaled, 1.0, s.rate_shift);
    } else if (total_uses_centered()) {
      return value(s.total_rate) + detail::scale_pow2_t(s.total_rate_centered, 1.0, s.e_dt);
    } else {
      return s.total_rate;
    }
  };
  [[maybe_unused]] auto add_centered_step = [&](size_t i, T& cum_c) {
    if constexpr (!std::is_same_v<T, double>) {
      T step_t = 0.0;
      if (!eval_special_diff_step(s, i, z[i], step_t)) {
        if (use_factored_step(s, i, z[i])) step_t = s.diff[i] * (z[i] - 0.5 * s.diff[i]);
        else step_t = s.vdrift[i] + s.diff[i] * z[i];
      }
      const double sv = value(step_t);
      if (std::isfinite(sv)) {
        cum_c = cum_c + (step_t - sv);
      } else {
        const T* const vp = detail::effective_vol_ptr(s, i);
        if (vp != nullptr && std::isfinite(z[i]) && std::isfinite(value(*vp)) && s.q_dt > 0.0) {
          // Finite vol & z whose squared step overflowed double (e.g. V = 2^1001 or 2^1023):
          // preserve the exact local vega `sdt * (z_i - vol_i * sdt)` via a zero-primal
          // exponent-separated hop chain so representable weighted vegas (e.g. -2V/3) survive.
          const double vv = value(*vp);
          detail::ExactSum dv_acc;
          detail::add_exact_local_vega_deriv_val(vv, s.sdt_man, s.sdt_exp, z[i], dv_acc);
          const auto ex_dv = dv_acc.exact_expansion();
          if (!ex_dv.is_special && !ex_dv.comp.empty() && ex_dv.comp.back() != 0.0) {
            int eh = 0;
            (void)std::frexp(ex_dv.comp.back(), &eh);
            const int total_exp = ex_dv.shift + eh;
            const double m_dv = dv_acc.value_at_shift(total_exp);
            if (m_dv != 0.0 && total_exp >= -3500 && total_exp <= 3500) {
              cum_c = cum_c + detail::scale_pow2_t<T>(T(*vp - vv), m_dv, total_exp);
            }
          }
        }
      }
    }
  };
  bool extreme_obs = false;
  bool exact_cum_needed = false;
  {
    int e_s_pre = 0;
    (void)std::frexp(value(s.spot), &e_s_pre);
    double cum_d = 0.0;
    double max_abs_cum = 0.0;
    for (size_t i = 0; i < m; ++i) {
      const double step_d = step_inc_val(s, i, z[i]);
      const double prev_cum = cum_d;
      cum_d = prev_cum + step_d;
      const double rem_d = value(s.rem_rate[i]);
      if (std::isnan(cum_d) || std::isnan(rem_d)) return PayoffStatus::NonFiniteAvg;
      const double abs_s = std::fabs(step_d);
      const double abs_c = std::fabs(cum_d);
      if (abs_c > max_abs_cum) max_abs_cum = abs_c;
      if (abs_s > max_abs_cum) max_abs_cum = abs_s;
      if (abs_s > 16.0 || abs_c > 16.0 || std::fabs(rem_d) > 16.0 ||
          (step_d != 0.0 && cum_d == prev_cum) ||
          (prev_cum != 0.0 && cum_d == step_d) ||
          (max_abs_cum > 0.0 && abs_c < 0x1.0p-24 * max_abs_cum)) {
        exact_cum_needed = true;
      }
      const double ex_d = cum_d - rem_d;
      const double obs_log2 = double(e_s_pre) + ex_d * std::numbers::log2e;
      if (!(std::fabs(ex_d) <= 700.0) || obs_log2 < -900.0) {
        extreme_obs = true;
        exact_cum_needed = true;
        break;
      }
    }
    if (exact_cum_needed && !extreme_obs) {
      detail::ExactSum cum_ex_pre;
      detail::ExactSum ex_run_pre = make_neg_total_rate_sum();
      for (size_t i = 0; i < m; ++i) {
        add_step_inc_exact(s, i, z[i], cum_ex_pre);
        double ex_d = 0.0;
        if (have_exact_rates) {
          add_step_inc_exact(s, i, z[i], ex_run_pre);
          ex_run_pre.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
          ex_d = ex_run_pre.value();
        } else {
          const double rem_d = value(s.rem_rate[i]);
          detail::ExactSum ex_sum = cum_ex_pre;
          ex_sum.add(-rem_d);
          ex_d = ex_sum.value();
        }
        if (std::isnan(ex_d)) return PayoffStatus::NonFiniteAvg;
        const double obs_log2 = double(e_s_pre) + ex_d * std::numbers::log2e;
        if (!(std::fabs(ex_d) <= 700.0) || obs_log2 < -900.0) {
          extreme_obs = true;
          break;
        }
      }
    }
  }
  [[maybe_unused]] bool rate_partial_near_tie = false;
  [[maybe_unused]] bool ds_has_mant_exp = false;
  [[maybe_unused]] double ds_man = 0.0;
  [[maybe_unused]] int64_t ds_exp = 0;
  [[maybe_unused]] double m_sm_pre = 0.0;
  [[maybe_unused]] int64_t e_sm_pre = 0;
  [[maybe_unused]] bool fast_rate_band_ok = false;
  [[maybe_unused]] double rate_lo_band = 0.0;
  [[maybe_unused]] double rate_hi_band = 0.0;
  [[maybe_unused]] double spot_over_m = 0.0;
  if constexpr (!std::is_same_v<T, double>) {
    if (strike > 0.0 && m >= 2) {
      const double tr_pre = value(s.total_rate);
      if (std::isfinite(tr_pre) && std::fabs(tr_pre) <= 1e6) {
        int ek_pre = 0;
        const double mk_pre = std::frexp(strike, &ek_pre);
        const int64_t p_tr = static_cast<int64_t>(std::floor(-tr_pre / std::numbers::ln2));
        const double r_tr = (-tr_pre - double(p_tr) * kLn2Hi) - double(p_tr) * kLn2Lo;
        int em_ds = 0;
        ds_man = std::frexp(mk_pre * std::exp(r_tr), &em_ds);
        ds_exp = int64_t(ek_pre) + p_tr + int64_t(em_ds);
        if (std::isfinite(ds_man) && ds_man > 0.0) {
          ds_has_mant_exp = true;
          int e_sp_p = 0, e_m_p = 0;
          const double m_sp_p = std::frexp(value(s.spot), &e_sp_p);
          const double m_m_p = std::frexp(double(m), &e_m_p);
          int e_q_p = 0;
          m_sm_pre = std::frexp(m_sp_p / m_m_p, &e_q_p);
          e_sm_pre = int64_t(e_sp_p) - int64_t(e_m_p) + int64_t(e_q_p);
          if (ds_exp > -900 && ds_exp < 900 && e_sp_p > -900 && e_sp_p < 900) {
            const double ds_pre_est = std::ldexp(ds_man, static_cast<int>(ds_exp));
            if (ds_pre_est > 0.0 && std::isfinite(ds_pre_est)) {
              fast_rate_band_ok = true;
              rate_lo_band = (1.0 - 1e-6) * ds_pre_est;
              rate_hi_band = (1.0 + 1e-6) * ds_pre_est;
              spot_over_m = value(s.spot) / double(m);
            }
          }
        }
      }
    }
  }
  [[maybe_unused]] auto check_prefix_rate_tie = [&](double mean_val, size_t count_i) {
    if (!ds_has_mant_exp || !(mean_val > 0.0) || !std::isfinite(mean_val)) return;
    if (fast_rate_band_ok && mean_val > 0x1.0p-900 && mean_val < 0x1.0p900) {
      const double pk = spot_over_m * mean_val * double(count_i);
      if (pk >= rate_lo_band && pk <= rate_hi_band) rate_partial_near_tie = true;
      return;
    }
    int e_mv = 0, e_c = 0, e_n = 0;
    const double m_mv = std::frexp(mean_val, &e_mv);
    const double m_c = std::frexp(double(count_i), &e_c);
    const double pk_man = std::frexp((m_sm_pre * m_mv) * m_c, &e_n);
    const int64_t pk_exp = e_sm_pre + int64_t(e_mv) + int64_t(e_c) + int64_t(e_n);
    const int64_t ediff = pk_exp - ds_exp;
    if (ediff >= -1 && ediff <= 1) {
      const double pk_rel = std::ldexp(pk_man, static_cast<int>(ediff));
      if (std::fabs(pk_rel - ds_man) <= 1e-6 * std::max(pk_rel, ds_man)) {
        rate_partial_near_tie = true;
      }
    }
  };
  T avg = 0.0;
  if (!extreme_obs && !exact_cum_needed) {
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (detail::obs_loop_probe) *detail::obs_loop_probe = detail::ObsLoopKind::Ordinary;
#endif
    T cum = 0.0;
    T mean = 0.0;
    for (size_t i = 0; i < m; ++i) {
      T sp_step = 0.0;
      if (eval_special_diff_step(s, i, z[i], sp_step)) {
        cum = cum + sp_step;
      } else if (use_factored_step(s, i, z[i])) {
        cum = cum + s.diff[i] * (z[i] - 0.5 * s.diff[i]);
      } else {
        cum = cum + (s.vdrift[i] + s.diff[i] * z[i]);
      }
      if constexpr (!std::is_same_v<T, double>) {
        if (any_manual_rate_aux && (suffix_uses_scaled(i) || suffix_uses_centered(i))) {
          const T rr = suffix_rate_t(i);
          if (i == 0) mean = exp(cum - rr);
          else mean = mean + (exp(cum - rr) - mean) / double(i + 1);
        } else {
          if (i == 0) mean = exp(cum - s.rem_rate[0]);
          else mean = mean + (exp(cum - s.rem_rate[i]) - mean) / double(i + 1);
        }
        if (ds_has_mant_exp && i + 1 < m) check_prefix_rate_tie(value(mean), i + 1);
      } else {
        if (any_manual_rate_aux && suffix_uses_scaled(i)) {
          const double rr = std::ldexp(s.rem_rate_scaled[i], s.rate_shift);
          if (i == 0) mean = exp(cum - rr);
          else mean = mean + (exp(cum - rr) - mean) / double(i + 1);
        } else {
          if (i == 0) mean = exp(cum - s.rem_rate[0]);
          else mean = mean + (exp(cum - s.rem_rate[i]) - mean) / double(i + 1);
        }
      }
    }
    avg = s.spot * mean;
  } else if (!extreme_obs) {
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (detail::obs_loop_probe) *detail::obs_loop_probe = detail::ObsLoopKind::ExactCum;
#endif
    // Preserve low-order cumulative log AND unrounded suffix-rate terms via a single O(m)
    // running ExactSum `ex_run = sum_{k<=i} step_k - sum_{k>i} rate_k*dt` while retaining exact
    // taped derivatives through a zero-primal centered cumulative sum.
    detail::ExactSum cum_ex;
    detail::ExactSum ex_run = make_neg_total_rate_sum();
    [[maybe_unused]] T cum_centered = 0.0;
    T mean = 0.0;
    for (size_t i = 0; i < m; ++i) {
      add_step_inc_exact(s, i, z[i], cum_ex);
      const double cum_exact = cum_ex.value();
      double ex_d = 0.0;
      if (have_exact_rates) {
        add_step_inc_exact(s, i, z[i], ex_run);
        ex_run.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
        ex_d = ex_run.value();
      } else if (suffix_uses_scaled(i) && s.rate_shift >= -3400 && s.rate_shift <= 2400) {
        detail::ExactSum ex_sum = cum_ex;
        ex_sum.add_scaled_product(-value(s.rem_rate_scaled[i]), 1.0, s.rate_shift);
        ex_d = ex_sum.value();
      } else {
        const double rem_d = value(s.rem_rate[i]);
        detail::ExactSum ex_sum = cum_ex;
        ex_sum.add(-rem_d);
        ex_d = ex_sum.value();
      }
      if (!std::isfinite(ex_d)) return PayoffStatus::NonFiniteAvg;
      T ex = ex_d;
      if constexpr (!std::is_same_v<T, double>) {
        add_centered_step(i, cum_centered);
        const double rem_v = value(s.rem_rate[i]);
        if (!suffix_uses_scaled(i) && !suffix_uses_centered(i) && std::isfinite(cum_exact) && std::isfinite(rem_v)) {
          const T ex_raw = (cum_centered + cum_exact) - s.rem_rate[i];
          if (std::isfinite(value(ex_raw)) && value(ex_raw) != ex_d) {
            ex = (ex_raw - value(ex_raw)) + ex_d;
          } else {
            ex = ex_raw;
          }
        } else {
          ex = (cum_centered - suffix_rate_centered(i)) + ex_d;
        }
      }
      if (i == 0) mean = exp(ex);
      else mean = mean + (exp(ex) - mean) / double(i + 1);
      if constexpr (!std::is_same_v<T, double>) {
        if (ds_has_mant_exp && i + 1 < m) check_prefix_rate_tie(value(mean), i + 1);
      }
    }
    avg = s.spot * mean;
  } else {
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (detail::obs_loop_probe) *detail::obs_loop_probe = detail::ObsLoopKind::ExtremeObs;
#endif
    // Carry mantissa and integer binary exponent separately through multiplication and averaging:
    // normalize spot via two safe power-of-two halves (so even spot == denorm_min(), e_s = -1073,
    // never overflows ldexp(1.0, -e_s)), reduce each observation to q_i in [8, 16) * 2^p_i so
    // neither exp() nor reverse adjoints can prematurely overflow, align at p_max, divide by the
    // normalized step count, and unscale in <= 512-bit steps. Any observation omitted from the
    // rounded primal sum retains its representable derivative via a zero-primal centered bridge.
    int e_s = 0;
    [[maybe_unused]] const double m_s = std::frexp(value(s.spot), &e_s);
    const int e_s_half = e_s / 2;
    const int e_s_rem = e_s - e_s_half;
    const T s_mid = s.spot * std::ldexp(1.0, -e_s_half);
    const T s_norm = s_mid * std::ldexp(1.0, -e_s_rem);
    std::vector<T> qs;
    std::vector<int> ps;
    std::vector<size_t> obs_idx;
    qs.reserve(m);
    ps.reserve(m);
    obs_idx.reserve(m);
    int p_max = std::numeric_limits<int>::min();
    [[maybe_unused]] double pref_rel_ds = 0.0;
    [[maybe_unused]] bool pref_rel_overflow = false;
    detail::ExactSum cum_ex;
    detail::ExactSum ex_run = make_neg_total_rate_sum();
    [[maybe_unused]] T cum_centered = 0.0;
    for (size_t i = 0; i < m; ++i) {
      add_step_inc_exact(s, i, z[i], cum_ex);
      const double cum_exact = cum_ex.value();
      if constexpr (!std::is_same_v<T, double>) {
        add_centered_step(i, cum_centered);
      }
      double ex_d = 0.0;
      if (have_exact_rates) {
        add_step_inc_exact(s, i, z[i], ex_run);
        ex_run.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
        ex_d = ex_run.value();
      } else if (suffix_uses_scaled(i) && s.rate_shift >= -3400 && s.rate_shift <= 2400) {
        const double rem_sd = value(s.rem_rate_scaled[i]);
        if (std::isnan(cum_exact) || std::isnan(rem_sd)) return PayoffStatus::NonFiniteAvg;
        detail::ExactSum ex_sum = cum_ex;
        ex_sum.add_scaled_product(-rem_sd, 1.0, s.rate_shift);
        ex_d = ex_sum.value();
      } else {
        const double rem_d = value(s.rem_rate[i]);
        if (std::isnan(cum_exact) || std::isnan(rem_d)) return PayoffStatus::NonFiniteAvg;
        detail::ExactSum ex_sum = cum_ex;
        ex_sum.add(-rem_d);
        ex_d = ex_sum.value();
      }
      if (std::isnan(ex_d) || ex_d > 1e6) return PayoffStatus::NonFiniteAvg;
      if constexpr (!std::is_same_v<T, double>) {
        if (ds_has_mant_exp && !pref_rel_overflow && i + 1 < m && ex_d >= -1e6) {
          const int64_t p_ex = static_cast<int64_t>(std::floor(ex_d / std::numbers::ln2));
          const double r_ex = (ex_d - double(p_ex) * kLn2Hi) - double(p_ex) * kLn2Lo;
          const int64_t rel_e = e_sm_pre - ds_exp + p_ex;
          if (rel_e > 100) {
            pref_rel_overflow = true;
          } else if (rel_e >= -100) {
            pref_rel_ds += std::ldexp(m_sm_pre * std::exp(r_ex), static_cast<int>(rel_e));
            if (std::fabs(pref_rel_ds - ds_man) <= 1e-6 * std::max(pref_rel_ds, ds_man)) {
              rate_partial_near_tie = true;
            }
          }
        }
      }
      if (ex_d < -1e6) continue;  // unambiguously underflows to 0.0 (including rem_rate == +inf)
      T cum_used = cum_exact;
      T ex = ex_d;
      if constexpr (!std::is_same_v<T, double>) {
        cum_used = std::isfinite(cum_exact) ? (cum_centered + cum_exact) : T(cum_exact);
        const double rem_v = value(s.rem_rate[i]);
        if (!suffix_uses_scaled(i) && !suffix_uses_centered(i) && std::isfinite(cum_exact) && std::isfinite(rem_v)) {
          const T ex_raw = cum_used - s.rem_rate[i];
          if (std::isfinite(value(ex_raw)) && value(ex_raw) != ex_d) {
            ex = (ex_raw - value(ex_raw)) + ex_d;
          } else {
            ex = ex_raw;
          }
        } else {
          ex = (cum_centered - suffix_rate_centered(i)) + ex_d;
        }
      }
      int p_i = 0;
      T q_i = 0.0;
      if (std::fabs(ex_d) <= 16.0) {
        // Exact power-of-two scaling (no ln(2) rounding): preserves exact 50.0 / 24.0 / 40.0
        // on normal steps such as ex == 0 while keeping p_i <= 1020 even at spot == DBL_MAX.
        p_i = e_s - 4;
        q_i = (s_norm * 16.0) * exp(ex);
      } else {
        const double arg_d = ex_d + double(e_s) * kLn2Hi + double(e_s) * kLn2Lo;
        if (!std::isfinite(arg_d) || arg_d > 1e6) return PayoffStatus::NonFiniteAvg;
        if (arg_d < -1e6) continue;
        p_i = static_cast<int>(std::floor(arg_d / std::numbers::ln2)) - 4;
        const int shift_i = e_s - p_i;
        q_i = s_norm * exp((ex + double(shift_i) * kLn2Hi) + double(shift_i) * kLn2Lo);
      }
      qs.push_back(q_i);
      ps.push_back(p_i);
      obs_idx.push_back(i);
      if (p_i > p_max) p_max = p_i;
    }
    if (qs.empty()) {
      avg = 0.0;
    } else {
      int e_m_adj = 0;
      const double m_norm = std::frexp(double(m), &e_m_adj);  // m = m_norm * 2^e_m_adj, m_norm in [0.5, 1)
      const int p_final = p_max - e_m_adj;
      if (p_final > 1030) return PayoffStatus::NonFiniteAvg;
      if constexpr (!std::is_same_v<T, double>) {
        T dropped_bridge = 0.0;
        bool has_dropped_bridge = false;
        // Accumulate bridged (underflowing / primal-omitted) observations using ExactScaledPos
        // (base-2^64 integer limb map) BEFORE rounding each input's sensitivity, so representable
        // sums across multiple steps (including 1 + 4*2^-54 in either order and m=4, spot=denorm_min() -> -d)
        // never drop low-order addition residuals or underflow per observation.
        T sum_scaled = 0.0;
        bool has_scaled = false;
        bool has_any_bridged = false;
        std::vector<double> bridged_q;
        std::vector<int> bridged_p;
        for (size_t j = 0; j < qs.size(); ++j) {
          const int obs_exp = ps[j] - e_m_adj;
          const int dp = ps[j] - p_max;  // <= 0
          if (obs_exp < -900 || dp < -900) {
            if (!has_any_bridged) {
              bridged_q.assign(m, 0.0);
              bridged_p.assign(m, 0);
              has_any_bridged = true;
            }
            const size_t oi = obs_idx[j];
            bridged_q[oi] = value(qs[j]);
            bridged_p[oi] = ps[j];
            continue;
          }
          has_scaled = true;
          if (dp < -512) {
            const int h1 = dp / 2;
            const T t1 = qs[j] * std::ldexp(1.0, h1);
            sum_scaled = sum_scaled + t1 * std::ldexp(1.0, dp - h1);
          } else {
            sum_scaled = sum_scaled + qs[j] * std::ldexp(1.0, dp);
          }
        }
        double primal_under = 0.0;
        if (has_any_bridged) {
          // 1. Forward prefix pass: exact base-2^64 integer limb-map (`ExactScaledPos`)
          //    accumulation for primal_under, spot delta, and rate[k] rho (k = 1..m-1, obs i < k).
#ifdef QC_MC_INTERNAL_TEST_HOOKS
          if (detail::dropped_rate_bridge_probe) {
            if (eff_rate == &s.rate) *detail::dropped_rate_bridge_probe = detail::DroppedRateBridgeKind::PublicRate;
            else if (eff_rate != nullptr) *detail::dropped_rate_bridge_probe = detail::DroppedRateBridgeKind::OriginalRate;
            else *detail::dropped_rate_bridge_probe = detail::DroppedRateBridgeKind::ManualSuffix;
          }
#endif
          // Unified per-handle signed base-2^64 limb-map accumulation across ALL dropped-bridge
          // inputs (rate, manual suffix centered/uncentered, spot if aliased, vol, vdrift, diff)
          // so any handle shared across multiple roles combines unrounded before one final rounding.
          struct SignedHandleGroup {
            const T* handle_ptr = nullptr;
            detail::ExactScaledPos pos;
            detail::ExactScaledPos neg;
          };
          std::unordered_map<uint64_t, size_t> bridge_slot;
          std::vector<SignedHandleGroup> bridge_groups;
          bridge_slot.reserve(2 * m + 1);
          bridge_groups.reserve(2 * m + 1);
          auto get_bridge_group = [&](const T* hptr) -> SignedHandleGroup* {
            const uint64_t hid = aad::handle_id(*hptr);
            if (hid == 0ull) return nullptr;
            auto [it, inserted] = bridge_slot.emplace(hid, bridge_groups.size());
            if (inserted) {
              SignedHandleGroup g;
              g.handle_ptr = hptr;
              bridge_groups.push_back(std::move(g));
            }
            return &bridge_groups[it->second];
          };
          auto add_bridge_term = [&](const T* hptr, const detail::ExactScaledPos& base_acc,
                                     double coeff_val, int64_t coeff_shift) -> bool {
            if (!std::isfinite(coeff_val)) return false;
            if (coeff_val == 0.0 || base_acc.empty()) return true;
            SignedHandleGroup* g = get_bridge_group(hptr);
            if (g == nullptr) return true;
            if (coeff_val > 0.0) g->pos.add_scaled_from(base_acc, coeff_val, coeff_shift);
            else g->neg.add_scaled_from(base_acc, -coeff_val, coeff_shift);
            return !g->pos.has_nonfinite && !g->neg.has_nonfinite;
          };
          auto add_bridge_obs = [&](const T* hptr, double obs_q, int64_t obs_p, bool positive) -> bool {
            if (!(obs_q > 0.0)) return true;
            SignedHandleGroup* g = get_bridge_group(hptr);
            if (g == nullptr) return true;
            if (positive) g->pos.add(obs_q, obs_p);
            else g->neg.add(obs_q, obs_p);
            return !g->pos.has_nonfinite && !g->neg.has_nonfinite;
          };
          auto add_exact_sum_terms = [&](const T* hptr, const detail::ExactScaledPos& base_acc,
                                         const detail::ExactSum& dv_acc) -> bool {
            if (dv_acc.indeterminate || dv_acc.has_pos_inf || dv_acc.has_neg_inf) return false;
            for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
              const auto bc = dv_acc.buckets[b].compress();
              const int64_t sh = static_cast<int64_t>(detail::ExactSum::kShifts[b]);
              for (double cv : bc) {
                if (cv != 0.0 && !add_bridge_term(hptr, base_acc, cv, sh)) return false;
              }
            }
            return true;
          };
          // 1. Forward prefix pass: exact primal_under and rate / manual-suffix contributions.
          detail::ExactScaledPos pref_acc;
          if (eff_rate != nullptr) {
            for (size_t i = 0; i < m; ++i) {
              if (i > 0 && !pref_acc.empty()) {
                if (!add_bridge_term(&(*eff_rate)[i], pref_acc, -s.q_dt, int64_t(s.e_dt)))
                  return PayoffStatus::NonFiniteAvg;
              }
              if (bridged_q[i] > 0.0) pref_acc.add(bridged_q[i], bridged_p[i]);
            }
          } else {
            for (size_t i = 0; i < m; ++i) {
              if (bridged_q[i] > 0.0) {
                pref_acc.add(bridged_q[i], bridged_p[i]);
                if (i + 1 < m) {
                  const bool use_sc = suffix_uses_scaled(i);
                  const bool use_c = !use_sc && suffix_uses_centered(i);
                  const T& h_i = use_sc ? s.rem_rate_scaled[i] : (use_c ? s.rem_rate_centered[i] : s.rem_rate[i]);
                  if (use_c || std::isfinite(value(h_i))) {
                    const int64_t sh = use_sc ? int64_t(s.rate_shift) : (use_c ? int64_t(s.e_dt) : int64_t(0));
                    if (!add_bridge_obs(&h_i, bridged_q[i], int64_t(bridged_p[i]) + sh, false))
                      return PayoffStatus::NonFiniteAvg;
                  }
                }
              }
            }
          }
          // 2. Backward suffix pass: vol / vdrift / diff contributions into the same per-handle map.
          {
            detail::ExactScaledPos suff_acc;
            for (size_t step = 0; step < m; ++step) {
              const size_t k = (m - 1) - step;
              if (bridged_q[k] > 0.0) suff_acc.add(bridged_q[k], bridged_p[k]);
              if (suff_acc.empty()) continue;
              const double zk = z[k];
              if (!std::isfinite(zk)) return PayoffStatus::NonFiniteAvg;
              const T* const vp = detail::effective_vol_ptr(s, k);
              if (vp != nullptr) {
                const double vk = value(*vp);
                if (!std::isfinite(vk)) return PayoffStatus::NonFiniteAvg;
                if (aad::handle_id(*vp) == 0ull) continue;
                // Exact unrounded local derivative `sdt * (z_k - vol_k * sdt)` matching the primal step.
                detail::ExactSum dv_acc;
                detail::add_exact_local_vega_deriv_val(vk, s.sdt_man, s.sdt_exp, zk, dv_acc);
                if (!add_exact_sum_terms(vp, suff_acc, dv_acc)) return PayoffStatus::NonFiniteAvg;
              } else {
                const double df = value(s.diff[k]);
                const double vd = value(s.vdrift[k]);
                if (!std::isfinite(df)) return PayoffStatus::NonFiniteAvg;
                // Differentiate strictly the primal branch actually executed by `step_inc_val`:
                // factored `df * (zk - 0.5 * df)` vs unfactored `vdrift + df * zk`.
                if (detail::use_factored_step(s, k, zk)) {
                  if (aad::handle_id(s.diff[k]) == 0ull) continue;
                  detail::ExactSum dd_acc;
                  dd_acc.add(zk);
                  dd_acc.add(-df);
                  if (!add_exact_sum_terms(&s.diff[k], suff_acc, dd_acc)) return PayoffStatus::NonFiniteAvg;
                } else {
                  if (std::isfinite(vd) && aad::handle_id(s.vdrift[k]) != 0ull) {
                    if (!add_bridge_term(&s.vdrift[k], suff_acc, 1.0, 0)) return PayoffStatus::NonFiniteAvg;
                  }
                  if (zk != 0.0 && aad::handle_id(s.diff[k]) != 0ull) {
                    if (!add_bridge_term(&s.diff[k], suff_acc, zk, 0)) return PayoffStatus::NonFiniteAvg;
                  }
                }
              }
            }
          }
          // 3. Primal underflow sum & spot handle registration (always rounded with exact common
          //    denominator `m * spot` in step 4 so aliased spot never pre-rounds `1/m_s`).
          const uint64_t spot_hid = aad::handle_id(s.spot);
          const bool have_spot_bridge = (!pref_acc.empty() && spot_hid != 0ull);
          if (!pref_acc.empty()) {
            if (!pref_acc.div_u64_pow2_to_double(static_cast<uint64_t>(m), 1.0, 0, primal_under))
              return PayoffStatus::NonFiniteAvg;
            if (have_spot_bridge) (void)get_bridge_group(&s.spot);
          }
          // 4. Single final gap-free signed difference, exact common-denominator division, and
          //    single IEEE-754 rounding per unique active handle (O(#limbs), O(1) borrow space).
          const uint64_t sig_s = static_cast<uint64_t>(std::ldexp(m_s, 53));
          uint64_t ms_d_hi = 0ull, ms_d_lo = 0ull;
          detail::ExactScaledPos::mul64_u128(static_cast<uint64_t>(m), sig_s, ms_d_hi, ms_d_lo);
          for (const auto& g : bridge_groups) {
            int sgn = 0;
            double d_mag = 0.0;
            const uint64_t ghid = aad::handle_id(*g.handle_ptr);
            if (have_spot_bridge && ghid == spot_hid) {
              // Exact common denominator `m * spot = m * sig_s * 2^(e_s - 53)`:
              //   num = pref_acc + (g.pos - g.neg) * spot
              detail::ExactScaledPos num_pos = pref_acc;
              num_pos.add_scaled_from(g.pos, value(s.spot), 0);
              detail::ExactScaledPos num_neg;
              num_neg.add_scaled_from(g.neg, value(s.spot), 0);
              if (!detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                      num_pos, num_neg, ms_d_hi, ms_d_lo, 53 - int64_t(e_s), sgn, d_mag))
                return PayoffStatus::NonFiniteAvg;
            } else {
              if (!detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                      g.pos, g.neg, 0ull, static_cast<uint64_t>(m), 0, sgn, d_mag))
                return PayoffStatus::NonFiniteAvg;
            }
            if (sgn == 0 || d_mag == 0.0) continue;
            const T& h = *g.handle_ptr;
            const double hv = value(h);
            if (!std::isfinite(hv)) return PayoffStatus::NonFiniteAvg;
            const double coeff = (sgn > 0) ? d_mag : -d_mag;
            const T dh = (hv == 0.0) ? h : (h - hv);
            dropped_bridge = dropped_bridge + coeff * dh;
            has_dropped_bridge = true;
          }
        }
        if (!has_scaled) {
          avg = has_dropped_bridge ? (primal_under + dropped_bridge) : T(primal_under);
        } else {
          T acc = sum_scaled / m_norm;
          int rem_p = p_final;
          while (rem_p > 512) { acc = acc * std::ldexp(1.0, 512); rem_p -= 512; }
          while (rem_p < -512) { acc = acc * std::ldexp(1.0, -512); rem_p += 512; }
          if (rem_p != 0) acc = acc * std::ldexp(1.0, rem_p);
          if (primal_under != 0.0) acc = acc + primal_under;
          avg = has_dropped_bridge ? (acc + dropped_bridge) : acc;
        }
      } else {
        T sum_scaled = 0.0;
        for (size_t j = 0; j < qs.size(); ++j) {
          const int dp = ps[j] - p_max;  // <= 0
          if (dp < -1075) continue;
          if (dp < -512) {
            const int h1 = dp / 2;
            const T t1 = qs[j] * std::ldexp(1.0, h1);
            sum_scaled = sum_scaled + t1 * std::ldexp(1.0, dp - h1);
          } else {
            sum_scaled = sum_scaled + qs[j] * std::ldexp(1.0, dp);
          }
        }
        if (p_final < -1600) {
          avg = 0.0;
        } else {
          T acc = sum_scaled / m_norm;
          int rem_p = p_final;
          while (rem_p > 512) { acc = acc * std::ldexp(1.0, 512); rem_p -= 512; }
          while (rem_p < -512) { acc = acc * std::ldexp(1.0, -512); rem_p += 512; }
          if (rem_p != 0) acc = acc * std::ldexp(1.0, rem_p);
          avg = acc;
        }
      }
    }
  }
  if (!std::isfinite(value(avg))) return PayoffStatus::NonFiniteAvg;
  // Shared unit-frame ExactSum assembly for `sum_i spot*exp(cum_i - rem_rate_i) - [m*strike*exp(-total_r)]`.
  // Handles:
  //   (1) zero-strike and truly infinite +total_rate subnormal rounding (preserving tiny nonzero
  //       negative exponents such as vol[0]=denorm_min() -> g=-d^2/2 alongside omitted positive tails);
  //   (2) finite ExactSum total_rate overflowing binary64 to +inf (e.g. T=4, rate={DBL_MAX,0} -> 2*DBL_MAX),
  //       comparing the omitted strike against omitted observations on the exact relative log scale;
  //   (3) unambiguous_itm or non-cancelling tie-block payoffs (disc_strike <= 2^-100 * avg), with
  //       certified error-bounded full-linear + exact integer-scaled degree-8 (refined to degree-16)
  //       Taylor + 106-bit double-double exp comparison of all omitted terms.
  auto try_direct_unit_diff = [&](bool has_strike, bool strike_forced_sub_neg, double neg_tr_val,
                                  double& out_val, bool& uncertified_midpoint) -> bool {
    uncertified_midpoint = false;
    constexpr double kDirectFact8 = 40320.0;
    constexpr double kDirectTaylor8[9] = {40320.0, 40320.0, 20160.0, 6720.0, 1680.0, 336.0, 56.0, 8.0, 1.0};
    if (!(value(s.spot) > 0.0) || m > (1ull << 37)) return false;
    int e_sp0 = 0;
    const double m_sp0 = std::frexp(value(s.spot), &e_sp0);
    int e_k0 = 0;
    const double m_k0 = has_strike ? std::frexp(strike, &e_k0) : 0.0;
    const int e_ratio0 = e_sp0 - e_k0;
    const double tr_raw = value(s.total_rate);
    std::vector<detail::ExactSum> rem_u;
    if (have_exact_rates) {
      rem_u.resize(m);
      detail::ExactSum ra;
      for (size_t step = m; step-- > 0;) {
        rem_u[step] = ra;
        ra.add_scaled_product(value((*eff_rate)[step]), s.q_dt, s.e_dt);
      }
    }
    // 8! (= 40320)-scaled exact sum & outward error bound so Taylor terms k=0..8 have EXACT
    // integer multipliers with zero rational-coefficient rounding error.
    detail::ExactSum direct_sum;
    detail::ExactSum direct_err;
    detail::ExactSum cum_u;
    detail::ExactSum pref_r_u;
    std::vector<detail::ExactSum> omitted_pos;
    std::vector<detail::ExactSum> omitted_pos_g;
    struct SubDevTerm {
      detail::ExactSum arg;
      double coeff_a;
      double coeff_b;
      int coeff_e;
      int sign_mul;
    };
    struct SubLinTerm {
      double cm_hi;
      double cm_lo;
      double mv;
      int64_t exp;
      int sign_mul;
    };
    struct SubQuadTerm {
      detail::ExactSum arg;
      double cm_hi;
      double cm_lo;
      int64_t e_coeff_tot;
      int64_t lead_e;
      int sign_mul;
    };
    std::vector<SubDevTerm> sub_dev_terms;
    std::vector<SubLinTerm> sub_lin_terms;
    std::vector<SubQuadTerm> sub_quad_terms;
    std::vector<int64_t> sub_rem_err_exps;
    bool has_sub_rem_err = false;
    int64_t max_sub_rem_err_exp = -1000000;
    bool has_sub_pos_log = false;
    double max_sub_pos_log2 = -std::numeric_limits<double>::infinity();
    bool has_sub_neg_log = false;
    double max_sub_neg_log2 = -std::numeric_limits<double>::infinity();
    bool has_sub_dev_pos = false;
    double max_sub_dev_pos_log2 = -std::numeric_limits<double>::infinity();
    size_t cnt_sub_dev_pos = 0;
    bool has_sub_dev_neg = false;
    double max_sub_dev_neg_log2 = -std::numeric_limits<double>::infinity();
    size_t cnt_sub_dev_neg = 0;
    double max_omitted_pos_log2 = -std::numeric_limits<double>::infinity();
    bool all_ok = true;
    auto add_direct_scaled = [&](double c_int, double m_fac, double v, int sh, int sign_mul) {
      const double cm_hi = c_int * m_fac;
      const double cm_lo = std::fma(c_int, m_fac, -cm_hi);
      direct_sum.add_scaled_product(double(sign_mul) * cm_hi, v, sh);
      if (cm_lo != 0.0) direct_sum.add_scaled_product(double(sign_mul) * cm_lo, v, sh);
    };
    auto add_direct_err_pow2 = [&](double coeff, int64_t exp2) {
      const int64_t clamped = (exp2 < -3450) ? -3450 : exp2;
      if (clamped <= 2500) direct_err.add_scaled_product(coeff, 1.0, static_cast<int>(clamped));
      else direct_err.add(std::numeric_limits<double>::infinity());
    };
    auto record_sub_rem_err = [&](int64_t unscaled_exp2) {
      sub_rem_err_exps.push_back(unscaled_exp2);
      if (!has_sub_rem_err || unscaled_exp2 > max_sub_rem_err_exp) max_sub_rem_err_exp = unscaled_exp2;
      has_sub_rem_err = true;
    };
    auto note_sub_log = [&](int sign, double log2_mag) {
      if (sign > 0) {
        if (!has_sub_pos_log || log2_mag > max_sub_pos_log2) max_sub_pos_log2 = log2_mag;
        has_sub_pos_log = true;
      } else if (sign < 0) {
        if (!has_sub_neg_log || log2_mag > max_sub_neg_log2) max_sub_neg_log2 = log2_mag;
        has_sub_neg_log = true;
      }
    };
    auto note_sub_dev = [&](int sign, double log2_mag) {
      note_sub_log(sign, log2_mag);
      if (sign > 0) {
        ++cnt_sub_dev_pos;
        if (!has_sub_dev_pos || log2_mag > max_sub_dev_pos_log2) max_sub_dev_pos_log2 = log2_mag;
        has_sub_dev_pos = true;
      } else if (sign < 0) {
        ++cnt_sub_dev_neg;
        if (!has_sub_dev_neg || log2_mag > max_sub_dev_neg_log2) max_sub_dev_neg_log2 = log2_mag;
        has_sub_dev_neg = true;
      }
    };
    auto add_tiny_exp_dev = [&](const detail::ExactSum& ex_arg, double coeff_a, double coeff_b,
                                int coeff_e, int sign_mul) {
      const auto exa = ex_arg.exact_expansion();
      if (exa.is_special || exa.comp.empty() || exa.comp.back() == 0.0) return;
      const double cm_hi = coeff_a * coeff_b;
      const double cm_lo = std::fma(coeff_a, coeff_b, -cm_hi);
      if (!(cm_hi > 0.0) || !std::isfinite(cm_hi)) { all_ok = false; return; }
      int e_cm = 0;
      const double m_cm = std::frexp(cm_hi, &e_cm);
      const int64_t e_coeff_tot = int64_t(coeff_e) + int64_t(e_cm);
      int eh = 0;
      (void)std::frexp(exa.comp.back(), &eh);
      const int64_t lead_e = int64_t(exa.shift) + int64_t(eh);
      const double g_norm = ex_arg.value_at_shift(lead_e);
      const int gs = ex_arg.exact_sign();
      const int64_t e_dev = e_coeff_tot + lead_e;
      if (e_dev > -3400 && e_dev < 2400) {
        const double cm_hi_norm = std::ldexp(cm_hi, -e_cm);
        const double cm_lo_norm = std::ldexp(cm_lo, -e_cm);
        // k = 1: exact 8!-scaled linear expansion into direct_sum, or exact SubLinTerm below -3400.
        const double c1 = kDirectTaylor8[1] * coeff_a;
        const double t1_hi = c1 * coeff_b;
        const double t1_lo = std::fma(c1, coeff_b, -t1_hi);
        int e_t1 = 0;
        (void)std::frexp(t1_hi, &e_t1);
        const double t1_hi_n = std::ldexp(t1_hi, -e_t1);
        const double t1_lo_n = std::ldexp(t1_lo, -e_t1);
        for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
          if (ex_arg.buckets[b].e.empty()) continue;
          const int64_t bsh_u = int64_t(detail::ExactSum::kShifts[b]) + e_coeff_tot;
          const int64_t bsh_s = int64_t(detail::ExactSum::kShifts[b]) + int64_t(coeff_e) + int64_t(e_t1);
          for (double v : ex_arg.buckets[b].e) {
            if (v == 0.0) continue;
            int ev = 0;
            const double mv = std::frexp(v, &ev);
            const int64_t tot_u = bsh_u + int64_t(ev);
            const int64_t tot_s = bsh_s + int64_t(ev);
            if (tot_u > -3400 && tot_s < 2400) {
              direct_sum.add_scaled_product(double(sign_mul) * t1_hi_n, mv, static_cast<int>(tot_s));
              if (t1_lo_n != 0.0) {
                direct_sum.add_scaled_product(double(sign_mul) * t1_lo_n, mv, static_cast<int>(tot_s));
              }
            } else if (tot_u <= -3400) {
              sub_lin_terms.push_back(SubLinTerm{cm_hi_norm, cm_lo_norm, mv, tot_u, sign_mul});
              note_sub_dev(sign_mul * (v > 0.0 ? 1 : -1),
                           double(tot_u) + std::log2(m_cm * std::fabs(mv)));
            } else {
              all_ok = false;
              return;
            }
          }
        }
        // k = 2..8: exact 8!-scaled Taylor powers via bounded exact expansion multiplication, with
        // certified outward enclosure of both product truncation error and k >= 9 Taylor remainder.
        const int64_t e_sq = e_coeff_tot + 2 * lead_e;
        if (g_norm != 0.0) {
          if (e_sq <= -3400) {
            sub_quad_terms.push_back(SubQuadTerm{ex_arg, cm_hi_norm, cm_lo_norm, e_coeff_tot, lead_e, sign_mul});
            note_sub_dev(sign_mul,
                         double(e_coeff_tot) + std::log2(0.5 * m_cm) + 2.0 * (double(lead_e) + std::log2(std::fabs(g_norm))));
          } else {
            detail::ExactSum pow_k = ex_arg;
            bool broke_below = false;
            for (int k = 2; k <= 8; ++k) {
              detail::ExactSum next_pow;
              bool mul_err = false;
              int64_t mul_err_e = -10000;
              detail::exact_sum_mul_bounded(pow_k, ex_arg, 8, next_pow, mul_err, mul_err_e);
              pow_k = std::move(next_pow);
              const double ck = kDirectTaylor8[k] * coeff_a;
              const double tk_hi = ck * coeff_b;
              const double tk_lo = std::fma(ck, coeff_b, -tk_hi);
              int e_tk = 0;
              (void)std::frexp(tk_hi, &e_tk);
              const double tk_hi_n = std::ldexp(tk_hi, -e_tk);
              const double tk_lo_n = std::ldexp(tk_lo, -e_tk);
              if (mul_err) {
                const int64_t merr_u = e_coeff_tot + mul_err_e;
                if (merr_u > -3400) {
                  add_direct_err_pow2(1.0, int64_t(coeff_e) + int64_t(e_tk) + mul_err_e + 1);
                } else {
                  record_sub_rem_err(merr_u + 1);
                }
              }
              const auto pex = pow_k.exact_expansion();
              if (pex.is_special) { all_ok = false; return; }
              if (pex.comp.empty() || pex.comp.back() == 0.0) { broke_below = true; break; }
              int ehp = 0;
              (void)std::frexp(pex.comp.back(), &ehp);
              const int64_t lead_p = int64_t(pex.shift) + int64_t(ehp);
              const int64_t term_u = e_coeff_tot + lead_p;
              if (term_u <= -3400) {
                // Enclose this term and all higher powers (geometric ratio |g| < 2^-40):
                record_sub_rem_err(term_u + 2);
                broke_below = true;
                break;
              }
              for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                if (pow_k.buckets[b].e.empty()) continue;
                const int64_t bsh_u = int64_t(detail::ExactSum::kShifts[b]) + e_coeff_tot;
                const int64_t bsh_s = int64_t(detail::ExactSum::kShifts[b]) + int64_t(coeff_e) + int64_t(e_tk);
                for (double v : pow_k.buckets[b].e) {
                  if (v == 0.0) continue;
                  int ev = 0;
                  const double mv = std::frexp(v, &ev);
                  const int64_t tot_u = bsh_u + int64_t(ev);
                  const int64_t tot_s = bsh_s + int64_t(ev);
                  if (tot_s >= 2400) { all_ok = false; return; }
                  if (tot_u <= -3400) {
                    record_sub_rem_err(tot_u + 2);
                  } else {
                    direct_sum.add_scaled_product(double(sign_mul) * tk_hi_n, mv, static_cast<int>(tot_s));
                    if (tk_lo_n != 0.0) {
                      direct_sum.add_scaled_product(double(sign_mul) * tk_lo_n, mv, static_cast<int>(tot_s));
                    }
                  }
                }
              }
            }
            if (!broke_below) {
              // Certified k >= 9 Taylor remainder bound for |g| < 2^-40:
              //   8! * |coeff| * sum_{k>=9} |g|^k / k! <= (2/9) * |coeff| * |g|^9 < m_cm * 2^(e_coeff_tot + 9*lead_e).
              const int64_t rem_u = e_coeff_tot + 9 * lead_e - 15;
              if (rem_u > -3400) {
                add_direct_err_pow2(m_cm, e_coeff_tot + 9 * lead_e);
              } else {
                record_sub_rem_err(rem_u + 1);
              }
            }
          }
        }
      } else if (e_dev <= -3400 && gs != 0 && g_norm != 0.0) {
        sub_dev_terms.push_back(SubDevTerm{ex_arg, coeff_a, coeff_b, coeff_e, sign_mul});
        const double l2 = double(e_coeff_tot) + std::log2(m_cm) + double(lead_e) + std::log2(std::fabs(g_norm));
        note_sub_dev(sign_mul * gs, l2);
      }
    };
    for (size_t i = 0; i < m; ++i) {
      if (!add_step_inc_exact(s, i, z[i], cum_u)) {
        if (cum_u.exact_sign() < 0) continue;
        all_ok = false;
        break;
      }
      if (have_exact_rates) {
        pref_r_u.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
      } else if (std::isfinite(tr_raw) || total_uses_scaled()) {
        if (!add_step_rate_delta_exact(i, true, pref_r_u)) {
          all_ok = false;
          break;
        }
      }
      detail::ExactSum g_acc = cum_u;
      if (have_exact_rates) {
        for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
          for (double v : rem_u[i].buckets[b].e) {
            if (v != 0.0) g_acc.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
          }
        }
      } else if (suffix_uses_scaled(i)) {
        if (s.rate_shift < -3400 || s.rate_shift > 2400) { all_ok = false; break; }
        g_acc.add_scaled_product(-value(s.rem_rate_scaled[i]), 1.0, s.rate_shift);
      } else {
        g_acc.add(-value(s.rem_rate[i]));
      }
      const auto ge = g_acc.exact_expansion();
      if (ge.is_special) {
        if (std::isnan(ge.special) || ge.special > 0.0) { all_ok = false; break; }
        continue;
      }
      const double gi = g_acc.value();
      if (std::isnan(gi) || gi > 1e6) { all_ok = false; break; }
      auto record_omitted_pos = [&]() {
        detail::ExactSum d_ex = cum_u;
        d_ex.merge_from(pref_r_u);
        omitted_pos.push_back(std::move(d_ex));
        omitted_pos_g.push_back(g_acc);
        const double obs_l2 = std::isfinite(gi)
                                  ? (double(e_sp0) + std::log2(m_sp0) + gi / std::numbers::ln2)
                                  : -std::numeric_limits<double>::infinity();
        if (obs_l2 > max_omitted_pos_log2) max_omitted_pos_log2 = obs_l2;
        note_sub_log(1, obs_l2);
      };
      if (std::fabs(gi) < 0x1.0p-40) {
        add_direct_scaled(kDirectFact8, m_sp0, 1.0, e_sp0, 1);
        add_tiny_exp_dev(g_acc, 1.0, m_sp0, e_sp0, 1);
        if (!all_ok) break;
      } else if (gi < -1e6) {
        record_omitted_pos();
      } else {
        const double obs_log2 = double(e_sp0) + gi / std::numbers::ln2;
        if (!std::isfinite(obs_log2) || obs_log2 >= 2380.0) { all_ok = false; break; }
        if (obs_log2 > -3400.0) {
          double eh = 0.0, el = 0.0;
          int ep = 0;
          if (!detail::dd_exp_exact_sum(g_acc, eh, el, ep)) { all_ok = false; break; }
          const int64_t sh = int64_t(e_sp0) + int64_t(ep);
          if (sh >= 2380) { all_ok = false; break; }
          if (sh <= -3400) {
            record_omitted_pos();
          } else {
            add_direct_scaled(kDirectFact8, m_sp0, eh, static_cast<int>(sh), 1);
            if (el != 0.0) add_direct_scaled(kDirectFact8, m_sp0, el, static_cast<int>(sh), 1);
            add_direct_err_pow2(kDirectFact8 * m_sp0, detail::dd_exp_err_exp_ub(sh, std::fabs(gi)));
          }
        } else {
          record_omitted_pos();
        }
      }
    }
    if (!all_ok) return false;
    bool has_sub_neg_strike = false;
    if (has_strike) {
      if (strike_forced_sub_neg) {
        has_sub_neg_strike = true;
      } else if (neg_tr_val > 1e6) {
        return false;
      } else if (neg_tr_val < -1e6) {
        has_sub_neg_strike = true;
      } else {
        const double k_log2 = double(e_k0) + std::log2(double(m)) + neg_tr_val / std::numbers::ln2;
        if (!std::isfinite(k_log2) || k_log2 >= 2380.0) return false;
        if (std::fabs(neg_tr_val) < 0x1.0p-40) {
          add_direct_scaled(kDirectFact8 * double(m), m_k0, 1.0, e_k0, -1);
          if (have_exact_rates) {
            const detail::ExactSum ntr_ex = make_neg_total_rate_sum();
            add_tiny_exp_dev(ntr_ex, double(m), m_k0, e_k0, -1);
          } else if (total_uses_scaled()) {
            if (s.rate_shift < -3400 || s.rate_shift > 2400) return false;
            detail::ExactSum ntr_ex;
            ntr_ex.add_scaled_product(-value(s.total_rate_scaled), 1.0, s.rate_shift);
            if (ntr_ex.exact_sign() != 0) add_tiny_exp_dev(ntr_ex, double(m), m_k0, e_k0, -1);
          } else if (neg_tr_val != 0.0) {
            detail::ExactSum ntr_ex;
            ntr_ex.add(neg_tr_val);
            add_tiny_exp_dev(ntr_ex, double(m), m_k0, e_k0, -1);
          }
          if (!all_ok) return false;
        } else if (k_log2 > -3400.0) {
          detail::ExactSum ntr_ex;
          if (have_exact_rates) {
            ntr_ex = make_neg_total_rate_sum();
          } else if (total_uses_scaled()) {
            if (s.rate_shift < -3400 || s.rate_shift > 2400) return false;
            ntr_ex.add_scaled_product(-value(s.total_rate_scaled), 1.0, s.rate_shift);
          } else {
            ntr_ex.add(neg_tr_val);
          }
          double eh = 0.0, el = 0.0;
          int ep = 0;
          if (!detail::dd_exp_exact_sum(ntr_ex, eh, el, ep)) return false;
          int e_m = 0;
          const double mm = std::frexp(double(m), &e_m);  // exact power-of-two scale (kDirectFact8 * m < 2^53)
          const int64_t sh_m = int64_t(e_k0) + int64_t(ep) + int64_t(e_m);
          if (sh_m >= 2380) return false;
          if (sh_m <= -3400) {
            has_sub_neg_strike = true;
          } else {
            add_direct_scaled(kDirectFact8 * mm, m_k0, eh, static_cast<int>(sh_m), -1);
            if (el != 0.0) add_direct_scaled(kDirectFact8 * mm, m_k0, el, static_cast<int>(sh_m), -1);
            add_direct_err_pow2(kDirectFact8 * mm * m_k0,
                                detail::dd_exp_err_exp_ub(sh_m, std::fabs(neg_tr_val)));
          }
        } else {
          has_sub_neg_strike = true;
        }
      }
    }
    int extra_tail_sign = 0;
    const bool has_sub_pos = !omitted_pos.empty();
    const double sub_margin = std::log2(double(m + cnt_sub_dev_pos + cnt_sub_dev_neg + sub_rem_err_exps.size() + 2)) + 4.0;
    double strike_sub_log2 = -std::numeric_limits<double>::infinity();
    if (has_sub_neg_strike) {
      if (have_exact_rates) {
        const detail::ExactSum ntr_ex = make_neg_total_rate_sum();
        const auto nte = ntr_ex.exact_expansion();
        if (!nte.is_special && !nte.comp.empty() && nte.comp.back() != 0.0) {
          int e_nt = 0;
          (void)std::frexp(nte.comp.back(), &e_nt);
          const int64_t lead_nt = int64_t(nte.shift) + int64_t(e_nt);
          if (lead_nt <= 900) {
            const double nt_val = std::ldexp(ntr_ex.value_at_shift(lead_nt), static_cast<int>(lead_nt));
            if (std::isfinite(nt_val)) {
              strike_sub_log2 = double(e_k0) + std::log2(double(m) * m_k0) + nt_val / std::numbers::ln2;
            }
          }
        }
      } else if (std::isfinite(neg_tr_val)) {
        strike_sub_log2 = double(e_k0) + std::log2(double(m) * m_k0) + neg_tr_val / std::numbers::ln2;
      }
    }
    // Unified certified interval rounding: encloses both in-window direct_err (including 106-bit
    // dd_exp bounds for |g| >= 2^-40, Taylor/product truncation remainders for |g| < 2^-40) and
    // (when tail_certified == false) all below-(-3400) omitted/tail terms, then compares the finite
    // rounded lower and upper endpoints directly (no exponent shortcut). Raises
    // uncertified_midpoint ONLY when the two finite endpoints round to distinct binary64 values,
    // establishing that the certified interval crosses a binary64 rounding boundary.
    auto finalize_direct_interval = [&](bool tail_certified, int tail_sign) -> bool {
      detail::ExactSum err_tot = direct_err;
      if (!tail_certified) {
        const size_t n_tail = m + sub_dev_terms.size() + sub_lin_terms.size() +
                              sub_quad_terms.size() + sub_rem_err_exps.size() + 2;
        const int64_t tail_ub_exp = -3380 + int64_t(detail::ceil_log2_size(n_tail));
        err_tot.add_scaled_product(1.0, 1.0, static_cast<int>(tail_ub_exp));
      }
      if (direct_sum.exact_expansion().is_special || err_tot.exact_expansion().is_special) return false;
      const uint64_t denom = uint64_t(m) * 40320ull;
      const int t_lo = tail_certified ? tail_sign : -1;
      const int t_hi = tail_certified ? tail_sign : 1;
      if (err_tot.exact_sign() == 0) {
        if (direct_sum.exact_sign() <= 0) {
          // Every omitted/tail term is strictly below 2^-3397 unscaled (< 2^-3381 in 8!-scaled units),
          // so for direct_sum <= 0, max(0, (direct_sum + tail) / (40320 * m)) < 2^-3300 << 0.5*d -> 0.0.
          out_val = 0.0;
          return true;
        }
        const double v_lo = detail::scale_exact_sum_exp_div(direct_sum, 0.0, denom, 0, t_lo);
        const double v_hi = detail::scale_exact_sum_exp_div(direct_sum, 0.0, denom, 0, t_hi);
        if (!std::isfinite(v_lo) || !std::isfinite(v_hi)) return false;
        if (v_lo == v_hi) {
          out_val = v_lo;
          return true;
        }
        uncertified_midpoint = true;
        return false;
      }
      detail::ExactSum lo_s = direct_sum;
      for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
        for (double v : err_tot.buckets[b].e) {
          if (v != 0.0) lo_s.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
        }
      }
      detail::ExactSum hi_s = direct_sum;
      hi_s.merge_from(err_tot);
      if (lo_s.exact_expansion().is_special || hi_s.exact_expansion().is_special) return false;
      const double v_lo = (lo_s.exact_sign() > 0) ? detail::scale_exact_sum_exp_div(lo_s, 0.0, denom, 0, t_lo) : 0.0;
      const double v_hi = (hi_s.exact_sign() > 0) ? detail::scale_exact_sum_exp_div(hi_s, 0.0, denom, 0, t_hi) : 0.0;
      if (!std::isfinite(v_lo) || !std::isfinite(v_hi)) return false;
      if (v_lo == v_hi) {
        out_val = v_lo;
        return true;
      }
      uncertified_midpoint = true;
      return false;
    };
    auto resolve_uncertified_tail = [&]() -> bool {
      return finalize_direct_interval(false, 0);
    };
    const bool rem_below_pos = !has_sub_rem_err || (double(max_sub_rem_err_exp) + sub_margin < max_sub_pos_log2);
    const bool rem_below_neg = !has_sub_rem_err || (double(max_sub_rem_err_exp) + sub_margin < max_sub_neg_log2);
    if (!has_sub_neg_strike) {
      if (has_sub_pos_log && !has_sub_neg_log && rem_below_pos) {
        extra_tail_sign = 1;
      } else if (has_sub_neg_log && !has_sub_pos_log && rem_below_neg) {
        extra_tail_sign = -1;
      } else if (has_sub_pos_log || has_sub_neg_log || has_sub_rem_err) {
        if (has_sub_neg_log && rem_below_neg &&
            (!has_sub_pos_log || max_sub_neg_log2 > max_sub_pos_log2 + sub_margin)) {
          extra_tail_sign = -1;
        } else if (has_sub_pos_log && rem_below_pos &&
                   (!has_sub_neg_log || max_sub_pos_log2 > max_sub_neg_log2 + sub_margin)) {
          extra_tail_sign = 1;
        } else {
          // Common-scaled-frame comparison for closely matched below-(-3400) positive observations
          // vs negative expm1 deviations (anchored at `2^anchor_shift` near the dominant log2 scale):
          const double anchor_l2 = std::max(max_sub_pos_log2, max_sub_neg_log2);
          bool certified_sub = false;
          if (std::isfinite(anchor_l2) && std::fabs(anchor_l2) < 1e9) {
            const int64_t anchor_shift = static_cast<int64_t>(std::floor(anchor_l2));
            detail::ExactSum sub_sum;
            detail::ExactSum sub_err;
            bool sub_frame_ok = true;
            auto add_sub_err_pow2 = [&](double coeff, int64_t exp2) {
              const int64_t clamped = (exp2 < -3450) ? -3450 : exp2;
              if (clamped <= 2500) sub_err.add_scaled_product(coeff, 1.0, static_cast<int>(clamped));
              else sub_err.add(std::numeric_limits<double>::infinity());
            };
            for (const auto& g_ex : omitted_pos_g) {
              const double gv = g_ex.value();
              if (!std::isfinite(gv) || std::fabs(gv) > 5000.0) {
                const double ol2 = std::isfinite(gv)
                                       ? (double(e_sp0) + std::log2(m_sp0) + gv / std::numbers::ln2)
                                       : -std::numeric_limits<double>::infinity();
                if (ol2 - double(anchor_shift) < -3000.0) {
                  add_sub_err_pow2(1.0, -3000);
                } else {
                  sub_frame_ok = false;
                  break;
                }
                continue;
              }
              double eh = 0.0, el = 0.0;
              int ep = 0;
              if (!detail::dd_exp_exact_sum(g_ex, eh, el, ep)) { sub_frame_ok = false; break; }
              const int64_t sh_rel = int64_t(e_sp0) + int64_t(ep) - anchor_shift;
              if (sh_rel > 2400) { sub_frame_ok = false; break; }
              if (sh_rel < -3400) {
                add_sub_err_pow2(1.0, sh_rel + 2);
                continue;
              }
              sub_sum.add_scaled_product(m_sp0, eh, static_cast<int>(sh_rel));
              if (el != 0.0) sub_sum.add_scaled_product(m_sp0, el, static_cast<int>(sh_rel));
              add_sub_err_pow2(m_sp0, detail::dd_exp_err_exp_ub(sh_rel, std::fabs(gv)));
            }
            if (sub_frame_ok) {
              for (const auto& sd : sub_dev_terms) {
                const auto exa = sd.arg.exact_expansion();
                if (exa.is_special || exa.comp.empty() || exa.comp.back() == 0.0) continue;
                const double cm_hi = sd.coeff_a * sd.coeff_b;
                const double cm_lo = std::fma(sd.coeff_a, sd.coeff_b, -cm_hi);
                if (!(cm_hi > 0.0) || !std::isfinite(cm_hi)) { sub_frame_ok = false; break; }
                int e_cm = 0;
                (void)std::frexp(cm_hi, &e_cm);
                const double cm_hi_n = std::ldexp(cm_hi, -e_cm);
                const double cm_lo_n = std::ldexp(cm_lo, -e_cm);
                const int64_t e_coeff_tot = int64_t(sd.coeff_e) + int64_t(e_cm);
                int eh = 0;
                (void)std::frexp(exa.comp.back(), &eh);
                const int64_t lead_e = int64_t(exa.shift) + int64_t(eh);
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  if (sd.arg.buckets[b].e.empty()) continue;
                  const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + e_coeff_tot - anchor_shift;
                  for (double v : sd.arg.buckets[b].e) {
                    if (v == 0.0) continue;
                    int ev = 0;
                    const double mv = std::frexp(v, &ev);
                    const int64_t tot_sh = bsh + int64_t(ev);
                    if (tot_sh > 2400) { sub_frame_ok = false; break; }
                    if (tot_sh < -3400) {
                      add_sub_err_pow2(std::fabs(cm_hi_n) + std::fabs(cm_lo_n), tot_sh + 2);
                    } else {
                      sub_sum.add_scaled_product(double(sd.sign_mul) * cm_hi_n, mv, static_cast<int>(tot_sh));
                      if (cm_lo_n != 0.0) {
                        sub_sum.add_scaled_product(double(sd.sign_mul) * cm_lo_n, mv, static_cast<int>(tot_sh));
                      }
                    }
                  }
                  if (!sub_frame_ok) break;
                }
                if (!sub_frame_ok) break;
                detail::ExactSum g2_sum;
                bool g2_err = false;
                int64_t g2_err_e = -10000;
                detail::exact_sum_mul_bounded(sd.arg, sd.arg, 8, g2_sum, g2_err, g2_err_e);
                if (g2_sum.exact_expansion().is_special) { sub_frame_ok = false; break; }
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  if (g2_sum.buckets[b].e.empty()) continue;
                  const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + e_coeff_tot - anchor_shift;
                  for (double v : g2_sum.buckets[b].e) {
                    if (v == 0.0) continue;
                    int ev = 0;
                    const double mv = std::frexp(v, &ev);
                    const int64_t tot_sh = bsh + int64_t(ev);
                    if (tot_sh > 2400) { sub_frame_ok = false; break; }
                    if (tot_sh < -3400) {
                      add_sub_err_pow2(0.5 * (std::fabs(cm_hi_n) + std::fabs(cm_lo_n)), tot_sh + 2);
                    } else {
                      sub_sum.add_scaled_product(double(sd.sign_mul) * 0.5 * cm_hi_n, mv, static_cast<int>(tot_sh));
                      if (cm_lo_n != 0.0) {
                        sub_sum.add_scaled_product(double(sd.sign_mul) * 0.5 * cm_lo_n, mv, static_cast<int>(tot_sh));
                      }
                    }
                  }
                  if (!sub_frame_ok) break;
                }
                if (!sub_frame_ok) break;
                if (g2_err) {
                  add_sub_err_pow2(0.5 * (std::fabs(cm_hi_n) + std::fabs(cm_lo_n)),
                                   e_coeff_tot + g2_err_e - anchor_shift + 1);
                }
                // Certified k >= 3 Taylor remainder bound for |g| < 2^-40: |coeff * g^3 / 3| < (|cm_hi_n|+|cm_lo_n|)*2^(e_coeff_tot+3*lead_e).
                add_sub_err_pow2(std::fabs(cm_hi_n) + std::fabs(cm_lo_n),
                                 e_coeff_tot + 3 * lead_e - anchor_shift);
              }
            }
            if (sub_frame_ok) {
              for (const auto& sl : sub_lin_terms) {
                const int64_t sh_rel = sl.exp - anchor_shift;
                if (sh_rel > 2400) { sub_frame_ok = false; break; }
                if (sh_rel < -3400) {
                  add_sub_err_pow2(std::fabs(sl.cm_hi) + std::fabs(sl.cm_lo), sh_rel + 2);
                } else {
                  sub_sum.add_scaled_product(double(sl.sign_mul) * sl.cm_hi, sl.mv, static_cast<int>(sh_rel));
                  if (sl.cm_lo != 0.0) {
                    sub_sum.add_scaled_product(double(sl.sign_mul) * sl.cm_lo, sl.mv, static_cast<int>(sh_rel));
                  }
                }
              }
            }
            if (sub_frame_ok) {
              for (const auto& sq : sub_quad_terms) {
                detail::ExactSum g2_sum;
                bool g2_err = false;
                int64_t g2_err_e = -10000;
                detail::exact_sum_mul_bounded(sq.arg, sq.arg, 8, g2_sum, g2_err, g2_err_e);
                if (g2_sum.exact_expansion().is_special) { sub_frame_ok = false; break; }
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  if (g2_sum.buckets[b].e.empty()) continue;
                  const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + sq.e_coeff_tot - anchor_shift;
                  for (double v : g2_sum.buckets[b].e) {
                    if (v == 0.0) continue;
                    int ev = 0;
                    const double mv = std::frexp(v, &ev);
                    const int64_t tot_sh = bsh + int64_t(ev);
                    if (tot_sh > 2400) { sub_frame_ok = false; break; }
                    if (tot_sh < -3400) {
                      add_sub_err_pow2(0.5 * (std::fabs(sq.cm_hi) + std::fabs(sq.cm_lo)), tot_sh + 2);
                    } else {
                      sub_sum.add_scaled_product(double(sq.sign_mul) * 0.5 * sq.cm_hi, mv, static_cast<int>(tot_sh));
                      if (sq.cm_lo != 0.0) {
                        sub_sum.add_scaled_product(double(sq.sign_mul) * 0.5 * sq.cm_lo, mv, static_cast<int>(tot_sh));
                      }
                    }
                  }
                  if (!sub_frame_ok) break;
                }
                if (!sub_frame_ok) break;
                if (g2_err) {
                  add_sub_err_pow2(0.5 * (std::fabs(sq.cm_hi) + std::fabs(sq.cm_lo)),
                                   sq.e_coeff_tot + g2_err_e - anchor_shift + 1);
                }
                // Certified k >= 3 Taylor remainder bound for |g| < 2^-40: |coeff * g^3 / 3|.
                add_sub_err_pow2(std::fabs(sq.cm_hi) + std::fabs(sq.cm_lo),
                                 sq.e_coeff_tot + 3 * sq.lead_e - anchor_shift);
              }
            }
            if (sub_frame_ok) {
              for (int64_t re : sub_rem_err_exps) {
                add_sub_err_pow2(1.0, re - anchor_shift);
              }
            }
            if (sub_frame_ok && !sub_sum.exact_expansion().is_special && !sub_err.exact_expansion().is_special) {
              const int ss = sub_sum.exact_sign();
              if (sub_err.exact_sign() == 0 && ss != 0) {
                extra_tail_sign = ss;
                certified_sub = true;
              } else if (ss > 0) {
                detail::ExactSum lo = sub_sum;
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  for (double v : sub_err.buckets[b].e) {
                    if (v != 0.0) lo.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
                  }
                }
                if (lo.exact_sign() > 0) { extra_tail_sign = 1; certified_sub = true; }
              } else if (ss < 0) {
                detail::ExactSum hi = sub_sum;
                hi.merge_from(sub_err);
                if (hi.exact_sign() < 0) { extra_tail_sign = -1; certified_sub = true; }
              }
            }
          }
          if (!certified_sub) return resolve_uncertified_tail();
        }
      }
    } else if (has_sub_dev_pos &&
               max_sub_dev_pos_log2 >
                   std::max(has_sub_dev_neg ? std::max(strike_sub_log2, max_sub_dev_neg_log2) : strike_sub_log2,
                            has_sub_rem_err ? double(max_sub_rem_err_exp)
                                            : -std::numeric_limits<double>::infinity()) +
                       sub_margin) {
      extra_tail_sign = 1;
    } else if (has_sub_dev_neg &&
               max_sub_dev_neg_log2 >
                   std::max(has_sub_dev_pos ? std::max(max_omitted_pos_log2, max_sub_dev_pos_log2)
                                            : max_omitted_pos_log2,
                            has_sub_rem_err ? double(max_sub_rem_err_exp)
                                            : -std::numeric_limits<double>::infinity()) +
                       sub_margin) {
      extra_tail_sign = -1;
    } else if (!has_sub_pos) {
      if (!has_sub_dev_pos && !has_sub_rem_err) {
        extra_tail_sign = -1;
      } else if (strike_sub_log2 >
                 std::max(has_sub_dev_pos ? max_sub_dev_pos_log2 : -std::numeric_limits<double>::infinity(),
                          has_sub_rem_err ? double(max_sub_rem_err_exp)
                                          : -std::numeric_limits<double>::infinity()) +
                     sub_margin) {
        extra_tail_sign = -1;
      } else {
        return resolve_uncertified_tail();
      }
    } else {
      // Certified error-bounded relative-to-strike comparison of all omitted terms:
      //   40320 * (sum_{j in omitted_pos} m_sp0 * 2^e_ratio0 * exp(d_j) - m * m_k0),
      // retaining exact TwoProd products of `coeff * m_sp0` (zero pre-rounding bias), the FULL
      // linear expansion of every tiny d_j, exact integer-scaled Taylor powers k=2..8 (refining to
      // k=9..16 if the certified interval includes zero), 106-bit double-double exp with outward
      // error bounds for larger exponents, and outward bounds for any below-range expm1 deviations.
      // Refuses to certify if the certified interval straddles 0.
      constexpr double kFact8 = 40320.0;
      constexpr double kTaylorMul8[9] = {40320.0, 40320.0, 20160.0, 6720.0, 1680.0, 336.0, 56.0, 8.0, 1.0};
      auto eval_tail_pass = [&](int max_deg, int& sign_out, bool& certified_out) -> bool {
        certified_out = false;
        sign_out = 0;
        detail::ExactSum tail_sum;
        detail::ExactSum err_sum;
        auto add_scaled_triple = [&](double c, double m_fac, double v, int sh) {
          const double cm_hi = c * m_fac;
          const double cm_lo = std::fma(c, m_fac, -cm_hi);
          tail_sum.add_scaled_product(cm_hi, v, sh);
          if (cm_lo != 0.0) tail_sum.add_scaled_product(cm_lo, v, sh);
        };
        add_scaled_triple(-kFact8, double(m), m_k0, 0);
        bool tail_pos_dom = false;
        bool tail_tiny_pos = false;
        auto add_err_pow2 = [&](double coeff, int64_t exp2) {
          const int64_t clamped = (exp2 < -3450) ? -3450 : exp2;
          if (clamped <= 2500) err_sum.add_scaled_product(coeff, 1.0, static_cast<int>(clamped));
          else err_sum.add(std::numeric_limits<double>::infinity());
        };
        if (has_sub_dev_pos || has_sub_dev_neg || has_sub_rem_err) {
          if (!std::isfinite(strike_sub_log2)) return false;
          const double max_dev_any = std::max(
              std::max(has_sub_dev_pos ? max_sub_dev_pos_log2 : -std::numeric_limits<double>::infinity(),
                       has_sub_dev_neg ? max_sub_dev_neg_log2 : -std::numeric_limits<double>::infinity()),
              has_sub_rem_err ? double(max_sub_rem_err_exp) : -std::numeric_limits<double>::infinity());
          const double dev_rel = max_dev_any - strike_sub_log2;
          if (!std::isfinite(dev_rel) || dev_rel > 2400.0) return false;
          const int64_t dev_err_e =
              (dev_rel < -3450.0) ? -3450 : static_cast<int64_t>(std::ceil(dev_rel));
          add_err_pow2(
              kFact8 * double(m) * m_k0,
              dev_err_e +
                  int64_t(detail::ceil_log2_size(cnt_sub_dev_pos + cnt_sub_dev_neg + sub_rem_err_exps.size())) + 2);
        }
        for (const auto& d_ex : omitted_pos) {
          const auto de = d_ex.exact_expansion();
          if (de.is_special) {
            if (std::isnan(de.special)) return false;
            if (de.special > 0.0) { tail_pos_dom = true; break; }
            continue;
          }
          const double d_v = d_ex.value();
          if (!std::isfinite(d_v)) {
            if (d_ex.exact_sign() > 0) { tail_pos_dom = true; break; }
            tail_tiny_pos = true;
            add_err_pow2(1.0, -3440);
            continue;
          }
          const double arg_j = (d_v + double(e_ratio0) * kLn2Hi) + double(e_ratio0) * kLn2Lo;
          if (arg_j > 1700.0) { tail_pos_dom = true; break; }
          if (arg_j < -2400.0) {
            tail_tiny_pos = true;
            add_err_pow2(1.0, -3440);
            continue;
          }
          if (std::fabs(d_v) < 0x1.0p-16 && std::abs(e_ratio0) <= 600) {
            // k = 0 (exact TwoProd of kFact8 and m_sp0 at shift e_ratio0):
            tail_sum.add_scaled_product(kFact8, m_sp0, e_ratio0);
            if (!de.comp.empty() && de.comp.back() != 0.0) {
              // k = 1 (FULL linear expansion across all buckets with exact TwoProd of kFact8*m_sp0):
              for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                if (d_ex.buckets[b].e.empty()) continue;
                const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + int64_t(e_ratio0);
                for (double v : d_ex.buckets[b].e) {
                  if (v == 0.0) continue;
                  if (bsh >= -3072 && bsh <= 2560) {
                    add_scaled_triple(kFact8, m_sp0, v, static_cast<int>(bsh));
                  } else {
                    int ev = 0;
                    const double mv = std::frexp(v, &ev);
                    const int64_t tot_sh = bsh + int64_t(ev);
                    if (tot_sh > 2560) return false;
                    if (tot_sh < -3072) {
                      add_err_pow2(kFact8 * m_sp0, tot_sh + 1);
                    } else {
                      add_scaled_triple(kFact8, m_sp0, mv, static_cast<int>(tot_sh));
                    }
                  }
                }
              }
              int eh_d = 0;
              (void)std::frexp(de.comp.back(), &eh_d);
              const int64_t lead_d = int64_t(de.shift) + int64_t(eh_d);  // |d| < 2^lead_d, lead_d <= -15
              // k = 2..max_deg via bounded exact expansion multiplication:
              detail::ExactSum pow_k = d_ex;
              double inv_tail_mul = 1.0;  // 8! / k! for k > 8
              int last_k = 1;
              for (int k = 2; k <= max_deg; ++k) {
                detail::ExactSum next_pow;
                bool mul_err = false;
                int64_t mul_err_e = -10000;
                detail::exact_sum_mul_bounded(pow_k, d_ex, 8, next_pow, mul_err, mul_err_e);
                pow_k = std::move(next_pow);
                last_k = k;
                double mul_c = 0.0;
                bool mul_exact = true;
                if (k <= 8) {
                  mul_c = kTaylorMul8[k];
                } else {
                  inv_tail_mul /= double(k);
                  mul_c = inv_tail_mul;
                  mul_exact = false;
                }
                if (mul_err) {
                  int emc = 0;
                  (void)std::frexp(mul_c, &emc);
                  add_err_pow2(m_sp0, mul_err_e + int64_t(emc) + int64_t(e_ratio0) + 2);
                }
                const auto pex = pow_k.exact_expansion();
                if (pex.is_special) return false;
                if (pex.comp.empty() || pex.comp.back() == 0.0) break;
                int ehp = 0;
                (void)std::frexp(pex.comp.back(), &ehp);
                const int64_t lead_p = int64_t(pex.shift) + int64_t(ehp);
                if (!mul_exact) {
                  int emc = 0;
                  (void)std::frexp(mul_c, &emc);
                  add_err_pow2(m_sp0, lead_p + int64_t(emc) + int64_t(e_ratio0) - 48);
                }
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  if (pow_k.buckets[b].e.empty()) continue;
                  const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + int64_t(e_ratio0);
                  for (double v : pow_k.buckets[b].e) {
                    if (v == 0.0) continue;
                    if (bsh >= -3072 && bsh <= 2560) {
                      add_scaled_triple(mul_c, m_sp0, v, static_cast<int>(bsh));
                    } else {
                      int ev = 0;
                      const double mv = std::frexp(v, &ev);
                      const int64_t tot_sh = bsh + int64_t(ev);
                      if (tot_sh > 2560) return false;
                      if (tot_sh < -3072) {
                        int emc = 0;
                        (void)std::frexp(mul_c, &emc);
                        add_err_pow2(m_sp0, tot_sh + int64_t(emc) + 1);
                      } else {
                        add_scaled_triple(mul_c, m_sp0, mv, static_cast<int>(tot_sh));
                      }
                    }
                  }
                }
                if (lead_p + int64_t(e_ratio0) < -3000) break;
              }
              // Certified remainder bound for k >= last_k + 1:
              //   8! * |d|^(last_k+1) / (last_k+1)! * 2 <= 2^(16 + (last_k+1)*lead_d + e_ratio0)
              add_err_pow2(m_sp0, int64_t(last_k + 1) * lead_d + int64_t(e_ratio0) + 16);
            }
          } else {
            double eh = 0.0, el = 0.0;
            int ep = 0;
            if (!detail::dd_exp_exact_sum(d_ex, eh, el, ep)) return false;
            const int64_t sh_tot = int64_t(e_ratio0) + int64_t(ep);
            if (sh_tot > 2400) { tail_pos_dom = true; break; }
            if (sh_tot < -3400) {
              tail_tiny_pos = true;
              add_err_pow2(1.0, detail::discarded_dd_exp_err_exp_ub(sh_tot));
              continue;
            }
            add_scaled_triple(kFact8, m_sp0, eh, static_cast<int>(sh_tot));
            if (el != 0.0) add_scaled_triple(kFact8, m_sp0, el, static_cast<int>(sh_tot));
            add_err_pow2(kFact8 * m_sp0, detail::dd_exp_err_exp_ub(sh_tot, std::fabs(d_v)));
          }
        }
        if (tail_pos_dom) {
          sign_out = 1;
          certified_out = true;
          return true;
        }
        if (err_sum.exact_expansion().is_special) return false;
        const int ts = tail_sum.exact_sign();
        if (err_sum.exact_sign() == 0) {
          sign_out = (ts != 0) ? ts : (tail_tiny_pos ? 1 : 0);
          certified_out = true;
          return true;
        }
        if (ts > 0) {
          detail::ExactSum lo = tail_sum;
          for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
            for (double v : err_sum.buckets[b].e) {
              if (v != 0.0) lo.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
            }
          }
          if (lo.exact_sign() > 0) { sign_out = 1; certified_out = true; }
        } else if (ts < 0) {
          detail::ExactSum hi = tail_sum;
          hi.merge_from(err_sum);
          if (hi.exact_sign() < 0) { sign_out = -1; certified_out = true; }
        }
        return true;
      };
      bool certified = false;
      if (!eval_tail_pass(8, extra_tail_sign, certified)) return resolve_uncertified_tail();
      if (!certified) {
        if (!eval_tail_pass(16, extra_tail_sign, certified)) return resolve_uncertified_tail();
      }
      if (!certified) return resolve_uncertified_tail();
    }
    return finalize_direct_interval(true, extra_tail_sign);
  };
  auto refine_subnormal_zero_strike_avg = [&]() -> PayoffStatus {
    const double av0 = value(avg);
    if (av0 >= 0.0 && av0 < 0x1.0p-960 && value(s.spot) > 0.0) {
      double exact_avg_val = 0.0;
      bool uncert = false;
      if (try_direct_unit_diff(false, false, 0.0, exact_avg_val, uncert)) {
        if constexpr (std::is_same_v<T, double>) {
          out = exact_avg_val;
        } else if (exact_avg_val != av0) {
          out = (avg - av0) + exact_avg_val;
        } else {
          out = avg;
        }
        return PayoffStatus::Ok;
      }
      if (uncert) return PayoffStatus::UncertifiedRounding;
    }
    out = (av0 >= 0.0) ? avg : T(0.0);
    return PayoffStatus::Ok;
  };
  if (strike == 0.0) {
    return refine_subnormal_zero_strike_avg();
  }
  const double total_r =
      (!have_exact_rates && total_uses_scaled())
          ? std::ldexp(value(s.total_rate_scaled), s.rate_shift)
          : value(s.total_rate);
  if (std::isnan(total_r)) return PayoffStatus::NonFiniteStrike;
  if (std::isinf(total_r)) {
    if (total_r > 0.0) {
      // Distinguish a truly infinite integrated rate from a FINITE ExactSum integrated rate that
      // merely overflowed binary64 on extraction (e.g. T=4, rate={DBL_MAX,0} -> 2*DBL_MAX): the
      // finite case still has a strictly positive discounted strike that must be compared against
      // omitted observations before midpoint rounding.
      const bool finite_exact_tr =
          have_exact_rates && !make_neg_total_rate_sum().exact_expansion().is_special;
      if (finite_exact_tr) {
        const double av0 = value(avg);
        double exact_val = 0.0;
        bool uncert = false;
        if (av0 >= 0.0 && try_direct_unit_diff(true, true, -std::numeric_limits<double>::infinity(), exact_val, uncert)) {
          if constexpr (std::is_same_v<T, double>) {
            out = exact_val;
          } else if (exact_val != av0) {
            out = (avg - av0) + exact_val;
          } else {
            out = avg;
          }
          return PayoffStatus::Ok;
        }
        if (uncert) return PayoffStatus::UncertifiedRounding;
        out = (av0 >= 0.0) ? avg : T(0.0);
        return PayoffStatus::Ok;
      }
      // Unambiguously positive-infinite integrated rate discounts strike to 0 across all types.
      return refine_subnormal_zero_strike_avg();
    }
    return PayoffStatus::NonFiniteStrike;
  }
  T disc_strike = 0.0;
  int e_k_disc = 0;
  const double m_k_disc = std::frexp(strike, &e_k_disc);
  const bool need_log_strike =
      (std::fabs(total_r) > 700.0) ||
      ((double(e_k_disc) * kLn2Hi - total_r) < -690.0);
  if (!need_log_strike) {
    disc_strike = strike * exp(-total_rate_t());
  } else {
    const double ln_hi = double(e_k_disc) * kLn2Hi;
    const double ln_lo = std::log(m_k_disc) + double(e_k_disc) * kLn2Lo;
    const double k_arg = (ln_hi - total_r) + ln_lo;
    if (k_arg < -700.0 && (have_exact_rates || total_uses_centered())) {
      // Combine strike, discount, and full timestep scale `q_dt * 2^e_dt` in log space BEFORE
      // rounding the rate sensitivity to binary64, for both negative and non-negative `e_dt`.
      const double ds_primal = std::exp(k_arg);
      if constexpr (std::is_same_v<T, double>) {
        disc_strike = ds_primal;
      } else if (have_exact_rates) {
        const double rho_arg = (ln_hi + double(s.e_dt) * kLn2Hi - total_r) +
                               (ln_lo + double(s.e_dt) * kLn2Lo + std::log(s.q_dt));
        if (std::isfinite(rho_arg) && rho_arg <= 709.0) {
          const double coeff = std::exp(rho_arg);
          T unit_rc = 0.0;
          for (size_t i = 0; i < m; ++i) unit_rc = unit_rc + ((*eff_rate)[i] - value((*eff_rate)[i]));
          disc_strike = ds_primal - coeff * unit_rc;
        } else {
          disc_strike = exp((ln_hi - total_rate_t()) + ln_lo);
        }
      } else {
        const double rho_arg = (ln_hi + double(s.e_dt) * kLn2Hi - total_r) + (ln_lo + double(s.e_dt) * kLn2Lo);
        if (std::isfinite(rho_arg) && rho_arg <= 709.0) {
          const double coeff = std::exp(rho_arg);
          disc_strike = ds_primal - coeff * s.total_rate_centered;
        } else {
          disc_strike = exp((ln_hi - total_rate_t()) + ln_lo);
        }
      }
    } else {
      disc_strike = exp((ln_hi - total_rate_t()) + ln_lo);
    }
  }
  if (!std::isfinite(value(disc_strike))) return PayoffStatus::NonFiniteStrike;

  // Shared certified moneyness-sign engine for ALL near-tie branches (scaled-rate tiny_rate,
  // small_delta, and extreme_obs / subnormal near-tie):
  // Evaluates the scale-invariant sign of
  //   40320 * 2^shift_boost * 2^(-e_base) * sum_{i=0}^{m-1} ((spot - strike) + spot * expm1(delta_i))
  // using exact 8!-scaled `exact_sum_mul_bounded` powers k=1..8 of the unit-rescaled COMPLETE
  // `delta_i` expansion when `|delta_i| < 2^-40` (retaining dm_lo^2 and dm_hi^2*dm_lo cross-terms
  // across any spot/strike scale down to denorm_min() and up to 2^1023) and 106-bit
  // `dd_exp_exact_sum` for larger `|delta_i| <= 1.0`, with outward sign enclosure `err_sum`.
  // Returns a 4-state `MoneynessCert`:
  //   - `CertifiedITM`: strictly positive exercise sign; primal computed from `sum_out` (`40320*m`,
  //     `extra_exp_out`, libm-evaluated discount — sign certified, value not interval-certified).
  //   - `CertifiedNonExercise`: non-positive (zero or strictly negative) -> passive `0.0`.
  //   - `Inconclusive`: certified sign interval straddles 0 -> fails closed (`UncertifiedMoneyness`).
  //   - `NotApplicable`: outside `|delta_i| <= 1.0` or intermediate bounds -> caller fallback runs.
  auto certify_moneyness_sign = [&](detail::MoneynessBranch branch,
                                    bool allow_scaled_rate,
                                    detail::ExactSum& sum_out,
                                    int& extra_exp_out,
                                    detail::MoneynessCert& cert_out) {
    sum_out = detail::ExactSum{};
    extra_exp_out = 0;
    cert_out = detail::MoneynessCert::NotApplicable;
    auto record_probe = [&]() {
#ifdef QC_MC_INTERNAL_TEST_HOOKS
      if (detail::moneyness_branch_probe) *detail::moneyness_branch_probe = branch;
      if (detail::moneyness_cert_probe) *detail::moneyness_cert_probe = cert_out;
#else
      (void)branch;
#endif
    };
    if (!(strike > 0.0) || !std::isfinite(strike) || m > (std::numeric_limits<size_t>::max() / 40320u)) {
      record_probe();
      return;
    }
    std::vector<detail::ExactSum> deltas;
    deltas.reserve(m);
    detail::ExactSum d_acc;
    bool have_max_ed = false;
    int64_t max_ed = -1000000;
    for (size_t i = 0; i < m; ++i) {
      if (!add_step_inc_exact(s, i, z[i], d_acc)) { record_probe(); return; }
      if (!add_step_rate_delta_exact(i, allow_scaled_rate, d_acc)) { record_probe(); return; }
      const auto de = d_acc.exact_expansion();
      if (de.is_special) { record_probe(); return; }
      const double dv = d_acc.value();
      if (!std::isfinite(dv) || std::fabs(dv) > 1.0) { record_probe(); return; }
      if (!de.comp.empty() && de.comp.back() != 0.0) {
        int eh = 0;
        (void)std::frexp(de.comp.back(), &eh);
        const int64_t ed = int64_t(de.shift) + int64_t(eh);
        if (!have_max_ed || ed > max_ed) { max_ed = ed; have_max_ed = true; }
      }
      deltas.push_back(d_acc);
    }
    int e_sp_c = 0, e_k_c = 0;
    const double sp_v = value(s.spot);
    const double m_sp_c = std::frexp(sp_v, &e_sp_c);
    const double m_k_c = std::frexp(strike, &e_k_c);
    const int e_base = std::max(e_sp_c, e_k_c);
    const bool same_sk = (sp_v == strike);
    const bool sterbenz_sk = (!same_sk && 0.5 * strike <= sp_v && sp_v <= 2.0 * strike);
    int64_t top_e = have_max_ed ? max_ed : -1000;
    double m_sk = 0.0;
    int e_sk_rel = 0;
    if (sterbenz_sk) {
      int e_sk = 0;
      m_sk = std::frexp(sp_v - strike, &e_sk);  // Sterbenz-exact
      e_sk_rel = e_sk - e_base;
      top_e = have_max_ed ? std::max<int64_t>(int64_t(e_sk_rel), max_ed) : int64_t(e_sk_rel);
    }
    int64_t shift_boost = 0;
    if ((same_sk || sterbenz_sk) && top_e < 0) {
      shift_boost = std::min<int64_t>(1800 - top_e, 3400);
    }
    constexpr double kCFact8 = 40320.0;
    constexpr double kCTaylor8[9] = {40320.0, 40320.0, 20160.0, 6720.0, 1680.0, 336.0, 56.0, 8.0, 1.0};
    detail::ExactSum err_sum;
    bool local_ok = true;
    auto add_c_err = [&](double coeff, int64_t exp2) {
      const int64_t sh = exp2 + shift_boost;
      const int64_t clamped = (sh < -3450) ? -3450 : sh;
      if (clamped <= 2500) err_sum.add_scaled_product(coeff, 1.0, static_cast<int>(clamped));
      else local_ok = false;
    };
    auto add_c_scaled = [&](double c_int, double m_fac, double v, int64_t rel_sh, int sign_mul) {
      if (!local_ok || v == 0.0) return;
      const int64_t sh = rel_sh + shift_boost;
      if (sh >= 2400) { local_ok = false; return; }
      if (sh <= -3400) {
        add_c_err(std::fabs(c_int * m_fac * v), rel_sh + 1);
        return;
      }
      const double cm_hi = c_int * m_fac;
      const double cm_lo = std::fma(c_int, m_fac, -cm_hi);
      sum_out.add_scaled_product(double(sign_mul) * cm_hi, v, static_cast<int>(sh));
      if (cm_lo != 0.0) {
        sum_out.add_scaled_product(double(sign_mul) * cm_lo, v, static_cast<int>(sh));
      }
    };
    const int64_t e_sp_rel = int64_t(e_sp_c) - int64_t(e_base);
    const int64_t e_k_rel = int64_t(e_k_c) - int64_t(e_base);
    for (size_t i = 0; i < m && local_ok; ++i) {
      if (!same_sk) {
        if (sterbenz_sk) {
          add_c_scaled(kCFact8, std::fabs(m_sk), 1.0, int64_t(e_sk_rel), m_sk > 0.0 ? 1 : -1);
        } else {
          add_c_scaled(kCFact8, m_sp_c, 1.0, e_sp_rel, 1);
          add_c_scaled(kCFact8, m_k_c, 1.0, e_k_rel, -1);
        }
      }
      const auto& d_ex = deltas[i];
      const auto de = d_ex.exact_expansion();
      if (de.is_special) { local_ok = false; break; }
      if (de.comp.empty() || de.comp.back() == 0.0) continue;
      int eh = 0;
      (void)std::frexp(de.comp.back(), &eh);
      const int64_t e_d = int64_t(de.shift) + int64_t(eh);
      if (e_d <= -40) {
        // Rescale `d_ex` to unit magnitude `d_unit = d_ex * 2^(-e_d)` so `exact_sum_mul_bounded`
        // powers k=2..8 never underflow ExactSum's [-3400, +2400] window even at e_d = -1074.
        detail::ExactSum d_unit;
        bool d_unit_err = false;
        int64_t d_unit_err_e = -10000;
        for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
          if (d_ex.buckets[b].e.empty()) continue;
          const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]);
          for (double v : d_ex.buckets[b].e) {
            if (v == 0.0) continue;
            int ev = 0;
            const double mv = std::frexp(v, &ev);
            const int64_t tot_orig = bsh + int64_t(ev);
            add_c_scaled(kCFact8, m_sp_c, mv, e_sp_rel + tot_orig, 1);
            const int64_t u_sh = tot_orig - e_d;
            if (u_sh >= -3400 && u_sh <= 2400) {
              d_unit.add_scaled_product(mv, 1.0, static_cast<int>(u_sh));
            } else if (u_sh < -3400) {
              if (!d_unit_err || u_sh > d_unit_err_e) d_unit_err_e = u_sh;
              d_unit_err = true;
            } else {
              local_ok = false;
            }
          }
        }
        if (d_unit_err) {
          add_c_err(kCFact8 * m_sp_c, e_sp_rel + 2 * e_d + d_unit_err_e + 4);
        }
        detail::ExactSum pow_k = d_unit;
        bool broke_below = false;
        for (int k = 2; k <= 8 && local_ok; ++k) {
          detail::ExactSum next_pow;
          bool mul_err = false;
          int64_t mul_err_e = -10000;
          detail::exact_sum_mul_bounded(pow_k, d_unit, 8, next_pow, mul_err, mul_err_e);
          pow_k = std::move(next_pow);
          const int64_t k_base = e_sp_rel + int64_t(k) * e_d;
          if (mul_err) {
            add_c_err(kCTaylor8[k] * m_sp_c, k_base + mul_err_e + 1);
          }
          const auto pex = pow_k.exact_expansion();
          if (pex.is_special) { local_ok = false; break; }
          if (pex.comp.empty() || pex.comp.back() == 0.0) { broke_below = true; break; }
          int ehp = 0;
          (void)std::frexp(pex.comp.back(), &ehp);
          const int64_t term_rel = k_base + int64_t(pex.shift) + int64_t(ehp);
          if (term_rel + shift_boost <= -3400) {
            add_c_err(kCTaylor8[k] * m_sp_c, term_rel + 2);
            broke_below = true;
            break;
          }
          for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
            if (pow_k.buckets[b].e.empty()) continue;
            const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + k_base;
            for (double v : pow_k.buckets[b].e) {
              if (v == 0.0) continue;
              int ev = 0;
              const double mv = std::frexp(v, &ev);
              add_c_scaled(kCTaylor8[k], m_sp_c, mv, bsh + int64_t(ev), 1);
            }
          }
        }
        if (!broke_below && local_ok) {
          add_c_err(m_sp_c, e_sp_rel + 9 * e_d);
        }
      } else {
        double ehd = 0.0, eld = 0.0;
        int epd = 0;
        if (!detail::dd_exp_exact_sum(d_ex, ehd, eld, epd)) {
          local_ok = false;
        } else {
          const int64_t sh_d = e_sp_rel + int64_t(epd);
          add_c_scaled(kCFact8, m_sp_c, ehd, sh_d, 1);
          if (eld != 0.0) add_c_scaled(kCFact8, m_sp_c, eld, sh_d, 1);
          add_c_scaled(kCFact8, m_sp_c, 1.0, e_sp_rel, -1);
          add_c_err(kCFact8 * m_sp_c, detail::dd_exp_err_exp_ub(sh_d, std::fabs(d_ex.value())));
        }
      }
    }
    if (!local_ok || sum_out.exact_expansion().is_special || err_sum.exact_expansion().is_special) {
      record_probe();
      return;
    }
    extra_exp_out = e_base - static_cast<int>(shift_boost);
    if (err_sum.exact_sign() == 0) {
      cert_out = (sum_out.exact_sign() > 0) ? detail::MoneynessCert::CertifiedITM
                                            : detail::MoneynessCert::CertifiedNonExercise;
    } else {
      detail::ExactSum lo_s = sum_out;
      for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
        for (double v : err_sum.buckets[b].e) {
          if (v != 0.0) lo_s.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
        }
      }
      detail::ExactSum hi_s = sum_out;
      hi_s.merge_from(err_sum);
      if (!lo_s.exact_expansion().is_special && !hi_s.exact_expansion().is_special) {
        if (lo_s.exact_sign() > 0) cert_out = detail::MoneynessCert::CertifiedITM;
        else if (hi_s.exact_sign() <= 0) cert_out = detail::MoneynessCert::CertifiedNonExercise;
        else cert_out = detail::MoneynessCert::Inconclusive;
      }
    }
    record_probe();
  };

  // Cancellation-safe near-tie ATM difference:
  //   spot * exp(ex_i) - strike * exp(-total_rate)
  //     = exp(ex_i) * ((spot - strike) - strike * expm1(-(ex_i + total_rate))).
  // Moneyness is determined in strike-normalized space (`m_s, m_k in [0.5, 1]`) BEFORE binary64
  // rounding of the payoff, so strictly ITM subnormal calls (e.g. spot=strike=denorm_min(), r=0.1)
  // retain their active ITM expression and exact delta even when the rounded price is 0.0.
  const double avg_v = value(avg);
  const double ds_v = value(disc_strike);
  if (!extreme_obs && std::fabs(avg_v - ds_v) <= 1e-6 * std::max(avg_v, ds_v) &&
      std::fabs(value(s.spot) - strike) <= 1e-6 * strike) {
    const double m_s_norm = std::ldexp(value(s.spot), -e_k_disc);
    if (all_scaled_valid) {
      bool small_cum = true;
      detail::ExactSum cum_ex_pre;
      for (size_t i = 0; i < m; ++i) {
        if (!add_step_inc_exact(s, i, z[i], cum_ex_pre)) { small_cum = false; break; }
        const double cum_d = cum_ex_pre.value();
        if (!(std::fabs(cum_d) <= 1.0)) { small_cum = false; break; }
      }
      if (small_cum) {
        // Certify ITM/OTM moneyness sign via the shared complete-expansion helper BEFORE evaluating
        // the taped payoff expression (handles scaled-rate degree-4 OTM fixtures like a=2^-510 at
        // spot=strike=2^1023 cleanly, returning passive zero on both tapes, and failing closed on
        // inconclusive enclosures).
        detail::ExactSum exact_diff_sum;
        int extra_exp_sc = 0;
        detail::MoneynessCert cert_sc = detail::MoneynessCert::NotApplicable;
        certify_moneyness_sign(detail::MoneynessBranch::ScaledRate, true, exact_diff_sum, extra_exp_sc, cert_sc);
        if (cert_sc == detail::MoneynessCert::Inconclusive) return PayoffStatus::UncertifiedMoneyness;
        if (cert_sc == detail::MoneynessCert::CertifiedNonExercise) {
          out = T(0.0);
          return PayoffStatus::Ok;
        }
        [[maybe_unused]] T cum_centered = 0.0;
        detail::ExactSum cum_ex_sc;
        T diff_mean = 0.0;
        double norm_diff_mean = 0.0;
        double scaled_rate_mean = 0.0;
        const bool have_exact_rates_sc = have_exact_rates;
        std::vector<detail::ExactSum> rem_exact_sc;
        if (have_exact_rates_sc) {
          rem_exact_sc.resize(m);
          detail::ExactSum rem_acc;
          for (size_t step = m; step-- > 0;) {
            rem_exact_sc[step] = rem_acc;
            rem_acc.add_scaled_product(value((*eff_rate)[step]), s.q_dt, s.e_dt);
          }
        }
        detail::ExactSum pref_exact_sc;
        for (size_t i = 0; i < m; ++i) {
          add_step_inc_exact(s, i, z[i], cum_ex_sc);
          const double cum_exact = cum_ex_sc.value();
          if (have_exact_rates_sc) {
            pref_exact_sc.add_scaled_product(value((*eff_rate)[i]), s.q_dt, s.e_dt);
          }
          T cum = cum_exact;
          if constexpr (!std::is_same_v<T, double>) {
            T step_t = 0.0;
            if (!eval_special_diff_step(s, i, z[i], step_t)) {
              if (use_factored_step(s, i, z[i])) step_t = s.diff[i] * (z[i] - 0.5 * s.diff[i]);
              else step_t = s.vdrift[i] + s.diff[i] * z[i];
            }
            const double sv = value(step_t);
            if (std::isfinite(sv)) cum_centered = cum_centered + (step_t - sv);
            cum = cum_centered + cum_exact;
          }
          const T ex = cum - suffix_rate_t(i);
          const double cum_v = cum_exact;
          const double ex_v = value(ex);
          const double sr_rem = have_exact_rates_sc ? rem_exact_sc[i].value_at_shift(s.rate_shift)
                                                    : value(s.rem_rate_scaled[i]);
          const double sr_diff = have_exact_rates_sc ? pref_exact_sc.value_at_shift(s.rate_shift)
                                                     : (value(s.total_rate_scaled) - sr_rem);
          const int e_shift = (e_k_disc > 512) ? 512 : ((e_k_disc < -512) ? -512 : 0);
          const double k_shifted = std::ldexp(strike, -e_shift);
          const double rp_shift_val = std::ldexp(m_k_disc * sr_diff, (e_k_disc - e_shift) + s.rate_shift);
          T rate_part_shifted = 0.0;
          if constexpr (std::is_same_v<T, double>) {
            rate_part_shifted = rp_shift_val;
          } else {
            const T tot_rp_sh = total_uses_scaled()
                                    ? detail::scale_pow2_t(s.total_rate_scaled, m_k_disc, (e_k_disc - e_shift) + s.rate_shift)
                                    : T(k_shifted * total_rate_t());
            const T suf_rp_sh = suffix_uses_scaled(i)
                                    ? detail::scale_pow2_t(s.rem_rate_scaled[i], m_k_disc, (e_k_disc - e_shift) + s.rate_shift)
                                    : T(k_shifted * suffix_rate_t(i));
            const T rp_sh_raw = tot_rp_sh - suf_rp_sh;
            if (std::isfinite(rp_shift_val) && std::isfinite(value(rp_sh_raw)) &&
                rp_shift_val != value(rp_sh_raw)) {
              rate_part_shifted = (rp_sh_raw - value(rp_sh_raw)) + rp_shift_val;
            } else {
              rate_part_shifted = rp_sh_raw;
            }
          }
          const T spot_shifted = (e_shift == 0) ? s.spot : T(s.spot * std::ldexp(1.0, -e_shift));
          const T term_shifted = exp(ex) * (((spot_shifted - k_shifted) - k_shifted * expm1(-cum)) +
                                            exp(-cum) * rate_part_shifted);
          const double nterm = std::exp(ex_v) * (((m_s_norm - m_k_disc) - m_k_disc * std::expm1(-cum_v)) +
                                                 std::exp(-cum_v) * std::ldexp(m_k_disc * sr_diff, s.rate_shift));
          const double rterm = std::exp(ex_v - cum_v) * (m_k_disc * sr_diff);
          if (i == 0) {
            diff_mean = term_shifted;
            norm_diff_mean = nterm;
            scaled_rate_mean = rterm;
          } else {
            diff_mean = diff_mean + (term_shifted - diff_mean) / double(i + 1);
            norm_diff_mean += (nterm - norm_diff_mean) / double(i + 1);
            scaled_rate_mean += (rterm - scaled_rate_mean) / double(i + 1);
          }
        }
        if (!std::isfinite(value(diff_mean))) return PayoffStatus::NonFiniteAvg;
        const bool cert_itm_sc = (cert_sc == detail::MoneynessCert::CertifiedITM);
        double exact_payoff = 0.0;
        if (cert_itm_sc) {
          exact_payoff = detail::scale_exact_sum_exp_div(exact_diff_sum, -total_r, m * 40320u, extra_exp_sc);
          if (!std::isfinite(exact_payoff)) return PayoffStatus::NonFiniteAvg;
        }
        const int e_shift_out = (e_k_disc > 512) ? 512 : ((e_k_disc < -512) ? -512 : 0);
        const T diff_rescaled = (e_shift_out == 0) ? diff_mean : T(diff_mean * std::ldexp(1.0, e_shift_out));
        const double diff_rescaled_v = value(diff_rescaled);
        const bool is_itm =
            cert_itm_sc ||
            ((value(diff_mean) > 0.0) ||
             (value(diff_mean) == 0.0 && (norm_diff_mean > 0.0 || (norm_diff_mean == 0.0 && scaled_rate_mean > 0.0))));
        if (!is_itm) {
          out = T(0.0);
        } else if constexpr (std::is_same_v<T, double>) {
          out = cert_itm_sc ? exact_payoff : diff_rescaled_v;
        } else if (std::isfinite(diff_rescaled_v)) {
          out = (cert_itm_sc && exact_payoff != diff_rescaled_v)
                    ? ((diff_rescaled - diff_rescaled_v) + exact_payoff)
                    : diff_rescaled;
        } else if (cert_itm_sc) {
          out = ((e_shift_out == 0)
                     ? T(diff_mean - value(diff_mean))
                     : T((diff_mean - value(diff_mean)) * std::ldexp(1.0, e_shift_out))) +
                exact_payoff;
        } else {
          return PayoffStatus::NonFiniteAvg;
        }
        return PayoffStatus::Ok;
      }
    }
    bool small_delta = true;
    detail::ExactSum delta_exact_pre;
    const bool have_rate_vec = have_exact_rates;
    const double dt_step = (have_rate_vec && s.e_dt >= -1000 && s.e_dt <= 1000)
                               ? std::ldexp(s.q_dt, s.e_dt)
                               : 0.0;
    bool direct_pref_rate_ok = (have_rate_vec && dt_step > 0.0 && std::isfinite(dt_step));
    for (size_t i = 0; i < m; ++i) {
      if (!add_step_inc_exact(s, i, z[i], delta_exact_pre)) { small_delta = false; break; }
      if (have_rate_vec) {
        const double rv = value((*eff_rate)[i]);
        delta_exact_pre.add_scaled_product(rv, s.q_dt, s.e_dt);
        if (direct_pref_rate_ok && !std::isfinite(rv * dt_step)) direct_pref_rate_ok = false;
      } else {
        if (!add_step_rate_delta_exact(i, true, delta_exact_pre)) { small_delta = false; break; }
      }
      const double d_i = delta_exact_pre.value();
      if (!(std::fabs(d_i) <= 1.0)) { small_delta = false; break; }
    }
    if (small_delta) {
      detail::ExactSum exact_diff_sum;
      int extra_exp_sd = 0;
      detail::MoneynessCert cert_sd = detail::MoneynessCert::NotApplicable;
      certify_moneyness_sign(detail::MoneynessBranch::SmallDelta, true, exact_diff_sum, extra_exp_sd, cert_sd);
      if (cert_sd == detail::MoneynessCert::Inconclusive) return PayoffStatus::UncertifiedMoneyness;
      if (cert_sd == detail::MoneynessCert::CertifiedNonExercise) {
        out = T(0.0);
        return PayoffStatus::Ok;
      }
      [[maybe_unused]] T cum_centered = 0.0;
      [[maybe_unused]] T pref_rate = 0.0;
      detail::ExactSum cum_ex_sd;
      detail::ExactSum delta_exact;
      const int e_sd_shift = (e_k_disc > 512) ? -512 : ((e_k_disc < -512) ? 512 : 0);
      const double sd_scale = (e_sd_shift == 0) ? 1.0 : std::ldexp(1.0, e_sd_shift);
      const double sd_unscale = (e_sd_shift == 0) ? 1.0 : std::ldexp(1.0, -e_sd_shift);
      T diff_mean = 0.0;
      double norm_diff_mean = 0.0;
      for (size_t i = 0; i < m; ++i) {
        add_step_inc_exact(s, i, z[i], cum_ex_sd);
        add_step_inc_exact(s, i, z[i], delta_exact);
        add_step_rate_delta_exact(i, true, delta_exact);
        const double cum_exact = cum_ex_sd.value();
        const double d_exact = delta_exact.value();

        T cum = cum_exact;
        if constexpr (!std::is_same_v<T, double>) {
          T step_t = 0.0;
          if (!eval_special_diff_step(s, i, z[i], step_t)) {
            if (use_factored_step(s, i, z[i])) step_t = s.diff[i] * (z[i] - 0.5 * s.diff[i]);
            else step_t = s.vdrift[i] + s.diff[i] * z[i];
          }
          const double sv = value(step_t);
          if (std::isfinite(sv)) cum_centered = cum_centered + (step_t - sv);
          cum = cum_centered + cum_exact;
        }
        const T ex = cum - suffix_rate_t(i);
        const double ex_v = value(ex);
        const double exp_ex = std::exp(ex_v);
        T delta = 0.0;
        if constexpr (std::is_same_v<T, double>) {
          delta = d_exact;
        } else {
          T delta_raw = 0.0;
          if (direct_pref_rate_ok) {
            pref_rate = pref_rate + (*eff_rate)[i] * dt_step;
            delta_raw = cum + pref_rate;
          } else {
            delta_raw = ex + total_rate_t();
          }
          if (std::isfinite(d_exact) && std::isfinite(value(delta_raw)) && d_exact != value(delta_raw)) {
            delta = (delta_raw - value(delta_raw)) + d_exact;
          } else {
            delta = delta_raw;
          }
        }
        const T term = (e_sd_shift == 0)
                           ? T(exp(ex) * ((s.spot - strike) - strike * expm1(-delta)))
                           : T(exp(ex) * ((s.spot * sd_scale - strike * sd_scale) -
                                          (strike * sd_scale) * expm1(-delta)));
        const double nterm = exp_ex * ((m_s_norm - m_k_disc) - m_k_disc * std::expm1(-d_exact));
        if (i == 0) {
          diff_mean = term;
          norm_diff_mean = nterm;
        } else {
          diff_mean = diff_mean + (term - diff_mean) / double(i + 1);
          norm_diff_mean += (nterm - norm_diff_mean) / double(i + 1);
        }
      }
      const T diff_rescaled = (e_sd_shift == 0) ? diff_mean : T(diff_mean * sd_unscale);
      if (!std::isfinite(value(diff_rescaled))) return PayoffStatus::NonFiniteAvg;
      const bool cert_itm_sd = (cert_sd == detail::MoneynessCert::CertifiedITM);
      double exact_payoff = 0.0;
      if (cert_itm_sd) {
        exact_payoff = detail::scale_exact_sum_exp_div(exact_diff_sum, -total_r, m * 40320u, extra_exp_sd);
        if (!std::isfinite(exact_payoff)) return PayoffStatus::NonFiniteAvg;
      }
      const bool is_itm =
          cert_itm_sd ||
          ((value(diff_rescaled) > 0.0) || (value(diff_rescaled) == 0.0 && norm_diff_mean > 0.0));
      if (!is_itm) {
        out = T(0.0);
      } else if (cert_itm_sd) {
        if constexpr (std::is_same_v<T, double>) {
          out = exact_payoff;
        } else if (exact_payoff != value(diff_rescaled)) {
          out = (diff_rescaled - value(diff_rescaled)) + exact_payoff;
        } else {
          out = diff_rescaled;
        }
      } else {
        out = diff_rescaled;
      }
      return PayoffStatus::Ok;
    }
  }
  if ((std::fabs(avg_v - ds_v) <= 1e-6 * std::max(avg_v, ds_v) ||
       std::max(avg_v, ds_v) < 0x1.0p-960 ||
       (rate_partial_near_tie && avg_v > ds_v)) &&
      strike > 0.0) {
    // Share the certified bounded-expansion moneyness-sign check BEFORE evaluating `strict_itm`
    // (covers extreme_obs / subnormal-spot fixtures such as spot=strike=denorm_min(), a=2^-60
    // and non-tiny cancellation ties such as spot=1, strike=1.5, rate=0x1.9f323ecbf984cp-2).
    detail::ExactSum tie_cert_sum;
    int tie_cert_extra_exp = 0;
    detail::MoneynessCert tie_cert = detail::MoneynessCert::NotApplicable;
    certify_moneyness_sign(detail::MoneynessBranch::ExtremeNearTie, true, tie_cert_sum, tie_cert_extra_exp, tie_cert);
    if (tie_cert == detail::MoneynessCert::Inconclusive) return PayoffStatus::UncertifiedMoneyness;
    if (tie_cert == detail::MoneynessCert::CertifiedNonExercise) {
      out = T(0.0);
      return PayoffStatus::Ok;
    }
    // Either discounted operands are close enough for catastrophic cancellation (even when
    // undiscounted spot != strike, e.g. spot=1, strike=0.5, rate={0,-600}, z0=0.5+2^-43+2^-45)
    // OR both operands lie in/near the subnormal range where rounding avg and disc_strike
    // separately before subtraction can corrupt the rounded payoff.
    // Compute BOTH moneyness and strike-exponent-aligned difference in an ExactSum expansion so
    // large opposing terms cancel cleanly without erasing smaller observations or tiny perturbations.
    // Track certified per-prefix truncation/rounding error bounds (`bk_errs`), adaptively refining
    // the tiny-delta Taylor degree (4 -> 8 -> 12 -> 16) whenever prefix cancellation exposes the
    // remainder, and failing closed (`UncertifiedRateGreek`) if any representable rate sensitivity
    // remains uncertified after refinement.
    int e_sp = 0;
    const double m_sp = std::frexp(value(s.spot), &e_sp);
    const int e_ratio = e_sp - e_k_disc;
    const bool have_rate_vec = have_exact_rates;
    auto add_tie_err_pow2 = [](detail::ExactSum& err_acc, double coeff, int64_t exp2) {
      if (!(coeff > 0.0)) return;
      const int64_t clamped = (exp2 < -3450) ? -3450 : exp2;
      if (clamped <= 2500) err_acc.add_scaled_product(coeff, 1.0, static_cast<int>(clamped));
      else err_acc.add(std::numeric_limits<double>::infinity());
    };
    auto build_tie_prefixes = [&](int max_taylor_deg,
                                  detail::ExactSum& diff_sum_out,
                                  detail::ExactSum& diff_err_out,
                                  std::vector<detail::ExactSum>& bk_sums_out,
                                  std::vector<detail::ExactSum>& bk_errs_out,
                                  std::vector<uint8_t>& bk_uncert_out,
                                  std::vector<int64_t>& bk_tail_exp_ub_out,
                                  detail::ExactSum& scaled_rate_out,
                                  double& scale_out,
                                  bool& unambiguous_out,
                                  bool& cum_nf_out,
                                  bool& any_tail_out,
                                  bool& used_tiny_out) {
      diff_sum_out = detail::ExactSum{};
      diff_err_out = detail::ExactSum{};
      scaled_rate_out = detail::ExactSum{};
      unambiguous_out = false;
      cum_nf_out = false;
      any_tail_out = false;
      used_tiny_out = false;
      bool prefix_uncert = false;
      int64_t prefix_tail_exp_ub = std::numeric_limits<int64_t>::min();
      if constexpr (!std::is_same_v<T, double>) {
        if (have_rate_vec) {
          bk_sums_out.assign(m, detail::ExactSum{});
          bk_errs_out.assign(m, detail::ExactSum{});
          bk_uncert_out.assign(m, 0u);
          bk_tail_exp_ub_out.assign(m, std::numeric_limits<int64_t>::min());
        }
      }
      // Exact integer factorials 0!..17! (16! = 20,922,789,888,000 < 2^45 and 17! < 2^53 are
      // bit-exact in binary64). Scaling all prefix sums by `kScale = max_taylor_deg!` makes EVERY
      // Taylor coefficient `kScale / k!` (k = 0..max_taylor_deg) an EXACT integer with ZERO
      // coefficient rounding error!
      constexpr double kFact[18] = {
          1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0,
          39916800.0, 479001600.0, 6227020800.0, 87178291200.0, 1307674368000.0,
          20922789888000.0, 355687428096000.0,
      };
      const double kScale = kFact[max_taylor_deg];
      scale_out = kScale;
      const double msp_s_hi = m_sp * kScale;
      const double msp_s_lo = std::fma(m_sp, kScale, -msp_s_hi);
      const double mkd_s_hi = m_k_disc * kScale;
      const double mkd_s_lo = std::fma(m_k_disc, kScale, -mkd_s_hi);
      auto add_msp_scaled = [&](detail::ExactSum& dst, double fac, int sh) {
        if (fac == 0.0) return;
        dst.add_scaled_product(msp_s_hi, fac, sh);
        if (msp_s_lo != 0.0) dst.add_scaled_product(msp_s_lo, fac, sh);
      };
      auto add_neg_mkd = [&](detail::ExactSum& dst) {
        dst.add(-mkd_s_hi);
        if (mkd_s_lo != 0.0) dst.add(-mkd_s_lo);
      };
      detail::ExactSum delta_exact_tie;
      detail::ExactSum cum_ex_tie;
      for (size_t i = 0; i < m; ++i) {
        if constexpr (!std::is_same_v<T, double>) {
          if (have_rate_vec) {
            // Exact `kScale`-scaled prefix rate bracket B_i = kScale * (m*m_k_disc - sum_{j<i} o_j).
            detail::ExactSum bk;
            for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
              for (double v : diff_sum_out.buckets[b].e) {
                if (v != 0.0) bk.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
              }
            }
            bk.add_scaled_product(double(m - i), mkd_s_hi, 0);
            if (mkd_s_lo != 0.0) bk.add_scaled_product(double(m - i), mkd_s_lo, 0);
            bk_sums_out[i] = std::move(bk);
            bk_errs_out[i] = diff_err_out;
            bk_uncert_out[i] = prefix_uncert ? 1u : 0u;
            bk_tail_exp_ub_out[i] = prefix_tail_exp_ub;
          }
        }
        if (!add_step_inc_exact(s, i, z[i], cum_ex_tie)) cum_nf_out = true;
        const double rem_d = value(s.rem_rate[i]);
        double d_i = 0.0;
        if (!cum_nf_out) {
          add_step_inc_exact(s, i, z[i], delta_exact_tie);
          const bool tie_allow_sc = (s.rate_shift >= -3400 && s.rate_shift <= 2400);
          (void)add_step_rate_delta_exact(i, tie_allow_sc, delta_exact_tie);
          d_i = delta_exact_tie.value();
        } else {
          d_i = cum_ex_tie.value() + (total_r - rem_d);
        }
        const double arg_i = (d_i + double(e_ratio) * kLn2Hi) + double(e_ratio) * kLn2Lo;
        if (arg_i > 1700.0) {
          unambiguous_out = true;
          break;
        }
        bool added_obs_term = false;
        const bool delta_is_exact_zero = (!cum_nf_out) ? (delta_exact_tie.exact_sign() == 0) : (d_i == 0.0);
        if (delta_is_exact_zero && std::abs(e_ratio) <= 600) {
          add_msp_scaled(diff_sum_out, 1.0, e_ratio);
          add_neg_mkd(diff_sum_out);
          added_obs_term = true;
        } else if (!cum_nf_out && !delta_is_exact_zero && std::abs(e_ratio) <= 600 && std::fabs(d_i) <= 1e-3) {
          const auto de = delta_exact_tie.exact_expansion();
          if (!de.is_special && !de.comp.empty() && de.comp.back() != 0.0) {
            int eh = 0;
            (void)std::frexp(de.comp.back(), &eh);
            const int64_t e_d = int64_t(de.shift) + int64_t(eh);
            if (e_d <= -30) {
              used_tiny_out = true;
              add_msp_scaled(diff_sum_out, 1.0, e_ratio);
              add_neg_mkd(diff_sum_out);
              detail::ExactSum d_unit;
              for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                if (delta_exact_tie.buckets[b].e.empty()) continue;
                const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]);
                for (double v : delta_exact_tie.buckets[b].e) {
                  if (v == 0.0) continue;
                  int ev = 0;
                  const double mv = std::frexp(v, &ev);
                  const int64_t tot_orig = bsh + int64_t(ev);
                  const int64_t sh1 = tot_orig + int64_t(e_ratio);
                  if (sh1 >= -3450 && sh1 <= 2450) {
                    add_msp_scaled(diff_sum_out, mv, static_cast<int>(sh1));
                  } else if (sh1 < -3450) {
                    add_tie_err_pow2(diff_err_out, m_sp * kScale, sh1 + 2);
                  }
                  const int64_t u_sh = tot_orig - e_d;
                  if (u_sh >= -3400 && u_sh <= 2400) {
                    d_unit.add_scaled_product(mv, 1.0, static_cast<int>(u_sh));
                  } else if (u_sh < -3400) {
                    add_tie_err_pow2(diff_err_out, m_sp * kScale, int64_t(e_ratio) + 2 * e_d + u_sh + 4);
                  }
                }
              }
              detail::ExactSum pow_k = d_unit;
              bool broke_early = false;
              for (int k = 2; k <= max_taylor_deg; ++k) {
                detail::ExactSum next_pow;
                bool mul_err = false;
                int64_t mul_err_e = -10000;
                detail::exact_sum_mul_bounded(pow_k, d_unit, 8, next_pow, mul_err, mul_err_e);
                pow_k = std::move(next_pow);
                const int64_t k_base = int64_t(e_ratio) + int64_t(k) * e_d;
                const double c_int = kScale / kFact[k];  // exact integer!
                if (mul_err) add_tie_err_pow2(diff_err_out, m_sp * c_int, k_base + mul_err_e + 2);
                if (k_base <= -3450) {
                  add_tie_err_pow2(diff_err_out, 2.0 * m_sp * c_int, k_base + 1);
                  broke_early = true;
                  break;
                }
                const double ch = m_sp * c_int;
                const double cl = std::fma(m_sp, c_int, -ch);
                for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
                  if (pow_k.buckets[b].e.empty()) continue;
                  const int64_t bsh = int64_t(detail::ExactSum::kShifts[b]) + k_base;
                  for (double v : pow_k.buckets[b].e) {
                    if (v == 0.0) continue;
                    int ev = 0;
                    const double mv = std::frexp(v, &ev);
                    const int64_t sh = bsh + int64_t(ev);
                    if (sh >= -3450 && sh <= 2450) {
                      diff_sum_out.add_scaled_product(ch, mv, static_cast<int>(sh));
                      if (cl != 0.0) diff_sum_out.add_scaled_product(cl, mv, static_cast<int>(sh));
                    } else if (sh < -3450) {
                      add_tie_err_pow2(diff_err_out, m_sp * c_int, sh + 2);
                    }
                  }
                }
              }
              if (!broke_early) {
                const int next_k = max_taylor_deg + 1;
                add_tie_err_pow2(diff_err_out, 2.0 * m_sp * (kScale / kFact[next_k]),
                                 int64_t(e_ratio) + int64_t(next_k) * e_d + 1);
              }
              added_obs_term = true;
            }
          }
        }
        if (!added_obs_term && !cum_nf_out && std::isfinite(d_i) && std::fabs(d_i) <= 5000.0) {
          double eh = 0.0, el = 0.0;
          int ep = 0;
          if (detail::dd_exp_exact_sum(delta_exact_tie, eh, el, ep)) {
            const int64_t sh_tot = int64_t(e_ratio) + int64_t(ep);
            if (sh_tot >= -3400 && sh_tot <= 2400) {
              add_neg_mkd(diff_sum_out);
              add_msp_scaled(diff_sum_out, eh, static_cast<int>(sh_tot));
              if (el != 0.0) add_msp_scaled(diff_sum_out, el, static_cast<int>(sh_tot));
              add_tie_err_pow2(diff_err_out, m_sp * kScale, detail::dd_exp_err_exp_ub(sh_tot, std::fabs(d_i)));
              added_obs_term = true;
            }
          }
        }
        if (!added_obs_term) {
          if (cum_nf_out) prefix_uncert = true;
          if (std::abs(e_ratio) <= 600 && std::fabs(d_i) <= 1e-3) {
            add_msp_scaled(diff_sum_out, 1.0, e_ratio);
            add_neg_mkd(diff_sum_out);
            if (d_i != 0.0) {
              const double em1 = std::expm1(d_i);
              if (!std::isfinite(em1)) {
                prefix_uncert = true;
              } else {
                add_msp_scaled(diff_sum_out, em1, e_ratio);
                add_tie_err_pow2(diff_err_out, m_sp * kScale * std::fabs(em1), e_ratio - 47);
              }
            }
          } else if (std::fabs(arg_i) <= 1.0) {
            add_msp_scaled(diff_sum_out, 1.0, 0);
            add_neg_mkd(diff_sum_out);
            const double em1 = std::expm1(arg_i);
            if (!std::isfinite(em1)) {
              prefix_uncert = true;
            } else {
              add_msp_scaled(diff_sum_out, em1, 0);
              add_tie_err_pow2(diff_err_out, m_sp * kScale * (4.0 + std::fabs(d_i) + std::fabs(double(e_ratio))), -47);
            }
          } else {
            add_neg_mkd(diff_sum_out);
            if (std::isfinite(arg_i) && arg_i > -2400.0) {
              const int p_o = static_cast<int>(std::floor(arg_i / std::numbers::ln2));
              const double rem_o = (arg_i - double(p_o) * kLn2Hi) - double(p_o) * kLn2Lo;
              const double eo = std::exp(rem_o);
              if (!std::isfinite(eo)) {
                prefix_uncert = true;
              } else {
                add_msp_scaled(diff_sum_out, eo, p_o);
                add_tie_err_pow2(diff_err_out,
                                 m_sp * kScale * eo * (2.0 + std::fabs(d_i) + std::fabs(double(e_ratio))), p_o - 47);
              }
            } else if (std::isfinite(arg_i) ||
                       (!cum_nf_out && !delta_exact_tie.exact_expansion().is_special &&
                        delta_exact_tie.exact_sign() < 0)) {
              any_tail_out = true;
              if (std::isfinite(arg_i) && !cum_nf_out) {
                const double arg_ub = arg_i + std::ldexp(1.0 + std::fabs(d_i) + std::fabs(double(e_ratio)), -48);
                if (!std::isfinite(arg_ub) || arg_ub > 0.0) {
                  prefix_uncert = true;
                } else if (arg_ub < -1e15) {
                  prefix_tail_exp_ub = std::max(prefix_tail_exp_ub, -(int64_t{1} << 45));
                } else {
                  const int64_t p_ub = static_cast<int64_t>(std::ceil(arg_ub / std::numbers::ln2)) + 2;
                  if (p_ub >= -3450) {
                    add_tie_err_pow2(diff_err_out, m_sp * kScale, p_ub);
                  } else {
                    prefix_tail_exp_ub = std::max(prefix_tail_exp_ub, p_ub);
                  }
                }
              } else {
                prefix_uncert = true;
              }
            } else {
              prefix_uncert = true;
            }
          }
        }
        if (all_scaled_valid) {
          scaled_rate_out.add(value(s.total_rate_scaled));
          scaled_rate_out.add(-value(s.rem_rate_scaled[i]));
        }
      }
    };

    bool unambiguous_itm = false;
    detail::ExactSum diff_sum;
    detail::ExactSum diff_err;
    std::vector<detail::ExactSum> bk_sums;
    std::vector<detail::ExactSum> bk_errs;
    std::vector<uint8_t> bk_uncert;
    std::vector<int64_t> bk_tail_exp_ub;
    detail::ExactSum scaled_rate_exact;
    double tie_scale = 24.0;
    bool cum_nonfinite = false;
    bool any_positive_tail = false;
    bool used_tiny_taylor = false;
    int cur_taylor_deg = 4;
    build_tie_prefixes(cur_taylor_deg, diff_sum, diff_err, bk_sums, bk_errs, bk_uncert, bk_tail_exp_ub,
                       scaled_rate_exact, tie_scale, unambiguous_itm, cum_nonfinite, any_positive_tail,
                       used_tiny_taylor);
    const bool tie_cert_itm = (tie_cert == detail::MoneynessCert::CertifiedITM);
    const int ds_sign = tie_cert_itm ? 1 : (unambiguous_itm ? 1 : diff_sum.exact_sign());
    const bool strict_itm =
        tie_cert_itm ||
        unambiguous_itm ||
        (ds_sign > 0) ||
        (ds_sign == 0 && (scaled_rate_exact.exact_sign() > 0 || any_positive_tail));
    if (!strict_itm) {
      out = T(0.0);
      return PayoffStatus::Ok;
    }
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (detail::strict_itm_probe) *detail::strict_itm_probe = true;
#endif
    double scaled_diff_val = avg_v - ds_v;
    const double neg_tr_tie = have_exact_rates ? make_neg_total_rate_sum().value() : -total_r;
    if ((unambiguous_itm || ds_sign > 0) && std::isfinite(neg_tr_tie)) {
      int diff_exp = 0;
      if (!unambiguous_itm) {
        const auto ex_ds = diff_sum.exact_expansion();
        if (!ex_ds.is_special && !ex_ds.comp.empty() && ex_ds.comp.back() != 0.0) {
          int eh_ds = 0;
          (void)std::frexp(ex_ds.comp.back(), &eh_ds);
          diff_exp = ex_ds.shift + eh_ds;
        }
      }
      int e_m_diff = 0;
      (void)std::frexp(double(m), &e_m_diff);
      bool direct_diff_ok = false;
      bool uncert_tie = false;
      if ((unambiguous_itm || diff_exp >= 100 + e_m_diff) && !cum_nonfinite) {
        direct_diff_ok = try_direct_unit_diff(true, false, neg_tr_tie, scaled_diff_val, uncert_tie);
      }
      if (uncert_tie) return PayoffStatus::UncertifiedRounding;
      if (!direct_diff_ok && !unambiguous_itm) {
        if (tie_cert_itm) {
          scaled_diff_val = detail::scale_exact_sum_exp_div(tie_cert_sum, neg_tr_tie, m * 40320u, tie_cert_extra_exp);
        } else {
          scaled_diff_val = detail::scale_exact_sum_exp_div(diff_sum, neg_tr_tie, m * static_cast<uint64_t>(tie_scale), e_k_disc);
        }
      }
    }
    if constexpr (std::is_same_v<T, double>) {
      out = std::isfinite(scaled_diff_val) ? scaled_diff_val : (avg - disc_strike);
    } else if (have_rate_vec && !cum_nonfinite &&
               !unambiguous_itm && ds_sign > 0 && std::isfinite(neg_tr_tie) && std::isfinite(scaled_diff_val)) {
      // Differentiate the cancellation-safe difference directly via exact scaled partials for
      // spot, every vol[k] (via Setup::vol or verified make_setup provenance, or manual
      // vdrift[k]/diff[k]), and every rate[k] (via Setup::rate or verified make_setup provenance),
      // detaching the cancelled `avg - disc_strike` rate graph so equal-and-opposite rounded rate
      // adjoints cannot erase rho (e.g. rate={2^-60,-600}).
      // Keep e_k_disc as an exact integer power-of-two shift (never e_k_disc * ln(2)) and evaluate
      // spot/vol partials from direct `cum_i - rem_rate_i` unit observations when in ExactSum range
      // so zero-vol/zero-rate ties preserve exact delta == 1.0 without exp(+r)*exp(-r) round-trip.
      T exact_pay(scaled_diff_val);
      std::vector<detail::ExactSum> rem_exact(m);
      {
        detail::ExactSum rem_acc;
        for (size_t step = m; step-- > 0;) {
          rem_exact[step] = rem_acc;
          rem_acc.add_scaled_product(value((*eff_rate)[step]), s.q_dt, s.e_dt);
        }
      }
      bool direct_unit_ok = true;
      std::vector<double> unit_g(m, 0.0);
      {
        detail::ExactSum cum_u;
        for (size_t i = 0; i < m; ++i) {
          if (!add_step_inc_exact(s, i, z[i], cum_u)) { direct_unit_ok = false; break; }
          detail::ExactSum g_acc = cum_u;
          for (size_t b = 0; b < detail::ExactSum::kNumBuckets; ++b) {
            for (double v : rem_exact[i].buckets[b].e) {
              if (v != 0.0) g_acc.add_scaled_product(-v, 1.0, detail::ExactSum::kShifts[b]);
            }
          }
          const double gi = g_acc.value();
          if (!std::isfinite(gi) || gi <= -2000.0 || gi >= 2000.0) { direct_unit_ok = false; break; }
          unit_g[i] = gi;
        }
      }
      auto make_empty_vol_d_inc = [&](size_t k, int& extra_shift_out) -> T {
        extra_shift_out = 0;
        const double df = value(s.diff[k]);
        if (detail::use_factored_step(s, k, z[k]) && std::isfinite(df)) {
          const double zd = z[k] - df;
          if (std::isfinite(zd)) {
            return T((s.diff[k] - df) * zd);
          }
          extra_shift_out = 1;
          return T((s.diff[k] - df) * (0.5 * z[k] - 0.5 * df));
        }
        return T((s.vdrift[k] - value(s.vdrift[k])) + (s.diff[k] - df) * z[k]);
      };
#ifdef QC_MC_INTERNAL_TEST_HOOKS
      if (detail::tie_direct_unit_probe) *detail::tie_direct_unit_probe = direct_unit_ok;
#endif
      if (direct_unit_ok) {
        std::vector<detail::ExactSum> tail_unit(m);
        detail::ExactSum u_acc;
        for (size_t step = m; step-- > 0;) {
          const double gi = unit_g[step];
          if (gi == 0.0) {
            u_acc.add(1.0);
          } else {
            const int pg = static_cast<int>(std::floor(gi / std::numbers::ln2));
            const double rg = (gi - double(pg) * kLn2Hi) - double(pg) * kLn2Lo;
            u_acc.add_scaled_product(1.0, std::exp(rg), pg);
          }
          tail_unit[step] = u_acc;
        }
        // 1. Spot partial: (1 / m) * sum_{i=0}^{m-1} exp(cum_i - rem_rate_i)
        double m_ds = 0.0;
        int e_ds = 0;
        if (detail::exact_sum_exp_div_to_mant_exp(tail_unit[0], 0.0, m, 0, 1.0, m_ds, e_ds) &&
            e_ds >= -3500 && e_ds <= 3500) {
          exact_pay = exact_pay + detail::scale_pow2_t<T>(T(s.spot - value(s.spot)), m_ds, e_ds);
        }
        // 2. Vol partials: (spot / m) * (sum_{i>=k} exp(cum_i - rem_rate_i)) * d(inc_k)
        for (size_t k = 0; k < m; ++k) {
          if (const T* const vp = detail::effective_vol_ptr(s, k); vp != nullptr) {
            const double vv = value(*vp);
            detail::ExactSum dv_acc;
            detail::add_exact_local_vega_deriv_val(vv, s.sdt_man, s.sdt_exp, z[k], dv_acc);
            const auto ex_dv = dv_acc.exact_expansion();
            if (!ex_dv.is_special && !ex_dv.comp.empty() && ex_dv.comp.back() != 0.0) {
              int eh_dv = 0;
              (void)std::frexp(ex_dv.comp.back(), &eh_dv);
              const int e_dv = ex_dv.shift + eh_dv;
              const double m_dv = dv_acc.value_at_shift(e_dv);
              if (m_dv != 0.0) {
                double m_vk = 0.0;
                int e_vk = 0;
                if (detail::exact_sum_exp_div_to_mant_exp(tail_unit[k], 0.0, m, e_sp + e_dv, m_sp * m_dv, m_vk, e_vk) &&
                    e_vk >= -3500 && e_vk <= 3500) {
                  exact_pay = exact_pay + detail::scale_pow2_t<T>(T(*vp - vv), m_vk, e_vk);
                }
              }
            }
          } else {
            int inc_sh = 0;
            const T d_inc_k = make_empty_vol_d_inc(k, inc_sh);
            if (d_inc_k.active()) {
              double m_vk = 0.0;
              int e_vk = 0;
              if (detail::exact_sum_exp_div_to_mant_exp(tail_unit[k], 0.0, m, e_sp + inc_sh, m_sp, m_vk, e_vk) &&
                  e_vk >= -3500 && e_vk <= 3500) {
                exact_pay = exact_pay + detail::scale_pow2_t<T>(d_inc_k, m_vk, e_vk);
              }
            }
          }
        }
      } else {
        // Fallback when unit observations exceed ExactSum range: use scaled frame with exact integer e_k_disc.
        const double mkd_fb_hi = m_k_disc * tie_scale;
        const double mkd_fb_lo = std::fma(m_k_disc, tie_scale, -mkd_fb_hi);
        detail::ExactSum obs_tot = diff_sum;
        obs_tot.add_scaled_product(double(m), mkd_fb_hi, 0);
        if (mkd_fb_lo != 0.0) obs_tot.add_scaled_product(double(m), mkd_fb_lo, 0);
        double m_ds = 0.0;
        int e_ds = 0;
        if (detail::exact_sum_exp_div_to_mant_exp(obs_tot, neg_tr_tie, m, e_k_disc - e_sp, 1.0 / (m_sp * tie_scale), m_ds, e_ds) &&
            e_ds >= -3500 && e_ds <= 3500) {
          exact_pay = exact_pay + detail::scale_pow2_t<T>(T(s.spot - value(s.spot)), m_ds, e_ds);
        }
        for (size_t k = 0; k < m; ++k) {
          if (const T* const vp = detail::effective_vol_ptr(s, k); vp != nullptr) {
            const double vv = value(*vp);
            detail::ExactSum dv_acc;
            detail::add_exact_local_vega_deriv_val(vv, s.sdt_man, s.sdt_exp, z[k], dv_acc);
            const auto ex_dv = dv_acc.exact_expansion();
            if (!ex_dv.is_special && !ex_dv.comp.empty() && ex_dv.comp.back() != 0.0) {
              int eh_dv = 0;
              (void)std::frexp(ex_dv.comp.back(), &eh_dv);
              const int e_dv = ex_dv.shift + eh_dv;
              const double m_dv = dv_acc.value_at_shift(e_dv);
              if (m_dv != 0.0) {
                detail::ExactSum tail_obs = diff_sum;
                tail_obs.merge_from(bk_sums[k]);
                double m_vk = 0.0;
                int e_vk = 0;
                if (detail::exact_sum_exp_div_to_mant_exp(tail_obs, neg_tr_tie, m, e_k_disc + e_dv, m_dv / tie_scale, m_vk, e_vk) &&
                    e_vk >= -3500 && e_vk <= 3500) {
                  exact_pay = exact_pay + detail::scale_pow2_t<T>(T(*vp - vv), m_vk, e_vk);
                }
              }
            }
          } else {
            int inc_sh = 0;
            const T d_inc_k = make_empty_vol_d_inc(k, inc_sh);
            if (d_inc_k.active()) {
              detail::ExactSum tail_obs = diff_sum;
              tail_obs.merge_from(bk_sums[k]);
              double m_vk = 0.0;
              int e_vk = 0;
              if (detail::exact_sum_exp_div_to_mant_exp(tail_obs, neg_tr_tie, m, e_k_disc + inc_sh, 1.0 / tie_scale, m_vk, e_vk) &&
                  e_vk >= -3500 && e_vk <= 3500) {
                exact_pay = exact_pay + detail::scale_pow2_t<T>(d_inc_k, m_vk, e_vk);
              }
            }
          }
        }
      }
      // 3. Rate partials: (2^e_k_disc * exp(-total_r) / (m * tie_scale)) * bk_sums[k] * dt.
      //    Verify certified remainder bounds `bk_errs[k]`, omitted-observation exponent upper bounds
      //    `bk_tail_exp_ub[k]`, and fallback uncertainty flags `bk_uncert[k]`, adaptively refining the
      //    tiny-delta Taylor degree (4 -> 8 -> 12 -> 16) when prefix cancellation exposes the remainder,
      //    and failing closed (`UncertifiedRateGreek`) if any representable rate sensitivity stays uncertified.
      double bk_scale = tie_scale;
      while (used_tiny_taylor && cur_taylor_deg < 16) {
        bool any_need = false;
        for (size_t k = 0; k < m; ++k) {
          if (detail::bk_exceeds_rel_err(bk_sums[k], bk_errs[k], 56)) { any_need = true; break; }
        }
        if (!any_need) break;
        cur_taylor_deg += 4;
        detail::ExactSum d_ref, de_ref, sr_ref;
        bool u_ref = false, nf_ref = false, at_ref = false, ut_ref = false;
        build_tie_prefixes(cur_taylor_deg, d_ref, de_ref, bk_sums, bk_errs, bk_uncert, bk_tail_exp_ub,
                           sr_ref, bk_scale, u_ref, nf_ref, at_ref, ut_ref);
      }
#ifdef QC_MC_INTERNAL_TEST_HOOKS
      if (detail::tie_taylor_deg_probe) *detail::tie_taylor_deg_probe = cur_taylor_deg;
      if (detail::bk_tail_exp_ub_probe) *detail::bk_tail_exp_ub_probe = bk_tail_exp_ub;
#endif
      int e_bk_scale = 0;
      (void)std::frexp(bk_scale, &e_bk_scale);
      int e_m_bits = 0;
      (void)std::frexp(double(m), &e_m_bits);
      for (size_t k = 0; k < m; ++k) {
        const PayoffStatus r_st = detail::certify_rate_prefix(
            bk_sums[k], bk_errs[k], bk_uncert[k], bk_tail_exp_ub[k],
            e_bk_scale, e_m_bits, m, e_k_disc, s.e_dt, s.q_dt, bk_scale, neg_tr_tie);
        if (r_st != PayoffStatus::Ok) return r_st;
        double m_rk = 0.0;
        int e_rk = 0;
        if (detail::exact_sum_exp_div_to_mant_exp(bk_sums[k], neg_tr_tie, m, e_k_disc + s.e_dt, s.q_dt / bk_scale, m_rk, e_rk) &&
            e_rk >= -3500 && e_rk <= 3500) {
          exact_pay = exact_pay + detail::scale_pow2_t<T>(T((*eff_rate)[k] - value((*eff_rate)[k])), m_rk, e_rk);
        }
      }
      out = exact_pay;
    } else {
      const T raw_diff = avg - disc_strike;
      if (std::isfinite(scaled_diff_val) && std::isfinite(value(raw_diff)) && scaled_diff_val != value(raw_diff)) {
        out = (raw_diff - value(raw_diff)) + scaled_diff_val;
      } else {
        out = raw_diff;
      }
    }
    return PayoffStatus::Ok;
  }
  out = max(avg - disc_strike, 0.0);
  return PayoffStatus::Ok;
}

template <class T>
T path_payoff_unchecked(const Setup<T>& s, const double* z, double strike) {
  if constexpr (!std::is_same_v<T, double>) {
    struct TapeRollbackGuard {
      aad::Tape* tape = nullptr;
      aad::Tape::Mark saved{};
      bool committed = false;
      explicit TapeRollbackGuard(aad::Tape* t) : tape(t), saved(t ? t->mark() : aad::Tape::Mark{}) {}
      ~TapeRollbackGuard() noexcept {
        if (!committed && tape && aad::Tape::active() == tape) {
          try { tape->rewind(saved); } catch (...) {}
        }
      }
    };
    TapeRollbackGuard guard(aad::Tape::active());
    T out = 0.0;
    const PayoffStatus st = path_payoff_eval(s, z, strike, out);
    if (st != PayoffStatus::Ok) throw_payoff_status(st);
    guard.committed = true;
    return out;
  } else {
    T out = 0.0;
    const PayoffStatus st = path_payoff_eval(s, z, strike, out);
    if (st != PayoffStatus::Ok) throw_payoff_status(st);
    return out;
  }
}

}  // namespace detail

// Every rate enters as an exponent-scaled per-step product `rate[k] * dt` fed directly into
// an exact 12-bucket non-overlapping expansion (`detail::ExactSum`, shifts -3072..+2560 with
// exact IEEE-754 round-to-nearest-even extraction) before binary64 multiplication can overflow. Suffix and total sums preserve exact finite cancellations
// (e.g. `{-DBL_MAX, -DBL_MAX, DBL_MAX, DBL_MAX}`, `{denorm_min(), -DBL_MAX, DBL_MAX}`, and
// `{4H, H+u, -H, 8*(-H/2)} == u`) across `double`, `aad::AD`, and `aad::naive::Var` while
// retaining exact unit partials. Unambiguously positive-overflowing integrated rates (`+inf`,
// e.g. `rate[k]*dt = +inf` with no opposing `-inf`) discount unambiguously to `exp(-inf) = 0`
// across all three types, whereas negative-infinite rates or indeterminate cancellations
// fail closed with `std::overflow_error` across all three types. Both `sqrt(dt)` and
// `rate[k] * dt` use exponent-safe power-of-two scaling (`std::frexp` / `std::ldexp`), and
// the variance drift is formed from `diff = vol * sqrt(dt)` as `(-0.5 * diff) * diff`.
//
// Public boundary: validates shape, finite domains, AND live tape identities of every active
// handle (`spot`, `vol`, `rate`) BEFORE recording any node onto the active tape.
template <class T>
Setup<T> make_setup(const T& spot, const std::vector<T>& vol, const std::vector<T>& rate, double maturity) {
  using aad::value;
  if (vol.empty() || vol.size() != rate.size())
    throw std::invalid_argument("mc_asian: vol and rate curves must be non-empty and equal length");
  if (!(maturity > 0.0) || !std::isfinite(maturity))
    throw std::invalid_argument("mc_asian: maturity must be finite and positive");
  if (!(value(spot) > 0.0) || !std::isfinite(value(spot)))
    throw std::invalid_argument("mc_asian: spot must be finite and positive");
  for (const T& v : vol)
    if (!std::isfinite(value(v)) || value(v) < 0.0)
      throw std::invalid_argument("mc_asian: vol must be finite and non-negative");
  for (const T& r : rate)
    if (!std::isfinite(value(r))) throw std::invalid_argument("mc_asian: rate must be finite");
  aad::require_live_if_active(spot);
  for (const T& v : vol) aad::require_live_if_active(v);
  for (const T& r : rate) aad::require_live_if_active(r);
  const size_t m = vol.size();
  int e_t = 0, e_m = 0;
  const double mt = std::frexp(maturity, &e_t);
  const double mm = std::frexp(double(m), &e_m);
  const double q_dt = mt / mm;  // in (0.5, 2.0): rounded binary64 significand ratio of dt = maturity / m
  const int e_dt = e_t - e_m;
  double q_s = q_dt;
  int e_s = e_dt;
  if (e_s & 1) { q_s *= 2.0; --e_s; }
  const double sdt = std::ldexp(std::sqrt(q_s), e_s / 2);
  if (!(sdt > 0.0) || !std::isfinite(sdt))
    throw std::overflow_error("mc_asian: non-representable diffusion timestep scale");
  const bool subnormal_dt = (e_dt < -1000);
  const double dt = subnormal_dt ? 0.0 : (maturity / double(m));
  const int e1 = e_dt / 2;
  const int e2 = e_dt - e1;
  const double s1 = subnormal_dt ? std::ldexp(1.0, e1) : 1.0;
  const double s2 = subnormal_dt ? std::ldexp(q_dt, e2) : dt;
  int e_qs = 0;
  const double m_qs = std::frexp(std::sqrt(q_s), &e_qs);
  Setup<T> s;
  s.spot = spot;
  s.vol = vol;
  s.rate = rate;
  s.e_dt = e_dt;
  s.q_dt = q_dt;
  s.sdt_man = m_qs;
  s.sdt_exp = e_s / 2 + e_qs;
  s.vdrift.resize(m); s.diff.resize(m); s.rem_rate.resize(m);
  for (size_t i = 0; i < m; ++i) {
    s.diff[i] = vol[i] * sdt;
    s.vdrift[i] = (-0.5 * s.diff[i]) * s.diff[i];
  }
  if (e_dt >= 0) {
    s.has_rate_centered = true;
    s.rem_rate_centered.assign(m, 0.0);
    if constexpr (!std::is_same_v<T, double>) {
      for (size_t i = m - 1; i > 0; --i) {
        const T rc = (rate[i] - value(rate[i])) * q_dt;
        s.rem_rate_centered[i - 1] = s.rem_rate_centered[i] + rc;
      }
      const T rc0 = (rate[0] - value(rate[0])) * q_dt;
      s.total_rate_centered = s.rem_rate_centered[0] + rc0;
    }
  }
  detail::ExactSum rate_sum;
  s.rem_rate[m - 1] = 0.0;  // empty suffix at maturity: the terminal observation carries no rate term
  int max_rate_exp = std::numeric_limits<int>::min();
  bool any_nonzero_rate = false;
  for (size_t i = 0; i < m; ++i) {
    const double rv = value(rate[i]);
    if (rv != 0.0) {
      any_nonzero_rate = true;
      int er = 0;
      (void)std::frexp(rv, &er);
      max_rate_exp = std::max(max_rate_exp, er + e_dt);
    }
  }
  const bool huge_rates = any_nonzero_rate && (max_rate_exp > 960);
  const bool tiny_rates = any_nonzero_rate && (max_rate_exp < -500);
  if (huge_rates) {
    // Dynamic power-of-two scaled suffix chain keeps intermediate sums finite across the entire
    // binary64 product range (including DBL_MAX * 2^64 before cancelling back to finite totals),
    // re-anchoring exact unscaled finite primals (down to denorm_min()) and matching +inf/-inf/NaN
    // identically across double, AD, and naive::Var without discarding rate derivatives.
    const int chain_shift = std::max(64, max_rate_exp - 940);
    const double dt_s = std::ldexp(q_dt, e_dt - chain_shift);
    auto unscale_chain = [&](const T& v) -> T {
      T acc = v;
      int rem = chain_shift;
      while (rem > 512) { acc = acc * std::ldexp(1.0, 512); rem -= 512; }
      if (rem > 0) acc = acc * std::ldexp(1.0, rem);
      return acc;
    };
    T acc_s = 0.0;
    auto commit_scaled = [&](const T& r_i, T& dst) {
      rate_sum.add_scaled_product(value(r_i), q_dt, e_dt);
      const double exact_s = rate_sum.value_at_shift(chain_shift);
      const double exact_u = rate_sum.value();
      if constexpr (std::is_same_v<T, double>) {
        acc_s = exact_s;
        dst = exact_u;
      } else {
        const double raw_s = value(acc_s) + value(r_i) * dt_s;
        if (std::isfinite(exact_s) && std::isfinite(raw_s) && exact_s != raw_s) {
          acc_s = ((acc_s + r_i * dt_s) - raw_s) + exact_s;
        } else {
          acc_s = acc_s + r_i * dt_s;
        }
        const T raw_u = unscale_chain(acc_s);
        if (std::isfinite(exact_u) && std::isfinite(value(raw_u)) && exact_u != value(raw_u)) {
          dst = (raw_u - value(raw_u)) + exact_u;
        } else if (!std::isfinite(exact_u)) {
          dst = exact_u;
        } else {
          dst = raw_u;
        }
      }
    };
    for (size_t i = m - 1; i > 0; --i) commit_scaled(rate[i], s.rem_rate[i - 1]);
    commit_scaled(rate[0], s.total_rate);
  } else if (tiny_rates) {
    // Sub-normal / below-subnormal rate products: retain scaled exact sums at `rate_shift`
    // (negative power-of-two shift) so terms such as `denorm_min() / 2` remain normal through
    // summation and near-tie ATM payoff scaling before final rounding.
    const int r_shift = std::min(-1024, max_rate_exp - 20);
    s.rate_shift = r_shift;
    s.rem_rate_scaled.assign(m, 0.0);
    // Split total boost `-r_shift` across two safe normal scales so neither factor overflows
    // even when `rate[i] == denorm_min()` and `dt == denorm_min()`.
    const int total_exp = e_dt - r_shift;
    const int boost_r = total_exp / 2;
    const double s_r = std::ldexp(1.0, boost_r);
    const double s_dt = std::ldexp(q_dt, total_exp - boost_r);
    for (size_t i = m - 1; i > 0; --i) {
      rate_sum.add_scaled_product(value(rate[i]), q_dt, e_dt);
      const double exact_sc = rate_sum.value_at_shift(r_shift);
      const double exact_u = rate_sum.value();
      if constexpr (std::is_same_v<T, double>) {
        s.rem_rate_scaled[i - 1] = exact_sc;
        s.rem_rate[i - 1] = exact_u;
      } else {
        // Materialize intermediate T so AD statement compression never forms s_r * s_dt (> DBL_MAX)
        // as a single edge weight when total_exp > 1023.
        const T scaled_r = rate[i] * s_r;
        const T scaled_term = scaled_r * s_dt;
        const double raw_sc = value(s.rem_rate_scaled[i]) + value(scaled_term);
        if (std::isfinite(exact_sc) && std::isfinite(raw_sc) && exact_sc != raw_sc) {
          s.rem_rate_scaled[i - 1] = ((s.rem_rate_scaled[i] + scaled_term) - raw_sc) + exact_sc;
        } else {
          s.rem_rate_scaled[i - 1] = s.rem_rate_scaled[i] + scaled_term;
        }
        T term_u = 0.0;
        if (subnormal_dt) {
          const T half_u = rate[i] * s1;
          term_u = half_u * s2;
        } else {
          term_u = rate[i] * dt;
        }
        const double raw_u = value(s.rem_rate[i]) + value(term_u);
        if (std::isfinite(exact_u) && std::isfinite(raw_u) && exact_u != raw_u) {
          s.rem_rate[i - 1] = ((s.rem_rate[i] + term_u) - raw_u) + exact_u;
        } else {
          s.rem_rate[i - 1] = s.rem_rate[i] + term_u;
        }
      }
    }
    rate_sum.add_scaled_product(value(rate[0]), q_dt, e_dt);
    const double exact0_sc = rate_sum.value_at_shift(r_shift);
    const double exact0_u = rate_sum.value();
    if constexpr (std::is_same_v<T, double>) {
      s.total_rate_scaled = exact0_sc;
      s.total_rate = exact0_u;
    } else {
      const T scaled_r0 = rate[0] * s_r;
      const T scaled_term0 = scaled_r0 * s_dt;
      const double raw0_sc = value(s.rem_rate_scaled[0]) + value(scaled_term0);
      if (std::isfinite(exact0_sc) && std::isfinite(raw0_sc) && exact0_sc != raw0_sc) {
        s.total_rate_scaled = ((s.rem_rate_scaled[0] + scaled_term0) - raw0_sc) + exact0_sc;
      } else {
        s.total_rate_scaled = s.rem_rate_scaled[0] + scaled_term0;
      }
      T term0_u = 0.0;
      if (subnormal_dt) {
        const T half0_u = rate[0] * s1;
        term0_u = half0_u * s2;
      } else {
        term0_u = rate[0] * dt;
      }
      const double raw0_u = value(s.rem_rate[0]) + value(term0_u);
      if (std::isfinite(exact0_u) && std::isfinite(raw0_u) && exact0_u != raw0_u) {
        s.total_rate = ((s.rem_rate[0] + term0_u) - raw0_u) + exact0_u;
      } else {
        s.total_rate = s.rem_rate[0] + term0_u;
      }
    }
  } else if (!subnormal_dt) {
    for (size_t i = m - 1; i > 0; --i) {
      rate_sum.add_scaled_product(value(rate[i]), q_dt, e_dt);
      const double exact = rate_sum.value();
      const double raw_v = value(s.rem_rate[i]) + value(rate[i]) * dt;
      if constexpr (std::is_same_v<T, double>) {
        s.rem_rate[i - 1] = exact;
      } else if (std::isfinite(exact) && std::isfinite(raw_v) && exact != raw_v) {
        s.rem_rate[i - 1] = ((s.rem_rate[i] + rate[i] * dt) - raw_v) + exact;
      } else if (!std::isfinite(exact)) {
        s.rem_rate[i - 1] = exact;
      } else {
        s.rem_rate[i - 1] = s.rem_rate[i] + rate[i] * dt;
      }
    }
    rate_sum.add_scaled_product(value(rate[0]), q_dt, e_dt);
    const double exact0 = rate_sum.value();
    const double raw0_v = value(s.rem_rate[0]) + value(rate[0]) * dt;
    if constexpr (std::is_same_v<T, double>) {
      s.total_rate = exact0;
    } else if (std::isfinite(exact0) && std::isfinite(raw0_v) && exact0 != raw0_v) {
      s.total_rate = ((s.rem_rate[0] + rate[0] * dt) - raw0_v) + exact0;
    } else if (!std::isfinite(exact0)) {
      s.total_rate = exact0;
    } else {
      s.total_rate = s.rem_rate[0] + rate[0] * dt;
    }
  } else {
    // Two-stage normal scaling: neither s1 nor s2 underflows, so large rate * tiny dt stays
    // non-zero in both forward evaluation and reverse adjoint propagation.
    for (size_t i = m - 1; i > 0; --i) {
      const T half = rate[i] * s1;
      rate_sum.add_scaled_product(value(rate[i]), q_dt, e_dt);
      const double exact = rate_sum.value();
      const double raw_v = value(s.rem_rate[i]) + value(half) * s2;
      if constexpr (std::is_same_v<T, double>) {
        s.rem_rate[i - 1] = exact;
      } else if (std::isfinite(exact) && std::isfinite(raw_v) && exact != raw_v) {
        s.rem_rate[i - 1] = ((s.rem_rate[i] + half * s2) - raw_v) + exact;
      } else if (!std::isfinite(exact)) {
        s.rem_rate[i - 1] = exact;
      } else {
        s.rem_rate[i - 1] = s.rem_rate[i] + half * s2;
      }
    }
    const T half0 = rate[0] * s1;
    rate_sum.add_scaled_product(value(rate[0]), q_dt, e_dt);
    const double exact0 = rate_sum.value();
    const double raw0_v = value(s.rem_rate[0]) + value(half0) * s2;
    if constexpr (std::is_same_v<T, double>) {
      s.total_rate = exact0;
    } else if (std::isfinite(exact0) && std::isfinite(raw0_v) && exact0 != raw0_v) {
      s.total_rate = ((s.rem_rate[0] + half0 * s2) - raw0_v) + exact0;
    } else if (!std::isfinite(exact0)) {
      s.total_rate = exact0;
    } else {
      s.total_rate = s.rem_rate[0] + half0 * s2;
    }
  }
  auto& p = s.prov_;
  p.constructed = true;
  p.vol = vol;
  p.vol_id.resize(m);
  p.vol_val.resize(m);
  p.diff_id.resize(m);
  p.vdrift_id.resize(m);
  p.diff_val.resize(m);
  p.vdrift_val.resize(m);
  p.sdt_man = s.sdt_man;
  p.sdt_exp = s.sdt_exp;
  p.rate = rate;
  p.rate_id.resize(m);
  p.rate_val.resize(m);
  p.rem_rate_id.resize(m);
  p.rem_rate_val.resize(m);
  p.total_rate_id = aad::handle_id(s.total_rate);
  p.total_rate_val = value(s.total_rate);
  p.has_rate_centered = s.has_rate_centered;
  if (s.has_rate_centered) {
    p.rem_rate_centered_id.resize(m);
    p.total_rate_centered_id = aad::handle_id(s.total_rate_centered);
  }
  p.rate_shift = s.rate_shift;
  if (s.rate_shift < 0) {
    p.rem_rate_scaled_id.resize(m);
    p.rem_rate_scaled_val.resize(m);
    p.total_rate_scaled_id = aad::handle_id(s.total_rate_scaled);
    p.total_rate_scaled_val = value(s.total_rate_scaled);
  }
  for (size_t i = 0; i < m; ++i) {
    p.vol_id[i] = aad::handle_id(vol[i]);
    p.vol_val[i] = value(vol[i]);
    p.diff_id[i] = aad::handle_id(s.diff[i]);
    p.vdrift_id[i] = aad::handle_id(s.vdrift[i]);
    p.diff_val[i] = value(s.diff[i]);
    p.vdrift_val[i] = value(s.vdrift[i]);
    p.rate_id[i] = aad::handle_id(rate[i]);
    p.rate_val[i] = value(rate[i]);
    p.rem_rate_id[i] = aad::handle_id(s.rem_rate[i]);
    p.rem_rate_val[i] = value(s.rem_rate[i]);
    if (s.has_rate_centered) p.rem_rate_centered_id[i] = aad::handle_id(s.rem_rate_centered[i]);
    if (s.rate_shift < 0) {
      p.rem_rate_scaled_id[i] = aad::handle_id(s.rem_rate_scaled[i]);
      p.rem_rate_scaled_val[i] = value(s.rem_rate_scaled[i]);
    }
  }
  p.q_dt = s.q_dt;
  p.e_dt = s.e_dt;
  return s;
}

// Public boundary for single-path payoff evaluation: validates finite positive spot, non-NaN
// total_rate, non-empty equal-length curves, zero/passive terminal rate suffixes (including zero
// primal values across all centered rate fields when `has_rate_centered` is set), conditional
// scaled/centered/vol/rate metadata invariants, exact `z.size() == m` finite normal draw
// span, and finite non-negative strike before touching the active tape.
template <class T>
T path_payoff(const Setup<T>& s, std::span<const double> z, double strike) {
  using aad::value;
  if (!std::isfinite(value(s.spot)) || !(value(s.spot) > 0.0))
    throw std::invalid_argument("mc_asian: Setup spot must be finite and positive");
  if (std::isnan(value(s.total_rate)))
    throw std::invalid_argument("mc_asian: Setup total_rate must not be NaN");
  const size_t m = s.vdrift.size();
  if (m == 0 || s.diff.size() != m || s.rem_rate.size() != m)
    throw std::invalid_argument("mc_asian: Setup curves must be non-empty and equal length");
  if (value(s.rem_rate[m - 1]) != 0.0)
    throw std::invalid_argument("mc_asian: Setup terminal rate suffix must be zero");
  if constexpr (!std::is_same_v<T, double>) {
    if (s.rem_rate[m - 1].active())
      throw std::invalid_argument("mc_asian: Setup terminal rate suffix must be passive");
  }
  if (s.rate_shift > 0 || s.rate_shift < -4096 || (s.rate_shift < 0 && s.rem_rate_scaled.size() != m) ||
      (s.rate_shift == 0 && !s.rem_rate_scaled.empty()))
    throw std::invalid_argument("mc_asian: Setup scaled rate curves inconsistent with rate_shift");
  if (!s.rem_rate_scaled.empty()) {
    if (value(s.rem_rate_scaled[m - 1]) != 0.0)
      throw std::invalid_argument("mc_asian: Setup terminal scaled rate suffix must be zero");
    if constexpr (!std::is_same_v<T, double>) {
      if (s.rem_rate_scaled[m - 1].active())
        throw std::invalid_argument("mc_asian: Setup terminal scaled rate suffix must be passive");
    }
  }
  if ((s.has_rate_centered && (s.rem_rate_centered.size() != m || s.e_dt < -1200 || s.e_dt > 1200)) ||
      (!s.has_rate_centered && !s.rem_rate_centered.empty()))
    throw std::invalid_argument("mc_asian: Setup centered rate curves or e_dt inconsistent with has_rate_centered");
  if (s.has_rate_centered) {
    if (value(s.total_rate_centered) != 0.0)
      throw std::invalid_argument("mc_asian: Setup centered total_rate must have zero primal value");
    for (size_t i = 0; i < m; ++i) {
      if (value(s.rem_rate_centered[i]) != 0.0)
        throw std::invalid_argument("mc_asian: Setup centered rate suffix must have zero primal value");
    }
    if constexpr (!std::is_same_v<T, double>) {
      if (s.rem_rate_centered[m - 1].active())
        throw std::invalid_argument("mc_asian: Setup terminal centered rate suffix must be passive");
    }
  }
  if (!s.vol.empty() && (s.vol.size() != m || !std::isfinite(s.q_dt) || !(s.q_dt > 0.5 && s.q_dt < 2.0) ||
                         s.e_dt < -1200 || s.e_dt > 1200 || !std::isfinite(s.sdt_man) ||
                         !(s.sdt_man >= 0.5 && s.sdt_man < 1.0) ||
                         s.sdt_exp < -700 || s.sdt_exp > 700))
    throw std::invalid_argument("mc_asian: Setup vol/timestep metadata inconsistent");
  if (!s.rate.empty() && (s.rate.size() != m || !std::isfinite(s.q_dt) || !(s.q_dt > 0.5 && s.q_dt < 2.0) ||
                          s.e_dt < -1200 || s.e_dt > 1200))
    throw std::invalid_argument("mc_asian: Setup rate/timestep metadata inconsistent");
  if (z.size() != m)
    throw std::invalid_argument("mc_asian: normal draw span length must match Setup curve length");
  for (size_t i = 0; i < m; ++i) {
    if (!std::isfinite(z[i])) throw std::invalid_argument("mc_asian: normal draws must be finite");
  }
  if (!std::isfinite(strike) || strike < 0.0)
    throw std::invalid_argument("mc_asian: strike must be finite and non-negative");
  return detail::path_payoff_unchecked(s, z.data(), strike);
}

namespace detail {

// Correctly-rounded IEEE-754 round-to-nearest-even quotient of exact `num / (c1 + c2)`
// for any finite `ExactSum` and 64-bit integer counts `c1, c2` with `c1 + c2 > 0`. Retains
// all 65 denominator bits through the final midpoint decision (no premature double conversion
// of counts such as `2^53 + 1`).
inline double exact_div_u64_pair(const ExactSum& num, uint64_t c1, uint64_t c2, int extra_tail_sign) {
  const auto ex = num.exact_expansion();
  if (ex.is_special) return ex.special;
  if (ex.comp.empty() || ex.comp.back() == 0.0) return 0.0;

  ExactSum den;
  den.add_weighted_u64(1.0, c1);
  den.add_weighted_u64(1.0, c2);
  const double den_hi = den.value();
  int e_den = 0;
  const double m_den = std::frexp(den_hi, &e_den);
  int e_num = 0;
  (void)std::frexp(ex.comp.back(), &e_num);
  const int total_e_num = ex.shift + e_num;
  const double norm_num = num.value_at_shift(total_e_num);

  auto res_sign = [&](double cand) -> int {
    ExactSum r = num;
    r.add_weighted_u64(-cand, c1);
    r.add_weighted_u64(-cand, c2);
    const int rs = r.exact_sign();
    return (rs != 0) ? rs : extra_tail_sign;
  };

  auto check_overflow_bound = [&](bool positive) -> double {
    const double lim = positive ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
    const double half_ulp = positive ? std::ldexp(1.0, 970) : -std::ldexp(1.0, 970);
    ExactSum ov = num;
    ov.add_weighted_u64(-lim, c1);
    ov.add_weighted_u64(-lim, c2);
    ov.add_weighted_u64(-half_ulp, c1);
    ov.add_weighted_u64(-half_ulp, c2);
    int os = ov.exact_sign();
    if (os == 0) os = extra_tail_sign;
    // DBL_MAX has odd LSB (all 1s); IEEE-754 round-to-nearest-even sends the exact midpoint to +/-inf.
    if (positive ? (os >= 0) : (os <= 0)) {
      return positive ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
    }
    return lim;
  };

  double q = std::ldexp(norm_num / m_den, total_e_num - e_den);
  if (!std::isfinite(q)) {
    const bool pos = (num.exact_sign() > 0);
    const double lim = pos ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
    const int ls = res_sign(lim);
    if (pos ? (ls > 0) : (ls < 0)) return check_overflow_bound(pos);
    q = lim;
  }

  const int s0 = res_sign(q);
  if (s0 == 0) return q;

  double q_lo = q, q_hi = q;
  if (s0 > 0) {
    for (int step = 0; step < 64; ++step) {
      q_hi = std::nextafter(q_lo, std::numeric_limits<double>::infinity());
      if (!std::isfinite(q_hi)) return check_overflow_bound(true);
      const int s = res_sign(q_hi);
      if (s == 0) return q_hi;
      if (s < 0) break;
      q_lo = q_hi;
    }
  } else {
    for (int step = 0; step < 64; ++step) {
      q_lo = std::nextafter(q_hi, -std::numeric_limits<double>::infinity());
      if (!std::isfinite(q_lo)) return check_overflow_bound(false);
      const int s = res_sign(q_lo);
      if (s == 0) return q_lo;
      if (s > 0) break;
      q_hi = q_lo;
    }
  }

  // Exact midpoint comparison: sign(2 * num - (q_lo + q_hi) * (c1 + c2)).
  ExactSum mid;
  for (size_t b = 0; b < ExactSum::kNumBuckets; ++b) {
    for (double v : num.buckets[b].e) {
      if (v != 0.0) mid.add_scaled_product(v, 1.0, ExactSum::kShifts[b] + 1);
    }
  }
  mid.add_weighted_u64(-q_lo, c1);
  mid.add_weighted_u64(-q_lo, c2);
  mid.add_weighted_u64(-q_hi, c1);
  mid.add_weighted_u64(-q_hi, c2);
  int ms = mid.exact_sign();
  if (ms == 0) ms = extra_tail_sign;
  if (ms > 0) return q_hi;
  if (ms < 0) return q_lo;
  return ((std::bit_cast<uint64_t>(q_lo) & 1ull) == 0ull) ? q_lo : q_hi;
}

// Per-worker and cross-worker path-payoff mean accumulator: uses a fast Neumaier compensated
// sum for ordinary normal payoffs and promotes automatically to `ExactSum` on any tiny/subnormal
// (`< 2^-500`) or extreme (`> 2^900`) value so subnormal sequences (e.g. `{d, d, 2d, 2d, 2d}`) and
// `DBL_MAX` sums NEVER round per path and round to binary64 ONLY ONCE at final reduction.
struct ExactMeanAcc {
  double fast_hi = 0.0;
  double fast_lo = 0.0;
  bool use_exact = false;
  ExactSum exact;
  uint64_t count = 0;

  void promote() {
    if (!use_exact) {
      use_exact = true;
      if (fast_hi != 0.0) exact.add(fast_hi);
      if (fast_lo != 0.0) exact.add(fast_lo);
      fast_hi = 0.0;
      fast_lo = 0.0;
    }
  }

  void add(double v) {
    ++count;
    if (use_exact) {
      exact.add(v);
      return;
    }
    if (v != 0.0 && (std::fabs(v) < 0x1.0p-500 || std::fabs(v) > 0x1.0p900 || std::fabs(fast_hi) > 0x1.0p900)) {
      promote();
      exact.add(v);
      return;
    }
    const double t = fast_hi + v;
    const double c = (std::fabs(fast_hi) >= std::fabs(v)) ? ((fast_hi - t) + v) : ((v - t) + fast_hi);
    const double s_lo = fast_lo + c;
    const double err_lo = (std::fabs(fast_lo) >= std::fabs(c)) ? ((fast_lo - s_lo) + c) : ((c - s_lo) + fast_lo);
    if (err_lo != 0.0) {
      // Promote BEFORE losing any third-order bit (e.g. {1, 2^-53, 2^-110, 0}).
      promote();
      exact.add(v);
      return;
    }
    fast_hi = t;
    fast_lo = s_lo;
  }

  void merge_from(const ExactMeanAcc& o) {
    if (o.count == 0) return;
    if (use_exact || o.use_exact || std::fabs(fast_hi) > 0x1.0p900 || std::fabs(o.fast_hi) > 0x1.0p900) {
      promote();
      if (o.use_exact) {
        exact.merge_from(o.exact);
      } else {
        if (o.fast_hi != 0.0) exact.add(o.fast_hi);
        if (o.fast_lo != 0.0) exact.add(o.fast_lo);
      }
      count += o.count;
      return;
    }
    const double h = o.fast_hi, l = o.fast_lo;
    const double t1 = fast_hi + h;
    const double c1 = (std::fabs(fast_hi) >= std::fabs(h)) ? ((fast_hi - t1) + h) : ((h - t1) + fast_hi);
    const double s1 = fast_lo + c1;
    const double e1 = (std::fabs(fast_lo) >= std::fabs(c1)) ? ((fast_lo - s1) + c1) : ((c1 - s1) + fast_lo);
    const double t2 = t1 + l;
    const double c2 = (std::fabs(t1) >= std::fabs(l)) ? ((t1 - t2) + l) : ((l - t2) + t1);
    const double s2 = s1 + c2;
    const double e2 = (std::fabs(s1) >= std::fabs(c2)) ? ((s1 - s2) + c2) : ((c2 - s2) + s1);
    if (e1 != 0.0 || e2 != 0.0) {
      promote();
      if (h != 0.0) exact.add(h);
      if (l != 0.0) exact.add(l);
      count += o.count;
      return;
    }
    fast_hi = t2;
    fast_lo = s2;
    count += o.count;
  }

  double mean() const {
    if (count == 0) return 0.0;
    if (!use_exact) {
      ExactSum s;
      if (fast_hi != 0.0) s.add(fast_hi);
      if (fast_lo != 0.0) s.add(fast_lo);
      return exact_div_u64_pair(s, count, 0);
    }
    return exact_div_u64_pair(exact, count, 0);
  }
};

}  // namespace detail

// Overflow-, underflow-, and 64-bit-count-exact weighted mean merge of two non-empty groups
// (m1, c1) and (m2, c2). Retains all 64 integer count bits for BOTH same-sign and opposite-sign
// inputs via `ExactSum` + `exact_div_u64_pair`, producing the correctly rounded IEEE-754
// binary64 mean (e.g. `merge_mean(d, 2^53+1, 2*d, 2^53) == d`, `merge_mean(d, 1, 2*d, 1) == 2*d`,
// `merge_mean(d, 1, -3*d, 1) == -d`, `merge_mean(1, 1, 0, 2^60) == 2^-60`).
inline double merge_mean(double m1, uint64_t c1, double m2, uint64_t c2) {
  if (c1 == 0) return m2;
  if (c2 == 0) return m1;
  if (!std::isfinite(m1) || !std::isfinite(m2)) return (m1 == m2) ? m1 : (m1 + m2);
  if (m1 == m2) return m1;
  detail::ExactSum num;
  num.add_weighted_u64(m1, c1);
  num.add_weighted_u64(m2, c2);
  return detail::exact_div_u64_pair(num, c1, c2);
}

// Path reduction (both APIs): on non-extreme paths, in-path observation growth factors use a Welford
// running mean (extreme paths use exponent-aligned reduction). Across paths, each worker retains an
// unrounded `detail::ExactMeanAcc` (compensated sum escalating automatically to `ExactSum` on
// subnormal or huge payoffs) merged across workers via `merge_from` and rounded to binary64 ONCE at
// the end, preserving constant values at `denorm_min()` and `DBL_MAX` and exact multi-path subnormal
// sequences (e.g. `{d, d, 2*d, 2*d, 2*d} -> 2*d`) across any worker count or partition.
inline double price(const AsianMarket& mk, uint64_t paths, unsigned threads = 1) {
  validate_workload(mk, paths, threads);
  const size_t m = mk.steps();
  const unsigned workers = uint64_t(threads) > paths ? unsigned(paths) : threads;
  std::vector<detail::ExactMeanAcc> part(workers);
  std::vector<detail::PayoffStatus> part_status(workers, detail::PayoffStatus::Ok);
  std::vector<std::exception_ptr> errs(workers);
  auto run_worker = [&](unsigned t) {
    try {
      const auto [p0, p1] = path_partition(paths, workers, t);
      const Setup<double> s = make_setup(mk.spot, mk.vol, mk.rate, mk.maturity);
      std::vector<double> z(m);
      detail::ExactMeanAcc acc;
      for (uint64_t p = p0; p < p1; ++p) {
        normals(p, m, z.data());
        double pv = 0.0;
        const detail::PayoffStatus st = detail::path_payoff_eval(s, z.data(), mk.strike, pv);
        if (st != detail::PayoffStatus::Ok) {
          part_status[t] = st;
          return;
        }
        acc.add(pv);
      }
      part[t] = std::move(acc);
    } catch (...) {
      errs[t] = std::current_exception();
    }
  };
  if (workers == 1) {
    run_worker(0);
  } else {
    std::vector<std::thread> th;
    th.reserve(workers);
    detail::ThreadJoinGuard guard{th};
    for (unsigned t = 0; t < workers; ++t) th.emplace_back([&, t] { run_worker(t); });
  }
  for (unsigned t = 0; t < workers; ++t) {
    if (errs[t]) std::rethrow_exception(errs[t]);
    if (part_status[t] != detail::PayoffStatus::Ok) detail::throw_payoff_status(part_status[t]);
  }
  detail::ExactMeanAcc agg = std::move(part[0]);
  for (unsigned t = 1; t < workers; ++t) {
    agg.merge_from(part[t]);
  }
  const double res = agg.mean();
  if (!std::isfinite(res)) throw std::overflow_error("mc_asian: non-finite price");
  return res;
}

namespace detail {

inline aad::Tape::Node node_of(const aad::AD& a) { return a.node(); }
inline aad::Tape::Node node_of(const aad::naive::Var& a) { return a.n; }
inline double num_value(const aad::AD& a) { return a.value(); }
inline double num_value(const aad::naive::Var& a) { return a.v; }

}  // namespace detail

struct TapeStats {
  size_t nodes_per_path = 0;
  size_t entries_per_path = 0;
  size_t min_nodes_per_path = 0;
  size_t min_entries_per_path = 0;
  size_t min_peak_bytes = 0;
  size_t peak_bytes = 0;            // max live logical payload per worker
  size_t peak_allocated_bytes = 0;  // max backing vector capacity per worker
  size_t total_allocated_bytes = 0; // sum of peak backing capacities across active workers
  unsigned active_workers = 0;
  unsigned shifted_workers = 0;     // number of workers that ran power-of-two shifted replay
};

namespace detail {

// Merge raw per-worker sensitivity sums across workers for one component, selecting per
// (worker, component): uses each worker's finite unscaled raw sum at binary exponent 0 and draws
// from that worker's shifted replay raw sum at exponent `+overflow_shift` ONLY when the unscaled
// raw sum is non-finite. Accumulates raw worker sums in ExactSum before a single final division
// by total path count (no intermediate per-worker division rounding).
inline double merge_worker_component(const std::vector<double>& unscaled_sums,
                                     const std::vector<double>& shifted_sums,
                                     const std::vector<uint8_t>& has_shifted,
                                     const std::vector<uint64_t>& counts,
                                     int overflow_shift) {
  const size_t workers = unscaled_sums.size();
  if (workers == 0) return 0.0;
  ExactSum num;
  uint64_t total_cnt = 0;
  for (size_t t = 0; t < workers; ++t) {
    double v = unscaled_sums[t];
    int v_exp = 0;
    if (!std::isfinite(v)) {
      if (t >= has_shifted.size() || !has_shifted[t] || t >= shifted_sums.size() || !std::isfinite(shifted_sums[t])) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      v = shifted_sums[t];
      v_exp = overflow_shift;
    }
    if (v != 0.0) {
      if (v_exp == 0) num.add(v);
      else num.add_scaled_product(v, 1.0, v_exp);
    }
    total_cnt += counts[t];
  }
  if (total_cnt == 0) return 0.0;
  return exact_div_u64_pair(num, total_cnt, 0ull);
}

}  // namespace detail

// Reverse accumulation runs with unit per-path seeds (`1.0`) on the fast path, so subnormal
// sensitivities (down to `denorm_min()`) never underflow under pre-division by `paths`. Each
// worker retains its raw accumulated setup-sweep adjoint sum (no per-worker division rounding); if
// any sensitivity component overflows on a worker, that worker replays once with an exact
// power-of-two seed shift (`2^-512`) into a separate shifted raw-sum buffer while RETAINING all
// finite unscaled raw sums. Cross-worker merging selects per (worker, component): every finite
// unscaled raw sum is preserved at exponent 0 even when that worker replayed for a different
// component, while only non-finite components draw from that worker's shifted replay raw sum at
// exponent +512 inside ExactSum before a single final division by total `paths`. Any sensitivity
// that remains non-finite fails closed with `std::overflow_error`.
template <class Num>
Greeks price_and_greeks(const AsianMarket& mk, uint64_t paths, unsigned threads = 1, TapeStats* stats = nullptr) {
  validate_workload(mk, paths, threads);
  const size_t m = mk.steps();
  const unsigned workers = uint64_t(threads) > paths ? unsigned(paths) : threads;
  constexpr int kOverflowShift = 512;
  std::vector<Greeks> part(workers);
  std::vector<Greeks> part_shifted(workers);
  std::vector<detail::ExactMeanAcc> part_price(workers);
  // Independently addressable bytes (never bit-packed std::vector<bool>) so concurrent workers
  // writing their own slot have zero data races under C++11 / ThreadSanitizer.
  std::vector<uint8_t> has_shifted(workers, 0);
  std::vector<uint64_t> part_cnt(workers, 0);
  std::vector<detail::PayoffStatus> part_status(workers, detail::PayoffStatus::Ok);
  std::vector<TapeStats> ts(workers);
  std::vector<std::exception_ptr> errs(workers);
  auto run_worker = [&](unsigned t) {
    try {
      const auto [p0, p1] = path_partition(paths, workers, t);
      Greeks& g = part[t];
      g.dvol.assign(m, 0.0);
      g.drate.assign(m, 0.0);
      ts[t].min_nodes_per_path = std::numeric_limits<size_t>::max();
      ts[t].min_entries_per_path = std::numeric_limits<size_t>::max();
      ts[t].min_peak_bytes = std::numeric_limits<size_t>::max();
      aad::Tape tape;
      aad::UseTape use(tape);
      Num spot = mk.spot;
      spot.make_input();
      std::vector<Num> vol(m), rate(m);
      for (size_t i = 0; i < m; ++i) { vol[i] = mk.vol[i]; vol[i].make_input(); }
      for (size_t i = 0; i < m; ++i) { rate[i] = mk.rate[i]; rate[i].make_input(); }
      const Setup<Num> s = make_setup(spot, vol, rate, mk.maturity);
      const auto mark = tape.mark();
      std::vector<double> z(m);
      detail::ExactMeanAcc price_acc;
      uint64_t k = 0;
      for (uint64_t p = p0; p < p1; ++p) {
        normals(p, m, z.data());
        Num pay = 0.0;
        const detail::PayoffStatus st = detail::path_payoff_eval(s, z.data(), mk.strike, pay);
        if (st != detail::PayoffStatus::Ok) {
          part_status[t] = st;
          return;
        }
        const double pv = detail::num_value(pay);
        ++k;
        price_acc.add(pv);
        const size_t pn = tape.nodes() - mark.nodes();
        const size_t pe = tape.entries() - mark.entries();
        ts[t].nodes_per_path = std::max(ts[t].nodes_per_path, pn);
        ts[t].entries_per_path = std::max(ts[t].entries_per_path, pe);
        ts[t].min_nodes_per_path = std::min(ts[t].min_nodes_per_path, pn);
        ts[t].min_entries_per_path = std::min(ts[t].min_entries_per_path, pe);
        const auto node = detail::node_of(pay);
        if (node != aad::Tape::kPassive) {
          pay.adjoint() = 1.0;
          tape.propagate_to(mark);
        }
        const size_t pb = tape.bytes();
        ts[t].peak_bytes = std::max(ts[t].peak_bytes, pb);
        ts[t].min_peak_bytes = std::min(ts[t].min_peak_bytes, pb);
        ts[t].peak_allocated_bytes = std::max(ts[t].peak_allocated_bytes, tape.allocated_bytes());
        tape.rewind(mark);
      }
      // Always run the setup sweep on the unscaled pass and retain raw worker sums (dividing ONCE
      // across all workers in merge_worker_component) so unaffected sensitivity components remain
      // finite and free of intermediate per-worker division rounding.
      tape.propagate(aad::Tape::Node(mark.nodes()) - 1, 0);
      ts[t].peak_bytes = std::max(ts[t].peak_bytes, tape.bytes());
      ts[t].peak_allocated_bytes = std::max(ts[t].peak_allocated_bytes, tape.allocated_bytes());
      g.dspot = tape.adjoint_or_zero(detail::node_of(spot));
      bool all_unscaled_finite = std::isfinite(g.dspot);
      for (size_t i = 0; i < m; ++i) {
        g.dvol[i] = tape.adjoint_or_zero(detail::node_of(vol[i]));
        g.drate[i] = tape.adjoint_or_zero(detail::node_of(rate[i]));
        if (!std::isfinite(g.dvol[i]) || !std::isfinite(g.drate[i])) all_unscaled_finite = false;
      }
      if (!all_unscaled_finite) {
        // Replay worker with exact power-of-two seed shift (2^-512) into part_shifted[t]
        // without overwriting the finite unscaled raw sums in part[t].
        Greeks& gs = part_shifted[t];
        gs.dvol.assign(m, 0.0);
        gs.drate.assign(m, 0.0);
        const double shifted_seed = std::ldexp(1.0, -kOverflowShift);
        tape.zero_adjoints();
        for (uint64_t p = p0; p < p1; ++p) {
          normals(p, m, z.data());
          Num pay;
          const detail::PayoffStatus st = detail::path_payoff_eval(s, z.data(), mk.strike, pay);
          if (st != detail::PayoffStatus::Ok) {
            part_status[t] = st;
            return;
          }
          const auto node = detail::node_of(pay);
          if (node != aad::Tape::kPassive) {
            pay.adjoint() = shifted_seed;
            tape.propagate_to(mark);
          }
          ts[t].peak_bytes = std::max(ts[t].peak_bytes, tape.bytes());
          ts[t].peak_allocated_bytes = std::max(ts[t].peak_allocated_bytes, tape.allocated_bytes());
          tape.rewind(mark);
        }
        tape.propagate(aad::Tape::Node(mark.nodes()) - 1, 0);
        ts[t].peak_bytes = std::max(ts[t].peak_bytes, tape.bytes());
        ts[t].peak_allocated_bytes = std::max(ts[t].peak_allocated_bytes, tape.allocated_bytes());
        gs.dspot = tape.adjoint_or_zero(detail::node_of(spot));
        for (size_t i = 0; i < m; ++i) {
          gs.dvol[i] = tape.adjoint_or_zero(detail::node_of(vol[i]));
          gs.drate[i] = tape.adjoint_or_zero(detail::node_of(rate[i]));
        }
        has_shifted[t] = 1;
      }
      ts[t].peak_allocated_bytes = std::max(ts[t].peak_allocated_bytes, tape.allocated_bytes());
      ts[t].active_workers = 1;
      ts[t].shifted_workers = has_shifted[t] ? 1u : 0u;
      part_price[t] = std::move(price_acc);
      part_cnt[t] = k;
    } catch (...) {
      errs[t] = std::current_exception();
    }
  };
  if (workers == 1) {
    run_worker(0);
  } else {
    std::vector<std::thread> th;
    th.reserve(workers);
    detail::ThreadJoinGuard guard{th};
    for (unsigned t = 0; t < workers; ++t) th.emplace_back([&, t] { run_worker(t); });
  }
  for (unsigned t = 0; t < workers; ++t) {
    if (errs[t]) std::rethrow_exception(errs[t]);
    if (part_status[t] != detail::PayoffStatus::Ok) detail::throw_payoff_status(part_status[t]);
  }
  auto merge_component = [&](auto get_field) -> double {
    std::vector<double> u_vals(workers, 0.0), s_vals(workers, 0.0);
    for (unsigned t = 0; t < workers; ++t) {
      u_vals[t] = get_field(part[t]);
      s_vals[t] = has_shifted[t] ? get_field(part_shifted[t]) : 0.0;
    }
    return detail::merge_worker_component(u_vals, s_vals, has_shifted, part_cnt, kOverflowShift);
  };
  Greeks g;
  g.dvol.assign(m, 0.0); g.drate.assign(m, 0.0);
  detail::ExactMeanAcc agg_price = std::move(part_price[0]);
  for (unsigned t = 1; t < workers; ++t) {
    agg_price.merge_from(part_price[t]);
  }
  g.price = agg_price.mean();
  g.dspot = merge_component([](const Greeks& x) { return x.dspot; });
  for (size_t i = 0; i < m; ++i) {
    g.dvol[i] = merge_component([i](const Greeks& x) { return x.dvol[i]; });
    g.drate[i] = merge_component([i](const Greeks& x) { return x.drate[i]; });
  }
  if (!std::isfinite(g.price) || !std::isfinite(g.dspot))
    throw std::overflow_error("mc_asian: non-finite price or delta");
  for (size_t i = 0; i < m; ++i) {
    if (!std::isfinite(g.dvol[i]) || !std::isfinite(g.drate[i]))
      throw std::overflow_error("mc_asian: non-finite curve sensitivity");
  }
  if (stats) {
    TapeStats agg;
    agg.min_nodes_per_path = std::numeric_limits<size_t>::max();
    agg.min_entries_per_path = std::numeric_limits<size_t>::max();
    agg.min_peak_bytes = std::numeric_limits<size_t>::max();
    for (const auto& w : ts) {
      agg.nodes_per_path = std::max(agg.nodes_per_path, w.nodes_per_path);
      agg.entries_per_path = std::max(agg.entries_per_path, w.entries_per_path);
      agg.min_nodes_per_path = std::min(agg.min_nodes_per_path, w.min_nodes_per_path);
      agg.min_entries_per_path = std::min(agg.min_entries_per_path, w.min_entries_per_path);
      agg.min_peak_bytes = std::min(agg.min_peak_bytes, w.min_peak_bytes);
      agg.peak_bytes = std::max(agg.peak_bytes, w.peak_bytes);
      agg.peak_allocated_bytes = std::max(agg.peak_allocated_bytes, w.peak_allocated_bytes);
      agg.total_allocated_bytes += w.peak_allocated_bytes;
      agg.active_workers += w.active_workers;
      agg.shifted_workers += w.shifted_workers;
    }
    if (agg.active_workers == 0) {
      agg.min_nodes_per_path = agg.min_entries_per_path = agg.min_peak_bytes = 0;
    }
    *stats = agg;
  }
  return g;
}

}  // namespace qc::mc
