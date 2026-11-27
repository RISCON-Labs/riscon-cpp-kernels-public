// SPDX-License-Identifier: MIT OR Apache-2.0
// Correctness tests for core 22: AAD gradients against analytic derivatives,
// finite differences with common random numbers, and Black-Scholes formulas.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <vector>

#include "qc/mc_asian.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using namespace qc;
using aad::AD;
static int g_fail = 0;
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

static bool close(double a, double b, double tol) {
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

static void test_close_comparator() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(!close(1.0, inf, 1e-5) && !close(1.0, -inf, 1e-5), "close accepted infinite reference");
  CHECK(!close(inf, 1.0, 1e-5) && !close(-inf, 1.0, 1e-5), "close accepted infinite candidate");
  CHECK(!close(inf, inf, 1e-5) && !close(-inf, -inf, 1e-5), "close accepted inf==inf");
  CHECK(!close(nan, 1.0, 1e-5) && !close(1.0, nan, 1e-5), "close accepted NaN");
  CHECK(close(10.0, 10.0 + 1e-9, 1e-8), "close rejected valid finite pair");
}

static void test_scalar_rules() {
  aad::Tape tape;
  aad::UseTape use(tape);
  AD x = 1.3, y = 0.7;
  x.make_input(); y.make_input();
  // f = x*y + exp(x)/y - log(y)*sqrt(x) + sin(x*y) + pow(x,3) + 2.5*x - y/4 + x*x
  AD f = x * y + exp(x) / y - log(y) * sqrt(x) + sin(x * y) + pow(x, 3.0) + 2.5 * x - y / 4.0 + x * x;
  const double X = 1.3, Y = 0.7;
  const double fx = Y + std::exp(X) / Y - std::log(Y) * 0.5 / std::sqrt(X) + std::cos(X * Y) * Y + 3 * X * X + 2.5 + 2 * X;
  const double fy = X - std::exp(X) / (Y * Y) - std::sqrt(X) / Y + std::cos(X * Y) * X - 0.25;
  tape.adjoint(f.node()) = 1.0;
  tape.propagate_all();
  CHECK(tape.nodes() == 3, "statement compression: expected 3 nodes (2 inputs + 1), got %zu", tape.nodes());
  CHECK(close(x.adjoint(), fx, 1e-13) && close(y.adjoint(), fy, 1e-13), "df/dx %g vs %g, df/dy %g vs %g",
        x.adjoint(), fx, y.adjoint(), fy);

  // Reduced expression on the operation-level tape, checked against its own analytic derivatives.
  aad::Tape t2;
  aad::UseTape use2(t2);
  aad::naive::Var a = 1.3, b = 0.7;
  a.make_input(); b.make_input();
  aad::naive::Var g = a * b + exp(a) / b + a * a;
  t2.adjoint(g.n) = 1.0;
  t2.propagate_all();
  CHECK(close(t2.adjoint_or_zero(a.n), Y + std::exp(X) / Y + 2 * X, 1e-13), "naive dx");
  CHECK(close(t2.adjoint_or_zero(b.n), X - std::exp(X) / (Y * Y), 1e-13), "naive dy");
}

static void test_compound_and_passive() {
  aad::Tape tape;
  aad::UseTape use(tape);
  AD x = 2.0;
  x.make_input();
  AD c = 5.0;          // passive constant
  AD k = c * 3.0;      // passive expression: must not touch the tape
  CHECK(!k.active() && tape.nodes() == 1, "passive values recorded");
  AD y = x;
  y += x * x;  // y = x + x^2
  y *= 3.0;    // y = 3x + 3x^2
  y -= k;      // constant shift
  y /= x;      // y = 3 + 3x - 15/x
  tape.adjoint(y.node()) = 1.0;
  tape.propagate_all();
  const double want = 3.0 + 15.0 / 4.0;
  CHECK(close(x.adjoint(), want, 1e-13), "compound dx %g vs %g", x.adjoint(), want);

  // Mark / rewind: two sweeps after a rewind must each match exact analytic derivative.
  tape.clear();
  AD u = 0.5;
  u.make_input();
  const auto m = tape.mark();
  const double want_du = std::exp(0.5 * 0.5) * (1.0 + 2.0 * 0.5 * 0.5);  // d/du (u * exp(u^2))
  double first = 0;
  for (int r = 0; r < 2; ++r) {
    AD v = exp(u * u) * u;
    tape.adjoint(v.node()) = 1.0;
    tape.propagate_to(m);
    if (r == 0) {
      first = tape.adjoint_or_zero(u.node());
      CHECK(close(first, want_du, 1e-13), "rewind first sweep %g vs analytic %g", first, want_du);
    }
    tape.rewind(m);
  }
  CHECK(close(tape.adjoint_or_zero(u.node()), 2.0 * want_du, 1e-13),
        "adjoints accumulate across rewinds: %g vs %g", tape.adjoint_or_zero(u.node()), 2.0 * want_du);

  // Power rule edge case: pow(0.0, 0.0) == 1.0 with derivative 0.0 (not NaN).
  tape.clear();
  AD z = 0.0;
  z.make_input();
  AD p0 = pow(z, 0.0);
  tape.adjoint(p0.node()) = 1.0;
  tape.propagate_all();
  CHECK(p0.value() == 1.0 && std::isfinite(z.adjoint()) && z.adjoint() == 0.0,
        "pow(0,0) value=%g adjoint=%g", p0.value(), z.adjoint());
}

static double bs_call(double S, double K, double r, double s, double T) {
  const double d1 = (std::log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T)), d2 = d1 - s * std::sqrt(T);
  return S * 0.5 * std::erfc(-d1 / std::sqrt(2.0)) - K * std::exp(-r * T) * 0.5 * std::erfc(-d2 / std::sqrt(2.0));
}

static void test_bs_formula_aad() {
  // Differentiate the closed-form Black-Scholes price itself.
  aad::Tape tape;
  aad::UseTape use(tape);
  AD S = 100, s = 0.2, r = 0.03;
  S.make_input(); s.make_input(); r.make_input();
  const double K = 105, T = 0.75;
  AD d1 = (log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T));
  AD d2 = d1 - s * std::sqrt(T);
  AD c = S * ncdf(d1) - K * exp(-(r * T)) * ncdf(d2);
  tape.adjoint(c.node()) = 1.0;
  tape.propagate_all();
  const double h = 1e-5;
  const double dS = (bs_call(100 + h, K, .03, .2, T) - bs_call(100 - h, K, .03, .2, T)) / (2 * h);
  const double dv = (bs_call(100, K, .03, .2 + h, T) - bs_call(100, K, .03, .2 - h, T)) / (2 * h);
  const double dr = (bs_call(100, K, .03 + h, .2, T) - bs_call(100, K, .03 - h, .2, T)) / (2 * h);
  CHECK(close(S.adjoint(), dS, 1e-8) && close(s.adjoint(), dv, 1e-7) && close(r.adjoint(), dr, 1e-7),
        "BS greeks: delta %g/%g vega %g/%g rho %g/%g", S.adjoint(), dS, s.adjoint(), dv, r.adjoint(), dr);
}

static void test_mc_vs_fd() {
  mc::AsianMarket mk;
  mk.vol.assign(12, 0.0); mk.rate.assign(12, 0.0);
  for (int i = 0; i < 12; ++i) { mk.vol[i] = 0.15 + 0.01 * i; mk.rate[i] = 0.02 + 0.001 * i; }
  const uint64_t N = 20000;
  auto g = mc::price_and_greeks<AD>(mk, N, 2);
  auto gn = mc::price_and_greeks<aad::naive::Var>(mk, N, 3);
  const double p0 = mc::price(mk, N, 4);
  CHECK(close(g.price, p0, 1e-12), "AAD price %g vs plain %g", g.price, p0);
  const double h = 1e-6;
  auto bump = [&](auto setter) {
    mc::AsianMarket up = mk, dn = mk;
    setter(up, +h); setter(dn, -h);
    return (mc::price(up, N, 4) - mc::price(dn, N, 4)) / (2 * h);
  };
  const double fd_spot = bump([](mc::AsianMarket& m, double e) { m.spot += e; });
  const double fd_v5 = bump([](mc::AsianMarket& m, double e) { m.vol[5] += e; });
  const double fd_r9 = bump([](mc::AsianMarket& m, double e) { m.rate[9] += e; });
  CHECK(close(g.dspot, fd_spot, 1e-5), "MC delta AAD %g FD %g", g.dspot, fd_spot);
  CHECK(close(g.dvol[5], fd_v5, 1e-5), "MC vega_5 AAD %g FD %g", g.dvol[5], fd_v5);
  CHECK(close(g.drate[9], fd_r9, 1e-5), "MC rho_9 AAD %g FD %g", g.drate[9], fd_r9);
  for (int i = 0; i < 12; ++i)
    CHECK(close(g.dvol[i], gn.dvol[i], 1e-11) && close(g.drate[i], gn.drate[i], 1e-11), "AD vs naive tape at %d", i);
  CHECK(close(g.dspot, gn.dspot, 1e-12), "AD vs naive delta");
}

static void test_mc_european_vs_bs() {
  // One step + average of one = European call: compare with the formula.
  mc::AsianMarket mk;
  mk.spot = 100; mk.strike = 100; mk.maturity = 1.0;
  mk.vol = {0.25}; mk.rate = {0.04};
  const uint64_t N = 400000;
  auto g = mc::price_and_greeks<AD>(mk, N, 4);
  const double S = 100, K = 100, r = 0.04, s = 0.25, T = 1;
  const double d1 = (std::log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T));
  const double delta = 0.5 * std::erfc(-d1 / std::sqrt(2.0));
  const double vega = S * std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi) * std::sqrt(T);
  const double price = bs_call(S, K, r, s, T);
  CHECK(std::fabs(g.price - price) < 0.06, "MC price %g vs BS %g", g.price, price);
  CHECK(std::fabs(g.dspot - delta) < 0.004, "MC delta %g vs BS %g", g.dspot, delta);
  CHECK(std::fabs(g.dvol[0] - vega) < 0.25, "MC vega %g vs BS %g", g.dvol[0], vega);
}

static void test_mc_large_rate_zero_strike() {
  // Deterministic edge case: 1 step, T=1, vol=0, rate=1000, strike=0.
  // Exact discounted payoff is spot (100.0), delta=1.0, rho=0.0 without inf*0 NaN.
  mc::AsianMarket mk;
  mk.spot = 100.0; mk.strike = 0.0; mk.maturity = 1.0;
  mk.vol = {0.0}; mk.rate = {1000.0};
  const double p = mc::price(mk, 16, 1);
  auto g = mc::price_and_greeks<AD>(mk, 16, 1);
  auto gn = mc::price_and_greeks<aad::naive::Var>(mk, 16, 1);
  CHECK(close(p, 100.0, 1e-12), "large-rate price %g vs 100", p);
  CHECK(close(g.price, 100.0, 1e-12) && close(g.dspot, 1.0, 1e-12) && close(g.drate[0], 0.0, 1e-12),
        "large-rate AAD price=%g delta=%g rho=%g", g.price, g.dspot, g.drate[0]);
  CHECK(close(gn.price, 100.0, 1e-12) && close(gn.dspot, 1.0, 1e-12) && close(gn.drate[0], 0.0, 1e-12),
        "large-rate naive price=%g delta=%g rho=%g", gn.price, gn.dspot, gn.drate[0]);
}

int main() {
  test_close_comparator();
  test_scalar_rules();
  test_compound_and_passive();
  test_bs_formula_aad();
  test_mc_vs_fd();
  test_mc_european_vs_bs();
  test_mc_large_rate_zero_strike();
  if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
  std::printf("core22 aad: all tests passed\n");
  return 0;
}
