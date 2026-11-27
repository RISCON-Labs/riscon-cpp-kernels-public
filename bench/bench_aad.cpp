// SPDX-License-Identifier: MIT OR Apache-2.0
// Benchmarks for core 22: cost of a full AAD gradient relative to one pricing,
// statement-level vs operation-level tape, and multi-threaded scaling.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <thread>

#include "qc/mc_asian.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using namespace qc;
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

static bool parse_strict_u64(const char* s, uint64_t& out) {
  if (!s || s[0] == '\0') return false;
  uint64_t v = 0;
  for (const char* p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
    const uint64_t d = uint64_t(*p - '0');
    if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
    v = v * 10ull + d;
  }
  out = v;
  return true;
}

static int run_bench(int argc, char** argv) {
  uint64_t N = 100000;
  uint64_t M_u64 = 252;
  if (argc > 3) {
    std::fprintf(stderr, "usage: bench_aad [paths] [steps]\nERROR: unexpected extra argument '%s'\n", argv[3]);
    return 2;
  }
  if (argc > 1 && (!parse_strict_u64(argv[1], N) || N == 0)) {
    std::fprintf(stderr, "ERROR: paths N must be a positive unsigned integer (got '%s')\n", argv[1]);
    return 2;
  }
  constexpr uint64_t kMaxSteps = 10'000'000ull;
  if (argc > 2 && (!parse_strict_u64(argv[2], M_u64) || M_u64 == 0 || M_u64 > kMaxSteps)) {
    std::fprintf(stderr, "ERROR: steps M must be in [1, %llu] (got '%s')\n",
                 (unsigned long long)kMaxSteps, argv[2]);
    return 2;
  }
  const size_t M = static_cast<size_t>(M_u64);
  const uint64_t P = 2ull * M_u64 + 1ull;
  const uint64_t bumps = P + 1ull;
  const unsigned T = std::max(1u, std::thread::hardware_concurrency());
  mc::AsianMarket mk;
  mk.vol.resize(M); mk.rate.resize(M);
  for (size_t i = 0; i < M; ++i) { mk.vol[i] = 0.18 + 0.05 * double(i) / double(M); mk.rate[i] = 0.03; }
  std::printf("Asian call, %llu steps, %llu paths, %llu inputs (spot, %llu vols, %llu rates)\n",
              (unsigned long long)M_u64, (unsigned long long)N, (unsigned long long)P,
              (unsigned long long)M_u64, (unsigned long long)M_u64);

  auto best = [](int reps, auto f) { double b = 1e30; for (int r = 0; r < reps; ++r) { auto t0 = clk::now(); f(); b = std::min(b, ms_since(t0)); } return b; };
  double p = 0;
  const double t_price = best(3, [&] { p = mc::price(mk, N, 1); });
  mc::Greeks g, gn;
  mc::TapeStats st, stn;
  const double t_aad = best(3, [&] { g = mc::price_and_greeks<aad::AD>(mk, N, 1, &st); });
  const double t_naive = best(3, [&] { gn = mc::price_and_greeks<aad::naive::Var>(mk, N, 1, &stn); });

  std::printf("\n1 thread\n");
  std::printf("  %-38s %9.1f ms   (price %.6f)\n", "price only (double)", t_price, p);
  std::printf("  price + %llu greeks, AAD statement tape  %9.1f ms   %.1fx price\n",
              (unsigned long long)P, t_aad, t_aad / t_price);
  std::printf("  price + %llu greeks, AAD operation tape  %9.1f ms   %.1fx price\n",
              (unsigned long long)P, t_naive, t_naive / t_price);
  std::printf("  %-38s %9.1f ms   %llux price (estimated, one-sided bumps)\n",
              "bump and revalue", t_price * double(bumps), (unsigned long long)bumps);
  std::printf("  tape per path: statement %zu nodes / %zu entries, operation %zu nodes / %zu entries\n",
              st.nodes_per_path, st.entries_per_path, stn.nodes_per_path, stn.entries_per_path);
  std::printf("  peak live logical tape (1 worker): statement %.1f KB (alloc %.1f KB), operation %.1f KB (alloc %.1f KB)\n",
              st.peak_bytes / 1e3, st.peak_allocated_bytes / 1e3,
              stn.peak_bytes / 1e3, stn.peak_allocated_bytes / 1e3);

  double pt = 0;
  const double t_price_mt = best(3, [&] { pt = mc::price(mk, N, T); });
  mc::Greeks gt;
  mc::TapeStats stt;
  const double t_aad_mt = best(3, [&] { gt = mc::price_and_greeks<aad::AD>(mk, N, T, &stt); });
  // Both kernels cap the worker count at the path count, so report what actually ran.
  const unsigned active_price = uint64_t(T) > N ? unsigned(N) : T;
  if (stt.active_workers != active_price) {
    std::fprintf(stderr, "ERROR: AAD kernel ran %u workers, expected %u\n", stt.active_workers, active_price);
    return 1;
  }
  std::printf("\n%u threads requested, %u active workers (capped at the path count)\n", T, stt.active_workers);
  std::printf("  %-38s %9.1f ms   (price %.6f)\n", "price only (double)", t_price_mt, pt);
  std::printf("  price + %llu greeks, AAD statement tape  %9.1f ms   %.1fx price\n",
              (unsigned long long)P, t_aad_mt, t_aad_mt / t_price_mt);

  // Outside timed region: NaN-safe finite and tolerance gate across prices and all gradient components.
  constexpr double kRelTol = 1e-10;
  bool ok = true;
  double maxdiff = 0.0;
  auto check_pair = [&](const char* label, double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "ERROR: non-finite %s (%g vs %g)\n", label, a, b);
      ok = false;
      return;
    }
    const double d = std::fabs(a - b);
    const double limit = kRelTol * std::max(1.0, std::fabs(b));
    if (d > maxdiff) maxdiff = d;
    if (d > limit) {
      std::fprintf(stderr, "ERROR: %s disagreement %.3e > %.3e (%.12g vs %.12g)\n", label, d, limit, a, b);
      ok = false;
    }
  };

  check_pair("price (mt vs 1t)", pt, p);
  check_pair("price (aad vs plain)", g.price, p);
  check_pair("price (naive vs plain)", gn.price, p);
  check_pair("price (aad_mt vs plain)", gt.price, p);
  check_pair("dspot (aad vs naive)", g.dspot, gn.dspot);
  check_pair("dspot (aad vs aad_mt)", g.dspot, gt.dspot);
  if (g.dvol.size() != M || gn.dvol.size() != M || gt.dvol.size() != M ||
      g.drate.size() != M || gn.drate.size() != M || gt.drate.size() != M) {
    std::fprintf(stderr, "ERROR: gradient vector length mismatch\n");
    return 1;
  }
  for (size_t i = 0; i < M; ++i) {
    check_pair("dvol (aad vs naive)", g.dvol[i], gn.dvol[i]);
    check_pair("dvol (aad vs aad_mt)", g.dvol[i], gt.dvol[i]);
    check_pair("drate (aad vs naive)", g.drate[i], gn.drate[i]);
    check_pair("drate (aad vs aad_mt)", g.drate[i], gt.drate[i]);
  }
  std::printf("\nconsistency: max |price/greek| difference across tapes/threads = %.2e (%s)\n",
              maxdiff, ok ? "ok" : "FAIL");
  double vsum = 0, rsum = 0;
  for (size_t i = 0; i < M; ++i) { vsum += g.dvol[i]; rsum += g.drate[i]; }
  std::printf("delta %.6f, total vega %.6f, total rho %.6f\n", g.dspot, vsum, rsum);
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return run_bench(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "ERROR: unknown exception\n");
    return 1;
  }
}
