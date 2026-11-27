// SPDX-License-Identifier: MIT OR Apache-2.0
// Benchmarks for core 21. Reports best-of-R wall time as billions of rows per
// second (Grows/s), measured hit selectivity, and packed compression ratio.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "qc/column.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using clk = std::chrono::steady_clock;
static volatile uint64_t g_sink;

// Compiler barrier making the entire buffer at `p` observable so dead-store elimination
// cannot elide decode or memcpy work inside timed repetitions.
static inline void clobber_memory(const void* p) {
  __asm__ volatile("" : : "r"(p) : "memory");
}

static double best_ms(int reps, const std::function<void()>& f) {
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    auto t0 = clk::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(clk::now() - t0).count());
  }
  return best;
}

static void row(const char* name, size_t n, double ms) {
  std::printf("  %-34s %8.2f ms  %6.2f Grows/s\n", name, ms, n / ms / 1e6);
}

#if defined(__GNUC__) && !defined(__clang__)
#define BENCH_NO_VECTORIZE __attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#else
#define BENCH_NO_VECTORIZE
#endif

BENCH_NO_VECTORIZE static void filter_u32_scalar_novec(const uint32_t* v, size_t n, uint32_t lo, uint32_t hi, qc::Bitmap& out) {
  qc::detail::check_input_count<uint32_t>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (lo > hi) return;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
  for (size_t i = 0; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) out[i >> 6] |= 1ull << (i & 63);
}

BENCH_NO_VECTORIZE static void filter_f64_scalar_novec(const double* v, size_t n, double lo, double hi, qc::Bitmap& out) {
  qc::detail::check_input_count<double>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (!(lo <= hi)) return;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
  for (size_t i = 0; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) out[i >> 6] |= 1ull << (i & 63);
}

BENCH_NO_VECTORIZE static uint64_t sum_where_scalar_novec(const uint32_t* v, size_t n, uint32_t lo, uint32_t hi, uint64_t& cnt) {
  uint64_t s = 0, c = 0;
  if (lo > hi) { cnt = 0; return 0; }
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
  for (size_t i = 0; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) { s += v[i]; ++c; }
  cnt = c;
  return s;
}
static uint64_t sum_where_autovec(const uint32_t* v, size_t n, uint32_t lo, uint32_t hi, uint64_t& cnt) {
  uint64_t s = 0, c = 0;
  if (lo > hi) { cnt = 0; return 0; }
  for (size_t i = 0; i < n; ++i) {
    const bool k = v[i] - lo <= hi - lo;
    s += k ? v[i] : 0; c += k;
  }
  cnt = c;
  return s;
}

// Strict unsigned decimal parser: the whole argument must be digits (no sign, no
// whitespace, no trailing characters) and the value must fit in uint64_t.
static bool parse_strict_u64(const char* s, uint64_t& out) {
  if (!s || s[0] == '\0') return false;
  uint64_t v = 0;
  for (const char* p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
    const uint64_t d = uint64_t(*p - '0');
    if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
    v = v * 10u + d;
  }
  out = v;
  return true;
}

// Joins every launched worker on scope exit, including when a later thread launch throws
// (destroying a joinable std::thread would call std::terminate).
struct ThreadJoinGuard {
  std::vector<std::thread>& threads;
  ~ThreadJoinGuard() {
    for (auto& x : threads)
      if (x.joinable()) x.join();
  }
};

static int run_bench(int argc, char** argv) {
  constexpr uint64_t kMinRows = 65;
  constexpr uint64_t kMaxRows = uint64_t(1) << 32;  // 16 GiB per plain u32 dataset
  uint64_t n_u64 = uint64_t(1) << 26;
  if (argc > 2) {
    std::fprintf(stderr, "usage: bench_columnar [rows]\nERROR: unexpected extra argument '%s'\n", argv[2]);
    return 2;
  }
  if (argc == 2 && (!parse_strict_u64(argv[1], n_u64) || n_u64 < kMinRows || n_u64 > kMaxRows ||
                    n_u64 > uint64_t(std::numeric_limits<size_t>::max() / sizeof(uint32_t)))) {
    std::fprintf(stderr,
                 "usage: bench_columnar [rows]\n"
                 "  rows: unsigned decimal integer in [%llu, %llu] (got '%s')\n",
                 (unsigned long long)kMinRows, (unsigned long long)kMaxRows, argv[1]);
    return 2;
  }
  const size_t n = size_t(n_u64);
  const int reps = 7;
  std::mt19937_64 rng(7);

  struct Dataset { const char* name; std::vector<uint32_t> v; };
  std::vector<Dataset> sets;
  {
    std::vector<uint32_t> v(n);
    int64_t p = 5'000'000;  // price in ticks, random walk
    for (auto& x : v) { p += int64_t(rng() % 7) - 3; x = uint32_t(p); }
    sets.push_back({"price random walk (ticks)", std::move(v)});
  }
  {
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = uint32_t(rng() & 0xFFF);
    sets.push_back({"uniform 12-bit (e.g. qty)", std::move(v)});
  }
  {
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = uint32_t(rng());
    sets.push_back({"uniform 32-bit (worst case)", std::move(v)});
  }

  std::printf("rows = %zu (%.0f MB as plain u32), best of %d\n", n, n * 4 / 1e6, reps);
  for (auto& ds : sets) {
    const auto& v = ds.v;
    qc::PackedColumn col;
    double ms_build = best_ms(1, [&] {
      col = qc::PackedColumn::build(v.data(), n);
      clobber_memory(col.words().data());
      clobber_memory(col.mins().data());
      clobber_memory(col.maxs().data());
      clobber_memory(col.bits().data());
      clobber_memory(col.offset().data());
      g_sink = col.bytes();
    });
    std::printf("\n[%s]  packed %.1f MB, ratio %.2fx, build %.0f ms\n", ds.name, col.bytes() / 1e6,
                double(n * 4) / col.bytes(), ms_build);

    std::vector<uint32_t> out(n);
    row("decode packed -> u32", n, best_ms(reps, [&] {
      col.decode(out.data());
      clobber_memory(out.data());
    }));
    if (out != v) {
      std::fprintf(stderr, "    MISMATCH in full decode verification!\n");
      return 1;
    }
    std::fill(out.begin(), out.end(), 0u);
    row("memcpy plain u32 (bandwidth ref)", n, best_ms(reps, [&] {
      std::memcpy(out.data(), v.data(), n * sizeof(uint32_t));
      clobber_memory(out.data());
    }));
    if (out != v) {
      std::fprintf(stderr, "    MISMATCH in memcpy reference verification!\n");
      return 1;
    }

    // Prefix-sample quantile bounds (note: random-walk full-column selectivity is printed explicitly).
    std::vector<uint32_t> sorted(v.begin(), v.begin() + std::min<size_t>(n, 1 << 20));
    std::sort(sorted.begin(), sorted.end());
    const size_t m = sorted.size();
    struct Q { const char* name; uint32_t lo, hi; } qs[] = {
        {"narrow band", sorted[m / 2], sorted[m / 2 + std::max<size_t>(1, m / 100)]},
        {"wide band", sorted[m / 4], sorted[3 * m / 4]},
    };
    // Single-thread scalar (count, sum) of the wide-band query (reference for multithreaded runs)
    // and verified narrow-band u32 bitmap (independent oracle for the f64 filters below, since every
    // uint32_t converts losslessly to IEEE-754 binary64).
    uint64_t wide_c1 = 0, wide_s1 = 0;
    qc::Bitmap narrow_bm_ref;
    for (auto& q : qs) {
      qc::Bitmap bm_scalar, bm_simd, bm_packed;
      qc::ScanStats st;
      std::printf(" query %s  [%u, %u]\n", q.name, q.lo, q.hi);
      row("filter plain u32, scalar no-vec", n, best_ms(reps, [&] { filter_u32_scalar_novec(v.data(), n, q.lo, q.hi, bm_scalar); g_sink = bm_scalar[0]; }));
      row("filter plain u32, SIMD", n, best_ms(reps, [&] { qc::filter_u32_simd(v.data(), n, q.lo, q.hi, bm_simd); g_sink = bm_simd[0]; }));
      row("filter packed+zonemap, SIMD", n, best_ms(reps, [&] { st = qc::filter_range(col, q.lo, q.hi, bm_packed); g_sink = bm_packed[0]; }));
      const size_t plain_words = (n + 63) / 64;
      const size_t packed_words = 2 * ((n + 127) / 128);
      bool bm_ok = (bm_scalar.size() == plain_words && bm_simd == bm_scalar && bm_packed.size() == packed_words);
      for (size_t w = 0; bm_ok && w < plain_words; ++w)
        if (bm_packed[w] != bm_scalar[w]) bm_ok = false;
      for (size_t w = plain_words; bm_ok && w < bm_packed.size(); ++w)
        if (bm_packed[w] != 0ull) bm_ok = false;
      if (!bm_ok) {
        std::fprintf(stderr, "    MISMATCH in filter bitmaps!\n");
        return 1;
      }
      const size_t hits = qc::popcount(bm_packed);
      std::printf("    zone map: skipped %zu, whole %zu, decoded %zu of %zu blocks; hits %zu (%.3f%%)\n",
                  st.skipped, st.full, st.decoded, col.blocks(), hits, 100.0 * double(hits) / double(n));
      uint64_t c1 = 0, c2 = 0;
      uint64_t s1 = 0, s2 = 0;
      row("count+sum plain, scalar no-vec", n, best_ms(reps, [&] { s1 = sum_where_scalar_novec(v.data(), n, q.lo, q.hi, c1); g_sink = s1 ^ c1; }));
      row("count+sum plain, compiler autovec", n, best_ms(reps, [&] { s2 = sum_where_autovec(v.data(), n, q.lo, q.hi, c2); g_sink = s2 ^ c2; }));
      qc::SumCount sc;
      row("count+sum packed+zonemap, SIMD", n, best_ms(reps, [&] { sc = qc::sum_where_range(col, q.lo, q.hi); g_sink = sc.sum ^ sc.count; }));
      if (sc.count != c1 || c1 != c2 || sc.count != hits || sc.sum != s1 || s1 != s2) {
        std::fprintf(stderr, "    MISMATCH in count+sum (c1=%llu c2=%llu sc=%llu hits=%zu)!\n",
                     (unsigned long long)c1, (unsigned long long)c2, (unsigned long long)sc.count, hits);
        return 1;
      }
      if (&q == &qs[0]) narrow_bm_ref = bm_scalar;
      if (&q == &qs[1]) { wide_c1 = c1; wide_s1 = s1; }
    }
    {
      const unsigned T = std::max(1u, std::thread::hardware_concurrency());
      const auto& q = qs[1];
      auto run = [&](bool packed) -> qc::SumCount {
        // `part` and `errs` are declared before the threads and the guard, so they outlive
        // every worker even if a launch fails part-way (the guard joins, then the launch
        // exception propagates to main(), which reports it with a nonzero exit status).
        std::vector<qc::SumCount> part(T);
        std::vector<std::exception_ptr> errs(T);
        std::vector<std::thread> th;
        th.reserve(T);
        {
          ThreadJoinGuard guard{th};
          for (unsigned t = 0; t < T; ++t)
            th.emplace_back([&, t] {
              try {
                const size_t b0 = col.blocks() * t / T, b1 = col.blocks() * (t + 1) / T;
                if (packed) part[t] = qc::sum_where_blocks(col, q.lo, q.hi, b0, b1);
                else {
                  uint64_t c = 0;
                  const size_t r0 = b0 * qc::kBlock, r1 = std::min(n, b1 * qc::kBlock);
                  const uint64_t s = sum_where_autovec(v.data() + r0, r1 - r0, q.lo, q.hi, c);
                  part[t] = {c, s};
                }
              } catch (...) {
                errs[t] = std::current_exception();
              }
            });
        }
        for (auto& e : errs) if (e) std::rethrow_exception(e);
        qc::SumCount tot;
        for (auto x : part) { qc::checked_add_u64(tot.count, x.count); qc::checked_add_u64(tot.sum, x.sum); }
        return tot;
      };
      std::printf(" %u threads, count+sum wide-band query\n", T);
      qc::SumCount a, b;
      row("plain, compiler autovec", n, best_ms(reps, [&] { a = run(false); g_sink = a.sum ^ a.count; }));
      row("packed+zonemap, SIMD", n, best_ms(reps, [&] { b = run(true); g_sink = b.sum ^ b.count; }));
      // Each multithreaded result is compared directly against the single-thread scalar
      // reference (not merely against the other multithreaded run, which shares its partition).
      const bool plain_ok = a.count == wide_c1 && a.sum == wide_s1;
      const bool packed_ok = b.count == wide_c1 && b.sum == wide_s1;
      if (!plain_ok || !packed_ok) {
        std::fprintf(stderr,
                     "    MISMATCH in multithreaded count+sum vs single-thread scalar reference "
                     "(plain %s, packed %s; ref c=%llu s=%llu, plain c=%llu s=%llu, packed c=%llu s=%llu)!\n",
                     plain_ok ? "ok" : "BAD", packed_ok ? "ok" : "BAD",
                     (unsigned long long)wide_c1, (unsigned long long)wide_s1,
                     (unsigned long long)a.count, (unsigned long long)a.sum,
                     (unsigned long long)b.count, (unsigned long long)b.sum);
        return 1;
      }
    }
    if (&ds == &sets.front()) {
      std::vector<double> d(v.begin(), v.end());
      qc::Bitmap bm_s, bm_v;
      const double lo = qs[0].lo, hi = qs[0].hi;
      std::printf(" plain f64 column, narrow-band query\n");
      row("filter f64, scalar no-vec", n, best_ms(reps, [&] { filter_f64_scalar_novec(d.data(), n, lo, hi, bm_s); g_sink = bm_s[0]; }));
      row("filter f64, SIMD", n, best_ms(reps, [&] { qc::filter_f64_simd(d.data(), n, lo, hi, bm_v); g_sink = bm_v[0]; }));
      if (bm_s != narrow_bm_ref || bm_v != narrow_bm_ref) {
        std::fprintf(stderr, "    MISMATCH in f64 filter bitmaps vs verified u32 reference!\n");
        return 1;
      }
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run_bench(argc, argv);
  } catch (const std::exception& e) {  // e.g. std::system_error from a failed thread launch
    std::fprintf(stderr, "ERROR: benchmark aborted: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "ERROR: benchmark aborted: unknown exception\n");
    return 1;
  }
}
