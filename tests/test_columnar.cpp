// SPDX-License-Identifier: MIT OR Apache-2.0
// Correctness tests for core 21: bit-packing round trips and fused scan kernels,
// checked against plain scalar loops across all 0..32 bit widths and adversarial data.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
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

static int g_fail = 0;
#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      ++g_fail;                                              \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);       \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
      if (g_fail > 20) std::exit(1);                         \
    }                                                        \
  } while (0)

static void test_roundtrip_all_widths(std::mt19937_64& rng) {
  alignas(16) uint32_t in[128], out[128];
  std::vector<uint32_t> packed(32 * 4 + 4);
  for (unsigned b = 0; b <= 32; ++b) {
    for (int rep = 0; rep < 200; ++rep) {
      const uint32_t mask = b == 32 ? ~0u : ((1u << b) - 1u);
      for (auto& x : in) x = uint32_t(rng()) & mask;
      if (rep == 0) for (auto& x : in) x = mask;  // all bits set
      qc::bp::pack_rt(b, in, packed.data());
      qc::bp::unpack_rt(b, packed.data(), out, 0);
      for (int i = 0; i < 128; ++i) CHECK(in[i] == out[i], "b=%u i=%d %u!=%u", b, i, in[i], out[i]);
    }
  }
}

static std::vector<uint32_t> make_data(std::mt19937_64& rng, size_t n, int kind) {
  std::vector<uint32_t> v(n);
  switch (kind) {
    case 0: for (auto& x : v) x = uint32_t(rng()); break;                    // full 32-bit
    case 1: for (auto& x : v) x = uint32_t(rng() % 1000); break;             // small
    case 2: {                                                                 // random walk "price"
      int64_t p = 1'000'000;
      for (auto& x : v) { p += int64_t(rng() % 21) - 10; x = uint32_t(p); }
      break;
    }
    case 3: for (size_t i = 0; i < n; ++i) v[i] = uint32_t(i * 3); break;    // sorted
    case 4: for (auto& x : v) x = 7; break;                                   // constant (b=0)
    case 5: for (size_t i = 0; i < n; ++i) v[i] = (i % 2) ? 0xFFFFFFFFu : 0; break;  // extremes
  }
  return v;
}

static void test_scans(std::mt19937_64& rng) {
  const size_t sizes[] = {1, 63, 64, 127, 128, 129, 1000, 4096, 100'003};
  for (int kind = 0; kind < 6; ++kind) {
    for (size_t n : sizes) {
      auto v = make_data(rng, n, kind);
      auto col = qc::PackedColumn::build(v.data(), n);
      std::vector<uint32_t> dec(n);
      col.decode(dec.data());
      for (size_t i = 0; i < n; ++i) CHECK(dec[i] == v[i], "decode kind=%d n=%zu i=%zu", kind, n, i);

      for (int q = 0; q < 12; ++q) {
        uint32_t a = v[rng() % n], b = v[rng() % n];
        if (q == 0) { a = 0; b = 0xFFFFFFFFu; }
        if (q == 1) { a = b = v[0]; }
        if (a > b) std::swap(a, b);

        uint64_t cnt = 0, sum = 0;
        qc::Bitmap ref((n + 63) / 64, 0);
        for (size_t i = 0; i < n; ++i)
          if (v[i] >= a && v[i] <= b) { ++cnt; sum += v[i]; ref[i >> 6] |= 1ull << (i & 63); }

        qc::Bitmap bm;
        qc::filter_range(col, a, b, bm);
        for (size_t i = 0; i < n; ++i) {
          const bool got = (bm[i >> 6] >> (i & 63)) & 1, want = (ref[i >> 6] >> (i & 63)) & 1;
          CHECK(got == want, "packed filter kind=%d n=%zu i=%zu", kind, n, i);
        }
        CHECK(qc::popcount(bm) == cnt, "popcount kind=%d n=%zu", kind, n);

        auto sc = qc::sum_where_range(col, a, b);
        CHECK(sc.count == cnt && sc.sum == sum, "sumcount kind=%d n=%zu got %llu/%llu want %llu/%llu",
              kind, n, (unsigned long long)sc.count, (unsigned long long)sc.sum,
              (unsigned long long)cnt, (unsigned long long)sum);

        qc::Bitmap s1, s2;
        qc::filter_u32_scalar(v.data(), n, a, b, s1);
        qc::filter_u32_simd(v.data(), n, a, b, s2);
        CHECK(s1 == ref && s2 == ref, "plain u32 filter kind=%d n=%zu", kind, n);

        std::vector<double> d(v.begin(), v.end());
        qc::filter_f64_scalar(d.data(), n, a, b, s1);
        qc::filter_f64_simd(d.data(), n, a, b, s2);
        CHECK(s1 == ref && s2 == ref, "f64 filter kind=%d n=%zu", kind, n);
      }
    }
  }
}

// Verify fused filter_range and sum_where_range across every bit width B = 0..32,
// including all-max payloads that exercise the 32-bit lane-sum overflow boundary (B = 27 vs 28..32).
static void test_fused_scans_all_widths() {
  for (unsigned b = 0; b <= 32; ++b) {
    const uint32_t max_v = (b == 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    const size_t n = 128 * 2 + 7;  // two full blocks + 7-row partial tail
    std::vector<uint32_t> v(n, max_v);
    v[0] = 0u;           // forces block 0 min=0, max=max_v -> exact bit width b
    v[128] = 0u;         // forces block 1 exact bit width b with 127 all-max values
    v[256] = 0u;         // forces tail block exact bit width b
    auto col = qc::PackedColumn::build(v.data(), n);
    CHECK(col.bits()[0] == b && col.bits()[1] == b && col.bits()[2] == b,
          "all-widths b=%u got widths %u/%u/%u", b, col.bits()[0], col.bits()[1], col.bits()[2]);

    const std::pair<uint32_t, uint32_t> queries[] = {
        {0u, max_v},
        {max_v, max_v},
        {0u, 0u},
        {b >= 2 ? 1u : 0u, max_v},
    };
    for (auto [lo, hi] : queries) {
      uint64_t exp_cnt = 0, exp_sum = 0;
      qc::Bitmap ref((n + 63) / 64, 0ull);
      for (size_t i = 0; i < n; ++i) {
        if (v[i] >= lo && v[i] <= hi) {
          ++exp_cnt;
          exp_sum += v[i];
          ref[i >> 6] |= (1ull << (i & 63));
        }
      }
      auto sc = qc::sum_where_range(col, lo, hi);
      CHECK(sc.count == exp_cnt && sc.sum == exp_sum,
            "all-widths sum b=%u [%u,%u] got %llu/%llu want %llu/%llu",
            b, lo, hi, (unsigned long long)sc.count, (unsigned long long)sc.sum,
            (unsigned long long)exp_cnt, (unsigned long long)exp_sum);
      qc::Bitmap bm;
      qc::filter_range(col, lo, hi, bm);
      for (size_t i = 0; i < n; ++i) {
        const bool got = (bm[i >> 6] >> (i & 63)) & 1;
        const bool want = (ref[i >> 6] >> (i & 63)) & 1;
        CHECK(got == want, "all-widths filter b=%u [%u,%u] row %zu", b, lo, hi, i);
      }
      CHECK(qc::popcount(bm) == exp_cnt, "all-widths popcount b=%u", b);
    }
  }
}

int main() {
  std::mt19937_64 rng(42);
  test_roundtrip_all_widths(rng);
  test_fused_scans_all_widths();
  test_scans(rng);
  if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
  std::printf("core21 columnar: all tests passed\n");
  return 0;
}
