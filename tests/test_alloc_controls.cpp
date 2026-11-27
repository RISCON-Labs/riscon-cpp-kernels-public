// SPDX-License-Identifier: MIT OR Apache-2.0
// Allocation-failure negative controls for riscon-cpp-kernels (Core 21 PackedColumn copy
// assignment and Core 24 Ldl::factor()). Kept in a dedicated non-sanitizer executable so global
// operator new/delete replacements never conflict with Linux Clang/GCC ASan or TSan runtimes.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "qc/column.hpp"
#include "qc/ldl.hpp"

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

#define REQUIRE(cond, ...)                                   \
  do {                                                       \
    if (!(cond)) {                                           \
      std::printf("FATAL %s:%d: ", __FILE__, __LINE__);      \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
      std::exit(1);                                          \
    }                                                        \
  } while (0)

// When armed, the (g_alloc_countdown + 1)-th allocation from now throws std::bad_alloc once.
static bool g_alloc_armed = false;
static long g_alloc_countdown = 0;
static long g_alloc_injected = 0;

#if defined(__GNUC__) && !defined(__clang__)
#define QC_TEST_NOINLINE __attribute__((noinline))
#else
#define QC_TEST_NOINLINE
#endif

QC_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_alloc_armed) {
    if (g_alloc_countdown == 0) {
      g_alloc_armed = false;
      ++g_alloc_injected;
      throw std::bad_alloc();
    }
    --g_alloc_countdown;
  }
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
QC_TEST_NOINLINE void* operator new[](std::size_t n) { return ::operator new(n); }
QC_TEST_NOINLINE void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  try { return ::operator new(n); } catch (...) { return nullptr; }
}
QC_TEST_NOINLINE void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  try { return ::operator new[](n); } catch (...) { return nullptr; }
}
QC_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
QC_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
QC_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
QC_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
QC_TEST_NOINLINE void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
QC_TEST_NOINLINE void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

int main() {
  using namespace qc::sp;
  // Strong exception safety of a numeric refactor under allocation failure: inject
  // std::bad_alloc at every successive allocation inside factor() (workspaces, factor
  // buffers, and the negative-raw-pivot list, which K_neg exercises) until the refactor
  // succeeds.
  //
  // Sweep 1 (solution-checked swept refactor): K_target shares K_ok's exact pattern with
  // signs {+1, -1} and exact nonuniform solution x = [2, -5] -> b = [1, 22]. After EVERY
  // injected bad_alloc the prior factor K_ok must stay intact; once the swept call succeeds,
  // solve and check the swept factor DIRECTLY with no intervening factor() call.
  Csc K_ok = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 5.0}});
  Csc K_target = from_triplets(2, 2, {{0, 0, 3.0}, {0, 1, 1.0}, {1, 1, -4.0}});
  Csc K_neg = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, -5.0}});
  REQUIRE(K_target.p == K_ok.p && K_target.i == K_ok.i && K_neg.p == K_ok.p && K_neg.i == K_ok.i,
          "alloc-control test matrices must share K_ok's CSC pattern");

  Ldl fl;
  fl.analyze(K_ok);
  fl.factor(K_ok);

  auto verify_preserved = [&](const char* what) {
    // K_ok = [[2,1],[1,5]], x = [1, 3] -> b = [5, 16]
    std::vector<double> x{5.0, 16.0};
    const double res = fl.solve(x);
    CHECK(std::isfinite(res) && res < 1e-12 && std::fabs(x[0] - 1.0) < 1e-12 && std::fabs(x[1] - 3.0) < 1e-12 &&
          fl.positive_pivots() == 2 && fl.negative_pivots() == 0 && fl.regularized() == 0 &&
          fl.negative_raw_pivots().empty(),
          "alloc-control %s corrupted prior factor (x=[%g,%g] res=%.3e pos=%d neg=%d reg=%d)",
          what, x[0], x[1], res, fl.positive_pivots(), fl.negative_pivots(), fl.regularized());
  };
  verify_preserved("baseline");

  const std::vector<double> signs1{1.0, -1.0};
  const long injected0 = g_alloc_injected;
  bool refactored1 = false;
  int attempts1 = 0;
  for (long fail_at = 0; fail_at < 64 && !refactored1; ++fail_at, ++attempts1) {
    bool threw = false;
    g_alloc_countdown = fail_at;
    g_alloc_armed = true;
    try {
      fl.factor(K_target, signs1);
      refactored1 = true;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_alloc_armed = false;
    if (threw) verify_preserved("Sweep 1 factor(K_target) with injected std::bad_alloc");
  }
  const long injected1 = g_alloc_injected - injected0;
  REQUIRE(refactored1, "alloc-control Sweep 1 refactor never succeeded");
  CHECK(injected1 >= 2 && injected1 == attempts1 - 1,
        "alloc-control Sweep 1 expected every pre-success attempt to inject one bad_alloc (injected=%ld attempts=%d)",
        injected1, attempts1);
  // Directly solve the factor committed by Sweep 1 BEFORE any subsequent factor() call:
  // K_target = [[3, 1], [1, -4]], x = [2, -5] -> b = [1, 22].
  {
    std::vector<double> x{1.0, 22.0};
    const double res = fl.solve(x);
    CHECK(std::isfinite(res) && res < 1e-12 && std::fabs(x[0] - 2.0) < 1e-12 && std::fabs(x[1] - (-5.0)) < 1e-12 &&
          fl.regularized() == 0 && fl.positive_pivots() == 1 && fl.negative_pivots() == 1 &&
          fl.negative_raw_pivots().empty(),
          "alloc-control Sweep 1 committed factor failed direct solve (x=[%g,%g] res=%.3e pos=%d neg=%d reg=%d)",
          x[0], x[1], res, fl.positive_pivots(), fl.negative_pivots(), fl.regularized());
  }

  // Sweep 2 (negative-pivot-list allocation sweep): reset to K_ok, then sweep default-sign
  // factor(K_neg) which allocates negative_raw_pivots_ and regularizes the negative Schur pivot
  // to +pivot_delta (+1e-7 by default) -> L D L' = [[2, 1], [1, 0.5 + pivot_delta]]. Check prior K_ok after every throw, and
  // check the swept regularized factor directly via solve() and statistics.
  fl.factor(K_ok);
  verify_preserved("Sweep 2 baseline");
  const long injected2_0 = g_alloc_injected;
  bool refactored2 = false;
  int attempts2 = 0;
  for (long fail_at = 0; fail_at < 64 && !refactored2; ++fail_at, ++attempts2) {
    bool threw = false;
    g_alloc_countdown = fail_at;
    g_alloc_armed = true;
    try {
      fl.factor(K_neg);
      refactored2 = true;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_alloc_armed = false;
    if (threw) verify_preserved("Sweep 2 factor(K_neg) with injected std::bad_alloc");
  }
  const long injected2 = g_alloc_injected - injected2_0;
  REQUIRE(refactored2, "alloc-control Sweep 2 refactor never succeeded");
  CHECK(injected2 >= 3 && injected2 == attempts2 - 1,
        "alloc-control Sweep 2 expected every pre-success attempt to inject one bad_alloc (injected=%ld attempts=%d)",
        injected2, attempts2);
  CHECK(fl.negative_raw_pivots().size() == 1 && fl.regularized() == 1 &&
        fl.positive_pivots() == 2 && fl.negative_pivots() == 0,
        "alloc-control Sweep 2 committed refactor statistics unexpected (neg_raw=%zu reg=%d pos=%d neg=%d)",
        fl.negative_raw_pivots().size(), fl.regularized(), fl.positive_pivots(), fl.negative_pivots());
  {
    // Regularized factor is [[2, 1], [1, 0.5 + pivot_delta]]; solving for b = [5, 2.5 + 3*pivot_delta]
    // recovers x = [1, 3] directly from the swept regularized factor (no intervening factor() call).
    const double delta = LdlOptions{}.pivot_delta;
    std::vector<double> x{5.0, 2.5 + 3.0 * delta};
    (void)fl.solve(x);
    CHECK(std::isfinite(x[0]) && std::isfinite(x[1]) &&
          std::fabs(x[0] - 1.0) < 1e-6 && std::fabs(x[1] - 3.0) < 1e-6,
          "alloc-control Sweep 2 committed regularized factor failed direct solve (x=[%g,%g])", x[0], x[1]);
  }
  // Sweep 3 (Core 21 PackedColumn strong-exception-safety copy assignment): assign a larger
  // multi-block column `col_src` onto an existing smaller column `col_dst` under every injected
  // std::bad_alloc countdown. After every throw `col_dst` must remain completely intact (exact
  // size, block count, decoded payload, and range sum); once assignment succeeds `col_dst` must
  // match `col_src` bit-for-bit.
  long injected3 = 0;
  {
    std::vector<uint32_t> dst_vals(131);
    for (size_t i = 0; i < dst_vals.size(); ++i) dst_vals[i] = static_cast<uint32_t>(500 + i * 3);
    std::vector<uint32_t> src_vals(515);
    for (size_t i = 0; i < src_vals.size(); ++i) src_vals[i] = static_cast<uint32_t>(10000 + i * 17);
    qc::PackedColumn col_dst = qc::PackedColumn::build(dst_vals.data(), dst_vals.size());
    const qc::PackedColumn col_src = qc::PackedColumn::build(src_vals.data(), src_vals.size());
    const auto dst_sum0 = qc::sum_where_range(col_dst, 500u, 900u);
    const auto src_sum0 = qc::sum_where_range(col_src, 10000u, 20000u);
    REQUIRE(col_dst.size() == dst_vals.size() && col_dst.blocks() == 2 &&
            col_src.size() == src_vals.size() && col_src.blocks() == 5,
            "alloc-control Sweep 3 PackedColumn fixture setup unexpected");

    auto verify_col_dst = [&](const char* what) {
      CHECK(col_dst.size() == dst_vals.size() && col_dst.blocks() == 2 &&
            col_dst.words().size() > 0 && col_dst.offset().size() == 2 &&
            col_dst.mins().size() == 2 && col_dst.maxs().size() == 2 && col_dst.bits().size() == 2,
            "alloc-control %s corrupted PackedColumn metadata (n=%zu blocks=%zu)",
            what, col_dst.size(), col_dst.blocks());
      std::vector<uint32_t> dec(col_dst.size(), 0u);
      col_dst.decode(dec.data());
      const auto sc = qc::sum_where_range(col_dst, 500u, 900u);
      CHECK(dec == dst_vals && sc.count == dst_sum0.count && sc.sum == dst_sum0.sum,
            "alloc-control %s corrupted PackedColumn payload/sum (cnt=%llu sum=%llu)",
            what, static_cast<unsigned long long>(sc.count), static_cast<unsigned long long>(sc.sum));
    };

    const long inj3_0 = g_alloc_injected;
    bool assigned = false;
    int attempts3 = 0;
    for (long fail_at = 0; fail_at < 64 && !assigned; ++fail_at, ++attempts3) {
      bool threw = false;
      g_alloc_countdown = fail_at;
      g_alloc_armed = true;
      try {
        col_dst = col_src;
        assigned = true;
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      g_alloc_armed = false;
      if (threw) verify_col_dst("Sweep 3 PackedColumn copy-assign with injected std::bad_alloc");
    }
    injected3 = g_alloc_injected - inj3_0;
    REQUIRE(assigned, "alloc-control Sweep 3 PackedColumn copy-assign never succeeded");
    CHECK(injected3 >= 5 && injected3 == attempts3 - 1,
          "alloc-control Sweep 3 expected all 5 vector allocations to inject bad_alloc (injected=%ld attempts=%d)",
          injected3, attempts3);
    std::vector<uint32_t> dec_after(col_dst.size(), 0u);
    col_dst.decode(dec_after.data());
    const auto sc_after = qc::sum_where_range(col_dst, 10000u, 20000u);
    CHECK(col_dst.size() == src_vals.size() && col_dst.blocks() == 5 && dec_after == src_vals &&
          sc_after.count == src_sum0.count && sc_after.sum == src_sum0.sum,
          "alloc-control Sweep 3 committed PackedColumn copy-assign mismatch");
  }
  const long injected = injected1 + injected2 + injected3;

  if (g_fail) {
    std::printf("riscon-cpp-kernels alloc controls: %d failures\n", g_fail);
    return 1;
  }
  std::printf("riscon-cpp-kernels alloc controls: PASS (injected=%ld bad_alloc points verified)\n", injected);
  return 0;
}
