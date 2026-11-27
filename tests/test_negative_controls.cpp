// SPDX-License-Identifier: MIT OR Apache-2.0
// Negative controls and refutation suite for riscon-cpp-kernels (Cores 21, 22, 24).
// Verifies bit-packing corruption and bit-width bounds, inverted/empty/decoded-empty
// (with zone-map ScanStats) and positive interior/tail-only bounds against input-derived
// block counts, checked uint64_t sum accumulation, stale/rewound/cleared and
// destroyed-address-reused AD & naive::Var handles with tape-state snapshots,
// no-active-tape fail-closed rejection, active-tape destruction, non-copyable/non-movable
// Tape, opaque Tape::Mark validation, partial-write rollback, capacity guards wired into
// Tape::new_input() and the AD::assign / naive::Var recorder preflight, overflow-free
// large-rate MC pricing & non-finite MC
// rejection across double/AD/naive::Var, per-worker tape minima, exact UINT64_MAX
// path_partition, size_t->idx wrap-boundary checks, malformed CSC/option/non-finite and
// independent p/i refactor state preservation (allocation-failure std::bad_alloc injection
// lives in tests/test_alloc_controls.cpp so this binary links cleanly under Linux ASan/TSan),
// finite-input numeric breakdown (distinct std::overflow_error, previous
// factor preserved, PSD Inconclusive), direct swap-matrix refinement oracle, 3-way PSD classification,
// platform-independent finite-input objective overflow on convergence and budget
// exhaustion, and exact direct infeasible QP residual checks.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <new>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <span>
#include <vector>

#include "qc/column.hpp"
#include "qc/mc_asian.hpp"
#include "qc/qp_admm.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

static_assert(!std::is_copy_constructible_v<qc::aad::Tape>, "Tape must be non-copyable");
static_assert(!std::is_copy_assignable_v<qc::aad::Tape>, "Tape must be non-copy-assignable");
static_assert(!std::is_move_constructible_v<qc::aad::Tape>, "Tape must be non-movable");
static_assert(!std::is_move_assignable_v<qc::aad::Tape>, "Tape must be non-move-assignable");
static_assert(!std::is_copy_constructible_v<qc::aad::UseTape>, "UseTape must be non-copyable");
static_assert(!std::is_move_constructible_v<qc::aad::UseTape>, "UseTape must be non-movable");

// Recording hooks (push) must be restricted to the expression recorder, not publicly callable.
template <class T>
concept HasPublicPush = requires(const T& x, double w, qc::aad::Tape& t) { x.push(w, t); };
static_assert(!HasPublicPush<qc::aad::AD>, "AD::push must not be publicly callable");
static_assert(!HasPublicPush<qc::aad::Const>, "Const::push must not be publicly callable");
static_assert(!HasPublicPush<decltype(std::declval<qc::aad::AD>() + std::declval<qc::aad::AD>())>,
              "Bin::push must not be publicly callable");

// Compile-time bitpack width constraints (`B <= 32`) and PackedColumn metadata immutability.
template <unsigned B>
concept CanPackWidth = requires(const uint32_t* in, uint32_t* out) { qc::bp::pack<B>(in, out); };
template <unsigned B>
concept CanUnpackWidth = requires(const uint32_t* in, uint32_t* out) { qc::bp::unpack<B>(in, out, 0u); };
struct NopUnpackOp {
  void operator()(auto, qc::bp::u32x4) const {}
};
template <unsigned B>
concept CanUnpackApplyWidth = requires(const uint32_t* in) {
  qc::bp::unpack_apply<B>(in, NopUnpackOp{});
};
static_assert(CanPackWidth<0> && CanPackWidth<32> && !CanPackWidth<33> && !CanPackWidth<64>,
              "qc::bp::pack<B> must constrain B <= 32");
static_assert(CanUnpackWidth<0> && CanUnpackWidth<32> && !CanUnpackWidth<33> && !CanUnpackWidth<64>,
              "qc::bp::unpack<B> must constrain B <= 32");
static_assert(CanUnpackApplyWidth<0> && CanUnpackApplyWidth<32> && !CanUnpackApplyWidth<33>,
              "qc::bp::unpack_apply<B> must constrain B <= 32");
static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<qc::PackedColumn&>().maxs())>>,
              "PackedColumn::maxs() must expose immutable const metadata");
static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<qc::PackedColumn&>().bits())>>,
              "PackedColumn::bits() must expose immutable const metadata");
static_assert(!HasPublicPush<decltype(qc::aad::exp(std::declval<qc::aad::AD>()))>,
              "Un::push must not be publicly callable");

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

// True only when fn() throws an exception whose DYNAMIC type is exactly Ex. A subclass
// (e.g. std::out_of_range where std::logic_error is expected) counts as a failure, so an
// identity/liveness check cannot be impersonated by a bounds check. Unrelated exception
// types propagate and terminate the run.
template <class Ex, class Fn>
static bool throws_ex(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const Ex& e) {
    return typeid(e) == typeid(Ex);
  }
}

template <class Ex, class Fn>
static bool throws_ex_msg(Fn&& fn, const char* substr) {
  try {
    fn();
    return false;
  } catch (const Ex& e) {
    return typeid(e) == typeid(Ex) && std::string(e.what()).find(substr) != std::string::npos;
  }
}

template <class Ex, class Fn>
static bool throws_ex_exact_msg(Fn&& fn, const char* exact) {
  try {
    fn();
    return false;
  } catch (const Ex& e) {
    return typeid(e) == typeid(Ex) && std::string(e.what()) == exact;
  }
}

// Global operator new/delete allocation-failure injection lives in tests/test_alloc_controls.cpp
// so test_negative_controls stays free of allocator replacements under Linux Clang/GCC ASan & TSan.

// Independent overflow-safe oracle for |a * b| > DBL_MAX using error-free TwoProd (`std::fma`)
// on normalized mantissas (algorithmically independent of Core 24's integer limb split):
static bool mul_overflows(double a, double b) {
  const double aa = std::fabs(a), ab = std::fabs(b);
  if (!std::isfinite(aa) || !std::isfinite(ab)) return true;
  if (aa == 0.0 || ab == 0.0) return false;
  int ea = 0, eb = 0;
  const double ma = std::frexp(aa, &ea);
  const double mb = std::frexp(ab, &eb);
  const int e_prod = ea + eb;
  if (e_prod > 1025) return true;   // (ma * mb) * 2^e_prod >= 0.25 * 2^1026 = 2^1024 > DBL_MAX
  if (e_prod < 1024) return false;  // (ma * mb) * 2^e_prod <  1.0  * 2^1023 < DBL_MAX
  // Exact mantissa product ma * mb == p_hi + p_lo (via TwoProd / std::fma) compared against
  // DBL_MAX * 2^(-e_prod) == (1 - 2^-53) * 2^(1024 - e_prod) (an exact binary64 value).
  const double p_hi = ma * mb;
  const double p_lo = std::fma(ma, mb, -p_hi);
  const double thr = (e_prod == 1024)
                         ? (1.0 - std::ldexp(1.0, -53))
                         : (0.5 - std::ldexp(1.0, -54));
  const double d_hi = p_hi - thr;
  return (d_hi + p_lo) > 0.0;
}

// Full observable tape state: node/entry counts, live logical bytes (`bytes()`), backing
// capacity (`allocated_bytes()`), every live node identity, and every adjoint.
struct TapeSnap {
  size_t nodes = 0, entries = 0, bytes = 0, alloc_bytes = 0;
  qc::aad::Tape::Capacities caps{};
  std::vector<uint64_t> ids;
  std::vector<double> adj;
  bool operator==(const TapeSnap& o) const {
    return nodes == o.nodes && entries == o.entries && bytes == o.bytes &&
           alloc_bytes == o.alloc_bytes && caps == o.caps && ids == o.ids && adj == o.adj;
  }
};
static TapeSnap snap(const qc::aad::Tape& t) {
  TapeSnap s;
  s.nodes = t.nodes();
  s.entries = t.entries();
  s.bytes = t.bytes();
  s.alloc_bytes = t.allocated_bytes();
  s.caps = t.capacities();
  for (size_t k = 0; k < s.nodes; ++k) {
    s.ids.push_back(t.node_id(qc::aad::Tape::Node(k)));
    s.adj.push_back(t.adjoint_or_zero(qc::aad::Tape::Node(k)));
  }
  return s;
}

// NC-01: Single-bit flip in word 5 bit 16 (12-bit packed, lane 1 stream bit 48 = row 17 bit 0)
// must change ONLY row 17 by XOR 1 when compared against the original input; out-of-range
// runtime bit widths (> 32) must throw std::out_of_range before table dispatch.
static void nc01_bitpack_exact_lane_corruption() {
  alignas(16) uint32_t in[128], out_ok[128], out_bad[128];
  for (int i = 0; i < 128; ++i) in[i] = static_cast<uint32_t>((i * 17) & 0xFFFu);
  std::vector<uint32_t> packed(12 * 4 + 4, 0u);
  qc::bp::pack_rt(12, in, packed.data());
  qc::bp::unpack_rt(12, packed.data(), out_ok, 0);
  for (int i = 0; i < 128; ++i) CHECK(in[i] == out_ok[i], "NC-01 baseline unpack mismatch");

  packed[5] ^= 0x00010000u;  // lane 1, word 1 of lane -> stream bit 48 -> row 17, bit 0
  qc::bp::unpack_rt(12, packed.data(), out_bad, 0);
  for (int i = 0; i < 128; ++i) {
    const uint32_t expect = (i == 17) ? (in[i] ^ 1u) : in[i];
    CHECK(out_bad[i] == expect, "NC-01 row %d got %u expected %u", i, out_bad[i], expect);
  }

  for (unsigned bad_rt : {33u, 40u, 100u, 255u}) {
    std::vector<uint32_t> p_sent(packed.size(), 0xA5A5A5A5u);
    const auto p_sent0 = p_sent;
    bool ok_p = false;
    try {
      qc::bp::pack_rt(bad_rt, in, p_sent.data());
    } catch (const std::out_of_range& e) {
      ok_p = (typeid(e) == typeid(std::out_of_range)) && (std::strstr(e.what(), "exceeds 32") != nullptr);
    }
    CHECK(ok_p && p_sent == p_sent0, "NC-01 pack_rt(%u) did not fail atomically with 'exceeds 32'", bad_rt);

    std::array<uint32_t, 128> u_sent;
    u_sent.fill(0xDEADBEEFu);
    const auto u_sent0 = u_sent;
    bool ok_u = false;
    try {
      qc::bp::unpack_rt(bad_rt, packed.data(), u_sent.data(), 0);
    } catch (const std::out_of_range& e) {
      ok_u = (typeid(e) == typeid(std::out_of_range)) && (std::strstr(e.what(), "exceeds 32") != nullptr);
    }
    CHECK(ok_u && u_sent == u_sent0, "NC-01 unpack_rt(%u) did not fail atomically with 'exceeds 32'", bad_rt);
  }

  // PackedColumn encapsulates its metadata as immutable private fields validated at construction
  // via build() / from_raw(). Any corrupted width (> 32), zone-map inversion, width disagreement,
  // width-preserving zone-map extrema mismatch (e.g. maxs[0] mutated 7 -> 6 while width stays 3),
  // out-of-buffer or aliased offset, trailing payload word, inconsistent row count, or truncated
  // metadata array MUST throw std::out_of_range (or std::length_error on wrapping row count)
  // before a PackedColumn can ever be constructed.
  {
    std::vector<uint32_t> vals(256);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = static_cast<uint32_t>(1000 + i * 5);
    const auto good = qc::PackedColumn::build(vals.data(), vals.size());
    REQUIRE(good.blocks() == 2 && good.bits()[0] <= 32, "NC-01 fused-scan fixture unexpected");
    const uint32_t lo = 1003u, hi = 1012u;  // straddles block 0's zone [1000, 1635]: must decode
    qc::Bitmap bm;
    REQUIRE(qc::filter_range(good, lo, hi, bm).decoded == 1 && qc::sum_where_range(good, lo, hi).count == 2,
            "NC-01 fused-scan baseline query unexpected");

    // Valid raw round-trip succeeds and reproduces decode(), filter_range(), and sum_where_range().
    {
      const auto rt = qc::PackedColumn::from_raw(good.size(), good.words(), good.offset(),
                                                 good.mins(), good.maxs(), good.bits());
      std::vector<uint32_t> dec(rt.size(), 0u);
      rt.decode(dec.data());
      qc::Bitmap rt_bm;
      const auto rt_st = qc::filter_range(rt, lo, hi, rt_bm);
      CHECK(dec == vals &&
            rt_st.decoded == 1 && rt_st.skipped == 1 && rt_st.full == 0 &&
            rt_bm.size() == 4 && qc::popcount(rt_bm) == 2 &&
            rt_bm[0] == ((1ull << 1) | (1ull << 2)) && rt_bm[1] == 0 && rt_bm[2] == 0 && rt_bm[3] == 0 &&
            qc::sum_where_range(rt, lo, hi).sum == 2015,
            "NC-01 valid PackedColumn::from_raw round-trip mismatch");
    }

    // Move-construct & move-assign leave the moved-from PackedColumn canonically empty (all
    // invariants valid, n=0, blocks=0, safe to query/decode) while preserving destination data.
    {
      qc::PackedColumn mc_src = qc::PackedColumn::build(vals.data(), vals.size());
      qc::PackedColumn mc_dst(std::move(mc_src));
      CHECK(mc_src.size() == 0 && mc_src.blocks() == 0 && mc_src.words().empty() &&
            mc_src.offset().empty() && mc_src.mins().empty() && mc_src.maxs().empty() &&
            mc_src.bits().empty(),
            "NC-01 move-constructed-from PackedColumn was not canonically empty");
      qc::Bitmap empty_bm;
      const auto empty_st = qc::filter_range(mc_src, lo, hi, empty_bm);
      const auto empty_sc = qc::sum_where_range(mc_src, lo, hi);
      mc_src.decode(nullptr);
      CHECK(empty_st.decoded == 0 && empty_st.skipped == 0 && empty_st.full == 0 &&
            empty_bm.empty() && empty_sc.count == 0 && empty_sc.sum == 0,
            "NC-01 querying move-constructed-from PackedColumn failed");
      std::vector<uint32_t> dec_mc(mc_dst.size(), 0u);
      mc_dst.decode(dec_mc.data());
      CHECK(dec_mc == vals && qc::sum_where_range(mc_dst, lo, hi).sum == 2015,
            "NC-01 move-constructed PackedColumn destination mismatch");

      std::vector<uint32_t> small_v{42u, 43u, 44u};
      qc::PackedColumn ma_dst = qc::PackedColumn::build(small_v.data(), small_v.size());
      qc::PackedColumn ma_src = qc::PackedColumn::build(vals.data(), vals.size());
      ma_dst = std::move(ma_src);
      CHECK(ma_src.size() == 0 && ma_src.blocks() == 0 && ma_src.words().empty() &&
            ma_src.offset().empty() && ma_src.mins().empty() && ma_src.maxs().empty() &&
            ma_src.bits().empty() && qc::sum_where_range(ma_src, lo, hi).count == 0,
            "NC-01 move-assigned-from PackedColumn was not canonically empty");
      std::vector<uint32_t> dec_ma(ma_dst.size(), 0u);
      ma_dst.decode(dec_ma.data());
      CHECK(dec_ma == vals && qc::sum_where_range(ma_dst, lo, hi).sum == 2015,
            "NC-01 move-assigned PackedColumn destination mismatch");
    }

    // Raw-import storage isolation: pin const-ref signature at compile time (forbidding silent
    // sink-parameter ownership transfer), verify all five nonempty caller buffers are copied to
    // distinct addresses before mutation, mutate every caller buffer, and assert the imported
    // column's metadata, decode(), filter_range(), and sum_where_range() remain unchanged.
    {
      using FromRawSig = qc::PackedColumn (*)(size_t, const std::vector<uint32_t>&,
                                              const std::vector<size_t>&,
                                              const std::vector<uint32_t>&,
                                              const std::vector<uint32_t>&,
                                              const std::vector<uint8_t>&);
      static_assert(std::is_same_v<decltype(&qc::PackedColumn::from_raw), FromRawSig>,
                    "PackedColumn::from_raw must take const-ref buffers to guarantee private copies");
      auto w_buf = good.words();
      auto off_buf = good.offset();
      auto mn_buf = good.mins();
      auto mx_buf = good.maxs();
      auto b_buf = good.bits();
      const auto orig_w = w_buf;
      const auto orig_off = off_buf;
      const auto orig_mn = mn_buf;
      const auto orig_mx = mx_buf;
      const auto orig_b = b_buf;
      uint32_t* w_ptr = w_buf.data();
      size_t* off_ptr = off_buf.data();
      uint32_t* mn_ptr = mn_buf.data();
      uint32_t* mx_ptr = mx_buf.data();
      uint8_t* b_ptr = b_buf.data();
      REQUIRE(w_ptr && off_ptr && mn_ptr && mx_ptr && b_ptr &&
              !w_buf.empty() && !off_buf.empty() && !mn_buf.empty() && !mx_buf.empty() && !b_buf.empty(),
              "NC-01 isolation fixture expected all five buffers nonempty");
      const auto iso = qc::PackedColumn::from_raw(good.size(), w_buf, off_buf, mn_buf, mx_buf, b_buf);
      CHECK(iso.words().data() != w_ptr && iso.offset().data() != off_ptr &&
            iso.mins().data() != mn_ptr && iso.maxs().data() != mx_ptr &&
            iso.bits().data() != b_ptr,
            "NC-01 PackedColumn::from_raw aliased one or more caller buffers");
      w_ptr[0] ^= 0xFFFFFFFFu;
      off_ptr[0] ^= 0x12345u;
      mn_ptr[0] ^= 0xAAAAAAAAu;
      mx_ptr[0] ^= 0x55555555u;
      b_ptr[0] = 31u;
      std::vector<uint32_t> dec_iso(iso.size(), 0u);
      iso.decode(dec_iso.data());
      qc::Bitmap iso_bm;
      const auto iso_st = qc::filter_range(iso, lo, hi, iso_bm);
      CHECK(iso.words() == orig_w && iso.offset() == orig_off && iso.mins() == orig_mn &&
            iso.maxs() == orig_mx && iso.bits() == orig_b &&
            dec_iso == vals && iso_st.decoded == 1 && qc::popcount(iso_bm) == 2 &&
            qc::sum_where_range(iso, lo, hi).sum == 2015,
            "NC-01 mutating caller buffers after from_raw corrupted PackedColumn");
    }

    struct RawParts {
      size_t n;
      std::vector<uint32_t> words;
      std::vector<size_t> offset;
      std::vector<uint32_t> mins;
      std::vector<uint32_t> maxs;
      std::vector<uint8_t> bits;
    };
    auto snapshot_raw = [](const qc::PackedColumn& c) -> RawParts {
      return {c.size(), c.words(), c.offset(), c.mins(), c.maxs(), c.bits()};
    };
    auto check_raw_rejected = [&](const RawParts& raw, const char* tag, const char* expected_msg) {
      bool ok_ex = false;
      try {
        (void)qc::PackedColumn::from_raw(raw.n, raw.words, raw.offset, raw.mins, raw.maxs, raw.bits);
      } catch (const std::out_of_range& e) {
        ok_ex = (typeid(e) == typeid(std::out_of_range)) &&
                (!expected_msg || std::strstr(e.what(), expected_msg) != nullptr);
      }
      CHECK(ok_ex, "NC-01 PackedColumn::from_raw did not throw expected std::out_of_range (%s)", tag);
    };

    // Width-preserving zone-map extrema mutation: block 0 has min=0, max=7 (width 3). Mutating
    // ONLY maxs[0] from 7 to 6 preserves width 3 (`bits_needed(6) == 3`) yet would disagree with
    // decoded row 7; from_raw() must reject it with exact diagnostic.
    {
      std::vector<uint32_t> v7(128, 0u);
      v7[17] = 7u;
      const auto col7 = qc::PackedColumn::build(v7.data(), v7.size());
      REQUIRE(col7.blocks() == 1 && col7.mins()[0] == 0u && col7.maxs()[0] == 7u && col7.bits()[0] == 3u,
              "NC-01 expected [0, 7] width-3 baseline");
      qc::Bitmap bm7;
      REQUIRE(qc::filter_range(col7, 7u, 7u, bm7).decoded == 1 && qc::popcount(bm7) == 1 &&
              qc::sum_where_range(col7, 7u, 7u).sum == 7u,
              "NC-01 [0, 7] baseline scan failed");
      RawParts bad_max6 = snapshot_raw(col7);
      bad_max6.maxs[0] = 6u;
      REQUIRE(qc::bp::bits_needed(bad_max6.maxs[0] - bad_max6.mins[0]) == bad_max6.bits[0],
              "NC-01 width-preserving maxs[0]=6 must keep width 3");
      check_raw_rejected(bad_max6, "width-preserving maxs[0]=6", "disagrees with decoded row extrema");

      // Also reject an over-stated maxs[0] (actual decoded max 6, forged maxs[0]=7, same width 3).
      std::vector<uint32_t> v6(128, 0u);
      v6[17] = 6u;
      const auto col6 = qc::PackedColumn::build(v6.data(), v6.size());
      REQUIRE(col6.bits()[0] == 3u && col6.maxs()[0] == 6u, "NC-01 expected [0, 6] width-3 baseline");
      RawParts bad_max7 = snapshot_raw(col6);
      bad_max7.maxs[0] = 7u;
      check_raw_rejected(bad_max7, "width-preserving inflated maxs[0]=7", "disagrees with decoded row extrema");
    }

    for (unsigned bad_width : {33u, 40u, 255u}) {
      RawParts raw = snapshot_raw(good);
      raw.bits[0] = static_cast<uint8_t>(bad_width);
      raw.words.resize(raw.words.size() + 4 * 256, 0u);
      check_raw_rejected(raw, "width > 32", "exceeds 32");
    }
    {
      RawParts raw = snapshot_raw(good);
      raw.offset[0] = raw.words.size();
      check_raw_rejected(raw, "out-of-buffer offset", "extends past packed words");
    }
    {
      std::vector<uint32_t> vals_const(256);
      for (size_t i = 0; i < 128; ++i) vals_const[i] = 1000u;
      for (size_t i = 128; i < 256; ++i) vals_const[i] = static_cast<uint32_t>(2000 + (i - 128) * 5);
      const auto col = qc::PackedColumn::build(vals_const.data(), vals_const.size());
      REQUIRE(col.blocks() == 2 && col.bits()[0] == 0u && col.mins()[0] == 1000u && col.maxs()[0] == 1000u,
              "NC-01 expected constant block 0 fixture");
      std::vector<uint32_t> ok_dec(col.size(), 0u);
      col.decode(ok_dec.data());
      qc::Bitmap ok_bm;
      const auto ok_st = qc::filter_range(col, 1000u, 1000u, ok_bm);
      const auto ok_sc = qc::sum_where_range(col, 1000u, 1000u);
      REQUIRE(ok_dec == vals_const && ok_st.full == 1 && qc::popcount(ok_bm) == 128 && ok_sc.count == 128,
              "NC-01 valid constant block 0 baseline failed before offset mutation");
      RawParts raw = snapshot_raw(col);
      raw.offset[0] = raw.words.size() + 1u;
      check_raw_rejected(raw, "zero-width past-end offset", "extends past packed words");
    }
    {
      std::vector<uint32_t> vals_alias(256);
      for (size_t i = 0; i < 128; ++i) vals_alias[i] = static_cast<uint32_t>(100 + i);
      for (size_t i = 0; i < 128; ++i) vals_alias[128 + i] = static_cast<uint32_t>(227 - i);
      const auto col_al = qc::PackedColumn::build(vals_alias.data(), vals_alias.size());
      REQUIRE(col_al.blocks() == 2 && col_al.bits()[0] == col_al.bits()[1] &&
              col_al.mins()[0] == col_al.mins()[1] && col_al.maxs()[0] == col_al.maxs()[1] &&
              col_al.offset()[0] == 0 && col_al.offset()[1] > 0,
              "NC-01 expected two equal-width equal-extrema distinct-order blocks");
      RawParts raw_al = snapshot_raw(col_al);
      raw_al.offset[1] = raw_al.offset[0];
      check_raw_rejected(raw_al, "in-bounds two-block offset alias", "disagrees with contiguous layout");

      RawParts raw_trail = snapshot_raw(col_al);
      raw_trail.words.push_back(0u);
      check_raw_rejected(raw_trail, "trailing packed words mismatch", "packed words length disagrees");
    }
    {
      std::vector<uint32_t> vals_w32(256, 100u);
      vals_w32[0] = 0u;
      vals_w32[1] = std::numeric_limits<uint32_t>::max();
      vals_w32[128] = 0u;
      vals_w32[129] = std::numeric_limits<uint32_t>::max();
      const auto col_w32 = qc::PackedColumn::build(vals_w32.data(), vals_w32.size());
      REQUIRE(col_w32.blocks() == 2 && col_w32.bits()[0] == 32u && col_w32.bits()[1] == 32u,
              "NC-01 expected width-32 baseline for isolated min > max check");
      RawParts raw_w32 = snapshot_raw(col_w32);
      raw_w32.mins[1] = 100u;
      raw_w32.maxs[1] = 99u;  // unsigned (99 - 100) == UINT32_MAX -> bits_needed == 32 == bits[1]
      REQUIRE(qc::bp::bits_needed(raw_w32.maxs[1] - raw_w32.mins[1]) == raw_w32.bits[1],
              "NC-01 width-32 inversion must satisfy width check so min > max guard is isolated");
      check_raw_rejected(raw_w32, "isolated width-32 min > max", "min > max");
    }
    {
      RawParts raw = snapshot_raw(good);
      raw.n = 1;
      check_raw_rejected(raw, "inconsistent row count", "inconsistent row count");
    }
    {
      RawParts raw_b = snapshot_raw(good); raw_b.bits.pop_back();
      check_raw_rejected(raw_b, "truncated bits metadata", "inconsistent row count");
      RawParts raw_m = snapshot_raw(good); raw_m.maxs.pop_back();
      check_raw_rejected(raw_m, "truncated maxs metadata", "inconsistent row count");
      RawParts raw_o = snapshot_raw(good); raw_o.offset.pop_back();
      check_raw_rejected(raw_o, "truncated offset metadata", "inconsistent row count");
      RawParts raw_wd = snapshot_raw(good);
      REQUIRE(raw_wd.bits[1] > 0u, "NC-01 expected nonzero block-1 width");
      raw_wd.maxs[1] = raw_wd.mins[1];
      check_raw_rejected(raw_wd, "width disagrees with zone map range", "disagrees with zone map range");
    }
    // Overflow-safe public length validation: n = SIZE_MAX (and first non-addressable element count)
    // must throw std::length_error before allocation/access, even on inverted bounds, without
    // mutating caller bitmaps.
    {
      const size_t kHuge = std::numeric_limits<size_t>::max();
      const size_t kOverU32 = kHuge / sizeof(uint32_t) + 1u;
      const size_t kOverF64 = kHuge / sizeof(double) + 1u;
      qc::Bitmap sent(2, 0xA5A5A5A5A5A5A5A5ull);
      const auto sent0 = sent;
      for (size_t bad_n : {kHuge, kOverU32}) {
        CHECK(throws_ex<std::length_error>([&] { (void)qc::PackedColumn::build(nullptr, bad_n); }),
              "NC-01 PackedColumn::build accepted wrapping row count");
        CHECK(throws_ex<std::length_error>([&] {
                (void)qc::PackedColumn::from_raw(bad_n, {}, {}, {}, {}, {});
              }),
              "NC-01 PackedColumn::from_raw accepted wrapping row count");
        CHECK(throws_ex<std::length_error>([&] { qc::filter_u32_scalar(nullptr, bad_n, 2u, 1u, sent); }),
              "NC-01 filter_u32_scalar accepted wrapping row count");
        CHECK(sent == sent0, "NC-01 rejected filter_u32_scalar mutated bitmap");
        CHECK(throws_ex<std::length_error>([&] { qc::filter_u32_simd(nullptr, bad_n, 2u, 1u, sent); }),
              "NC-01 filter_u32_simd accepted wrapping row count");
        CHECK(sent == sent0, "NC-01 rejected filter_u32_simd mutated bitmap");
      }
      for (size_t bad_n : {kHuge, kOverF64}) {
        CHECK(throws_ex<std::length_error>([&] { qc::filter_f64_scalar(nullptr, bad_n, 2.0, 1.0, sent); }),
              "NC-01 filter_f64_scalar accepted wrapping row count");
        CHECK(sent == sent0, "NC-01 rejected filter_f64_scalar mutated bitmap");
        CHECK(throws_ex<std::length_error>([&] { qc::filter_f64_simd(nullptr, bad_n, 2.0, 1.0, sent); }),
              "NC-01 filter_f64_simd accepted wrapping row count");
        CHECK(sent == sent0, "NC-01 rejected filter_f64_simd mutated bitmap");
      }
    }
    // Positive baseline query on the unmutated reference column.
    CHECK(qc::sum_where_range(good, lo, hi).sum == 2015, "NC-01 baseline fused-scan query mismatch");

    // Isolated non-anchored offset layout: prepend 4*w padding words so offsets {4*w, 8*w, 12*w}
    // are strictly contiguous, non-aliasing, and end exactly at words.size() == 16*w, isolating
    // ONLY the `offset[0] != 0` guard at construction in from_raw().
    {
      std::vector<uint32_t> vals3(3 * qc::kBlock);
      for (size_t i = 0; i < vals3.size(); ++i) vals3[i] = static_cast<uint32_t>(100 + (i % qc::kBlock));
      const qc::PackedColumn col3 = qc::PackedColumn::build(vals3.data(), vals3.size());
      REQUIRE(col3.blocks() == 3 && col3.bits()[0] == col3.bits()[1] &&
              col3.bits()[1] == col3.bits()[2] && col3.bits()[0] > 0,
              "NC-01 3-block partial-range fixture setup unexpected");
      const size_t w = col3.bits()[0];
      REQUIRE(col3.words().size() == 12 * w, "NC-01 3-block words size unexpected");
      RawParts raw3 = snapshot_raw(col3);
      raw3.words.insert(raw3.words.begin(), 4 * w, 0u);
      raw3.offset = {4 * w, 8 * w, 12 * w};
      REQUIRE(raw3.words.size() == 16 * w && raw3.offset[2] + 4 * w == raw3.words.size(),
              "NC-01 isolated non-anchored offset layout setup unexpected");
      check_raw_rejected(raw3, "isolated non-anchored offset layout {4w,8w,12w}", "disagrees with contiguous layout");
    }
  }
}

// NC-02: Expected block count and tail boundary derived independently from fixed 128-row spec
// (asserting qc::bp::kBlock == 128 rather than deriving test expectations from qc::bp::kBlock);
// inverted bounds (full block, 3-row partial tail n=131, singleton tail boundary n=513),
// decoded-but-empty gap query [1001, 1004] (ScanStats prove block 0 was decoded, not skipped),
// interior positive hit in block 0, out-of-range queries, positive tail-only hits, and the
// checked uint64_t sum accumulator boundary (no huge allocation).
static void nc02_inverted_and_out_of_range_bounds() {
  static_assert(qc::bp::kBlock == 128, "NC-02 advertised block size must be 128 rows");
  const size_t fixture_ns[] = {131, 513};
  for (const size_t n : fixture_ns) {
    std::vector<uint32_t> vals(n);
    for (size_t i = 0; i < n; ++i) vals[i] = static_cast<uint32_t>(1000 + i * 5);
    auto col = qc::PackedColumn::build(vals.data(), vals.size());
    const size_t exp_blocks = n / 128 + (n % 128 != 0 ? 1 : 0);
    REQUIRE(col.blocks() == exp_blocks, "NC-02 n=%zu expected %zu blocks, got %zu", n, exp_blocks, col.blocks());
    const size_t exp_packed_words = exp_blocks * 2;
    const size_t exp_plain_words = (n + 63) / 64;
    const qc::Bitmap zero_packed(exp_packed_words, 0ull);
    const qc::Bitmap zero_plain(exp_plain_words, 0ull);
    const size_t tail_first = (exp_blocks - 1) * 128;
    const uint32_t tail_start = vals[tail_first];

    const std::pair<uint32_t, uint32_t> empty_queries[] = {
        {1501u, 1500u},                 // inverted inside full block 0 [1000, 1635]
        {tail_start + 1u, tail_start},  // inverted at partial/singleton tail boundary
        {2000u, 1500u},                 // straddling inverted range
        {1001u, 1004u},                 // non-inverted decoded-but-empty gap inside block 0 (cannot be zone-map skipped)
        {100000u, 200000u},             // strictly above max
        {0u, 999u},                     // strictly below min
    };

    for (const auto& eq : empty_queries) {
      const uint32_t lo = eq.first, hi = eq.second;
      auto sc = qc::sum_where_range(col, lo, hi);
      CHECK(sc.count == 0 && sc.sum == 0, "NC-02 n=%zu sum_where [%u,%u] got %llu/%llu",
            n, lo, hi, (unsigned long long)sc.count, (unsigned long long)sc.sum);

      qc::Bitmap bm_packed(exp_packed_words, ~0ull);
      const qc::ScanStats st = qc::filter_range(col, lo, hi, bm_packed);
      CHECK(bm_packed == zero_packed, "NC-02 n=%zu packed bitmap [%u,%u] mismatch (len=%zu)", n, lo, hi, bm_packed.size());
      CHECK(st.skipped + st.full + st.decoded == exp_blocks,
            "NC-02 n=%zu [%u,%u] ScanStats do not cover all blocks (%zu/%zu/%zu)",
            n, lo, hi, st.skipped, st.full, st.decoded);
      if (lo == 1001u && hi == 1004u) {
        // The gap lies inside block 0's zone [1000, 1635]: the block MUST be decoded (a wrongly
        // skipped block would yield the same all-zero bitmap), and every other block skipped.
        CHECK(st.decoded == 1 && st.full == 0 && st.skipped == exp_blocks - 1,
              "NC-02 n=%zu decoded-empty [1001,1004] ScanStats skipped=%zu full=%zu decoded=%zu (want %zu/0/1)",
              n, st.skipped, st.full, st.decoded, exp_blocks - 1);
      } else {
        CHECK(st.decoded == 0 && st.full == 0 && st.skipped == exp_blocks,
              "NC-02 n=%zu [%u,%u] expected every block skipped (skipped=%zu full=%zu decoded=%zu)",
              n, lo, hi, st.skipped, st.full, st.decoded);
      }

      qc::Bitmap bm_scalar(exp_plain_words, ~0ull), bm_simd(exp_plain_words, ~0ull);
      qc::filter_u32_scalar(vals.data(), vals.size(), lo, hi, bm_scalar);
      qc::filter_u32_simd(vals.data(), vals.size(), lo, hi, bm_simd);
      CHECK(bm_scalar == zero_plain, "NC-02 n=%zu scalar bitmap [%u,%u] mismatch (len=%zu)", n, lo, hi, bm_scalar.size());
      CHECK(bm_simd == zero_plain, "NC-02 n=%zu simd bitmap [%u,%u] mismatch (len=%zu)", n, lo, hi, bm_simd.size());
    }

    // Interior positive hit in block 0: [1003, 1012] matches exactly rows 1 and 2 (1005, 1010)
    // through the same decoded (non-skipped, non-whole) path as the decoded-empty query, so a
    // kernel that returned zero for every decoded block-0 query fails here.
    {
      const uint32_t lo = 1003u, hi = 1012u;
      qc::Bitmap want_packed(exp_packed_words, 0ull), want_plain(exp_plain_words, 0ull);
      want_packed[0] = want_plain[0] = (1ull << 1) | (1ull << 2);
      auto sc = qc::sum_where_range(col, lo, hi);
      CHECK(sc.count == 2 && sc.sum == 2015, "NC-02 n=%zu interior hit sum_where got %llu/%llu (want 2/2015)",
            n, (unsigned long long)sc.count, (unsigned long long)sc.sum);
      qc::Bitmap bm_packed(exp_packed_words, ~0ull), bm_scalar(exp_plain_words, ~0ull), bm_simd(exp_plain_words, ~0ull);
      const qc::ScanStats st = qc::filter_range(col, lo, hi, bm_packed);
      qc::filter_u32_scalar(vals.data(), vals.size(), lo, hi, bm_scalar);
      qc::filter_u32_simd(vals.data(), vals.size(), lo, hi, bm_simd);
      CHECK(st.decoded == 1 && st.full == 0 && st.skipped == exp_blocks - 1,
            "NC-02 n=%zu interior hit ScanStats skipped=%zu full=%zu decoded=%zu", n, st.skipped, st.full, st.decoded);
      CHECK(bm_packed == want_packed, "NC-02 n=%zu interior hit packed bitmap mismatch", n);
      CHECK(bm_scalar == want_plain, "NC-02 n=%zu interior hit scalar bitmap mismatch", n);
      CHECK(bm_simd == want_plain, "NC-02 n=%zu interior hit simd bitmap mismatch", n);
    }

    // Positive tail-only hit: match only rows [tail_first .. n-1] in the partial/singleton tail.
    const uint32_t tail_lo = vals[tail_first];
    const uint32_t tail_hi = vals[n - 1];
    uint64_t exp_cnt = 0, exp_sum = 0;
    qc::Bitmap exp_bm_packed(exp_packed_words, 0ull), exp_bm_plain(exp_plain_words, 0ull);
    for (size_t i = tail_first; i < n; ++i) {
      ++exp_cnt;
      exp_sum += vals[i];
      exp_bm_packed[i >> 6] |= (1ull << (i & 63));
      exp_bm_plain[i >> 6] |= (1ull << (i & 63));
    }
    auto sc_tail = qc::sum_where_range(col, tail_lo, tail_hi);
    CHECK(sc_tail.count == exp_cnt && sc_tail.sum == exp_sum,
          "NC-02 n=%zu positive tail sum_where got %llu/%llu expected %llu/%llu",
          n, (unsigned long long)sc_tail.count, (unsigned long long)sc_tail.sum,
          (unsigned long long)exp_cnt, (unsigned long long)exp_sum);

    qc::Bitmap bm_packed(exp_packed_words, ~0ull), bm_scalar(exp_plain_words, ~0ull), bm_simd(exp_plain_words, ~0ull);
    qc::filter_range(col, tail_lo, tail_hi, bm_packed);
    qc::filter_u32_scalar(vals.data(), vals.size(), tail_lo, tail_hi, bm_scalar);
    qc::filter_u32_simd(vals.data(), vals.size(), tail_lo, tail_hi, bm_simd);
    CHECK(bm_packed == exp_bm_packed, "NC-02 n=%zu positive tail packed bitmap mismatch", n);
    CHECK(bm_scalar == exp_bm_plain, "NC-02 n=%zu positive tail scalar bitmap mismatch", n);
    CHECK(bm_simd == exp_bm_plain, "NC-02 n=%zu positive tail simd bitmap mismatch", n);

    // Checked uint64_t sum accumulation at the exact UINT64_MAX boundary, driven through the
    // real scan (fused full-block path and scalar tail path) by seeding the running
    // accumulator instead of allocating a multi-billion-row column.
    {
      constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
      constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();
      uint64_t total = 0, block0 = 0;
      for (size_t i = 0; i < n; ++i) {
        total += vals[i];
        if (i < qc::bp::kBlock) block0 += vals[i];
      }
      const uint64_t tail_total = exp_sum;  // rows [tail_first, n): the partial/singleton tail block
      qc::SumCount seed;
      seed.sum = kU64Max - total;
      const auto at_limit = qc::sum_where_blocks(col, 0u, kU32Max, 0, exp_blocks, seed);
      CHECK(at_limit.sum == kU64Max && at_limit.count == n,
            "NC-02 n=%zu exact-boundary sum got %llu/%llu", n,
            (unsigned long long)at_limit.count, (unsigned long long)at_limit.sum);
      seed.sum = kU64Max - total + 1;
      CHECK(throws_ex<std::overflow_error>([&] { (void)qc::sum_where_blocks(col, 0u, kU32Max, 0, exp_blocks, seed); }),
            "NC-02 n=%zu uint64 sum wrap (whole column) not rejected", n);
      seed.sum = kU64Max - block0 + 1;  // fused full-block path only
      CHECK(throws_ex<std::overflow_error>([&] { (void)qc::sum_where_blocks(col, 0u, kU32Max, 0, 1, seed); }),
            "NC-02 n=%zu uint64 sum wrap (fused full block) not rejected", n);
      seed.sum = kU64Max - block0;
      CHECK(qc::sum_where_blocks(col, 0u, kU32Max, 0, 1, seed).sum == kU64Max,
            "NC-02 n=%zu fused full block exact boundary rejected", n);
      seed.sum = kU64Max - tail_total + 1;  // scalar tail path only
      CHECK(throws_ex<std::overflow_error>([&] {
              (void)qc::sum_where_blocks(col, 0u, kU32Max, exp_blocks - 1, exp_blocks, seed);
            }),
            "NC-02 n=%zu uint64 sum wrap (tail block) not rejected", n);
      seed.sum = kU64Max - tail_total;
      CHECK(qc::sum_where_blocks(col, 0u, kU32Max, exp_blocks - 1, exp_blocks, seed).sum == kU64Max,
            "NC-02 n=%zu tail block exact boundary rejected", n);
      qc::SumCount seed_cnt;
      seed_cnt.count = kU64Max;
      CHECK(throws_ex<std::overflow_error>([&] { (void)qc::sum_where_blocks(col, 0u, kU32Max, 0, 1, seed_cnt); }),
            "NC-02 n=%zu uint64 count wrap not rejected", n);

      // Block-range validation: b0 <= b1 <= blocks() is required by both block-range scans
      // (std::out_of_range, checked before the inverted-bounds early return and before any
      // output word is written).
      {
        const std::pair<size_t, size_t> bad_ranges[] = {
            {0, exp_blocks + 1},                             // one past the end
            {exp_blocks + 1, exp_blocks + 1},                // empty but out of range
            {1, 0},                                          // inverted
            {0, std::numeric_limits<size_t>::max()},         // huge end
            {std::numeric_limits<size_t>::max(), 0},         // huge start
        };
        for (const auto& br : bad_ranges) {
          for (const auto& qr : {std::pair<uint32_t, uint32_t>{0u, kU32Max}, std::pair<uint32_t, uint32_t>{5u, 4u}}) {
            qc::Bitmap sentinel(exp_packed_words, 0xA5A5A5A5A5A5A5A5ull);
            const qc::Bitmap sentinel0 = sentinel;
            CHECK(throws_ex<std::out_of_range>([&] {
                    (void)qc::filter_blocks(col, qr.first, qr.second, sentinel.data(), br.first, br.second);
                  }),
                  "NC-02 n=%zu filter_blocks accepted block range [%zu,%zu)", n, br.first, br.second);
            CHECK(sentinel == sentinel0, "NC-02 n=%zu rejected filter_blocks [%zu,%zu) wrote output", n, br.first, br.second);
            CHECK(throws_ex<std::out_of_range>([&] {
                    (void)qc::sum_where_blocks(col, qr.first, qr.second, br.first, br.second);
                  }),
                  "NC-02 n=%zu sum_where_blocks accepted block range [%zu,%zu)", n, br.first, br.second);
          }
        }
        // Boundary ranges that ARE valid: empty at the end (must leave mixed-bit bitmap and
        // nonzero SumCount seed completely untouched with zero scan statistics), and full column.
        qc::Bitmap ok_bm(exp_packed_words, 0xA5A5A5A5A5A5A5A5ull);
        for (size_t k = 0; k < exp_packed_words; ++k)
          ok_bm[k] ^= uint64_t(k) * 0x0101010101010101ull;
        const qc::Bitmap ok_bm0 = ok_bm;
        const qc::ScanStats st_empty = qc::filter_blocks(col, 0u, kU32Max, ok_bm.data(), exp_blocks, exp_blocks);
        const qc::SumCount sc_seed{17ull, 123456789ull};
        const qc::SumCount sc_empty = qc::sum_where_blocks(col, 0u, kU32Max, exp_blocks, exp_blocks, sc_seed);
        CHECK(st_empty.skipped == 0 && st_empty.full == 0 && st_empty.decoded == 0 &&
              ok_bm == ok_bm0 &&
              sc_empty.count == sc_seed.count && sc_empty.sum == sc_seed.sum &&
              qc::sum_where_blocks(col, 0u, kU32Max, 0, exp_blocks).count == n,
              "NC-02 n=%zu valid boundary block ranges rejected, mutated output, or wrong", n);
      }

      uint64_t acc = kU64Max - 5;
      qc::checked_add_u64(acc, 5);
      CHECK(acc == kU64Max, "NC-02 checked_add_u64 exact boundary failed");
      CHECK(throws_ex<std::overflow_error>([&] { qc::checked_add_u64(acc, 1); }) && acc == kU64Max,
            "NC-02 checked_add_u64 wrap not rejected or accumulator modified");
    }
  }
}

// NC-03: AAD foreign-tape partial-write rollback (x*y and y*x), stale handle rejection before/after
// slot reuse on rewind()/clear() (exact std::logic_error, never the std::out_of_range bounds
// check), destroyed-tape address-reuse rejection with full tape-state snapshots and an empty
// mark isolating the tape-uid guard, opaque Mark validation, capacity limits enforced by
// Tape::new_input() and the AD::assign / naive::Var recorder preflight, naive::Var pre-validation
// & staleness, large-rate deterministic & overflowing MC checks across double/AD/naive::Var,
// per-worker minima, and exact UINT64_MAX path_partition.
static void nc03_part1_tape_and_basic_mc() {
  // Control: TapeSnap distinguishes absent zero adjoints from materialized zero adjoints
  // (`ensure_adj()`) even when backing capacity (`allocated_bytes()`) does not change.
  {
    qc::aad::Tape ts;
    qc::aad::UseTape uts(ts);
    qc::aad::AD a = 1.0;
    a.make_input();
    const auto m1 = ts.mark();
    qc::aad::AD b = 2.0;
    b.make_input();
    ts.ensure_adj();   // reserves adj_ capacity >= 2
    ts.rewind(m1);     // adj_.size() drops to 1 while adj_.capacity() >= 2 is retained
    qc::aad::AD c = 3.0;
    c.make_input();    // nodes()==2, adj_.size()==1, adj_.capacity()>=2
    const TapeSnap before_mat = snap(ts);
    ts.ensure_adj();   // materializes zero adjoint at slot 1 without growing capacity
    const TapeSnap after_mat = snap(ts);
    CHECK(before_mat.alloc_bytes == after_mat.alloc_bytes &&
          before_mat.nodes == after_mat.nodes &&
          before_mat.entries == after_mat.entries &&
          before_mat.ids == after_mat.ids &&
          before_mat.adj == after_mat.adj &&
          after_mat.bytes == before_mat.bytes + sizeof(double) &&
          !(before_mat == after_mat),
          "NC-03 TapeSnap failed to distinguish absent vs materialized zero adjoint at unchanged capacity");
  }

  qc::aad::Tape outer_tape;
  qc::aad::UseTape use_outer(outer_tape);
  qc::aad::AD x = 1.7;
  x.make_input();
  qc::aad::AD passive = qc::aad::AD(4.0) * 3.5 + 1.0;
  CHECK(!passive.active() && outer_tape.nodes() == 1, "NC-03 passive expression leaked onto tape");

  // Foreign-tape isolation + partial-write rollback (`x * y` AND `y * x`) + valid inner diff.
  {
    qc::aad::Tape inner_tape;
    qc::aad::UseTape use_inner(inner_tape);
    qc::aad::AD y = 2.0;
    y.make_input();  // node 0 on inner_tape (same index as x on outer_tape)
    const TapeSnap outer_before = snap(outer_tape);
    const TapeSnap inner_before = snap(inner_tape);
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD bad = x * y; (void)bad; }),
          "NC-03 foreign outer AD leaf first (x * y) accepted on inner tape");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD bad = y * x; (void)bad; }),
          "NC-03 foreign outer AD leaf second (y * x, partial write) accepted on inner tape");
    CHECK(throws_ex<std::logic_error>([&] { (void)x.adjoint(); }),
          "NC-03 adjoint() accepted for foreign-tape AD handle");
    CHECK(snap(outer_tape) == outer_before,
          "NC-03 outer tape (logical state or allocated_bytes) modified during inner rejection");
    CHECK(snap(inner_tape) == inner_before,
          "NC-03 failed partial-write push mutated inner tape state or backing capacity (nodes=%zu entries=%zu alloc=%zu vs %zu)",
          inner_tape.nodes(), inner_tape.entries(), inner_tape.allocated_bytes(), inner_before.alloc_bytes);

    qc::aad::AD g_in = exp(y) * y;
    inner_tape.adjoint(g_in.node()) = 1.0;
    inner_tape.propagate_all();
    const double want_dy = std::exp(2.0) * 3.0;
    CHECK(std::fabs(y.adjoint() - want_dy) < 1e-12, "NC-03 post-rollback inner diff %g vs %g", y.adjoint(), want_dy);
  }

  // Stale AD handles before AND after slot reuse on rewind() and clear(), plus opaque Mark checks.
  {
    qc::aad::Tape t1, t2;
    qc::aad::UseTape u1(t1);
    const auto m_empty = t1.mark();
    qc::aad::AD a = 3.0;
    a.make_input();  // slot 0
    const auto m_after_a = t1.mark();
    qc::aad::AD b = 4.0;
    b.make_input();  // slot 1
    const auto m_after_b = t1.mark();

    t1.rewind(m_after_a);
    CHECK(throws_ex<std::logic_error>([&] { (void)b.adjoint(); }), "NC-03 rewound stale b.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD c = a * b; (void)c; }), "NC-03 rewound stale a*b accepted");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD c = b * a; (void)c; }), "NC-03 rewound stale b*a accepted");
    CHECK(t1.nodes() == 1 && t1.entries() == 0, "NC-03 stale handle push mutated tape");
    CHECK(throws_ex<std::logic_error>([&] { t1.rewind(m_after_b); }), "NC-03 discarded mark accepted by rewind()");
    CHECK(throws_ex<std::logic_error>([&] { t1.propagate_to(m_after_b); }), "NC-03 discarded mark accepted by propagate_to()");

    qc::aad::AD d = 5.0;
    d.make_input();  // reuses node index 1 with a new process-wide id
    CHECK(d.node() == b.node() && d.id() != b.id(), "NC-03 expected reused node index with distinct id");
    CHECK(throws_ex<std::logic_error>([&] { (void)b.adjoint(); }), "NC-03 reused-slot stale b.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD c = d * b; (void)c; }), "NC-03 reused-slot stale d*b accepted");
    CHECK(throws_ex<std::logic_error>([&] { t1.rewind(m_after_b); }), "NC-03 overwritten-history mark accepted by rewind()");
    CHECK(throws_ex<std::logic_error>([&] { t1.propagate_to(m_after_b); }), "NC-03 overwritten-history mark accepted by propagate_to()");

    qc::aad::AD prod = a * d;
    t1.adjoint(prod.node()) = 1.0;
    t1.propagate_to(m_after_a);
    CHECK(std::fabs(a.adjoint() - 5.0) < 1e-12, "NC-03 surviving prefix a.adjoint() mismatch %g", a.adjoint());
    t1.rewind(m_after_a);
    t1.rewind(m_after_a);  // idempotent repeated rewind to same valid prefix
    CHECK(t1.nodes() == 1 && t1.entries() == 0, "NC-03 repeated valid rewind failed");

    qc::aad::Tape::Mark default_mark;
    auto foreign_mark = t2.mark();
    CHECK(throws_ex<std::logic_error>([&] { t1.rewind(default_mark); }), "NC-03 default mark accepted");
    CHECK(throws_ex<std::logic_error>([&] { t1.rewind(foreign_mark); }), "NC-03 foreign mark accepted by rewind()");
    CHECK(throws_ex<std::logic_error>([&] { t1.propagate_to(foreign_mark); }), "NC-03 foreign mark accepted by propagate_to()");
    CHECK(t1.nodes() == 1, "NC-03 invalid mark mutated tape");

    t1.clear();
    CHECK(throws_ex<std::logic_error>([&] { (void)a.adjoint(); }), "NC-03 cleared stale a.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD c = a * 2.0; (void)c; }), "NC-03 cleared stale a*2 accepted");
    CHECK(throws_ex<std::logic_error>([&] { t1.rewind(m_empty); }), "NC-03 pre-clear empty mark accepted after clear()");
    qc::aad::AD e = 7.0;
    e.make_input();  // reuses slot 0 after clear()
    CHECK(e.node() == a.node() && e.id() != a.id(), "NC-03 expected reused slot 0 after clear()");
    CHECK(throws_ex<std::logic_error>([&] { (void)a.adjoint(); }), "NC-03 post-clear reused slot a.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD c = e * a; (void)c; }), "NC-03 post-clear reused slot e*a accepted");
  }

  // Deterministic destroyed-tape address-reuse check: a new Tape at the exact same address must
  // reject handles and marks created on the destroyed Tape WITHOUT mutating any tape state.
  // `old_empty` (same owner address, epoch 0, zero nodes/entries, tip id 0) differs from a
  // fresh tape's own empty mark ONLY in the process-wide tape uid, so its rejection isolates
  // the uid guard (node ids and tip ids cannot account for it).
  {
    alignas(qc::aad::Tape) unsigned char raw_buf[sizeof(qc::aad::Tape)];
    qc::aad::AD old_ad;
    qc::aad::naive::Var old_nv;
    qc::aad::Tape::Mark old_mark, old_empty;
    {
      auto* t_old = new (raw_buf) qc::aad::Tape();
      {
        qc::aad::UseTape u(*t_old);
        old_empty = t_old->mark();
        old_ad = 3.0; old_ad.make_input();
        old_nv = 4.0; old_nv.make_input();
        old_mark = t_old->mark();
      }
      t_old->~Tape();
    }
    auto* t_new = new (raw_buf) qc::aad::Tape();
    struct PlacementDtor { qc::aad::Tape* p; ~PlacementDtor() { p->~Tape(); } } guard{t_new};
    qc::aad::UseTape u(*t_new);
    REQUIRE(old_ad.owner_addr() == reinterpret_cast<std::uintptr_t>(t_new) &&
            old_nv.owner_addr == reinterpret_cast<std::uintptr_t>(t_new),
            "NC-03 expected exact address reuse");

    // (1) Empty replacement tape vs the destroyed tape's empty mark: only the uid differs.
    REQUIRE(t_new->nodes() == 0 && t_new->entries() == 0 && old_empty.nodes() == 0 && old_empty.entries() == 0,
            "NC-03 expected empty replacement tape and empty old mark");
    CHECK(throws_ex<std::logic_error>([&] { t_new->rewind(old_empty); }),
          "NC-03 address-reused EMPTY old mark accepted by rewind() on fresh tape (uid guard)");
    CHECK(throws_ex<std::logic_error>([&] { t_new->propagate_to(old_empty); }),
          "NC-03 address-reused EMPTY old mark accepted by propagate_to() on fresh tape (uid guard)");
    const auto own_empty = t_new->mark();
    t_new->rewind(own_empty);       // the tape's own empty mark stays valid (no blanket rejection)
    t_new->propagate_to(own_empty);
    CHECK(t_new->nodes() == 0 && t_new->entries() == 0, "NC-03 empty-mark checks mutated fresh tape");

    // (2) Populated replacement tape with seeded (unpropagated) adjoints on every node.
    qc::aad::AD fresh_ad = 5.0; fresh_ad.make_input();
    qc::aad::naive::Var fresh_nv = 6.0; fresh_nv.make_input();
    qc::aad::AD fresh_prod = fresh_ad * fresh_ad;
    t_new->adjoint(fresh_ad.node()) = 0.25;
    t_new->adjoint(fresh_nv.n) = 0.5;
    t_new->adjoint(fresh_prod.node()) = 0.75;
    const TapeSnap before = snap(*t_new);
    REQUIRE(before.nodes == 3 && before.entries == 2 && before.adj[0] == 0.25 && before.adj[1] == 0.5 &&
            before.adj[2] == 0.75 && before.ids[0] != 0 && before.ids[1] != 0 && before.ids[2] != 0,
            "NC-03 address-reuse baseline snapshot unexpected");
    auto unchanged = [&](const char* what) {
      const TapeSnap now = snap(*t_new);
      CHECK(now == before, "NC-03 tape state changed after rejected %s (nodes %zu->%zu entries %zu->%zu)",
            what, before.nodes, now.nodes, before.entries, now.entries);
    };
    CHECK(throws_ex<std::logic_error>([&] { (void)old_ad.adjoint(); }), "NC-03 address-reused old_ad.adjoint() accepted");
    unchanged("old_ad.adjoint()");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD bad = fresh_ad * old_ad; (void)bad; }),
          "NC-03 address-reused fresh_ad * old_ad (valid leaf pushed first) accepted");
    unchanged("fresh_ad * old_ad");
    CHECK(throws_ex<std::logic_error>([&] { qc::aad::AD bad = old_ad * fresh_ad; (void)bad; }),
          "NC-03 address-reused old_ad * fresh_ad accepted");
    unchanged("old_ad * fresh_ad");
    CHECK(throws_ex<std::logic_error>([&] { auto bad = fresh_nv * old_nv; (void)bad; }),
          "NC-03 address-reused fresh_nv * old_nv accepted");
    unchanged("fresh_nv * old_nv");
    CHECK(throws_ex<std::logic_error>([&] { auto bad = old_nv * fresh_nv; (void)bad; }),
          "NC-03 address-reused old_nv * fresh_nv accepted");
    unchanged("old_nv * fresh_nv");
    CHECK(throws_ex<std::logic_error>([&] { auto bad = qc::aad::naive::max(old_nv, 100.0); (void)bad; }),
          "NC-03 address-reused naive::max(old_nv, 100) accepted on inactive branch");
    unchanged("naive::max(old_nv, 100)");
    CHECK(throws_ex<std::logic_error>([&] { t_new->rewind(old_mark); }), "NC-03 address-reused old_mark rewind accepted");
    unchanged("rewind(old_mark)");
    CHECK(throws_ex<std::logic_error>([&] { t_new->propagate_to(old_mark); }),
          "NC-03 address-reused old_mark propagate_to accepted");
    unchanged("propagate_to(old_mark)");
    CHECK(throws_ex<std::logic_error>([&] { t_new->rewind(old_empty); }), "NC-03 address-reused old_empty rewind accepted");
    unchanged("rewind(old_empty)");
    CHECK(throws_ex<std::logic_error>([&] { t_new->propagate_to(old_empty); }),
          "NC-03 address-reused old_empty propagate_to accepted");
    unchanged("propagate_to(old_empty)");

    // (3) The replacement tape still differentiates a fresh expression correctly afterward.
    t_new->zero_adjoints();
    qc::aad::AD fresh_g = exp(fresh_ad) * fresh_ad;
    t_new->adjoint(fresh_g.node()) = 1.0;
    t_new->propagate_all();
    const double want_fresh = std::exp(5.0) * 6.0;
    CHECK(std::fabs(fresh_ad.adjoint() - want_fresh) < 1e-10 && t_new->adjoint_or_zero(fresh_nv.n) == 0.0,
          "NC-03 post-rejection fresh derivative %.17g vs %.17g", fresh_ad.adjoint(), want_fresh);
  }

  // Capacity guard: the pure predicate at the real representable limits (no huge allocation)...
  qc::aad::Tape::check_representable_append(qc::aad::Tape::kMaxNodes - 1, 1, qc::aad::Tape::kMaxEntries - 2, 2);
  CHECK(throws_ex<std::overflow_error>([] {
          qc::aad::Tape::check_representable_append(qc::aad::Tape::kMaxNodes, 1, 0, 0);
        }),
        "NC-03 node capacity overflow not rejected");
  CHECK(throws_ex<std::overflow_error>([] {
          qc::aad::Tape::check_representable_append(0, 0, qc::aad::Tape::kMaxEntries, 1);
        }),
        "NC-03 entry capacity overflow not rejected");
  // ...and its WIRING into Tape::new_input() and the public AD::assign / naive::Var recorder
  // preflight checks (which throw before pushing any dependency, preserving backing capacity),
  // proven through per-instance limits (defaulting to, and clamped at, the real limits).
  {
    qc::aad::Tape dflt, huge(std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max());
    CHECK(dflt.max_nodes() == qc::aad::Tape::kMaxNodes && dflt.max_entries() == qc::aad::Tape::kMaxEntries &&
          huge.max_nodes() == qc::aad::Tape::kMaxNodes && huge.max_entries() == qc::aad::Tape::kMaxEntries,
          "NC-03 Tape limits must default to and be clamped at the representable limits");
  }
  {
    // Node limit 2: new_input() (make_input) and AD::assign preflight must throw before mutating.
    qc::aad::Tape cap(2, 100);
    qc::aad::UseTape ucap(cap);
    qc::aad::AD a = 1.5, b = 2.5, c = 3.5;
    a.make_input();
    b.make_input();
    const TapeSnap full = snap(cap);
    CHECK(throws_ex<std::overflow_error>([&] { c.make_input(); }) && !c.active(),
          "NC-03 AD make_input() beyond node limit not rejected by Tape::new_input()");
    CHECK(snap(cap) == full, "NC-03 rejected AD make_input() mutated tape");
    CHECK(throws_ex<std::overflow_error>([&] { qc::aad::AD bad = a * b; (void)bad; }),
          "NC-03 AD expression beyond node limit not rejected by AD::assign capacity preflight");
    CHECK(snap(cap) == full, "NC-03 rejected AD expression leaked entries or capacity (entries=%zu)", cap.entries());
    qc::aad::naive::Var nc = 4.5;
    CHECK(throws_ex<std::overflow_error>([&] { nc.make_input(); }) && !nc.active(),
          "NC-03 naive make_input() beyond node limit not rejected by Tape::new_input()");
    CHECK(snap(cap) == full, "NC-03 rejected naive make_input() mutated tape");
  }
  {
    qc::aad::Tape capn(2, 100);
    qc::aad::UseTape ucapn(capn);
    qc::aad::naive::Var na = 1.5, nb = 2.5;
    na.make_input();
    nb.make_input();
    const TapeSnap full = snap(capn);
    CHECK(throws_ex<std::overflow_error>([&] { auto bad = na * nb; (void)bad; }),
          "NC-03 naive operation beyond node limit not rejected by naive::Var capacity preflight");
    CHECK(snap(capn) == full, "NC-03 rejected naive operation leaked entries or capacity (entries=%zu)", capn.entries());
  }
  {
    // Entry limit 3: recorder preflight must throw when an expression would exceed it; exactly 3 fit.
    qc::aad::Tape cap(100, 3);
    qc::aad::UseTape ucap(cap);
    qc::aad::AD a = 1.5, b = 2.5;
    a.make_input();
    b.make_input();
    qc::aad::AD ab = a * b;  // entries 0 -> 2
    const TapeSnap two = snap(cap);
    REQUIRE(two.nodes == 3 && two.entries == 2, "NC-03 entry-limit fixture unexpected");
    CHECK(throws_ex<std::overflow_error>([&] { qc::aad::AD bad = a * b; (void)bad; }),
          "NC-03 AD expression beyond entry limit not rejected by AD::assign capacity preflight");
    CHECK(snap(cap) == two, "NC-03 rejected AD expression leaked entries or capacity (entries=%zu)", cap.entries());
    qc::aad::AD one_more = a * 2.0;  // entries 2 -> 3: exactly at the limit is accepted
    CHECK(one_more.active() && cap.entries() == 3 && cap.nodes() == 4, "NC-03 entry exactly at limit rejected");
    const TapeSnap three = snap(cap);
    CHECK(throws_ex<std::overflow_error>([&] { qc::aad::AD bad = b * 2.0; (void)bad; }),
          "NC-03 AD single entry beyond entry limit not rejected by AD::assign capacity preflight");
    CHECK(snap(cap) == three, "NC-03 rejected AD expression at limit mutated tape");
    (void)ab;
  }
  {
    qc::aad::Tape capn(100, 3);
    qc::aad::UseTape ucapn(capn);
    qc::aad::naive::Var na = 1.5, nb = 2.5;
    na.make_input();
    nb.make_input();
    auto nab = na * nb;  // entries 0 -> 2
    const TapeSnap two = snap(capn);
    CHECK(throws_ex<std::overflow_error>([&] { auto bad = na * nb; (void)bad; }),
          "NC-03 naive operation beyond entry limit not rejected by naive::Var capacity preflight");
    CHECK(snap(capn) == two, "NC-03 rejected naive operation leaked entries or capacity (entries=%zu)", capn.entries());
    (void)nab;
  }

  // Operation-level reference type naive::Var: foreign-tape pre-validation rejection,
  // inactive max branch check, and stale handle rejection before & after slot reuse.
  {
    qc::aad::Tape nt1;
    qc::aad::UseTape un1(nt1);
    qc::aad::naive::Var nx = 2.5;
    nx.make_input();
    {
      qc::aad::Tape nt2;
      qc::aad::UseTape un2(nt2);
      qc::aad::naive::Var ny = 3.0;
      ny.make_input();
      CHECK(throws_ex<std::logic_error>([&] { auto bad = nx * ny; (void)bad; }), "NC-03 naive foreign nx*ny accepted");
      CHECK(throws_ex<std::logic_error>([&] { auto bad = ny * nx; (void)bad; }), "NC-03 naive foreign ny*nx accepted");
      CHECK(throws_ex<std::logic_error>([&] { auto bad = qc::aad::naive::max(nx, 10.0); (void)bad; }),
            "NC-03 naive foreign max(nx, 10) accepted on inactive branch");
      CHECK(nt2.nodes() == 1 && nt2.entries() == 0, "NC-03 naive foreign rejection mutated inner tape");
    }
    const auto nm = nt1.mark();
    qc::aad::naive::Var nz = 4.0;
    nz.make_input();
    nt1.rewind(nm);
    CHECK(throws_ex<std::logic_error>([&] { auto bad = nx * nz; (void)bad; }), "NC-03 naive rewound nz accepted");
    qc::aad::naive::Var nw = 6.0;
    nw.make_input();
    CHECK(throws_ex<std::logic_error>([&] { auto bad = nw * nz; (void)bad; }), "NC-03 naive reused-slot nz accepted");
    nt1.clear();
    qc::aad::naive::Var nr = 8.0;
    nr.make_input();
    CHECK(throws_ex<std::logic_error>([&] { auto bad = nr + nx; (void)bad; }), "NC-03 naive cleared reused-slot nx accepted");
  }

  qc::aad::AD f = exp(x) * x;
  outer_tape.adjoint(f.node()) = 1.0;
  outer_tape.propagate_all();
  const double exact_dx = std::exp(1.7) * (1.7 + 1.0);
  CHECK(std::fabs(x.adjoint() - exact_dx) < 1e-12, "NC-03 exact derivative mismatch");

  // Seeding a newly created independent input must never affect an earlier input's adjoint.
  {
    qc::aad::Tape tind;
    qc::aad::UseTape uind(tind);
    qc::aad::AD in1 = 2.0, in2 = 3.0;
    in1.make_input();
    qc::aad::AD tmp = in1 * in1;
    (void)tmp;
    in2.make_input();
    in2.adjoint() = 1.0;
    tind.propagate_all();
    CHECK(in1.adjoint() == 0.0 && in2.adjoint() == 1.0,
          "NC-03 independent input propagation leaked onto earlier input (in1=%g in2=%g)",
          in1.adjoint(), in2.adjoint());
    tind.zero_adjoints();
    qc::aad::AD prod = in1 * in2;
    prod.adjoint() = 1.0;
    tind.propagate_all();
    CHECK(std::fabs(in1.adjoint() - 3.0) < 1e-15 && std::fabs(in2.adjoint() - 2.0) < 1e-15,
          "NC-03 dependent expression propagation mismatch (%g/%g)", in1.adjoint(), in2.adjoint());
  }

  // Full gradient parity (price, spot, every vol, every rate) across 1 vs 4 threads + per-worker minima.
  qc::mc::AsianMarket mk;
  mk.vol = {0.18, 0.20, 0.22, 0.24};
  mk.rate = {0.03, 0.03, 0.035, 0.035};
  qc::mc::TapeStats st1, st4;
  auto g1 = qc::mc::price_and_greeks<qc::aad::AD>(mk, 4096, 1, &st1);
  auto g4 = qc::mc::price_and_greeks<qc::aad::AD>(mk, 4096, 4, &st4);
  REQUIRE(g1.dvol.size() == mk.vol.size() && g4.dvol.size() == mk.vol.size(), "NC-03 dvol length mismatch");
  REQUIRE(g1.drate.size() == mk.rate.size() && g4.drate.size() == mk.rate.size(), "NC-03 drate length mismatch");
  CHECK(std::fabs(g1.price - g4.price) < 1e-12, "NC-03 MC price varied across thread counts");
  CHECK(std::fabs(g1.dspot - g4.dspot) < 1e-12, "NC-03 MC delta varied across thread counts");
  for (size_t i = 0; i < mk.vol.size(); ++i) {
    CHECK(std::fabs(g1.dvol[i] - g4.dvol[i]) < 1e-12, "NC-03 MC vega[%zu] varied across threads", i);
    CHECK(std::fabs(g1.drate[i] - g4.drate[i]) < 1e-12, "NC-03 MC rho[%zu] varied across threads", i);
  }
  CHECK(st1.active_workers == 1, "NC-03 expected 1 active worker, got %u", st1.active_workers);
  CHECK(st1.min_nodes_per_path > 0 && st1.min_entries_per_path > 0 && st1.min_peak_bytes > 0,
        "NC-03 zero 1-worker minima (%zu/%zu/%zu)",
        st1.min_nodes_per_path, st1.min_entries_per_path, st1.min_peak_bytes);
  CHECK(st4.active_workers == 4, "NC-03 expected 4 active workers, got %u", st4.active_workers);
  CHECK(st4.min_nodes_per_path > 0 && st4.min_entries_per_path > 0 && st4.min_peak_bytes > 0 &&
        st4.nodes_per_path >= st4.min_nodes_per_path &&
        st4.entries_per_path >= st4.min_entries_per_path &&
        st4.peak_bytes >= st4.min_peak_bytes,
        "NC-03 invalid 4-worker minima (%zu/%zu/%zu)",
        st4.min_nodes_per_path, st4.min_entries_per_path, st4.min_peak_bytes);
  CHECK(st4.peak_allocated_bytes >= st4.peak_bytes &&
        st4.total_allocated_bytes >= 4 * st4.min_peak_bytes &&
        st4.total_allocated_bytes >= st1.peak_allocated_bytes,
        "NC-03 tape aggregate capacity inconsistent (peak=%zu alloc=%zu total=%zu)",
        st4.peak_bytes, st4.peak_allocated_bytes, st4.total_allocated_bytes);

  // All three numeric types agree on an ordinary finite positive-strike market.
  {
    const double p_plain = qc::mc::price(mk, 4096, 1);
    auto g_naive = qc::mc::price_and_greeks<qc::aad::naive::Var>(mk, 4096, 1);
    CHECK(std::fabs(g1.price - p_plain) < 1e-12 && std::fabs(g_naive.price - p_plain) < 1e-12 &&
          std::fabs(g_naive.dspot - g1.dspot) < 1e-12,
          "NC-03 finite market disagreement plain=%.17g AD=%.17g naive=%.17g", p_plain, g1.price, g_naive.price);
  }

  // Deterministic large-rate zero-strike MC edge cases (never inf*0 / inf-inf), and genuinely
  // overflowing markets (must throw std::overflow_error rather than return inf/NaN or a
  // floored zero), each across double, statement-tape AD and operation-tape naive::Var.
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    qc::mc::AsianMarket mk_big;
    mk_big.spot = 100.0; mk_big.strike = 0.0; mk_big.maturity = 1.0;
    mk_big.vol = {0.0}; mk_big.rate = {1000.0};
    const double p_big = qc::mc::price(mk_big, 8, 1);
    auto g_big = qc::mc::price_and_greeks<AD>(mk_big, 8, 1);
    auto n_big = qc::mc::price_and_greeks<NV>(mk_big, 8, 1);
    CHECK(std::isfinite(p_big) && std::fabs(p_big - 100.0) < 1e-12, "NC-03 large-rate price %g", p_big);
    CHECK(std::isfinite(g_big.price) && std::fabs(g_big.price - 100.0) < 1e-12 &&
          std::fabs(g_big.dspot - 1.0) < 1e-12 && std::fabs(g_big.drate[0]) < 1e-12,
          "NC-03 large-rate AAD mismatch (%g/%g/%g)", g_big.price, g_big.dspot, g_big.drate[0]);
    CHECK(std::isfinite(n_big.price) && std::fabs(n_big.price - 100.0) < 1e-12 &&
          std::fabs(n_big.dspot - 1.0) < 1e-12 && std::fabs(n_big.drate[0]) < 1e-12,
          "NC-03 large-rate naive mismatch (%g/%g/%g)", n_big.price, n_big.dspot, n_big.drate[0]);

    // Two DBL_MAX rates, T=1 (dt=0.5): each per-step integrated rate DBL_MAX/2 is finite while
    // the unscaled rate sum overflows. Observation 0 discounts to exactly 0, the terminal
    // observation (empty remaining-rate suffix) to exactly spot: price = 100/2 = 50, delta = 0.5.
    qc::mc::AsianMarket mk_max;
    mk_max.spot = 100.0; mk_max.strike = 0.0; mk_max.maturity = 1.0;
    mk_max.vol = {0.0, 0.0};
    mk_max.rate = {std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
    const double p_max = qc::mc::price(mk_max, 8, 1);
    auto g_max = qc::mc::price_and_greeks<AD>(mk_max, 8, 1);
    auto n_max = qc::mc::price_and_greeks<NV>(mk_max, 8, 1);
    CHECK(p_max == 50.0, "NC-03 DBL_MAX-rate plain price %.17g (want exactly 50)", p_max);
    CHECK(g_max.price == 50.0 && g_max.dspot == 0.5, "NC-03 DBL_MAX-rate AD price=%.17g delta=%.17g (want 50 / 0.5)",
          g_max.price, g_max.dspot);
    CHECK(n_max.price == 50.0 && n_max.dspot == 0.5, "NC-03 DBL_MAX-rate naive price=%.17g delta=%.17g (want 50 / 0.5)",
          n_max.price, n_max.dspot);
    REQUIRE(g_max.drate.size() == 2 && n_max.drate.size() == 2 && g_max.dvol.size() == 2 && n_max.dvol.size() == 2,
            "NC-03 DBL_MAX-rate gradient shape mismatch");
    double ref_v_max[2] = {0.0, 0.0};
    for (uint64_t p = 0; p < 8; ++p) {
      double zp[2] = {0.0, 0.0};
      qc::mc::normals(p, 2, zp);
      ref_v_max[0] += zp[0];
      ref_v_max[1] += zp[1];
    }
    const double vscale_max = 50.0 * std::sqrt(0.5) / 8.0;
    ref_v_max[0] *= vscale_max;
    ref_v_max[1] *= vscale_max;
    for (size_t i = 0; i < 2; ++i) {
      REQUIRE(std::isfinite(ref_v_max[i]) && std::fabs(ref_v_max[i]) > 1e-6,
              "NC-03 DBL_MAX-rate analytic vega ref[%zu]=%.17g unexpectedly tiny", i, ref_v_max[i]);
      CHECK(g_max.drate[i] == 0.0 && n_max.drate[i] == 0.0 && std::isfinite(g_max.dvol[i]) &&
            std::isfinite(n_max.dvol[i]) &&
            std::fabs(g_max.dvol[i] - ref_v_max[i]) <= 1e-12 * std::fabs(ref_v_max[i]) &&
            std::fabs(n_max.dvol[i] - ref_v_max[i]) <= 1e-12 * std::fabs(ref_v_max[i]),
            "NC-03 DBL_MAX-rate sensitivities[%zu] rho=%g/%g vega=%.17g/%.17g ref=%.17g", i,
            g_max.drate[i], n_max.drate[i], g_max.dvol[i], n_max.dvol[i], ref_v_max[i]);
    }

    auto all_overflow = [&](const qc::mc::AsianMarket& m, const char* want_sub, const char* label) {
      auto check_ovf_msg = [&](auto fn, const char* api) {
        std::string msg;
        bool exact = false;
        try {
          fn();
        } catch (const std::overflow_error& e) {
          exact = (typeid(e) == typeid(std::overflow_error));
          msg = e.what();
        } catch (...) {
          exact = false;
        }
        CHECK(exact && msg.find(want_sub) != std::string::npos,
              "NC-03 %s: %s did not throw std::overflow_error containing '%s' (got '%s')",
              label, api, want_sub, msg.c_str());
      };
      check_ovf_msg([&] { (void)qc::mc::price(m, 4, 1); }, "plain price");
      check_ovf_msg([&] { (void)qc::mc::price_and_greeks<AD>(m, 4, 1); }, "AD price_and_greeks");
      check_ovf_msg([&] { (void)qc::mc::price_and_greeks<NV>(m, 4, 1); }, "naive price_and_greeks");
    };
    qc::mc::AsianMarket mk_ovf;
    mk_ovf.spot = 100.0; mk_ovf.strike = 0.0; mk_ovf.maturity = 1.0;
    mk_ovf.vol = {0.0, 0.0}; mk_ovf.rate = {-2000.0, -2000.0};
    all_overflow(mk_ovf, "non-finite discounted average", "zero-strike rate={-2000,-2000} (+inf average)");
    // Positive strike, two steps: first growth factor is +inf and the Welford mean update yields
    // a non-finite discounted average, which must be rejected BEFORE max(., 0) can floor it.
    mk_ovf.strike = 100.0;
    all_overflow(mk_ovf, "non-finite discounted average", "positive-strike rate={-2000,-2000} (non-finite average)");
    // Positive strike, single step: the average is finite (exactly spot) but the discounted
    // strike is +inf, so average - strike = -inf would floor to a silent zero.
    // Pair with the exact same market at zero strike to prove the average itself is finite (spot=100).
    qc::mc::AsianMarket mk_k;
    mk_k.spot = 100.0; mk_k.strike = 0.0; mk_k.maturity = 1.0;
    mk_k.vol = {0.0}; mk_k.rate = {-2000.0};
    CHECK(qc::mc::price(mk_k, 4, 1) == 100.0 &&
          qc::mc::price_and_greeks<AD>(mk_k, 4, 1).price == 100.0 &&
          qc::mc::price_and_greeks<NV>(mk_k, 4, 1).price == 100.0,
          "NC-03 single-step rate={-2000} zero-strike finite spot baseline failed");
    mk_k.strike = 100.0;
    all_overflow(mk_k, "non-finite discounted strike", "positive-strike rate={-2000} (finite average, +inf discounted strike)");

    // Large-cancellation finite rate curve: maturity=3, rates={-2^60, 2^60, 1}, vol=0, spot=100,
    // strike=1 (each dt=1). Uncompensated suffix 2^60 + 1 rounds to 2^60 and cancels to total_rate=0
    // instead of 1; compensated exact expansion must match 100*(1 + exp(-1))/3 - exp(-1) across
    // double, AD, and naive::Var, with exact delta and sensitivities.
    {
      qc::mc::AsianMarket mk_can;
      mk_can.spot = 100.0; mk_can.strike = 1.0; mk_can.maturity = 3.0;
      mk_can.vol = {0.0, 0.0, 0.0};
      const double big = std::ldexp(1.0, 60);
      mk_can.rate = {-big, big, 1.0};
      const double e1 = std::exp(-1.0);
      const double want_p = 100.0 * (1.0 + e1) / 3.0 - e1;
      const double want_d = (1.0 + e1) / 3.0;
      const double p_c = qc::mc::price(mk_can, 4, 1);
      const auto g_c = qc::mc::price_and_greeks<AD>(mk_can, 4, 1);
      const auto n_c = qc::mc::price_and_greeks<NV>(mk_can, 4, 1);
      CHECK(std::fabs(p_c - want_p) <= 1e-12 * want_p,
            "NC-03 rate-cancellation plain price=%.17g want=%.17g", p_c, want_p);
      CHECK(std::fabs(g_c.price - want_p) <= 1e-12 * want_p && std::fabs(g_c.dspot - want_d) <= 1e-12,
            "NC-03 rate-cancellation AD price=%.17g delta=%.17g (want %.17g / %.17g)", g_c.price, g_c.dspot, want_p, want_d);
      CHECK(std::fabs(n_c.price - want_p) <= 1e-12 * want_p && std::fabs(n_c.dspot - want_d) <= 1e-12,
            "NC-03 rate-cancellation naive price=%.17g delta=%.17g (want %.17g / %.17g)", n_c.price, n_c.dspot, want_p, want_d);
      // drate[0] = +exp(-1) (only discounts strike); drate[1] = +exp(-1) (obs 0 has exp(-2^60)=0);
      // drate[2] = -100/3*exp(-1) + exp(-1).
      const double want_r0 = e1, want_r1 = e1, want_r2 = e1 * (1.0 - 100.0 / 3.0);
      CHECK(std::fabs(g_c.drate[0] - want_r0) <= 1e-12 && std::fabs(n_c.drate[0] - want_r0) <= 1e-12 &&
            std::fabs(g_c.drate[1] - want_r1) <= 1e-12 && std::fabs(n_c.drate[1] - want_r1) <= 1e-12 &&
            std::fabs(g_c.drate[2] - want_r2) <= 1e-11 && std::fabs(n_c.drate[2] - want_r2) <= 1e-11,
            "NC-03 rate-cancellation rho mismatch AD=(%.12g,%.12g,%.12g) naive=(%.12g,%.12g,%.12g)",
            g_c.drate[0], g_c.drate[1], g_c.drate[2], n_c.drate[0], n_c.drate[1], n_c.drate[2]);

      // Intermediate binary64 overflow followed by exact cancellation to 0:
      // maturity=4, rates={-DBL_MAX, -DBL_MAX, DBL_MAX, DBL_MAX}, vol=0, spot=100, strike=1.
      // Only terminal obs (i=3, rem_rate=0) survives -> avg = 25; total_rate = 0 -> disc_strike = 1;
      // exact payoff = 24 (never 25), delta = 0.25, drate = {1, 1, 1, 1}.
      qc::mc::AsianMarket mk_ovc;
      const double kDMax = std::numeric_limits<double>::max();
      mk_ovc.spot = 100.0; mk_ovc.strike = 1.0; mk_ovc.maturity = 4.0;
      mk_ovc.vol = {0.0, 0.0, 0.0, 0.0};
      mk_ovc.rate = {-kDMax, -kDMax, kDMax, kDMax};
      const double p_ovc = qc::mc::price(mk_ovc, 2, 1);
      const auto g_ovc = qc::mc::price_and_greeks<AD>(mk_ovc, 2, 1);
      const auto n_ovc = qc::mc::price_and_greeks<NV>(mk_ovc, 2, 1);
      CHECK(p_ovc == 24.0 && g_ovc.price == 24.0 && n_ovc.price == 24.0 &&
            g_ovc.dspot == 0.25 && n_ovc.dspot == 0.25,
            "NC-03 DBL_MAX rate cancellation failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g, want 24 / 0.25)",
            p_ovc, g_ovc.price, n_ovc.price, g_ovc.dspot, n_ovc.dspot);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(g_ovc.drate[i] == 1.0 && n_ovc.drate[i] == 1.0,
              "NC-03 DBL_MAX rate cancellation drate[%zu]=%.17g/%.17g (want 1)", i, g_ovc.drate[i], n_ovc.drate[i]);
      }
    }

    // Exponent-scaled observation evaluation: spot=1e300, T=1, m=1, vol=40, rate=0, z[0]=0, strike=0.
    // exp(-800) underflows to 0 alone, but 1e300 * exp(-800) = exp(log(1e300) - 800) ~= 3.669e-48
    // is a positive normal binary64 payoff; check plain, AD, and naive::Var direct path_payoff.
    {
      const double z0[1] = {0.0};
      const double ref_obs = std::exp(std::log(1e300) - 800.0);
      REQUIRE(ref_obs > 0.0 && std::isfinite(ref_obs), "NC-03 1e300*exp(-800) reference must be positive finite");
      const auto s_d = qc::mc::make_setup<double>(1e300, {40.0}, {0.0}, 1.0);
      const double p_obs = qc::mc::path_payoff(s_d, z0, 0.0);
      CHECK(std::fabs(p_obs - ref_obs) <= 1e-12 * ref_obs,
            "NC-03 1e300*exp(-800) plain=%.17g want=%.17g", p_obs, ref_obs);
      qc::aad::Tape tobs;
      qc::aad::UseTape uobs(tobs);
      AD as(1e300), av(40.0), ar(0.0);
      as.make_input(); av.make_input(); ar.make_input();
      const auto s_a = qc::mc::make_setup<AD>(as, {av}, {ar}, 1.0);
      const AD pa = qc::mc::path_payoff(s_a, z0, 0.0);
      pa.adjoint() = 1.0;
      tobs.propagate_all();
      const double want_vega = -40.0 * ref_obs;
      CHECK(std::fabs(pa.value() - ref_obs) <= 1e-12 * ref_obs &&
            std::fabs(av.adjoint() - want_vega) <= 1e-12 * std::fabs(want_vega),
            "NC-03 1e300*exp(-800) AD=%.17g vega=%.17g (want %.17g / %.17g)",
            pa.value(), av.adjoint(), ref_obs, want_vega);
      qc::aad::Tape tobsn;
      qc::aad::UseTape uobsn(tobsn);
      NV ns(1e300), nv(40.0), nr(0.0);
      ns.make_input(); nv.make_input(); nr.make_input();
      const auto s_n = qc::mc::make_setup<NV>(ns, {nv}, {nr}, 1.0);
      const NV pn_obs = qc::mc::path_payoff(s_n, z0, 0.0);
      pn_obs.adjoint() = 1.0;
      tobsn.propagate_all();
      CHECK(std::fabs(pn_obs.v - ref_obs) <= 1e-12 * ref_obs &&
            std::fabs(nv.adjoint() - want_vega) <= 1e-12 * std::fabs(want_vega),
            "NC-03 1e300*exp(-800) naive=%.17g vega=%.17g (want %.17g / %.17g)",
            pn_obs.v, nv.adjoint(), ref_obs, want_vega);
    }

    // Extreme-rate discounted strike (avoiding premature exp(-R) underflow to 0 or overflow to inf):
    //   (a) OTM: maturity=1, vol=0, rate=746, spot=1e-18, strike=DBL_MAX: exp(-746) underflows
    //       to 0 in binary64, but strike * exp(-746) ~= 1.8665e-16 > spot -> payoff=0, delta=0, rho=0.
    //   (b) ITM: same with spot=1e-15 > disc_strike -> positive payoff, delta=1, rho=+disc_strike.
    //   (c) Negative rate: maturity=1, vol=0, rate=-746, spot=1.0, strike=denorm_min(): exp(+746)
    //       overflows, but strike * exp(+746) ~= 4.758 > spot -> finite zero payoff, delta=0.
    {
      qc::mc::AsianMarket mk_u;
      mk_u.maturity = 1.0; mk_u.vol = {0.0}; mk_u.rate = {746.0};
      mk_u.spot = 1e-18; mk_u.strike = std::numeric_limits<double>::max();
      const double pu = qc::mc::price(mk_u, 2, 1);
      const auto gu = qc::mc::price_and_greeks<AD>(mk_u, 2, 1);
      const auto nu = qc::mc::price_and_greeks<NV>(mk_u, 2, 1);
      CHECK(pu == 0.0 && gu.price == 0.0 && nu.price == 0.0 &&
            gu.dspot == 0.0 && nu.dspot == 0.0 && gu.drate[0] == 0.0 && nu.drate[0] == 0.0,
            "NC-03 exp(-746)*DBL_MAX OTM oracle failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
            pu, gu.price, nu.price, gu.dspot, nu.dspot);

      qc::mc::AsianMarket mk_itm = mk_u;
      mk_itm.spot = 1e-15;
      const double ref_disc = std::exp(std::log(mk_itm.strike) - 746.0);
      const double ref_pay = mk_itm.spot - ref_disc;
      const double pi = qc::mc::price(mk_itm, 2, 1);
      const auto gi = qc::mc::price_and_greeks<AD>(mk_itm, 2, 1);
      const auto ni = qc::mc::price_and_greeks<NV>(mk_itm, 2, 1);
      CHECK(std::fabs(pi - ref_pay) <= 1e-12 * ref_pay &&
            std::fabs(gi.price - ref_pay) <= 1e-12 * ref_pay &&
            std::fabs(ni.price - ref_pay) <= 1e-12 * ref_pay &&
            gi.dspot == 1.0 && ni.dspot == 1.0 &&
            std::fabs(gi.drate[0] - ref_disc) <= 1e-12 * ref_disc &&
            std::fabs(ni.drate[0] - ref_disc) <= 1e-12 * ref_disc,
            "NC-03 exp(-746)*DBL_MAX ITM oracle failed (p=%.17g rho=%.17g/%.17g want=%.17g)",
            pi, gi.drate[0], ni.drate[0], ref_disc);

      qc::mc::AsianMarket mk_neg;
      mk_neg.maturity = 1.0; mk_neg.vol = {0.0}; mk_neg.rate = {-746.0};
      mk_neg.spot = 1.0; mk_neg.strike = std::numeric_limits<double>::denorm_min();
      const double pn = qc::mc::price(mk_neg, 2, 1);
      const auto gn = qc::mc::price_and_greeks<AD>(mk_neg, 2, 1);
      const auto nn = qc::mc::price_and_greeks<NV>(mk_neg, 2, 1);
      CHECK(pn == 0.0 && gn.price == 0.0 && nn.price == 0.0 && gn.dspot == 0.0 && nn.dspot == 0.0,
            "NC-03 exp(+746)*denorm_min() OTM oracle failed (p=%.17g/%.17g/%.17g)", pn, gn.price, nn.price);

      // ITM companion for exp(+746)*denorm_min(): spot=10 > ~4.75848 -> positive payoff, delta=1,
      // rho within relative 1e-12 of independently scaled denorm_min()*exp(+746) on both tapes.
      qc::mc::AsianMarket mk_neg_itm = mk_neg;
      mk_neg_itm.spot = 10.0;
      const double ref_neg_disc = std::exp(-1074.0 * std::numbers::ln2 + 746.0);
      const double ref_neg_pay = mk_neg_itm.spot - ref_neg_disc;
      const double pni = qc::mc::price(mk_neg_itm, 2, 1);
      const auto gni = qc::mc::price_and_greeks<AD>(mk_neg_itm, 2, 1);
      const auto nni = qc::mc::price_and_greeks<NV>(mk_neg_itm, 2, 1);
      CHECK(std::fabs(pni - ref_neg_pay) <= 1e-12 * ref_neg_pay &&
            std::fabs(gni.price - ref_neg_pay) <= 1e-12 * ref_neg_pay &&
            std::fabs(nni.price - ref_neg_pay) <= 1e-12 * ref_neg_pay &&
            gni.dspot == 1.0 && nni.dspot == 1.0 &&
            std::fabs(gni.drate[0] - ref_neg_disc) <= 1e-12 * ref_neg_disc &&
            std::fabs(nni.drate[0] - ref_neg_disc) <= 1e-12 * ref_neg_disc,
            "NC-03 exp(+746)*denorm_min() ITM oracle failed (p=%.17g rho=%.17g/%.17g want=%.17g)",
            pni, gni.drate[0], nni.drate[0], ref_neg_disc);
    }
  }
}

static void nc03_part2_subnormal_and_payoff_cert() {
  using AD = qc::aad::AD;
  using NV = qc::aad::naive::Var;
    // Subnormal Greek preservation + same-sign/opposite-sign/extreme-ratio merge_mean +
    // combined DBL_MAX spot with denorm_min() strike (analytic shifted-vega reference +
    // TapeStats::shifted_workers + simultaneous multi-worker concurrent replay under TSan) +
    // ATM near-tie cancellation + extreme-observation scaling + positive-overflowing rate parity +
    // cross-bucket ExactSum unrounded cancellation & exact round-to-nearest-even rounding.
    {
      constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
      CHECK(qc::mc::merge_mean(kDenorm, 1, -3.0 * kDenorm, 1) == -kDenorm &&
            qc::mc::merge_mean(-3.0 * kDenorm, 1, kDenorm, 1) == -kDenorm,
            "NC-03 opposite-sign subnormal merge_mean failed (%.17g / %.17g want -d)",
            qc::mc::merge_mean(kDenorm, 1, -3.0 * kDenorm, 1),
            qc::mc::merge_mean(-3.0 * kDenorm, 1, kDenorm, 1));
      CHECK(qc::mc::merge_mean(kDenorm, 1, 2.0 * kDenorm, 1) == 2.0 * kDenorm &&
            qc::mc::merge_mean(2.0 * kDenorm, 1, kDenorm, 1) == 2.0 * kDenorm,
            "NC-03 same-sign subnormal merge_mean(d,1,2d,1) failed (%.17g / %.17g)",
            qc::mc::merge_mean(kDenorm, 1, 2.0 * kDenorm, 1),
            qc::mc::merge_mean(2.0 * kDenorm, 1, kDenorm, 1));
      const uint64_t kBigCnt = 1ull << 60;
      const double want_tiny_w = std::ldexp(1.0, -60);
      const double mm_lr = qc::mc::merge_mean(1.0, 1, 0.0, kBigCnt);
      const double mm_rl = qc::mc::merge_mean(0.0, kBigCnt, 1.0, 1);
      CHECK(mm_lr == want_tiny_w && mm_rl == want_tiny_w,
            "NC-03 extreme-ratio merge_mean(1,1,0,2^60) failed (%.17g / %.17g want %.17g)",
            mm_lr, mm_rl, want_tiny_w);
      // Signed opposite-sign extreme-count cancellation: (1 * (2^60 + 1) + (-2^60) * 1) / (2^60 + 2)
      // has exact numerator +1 (lost if 2^60 + 1 is rounded to double before multiplication).
      const uint64_t kBigPlus1 = kBigCnt + 1ull;
      const double want_signed_w = 1.0 / (double(kBigCnt) + 2.0);
      const double mms_lr = qc::mc::merge_mean(1.0, kBigPlus1, -double(kBigCnt), 1ull);
      const double mms_rl = qc::mc::merge_mean(-double(kBigCnt), 1ull, 1.0, kBigPlus1);
      CHECK(mms_lr > 0.0 && mms_rl > 0.0 &&
            std::fabs(mms_lr - want_signed_w) <= 1e-12 * want_signed_w &&
            std::fabs(mms_rl - want_signed_w) <= 1e-12 * want_signed_w,
            "NC-03 signed extreme-count merge_mean failed (%.17g / %.17g want %.17g)",
            mms_lr, mms_rl, want_signed_w);

      // Worker-local vs 2-worker subnormal payoff reduction: vol = ln2/(z1-z0), spot = d*exp(-ex0),
      // so path 0 pays d and path 1 pays 2*d (REQUIREd below); verify both 1-worker and 2-worker
      // production reducers return exact 2*d across double, AD, and naive::Var.
      {
        double zr0 = 0.0, zr1 = 0.0;
        qc::mc::normals(0, 1, &zr0);
        qc::mc::normals(1, 1, &zr1);
        const double vol_r = std::numbers::ln2 / (zr1 - zr0);
        const double ex0 = -0.5 * vol_r * vol_r + vol_r * zr0;
        qc::mc::AsianMarket mk_loc;
        mk_loc.maturity = 1.0;
        mk_loc.vol = {vol_r};
        mk_loc.rate = {0.0};
        mk_loc.strike = 0.0;
        mk_loc.spot = kDenorm * std::exp(-ex0);
        REQUIRE(mk_loc.spot > 0.0 && std::isfinite(mk_loc.spot),
                "NC-03 worker-local subnormal fixture spot underflowed or non-finite (%.17g)", mk_loc.spot);
        // Confirm the exact per-path payoffs are d and 2*d before asserting 1-worker and 2-worker means == 2*d.
        // Because subnormal spacing is 1*d, any value strictly inside the open interval (k*d - 0.5*d, k*d + 0.5*d)
        // rounds to k*d (endpoints 0.5*d -> 0 and 1.5*d -> 2*d under round-to-nearest-even). Verify a wide
        // margin (>= 0.15*d away from every half-d rounding boundary) so 1-ULP libm differences in Box-Muller or
        // exp cannot shift either path across a midpoint.
        const double ex1 = -0.5 * vol_r * vol_r + vol_r * zr1;
        const double raw_u0 = (mk_loc.spot / kDenorm) * std::exp(ex0);
        const double raw_u1 = (mk_loc.spot / kDenorm) * std::exp(ex1);
        REQUIRE(std::fabs(raw_u0 - 1.0) <= 0.35 && std::fabs(raw_u1 - 2.0) <= 0.35,
                "NC-03 worker-local subnormal fixture too close to midpoint boundary (u0=%.17g u1=%.17g)",
                raw_u0, raw_u1);
        const auto s_loc = qc::mc::make_setup(mk_loc.spot, mk_loc.vol, mk_loc.rate, mk_loc.maturity);
        const double pay0 = qc::mc::path_payoff(s_loc, std::span<const double>(&zr0, 1), 0.0);
        const double pay1 = qc::mc::path_payoff(s_loc, std::span<const double>(&zr1, 1), 0.0);
        REQUIRE(pay0 == kDenorm && pay1 == 2.0 * kDenorm,
                "NC-03 worker-local subnormal fixture payoffs unexpected (pay0=%.17g pay1=%.17g)", pay0, pay1);
        const double pl1 = qc::mc::price(mk_loc, 2, 1);
        const double pl2 = qc::mc::price(mk_loc, 2, 2);
        const auto ga1 = qc::mc::price_and_greeks<AD>(mk_loc, 2, 1);
        const auto ga2 = qc::mc::price_and_greeks<AD>(mk_loc, 2, 2);
        const auto na1 = qc::mc::price_and_greeks<NV>(mk_loc, 2, 1);
        const auto na2 = qc::mc::price_and_greeks<NV>(mk_loc, 2, 2);
        CHECK(pl1 == 2.0 * kDenorm && pl2 == 2.0 * kDenorm &&
              ga1.price == 2.0 * kDenorm && ga2.price == 2.0 * kDenorm &&
              na1.price == 2.0 * kDenorm && na2.price == 2.0 * kDenorm,
              "NC-03 worker-local vs 2-worker subnormal reduction failed (plain=%.17g/%.17g AD=%.17g/%.17g naive=%.17g/%.17g)",
              pl1, pl2, ga1.price, ga2.price, na1.price, na2.price);

        // 5-payoff subnormal sequence {d, d, 2*d, 2*d, 2*d} (exact mean = 1.6*d -> rounds to 2*d;
        // per-path rounding at step 3 rounds 4d/3 -> d and drifts to d). Verify ExactMeanAcc across
        // multiple partitions AND verify 64-bit integer count precision in merge_mean at 2^53 + 1.
        {
          const double seq5[5] = {kDenorm, kDenorm, 2.0 * kDenorm, 2.0 * kDenorm, 2.0 * kDenorm};
          auto eval_part = [&](std::initializer_list<size_t> cuts) -> double {
            qc::mc::detail::ExactMeanAcc agg;
            size_t pos = 0;
            for (size_t cnt : cuts) {
              qc::mc::detail::ExactMeanAcc w;
              for (size_t j = 0; j < cnt; ++j) w.add(seq5[pos++]);
              agg.merge_from(w);
            }
            return agg.mean();
          };
          CHECK(eval_part({5}) == 2.0 * kDenorm &&
                eval_part({3, 2}) == 2.0 * kDenorm &&
                eval_part({2, 3}) == 2.0 * kDenorm &&
                eval_part({2, 2, 1}) == 2.0 * kDenorm &&
                eval_part({1, 2, 2}) == 2.0 * kDenorm &&
                eval_part({1, 1, 1, 1, 1}) == 2.0 * kDenorm,
                "NC-03 5-payoff subnormal sequence {d,d,2d,2d,2d} failed exact partitioned reduction");

          // Production 5-path subnormal reduction across 1, 2, 3, and 5 workers: independently
          // express each generated subnormal payoff as an exact integer count of denorm_min()
          // units, sum in uint64_t, and apply exact integer round-to-nearest-even division by 5.
          const double p5_1 = qc::mc::price(mk_loc, 5, 1);
          const double p5_2 = qc::mc::price(mk_loc, 5, 2);
          const double p5_3 = qc::mc::price(mk_loc, 5, 3);
          const double p5_5 = qc::mc::price(mk_loc, 5, 5);
          const auto g5_1 = qc::mc::price_and_greeks<AD>(mk_loc, 5, 1);
          const auto g5_3 = qc::mc::price_and_greeks<AD>(mk_loc, 5, 3);
          const auto n5_2 = qc::mc::price_and_greeks<NV>(mk_loc, 5, 2);
          uint64_t sum5_units = 0;
          for (uint64_t p = 0; p < 5; ++p) {
            double zp = 0.0;
            qc::mc::normals(p, 1, &zp);
            const double pv = qc::mc::path_payoff(s_loc, std::span<const double>(&zp, 1), 0.0);
            const uint64_t bits = std::bit_cast<uint64_t>(pv);
            // Positive binary64 subnormals have exponent field 0, so their bit pattern IS their
            // exact integer count of denorm_min() units (0 < bits < 2^52).
            REQUIRE(pv >= 0.0 && (bits >> 52) == 0ull && bits <= 1000000ull,
                    "NC-03 production 5-path subnormal fixture payoff %llu out of expected subnormal range (%.17g)",
                    static_cast<unsigned long long>(p), pv);
            sum5_units += bits;
          }
          const uint64_t q5 = sum5_units / 5ull;
          const uint64_t r5 = sum5_units % 5ull;
          const uint64_t rounded5_units = q5 + ((2ull * r5 > 5ull || (2ull * r5 == 5ull && (q5 & 1ull) != 0ull)) ? 1ull : 0ull);
          const double want5 = std::bit_cast<double>(rounded5_units);
          CHECK(p5_1 == want5 && p5_2 == want5 && p5_3 == want5 && p5_5 == want5 &&
                g5_1.price == want5 && g5_3.price == want5 && n5_2.price == want5,
                "NC-03 production 5-path subnormal reduction disagreed with exact integer rounding");

          // Ordinary fast-path ExactMeanAcc midpoint control: {1.0, 2^-53, 2^-110, 0.0}.
          // Naive 2-word Neumaier rounds fast_lo = 2^-53 + 2^-110 back to 2^-53 and returns
          // 0.25 (midpoint tie-to-even), whereas exact sum > 1 + 2^-53 must round UP to nextafter(0.25, 1.0).
          {
            const double seq4[4] = {1.0, std::ldexp(1.0, -53), std::ldexp(1.0, -110), 0.0};
            const double want4 = std::nextafter(0.25, 1.0);
            auto eval4 = [&](std::initializer_list<size_t> cuts) -> double {
              qc::mc::detail::ExactMeanAcc agg;
              size_t pos = 0;
              for (size_t cnt : cuts) {
                qc::mc::detail::ExactMeanAcc w;
                for (size_t j = 0; j < cnt; ++j) w.add(seq4[pos++]);
                agg.merge_from(w);
              }
              return agg.mean();
            };
            CHECK(eval4({4}) == want4 && eval4({2, 2}) == want4 && eval4({1, 1, 1, 1}) == want4,
                  "NC-03 ExactMeanAcc 4-value third-order midpoint {1, 2^-53, 2^-110, 0} lost residual");
          }

          // Large-exponent near-tie rate cancellation rho control:
          // spot=2, strike=1, T=2, vol={0,0}, rate={2^-60, -600}.
          // Payoff = 1 + exp(600)*(1 - exp(-a)), d(payoff)/d(rate[1]) = exp(600)*expm1(-a).
          // Differentiating raw `avg - disc_strike` loses drate[1] to 0 because total_rate rounds
          // to -600; exact scaled partials must recover drate[1] to < 1e-12 relative error on BOTH tapes.
          {
            const double a60 = std::ldexp(1.0, -60);
            const double z00[2] = {0.0, 0.0};
            const double want_p600 = 1.0 - std::exp(600.0) * std::expm1(-a60);
            const double want_r1 = std::exp(600.0) * std::expm1(-a60);
            const double pd600 = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0, {0.0, 0.0}, {a60, -600.0}, 2.0), z00, 1.0);
            double pa600 = 0.0, da600 = 0.0, r0a600 = 0.0, r1a600 = 0.0;
            double pn600 = 0.0, dn600 = 0.0, r0n600 = 0.0, r1n600 = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(-600.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z00, 1.0);
              pa600 = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da600 = sp.adjoint(); r0a600 = r0.adjoint(); r1a600 = r1.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(-600.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z00, 1.0);
              pn600 = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn600 = sp.adjoint(); r0n600 = r0.adjoint(); r1n600 = r1.adjoint();
            }
            const double want_d600 = 0.5 * (std::exp(600.0) + 1.0);
            const double want_r0 = std::exp(600.0);
            CHECK(std::fabs(pd600 - want_p600) <= 1e-12 * std::fabs(want_p600) &&
                  std::fabs(pa600 - want_p600) <= 1e-12 * std::fabs(want_p600) &&
                  std::fabs(pn600 - want_p600) <= 1e-12 * std::fabs(want_p600) &&
                  std::fabs(da600 - want_d600) <= 1e-12 * want_d600 &&
                  std::fabs(dn600 - want_d600) <= 1e-12 * want_d600 &&
                  std::fabs(r0a600 - want_r0) <= 1e-12 * want_r0 &&
                  std::fabs(r0n600 - want_r0) <= 1e-12 * want_r0 &&
                  std::fabs(r1a600 - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                  std::fabs(r1n600 - want_r1) <= 1e-12 * std::fabs(want_r1),
                  "NC-03 large-exponent near-tie rate cancellation rho failed (r1 AD=%.17g naive=%.17g want=%.17g)",
                  r1a600, r1n600, want_r1);

            // Companion with draws z={1, 1}: vol={0,0} leaves price and rhos identical while
            // activating exact direct vegas dvol[0] = exp(600) + 1 and dvol[1] = 1 on BOTH tapes.
            const double z11[2] = {1.0, 1.0};
            double v0a = 0.0, v1a = 0.0, v0n = 0.0, v1n = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(-600.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z11, 1.0);
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              v0a = v0.adjoint(); v1a = v1.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(-600.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z11, 1.0);
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              v0n = v0.adjoint(); v1n = v1.adjoint();
            }
            const double want_v0 = std::exp(600.0) + 1.0;
            CHECK(std::fabs(v0a - want_v0) <= 1e-12 * want_v0 &&
                  std::fabs(v0n - want_v0) <= 1e-12 * want_v0 &&
                  std::fabs(v1a - 1.0) <= 1e-12 &&
                  std::fabs(v1n - 1.0) <= 1e-12,
                  "NC-03 large-exponent near-tie direct vega failed (v0=%.17g/%.17g v1=%.17g/%.17g)",
                  v0a, v0n, v1a, v1n);
          }

          // Huge-discount strict-ITM exact-cancellation float->int range guard (UBSan float-cast-overflow):
          // (a) T=1, spot=2, strike=1, vol=2^30, z=-2^29, rate=2^60 -> cum=-2^60, cum+rate=0, log_scale=-2^60;
          // (b) T=1, spot=2, strike=1, vol=2^500, z=0, rate=2^999 -> cum=-2^999, cum+rate=0, log_scale=-2^999.
          // Both must yield exact 0.0 rounded payoff and 0.0 finite Greeks across double and both tapes with zero UB.
          for (int kcase = 0; kcase < 2; ++kcase) {
            const double v_in = (kcase == 0) ? std::ldexp(1.0, 30) : std::ldexp(1.0, 500);
            const double z_in = (kcase == 0) ? -std::ldexp(1.0, 29) : 0.0;
            const double r_in = (kcase == 0) ? std::ldexp(1.0, 60) : std::ldexp(1.0, 999);
            bool hit_itm_d = false, hit_itm_a = false, hit_itm_n = false;
            qc::mc::detail::strict_itm_probe = &hit_itm_d;
            const double pd_u = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0, {v_in}, {r_in}, 1.0), std::span<const double>(&z_in, 1), 1.0);
            qc::mc::detail::strict_itm_probe = nullptr;
            double pa_u = -1.0, da_u = -1.0, va_u = -1.0, ra_u = -1.0;
            double pn_u = -1.0, dn_u = -1.0, vn_u = -1.0, rn_u = -1.0;
            bool act_a_u = false, act_n_u = false;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0), vl(v_in), rt(r_in);
              sp.make_input(); vl.make_input(); rt.make_input();
              qc::mc::detail::strict_itm_probe = &hit_itm_a;
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z_in, 1), 1.0);
              qc::mc::detail::strict_itm_probe = nullptr;
              pa_u = pay.value();
              act_a_u = pay.active();
              if (act_a_u) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_u = sp.adjoint(); va_u = vl.adjoint(); ra_u = rt.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0), vl(v_in), rt(r_in);
              sp.make_input(); vl.make_input(); rt.make_input();
              qc::mc::detail::strict_itm_probe = &hit_itm_n;
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z_in, 1), 1.0);
              qc::mc::detail::strict_itm_probe = nullptr;
              pn_u = pay.v;
              act_n_u = pay.active();
              if (act_n_u) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_u = sp.adjoint(); vn_u = vl.adjoint(); rn_u = rt.adjoint();
            }
            // Verify BOTH that every numeric type genuinely selected strict-ITM scaling (NOT the OTM
            // early return) AND that because every sensitivity underflows below 2^-3500 to exact 0.0,
            // exact_pay emits a passive zero node on both tapes (zero wasted edges, zero UB).
            CHECK(hit_itm_d && hit_itm_a && hit_itm_n &&
                  pd_u == 0.0 && pa_u == 0.0 && pn_u == 0.0 &&
                  !act_a_u && !act_n_u &&
                  da_u == 0.0 && va_u == 0.0 && ra_u == 0.0 &&
                  dn_u == 0.0 && vn_u == 0.0 && rn_u == 0.0,
                  "NC-03 huge-discount strict-ITM case %d failed (itm=%d/%d/%d p=%.17g/%.17g/%.17g act=%d/%d d=%.17g/%.17g)",
                  kcase, int(hit_itm_d), int(hit_itm_a), int(hit_itm_n),
                  pd_u, pa_u, pn_u, int(act_a_u), int(act_n_u), da_u, dn_u);
          }
          // Active zero-payoff strict-ITM companion: spot=2d, strike=d, vol=2, z=0, rate=2, T=1 ->
          // obs = 2d*exp(-2), disc_strike = d*exp(-2), payoff = d*exp(-2) ~= 0.135*d rounds to 0.0,
          // yet spot delta = exp(-2) MUST stay active and finite across both tapes!
          {
            const double d_min = std::numeric_limits<double>::denorm_min();
            const double z0_itm = 0.0;
            const double want_d_itm = std::exp(-2.0);
            const double pd_z = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0 * d_min, {2.0}, {2.0}, 1.0), std::span<const double>(&z0_itm, 1), d_min);
            double pa_z = -1.0, da_z = 0.0, pn_z = -1.0, dn_z = 0.0;
            bool act_a_z = false, act_n_z = false;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0 * d_min), vl(2.0), rt(2.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z0_itm, 1), d_min);
              pa_z = pay.value(); act_a_z = pay.active();
              if (act_a_z) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_z = sp.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0 * d_min), vl(2.0), rt(2.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z0_itm, 1), d_min);
              pn_z = pay.v; act_n_z = pay.active();
              if (act_n_z) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_z = sp.adjoint();
            }
            CHECK(pd_z == 0.0 && pa_z == 0.0 && pn_z == 0.0 &&
                  act_a_z && act_n_z &&
                  std::fabs(da_z - want_d_itm) <= 1e-12 * want_d_itm &&
                  std::fabs(dn_z - want_d_itm) <= 1e-12 * want_d_itm,
                  "NC-03 active zero-payoff strict-ITM companion failed (p=%.17g/%.17g/%.17g act=%d/%d d=%.17g/%.17g want=%.17g)",
                  pd_z, pa_z, pn_z, int(act_a_z), int(act_n_z), da_z, dn_z, want_d_itm);
          }

          // Direct unit controls on BOTH exponent helpers across extreme finite log scales
          // (-2^60, -2^999, +2^999, -DBL_MAX, +DBL_MAX) under UBSan float-cast-overflow, verifying
          // zero/false returns and signed underflow/overflow sign preservation:
          {
            qc::mc::detail::ExactSum s_pos, s_neg;
            s_pos.add(1.0);
            s_neg.add(-1.0);
            const double neg_scales[] = {
                -std::ldexp(1.0, 60), -std::ldexp(1.0, 999), -std::numeric_limits<double>::max()};
            for (double ls : neg_scales) {
              const double rp = qc::mc::detail::scale_exact_sum_exp_div(s_pos, ls, 1, 0);
              const double rn = qc::mc::detail::scale_exact_sum_exp_div(s_neg, ls, 1, 0);
              CHECK(rp == 0.0 && !std::signbit(rp) && rn == 0.0 && std::signbit(rn),
                    "NC-03 scale_exact_sum_exp_div negative extreme ls=%g gave rp=%.17g(sign=%d) rn=%.17g(sign=%d)",
                    ls, rp, int(std::signbit(rp)), rn, int(std::signbit(rn)));
              double om = 1.0;
              int oe = 1;
              CHECK(!qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_pos, ls, 1, 0, 1.0, om, oe) &&
                    !qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_neg, ls, 1, 0, 1.0, om, oe),
                    "NC-03 exact_sum_exp_div_to_mant_exp negative extreme ls=%g unexpectedly returned true", ls);
            }
            const double pos_scales[] = {
                std::ldexp(1.0, 999), std::numeric_limits<double>::max()};
            for (double ls : pos_scales) {
              const double rp = qc::mc::detail::scale_exact_sum_exp_div(s_pos, ls, 1, 0);
              const double rn = qc::mc::detail::scale_exact_sum_exp_div(s_neg, ls, 1, 0);
              CHECK(std::isinf(rp) && rp > 0.0 && std::isinf(rn) && rn < 0.0,
                    "NC-03 scale_exact_sum_exp_div positive extreme ls=%g gave rp=%.17g rn=%.17g", ls, rp, rn);
              double om = 1.0;
              int oe = 1;
              CHECK(!qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_pos, ls, 1, 0, 1.0, om, oe) &&
                    !qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_neg, ls, 1, 0, 1.0, om, oe),
                    "NC-03 exact_sum_exp_div_to_mant_exp positive extreme ls=%g unexpectedly returned true", ls);
            }
          }

          // Strict-ITM decision separated from rounded-zero payoff: T=2^1000, vol=40*2^-500, z=0,
          // rate=800*2^-1000 -> cum=-800, rate*T=+800, avg==0.0, disc_strike==0.0, rounded price==0.0,
          // yet strict-ITM (spot=2, strike=1) MUST keep an active tape node with drate[0]=2^1000*exp(-800)
          // while the OTM companion (spot=1, strike=2) returns passive 0.0 with drate[0]==0.0.
          {
            const double T_hd = std::ldexp(1.0, 1000);
            const double v_hd = std::ldexp(40.0, -500);
            const double r_hd = std::ldexp(800.0, -1000);
            const double z_hd = 0.0;
            // Independent oracle for 2^1000 * exp(-800) without overflow/underflow:
            // exp(1000*ln(2) - 800) = exp(-106.85281944005469...) ~= 3.9301...e-47.
            const double want_rho_hd = std::exp(1000.0 * std::numbers::ln2 - 800.0);
            REQUIRE(want_rho_hd > 0.0 && std::isfinite(want_rho_hd), "NC-03 strict-ITM rho oracle non-positive");
            for (int is_itm_case = 0; is_itm_case < 2; ++is_itm_case) {
              const double sp_v = is_itm_case ? 2.0 : 1.0;
              const double st_v = is_itm_case ? 1.0 : 2.0;
              const double pd_hd = qc::mc::path_payoff(
                  qc::mc::make_setup<double>(sp_v, {v_hd}, {r_hd}, T_hd), std::span<const double>(&z_hd, 1), st_v);
              double pa_hd = -1.0, ra_hd = -1.0, pn_hd = -1.0, rn_hd = -1.0;
              bool act_a = false, act_n = false;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(sp_v), vl(v_hd), rt(r_hd);
                sp.make_input(); vl.make_input(); rt.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, T_hd), std::span<const double>(&z_hd, 1), st_v);
                pa_hd = pay.value();
                act_a = pay.active();
                if (act_a) { pay.adjoint() = 1.0; t.propagate_all(); }
                ra_hd = rt.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(sp_v), vl(v_hd), rt(r_hd);
                sp.make_input(); vl.make_input(); rt.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, T_hd), std::span<const double>(&z_hd, 1), st_v);
                pn_hd = pay.v;
                act_n = pay.active();
                if (act_n) { pay.adjoint() = 1.0; t.propagate_all(); }
                rn_hd = rt.adjoint();
              }
              if (is_itm_case) {
                CHECK(pd_hd == 0.0 && pa_hd == 0.0 && pn_hd == 0.0 && act_a && act_n &&
                      std::fabs(ra_hd - want_rho_hd) <= 1e-12 * want_rho_hd &&
                      std::fabs(rn_hd - want_rho_hd) <= 1e-12 * want_rho_hd,
                      "NC-03 strict-ITM underflow-payoff decision failed (p=%g/%g/%g act=%d/%d rho=%.17g/%.17g want=%.17g)",
                      pd_hd, pa_hd, pn_hd, int(act_a), int(act_n), ra_hd, rn_hd, want_rho_hd);
              } else {
                CHECK(pd_hd == 0.0 && pa_hd == 0.0 && pn_hd == 0.0 && !act_a && !act_n &&
                      ra_hd == 0.0 && rn_hd == 0.0,
                      "NC-03 strict-OTM underflow-payoff companion failed (act=%d/%d rho=%.17g/%.17g)",
                      int(act_a), int(act_n), ra_hd, rn_hd);
              }
            }
          }

          // Exact midpoint rounding in scale_exact_sum_exp_div(sum, 0.0, m=3, extra_exp) for non-power-of-two m:
          // sum = 3 + 3*2^-53 -> exact quotient 1 + 2^-53 (midpoint -> round-to-even 1.0);
          // perturbations +2^-100 -> nextafter(1.0, 2.0), -2^-100 -> 1.0 across extra_exp in {0, -1, +1}.
          {
            const double eps53 = std::ldexp(1.0, -53);
            const double tiny100 = std::ldexp(1.0, -100);
            qc::mc::detail::ExactSum s_mid, s_up, s_dn;
            s_mid.add(3.0); s_mid.add(3.0 * eps53);
            s_up = s_mid; s_up.add(tiny100);
            s_dn = s_mid; s_dn.add(-tiny100);
            const double q_mid = qc::mc::detail::scale_exact_sum_exp_div(s_mid, 0.0, 3, 0);
            const double q_up = qc::mc::detail::scale_exact_sum_exp_div(s_up, 0.0, 3, 0);
            const double q_dn = qc::mc::detail::scale_exact_sum_exp_div(s_dn, 0.0, 3, 0);
            const double q_mid_half = qc::mc::detail::scale_exact_sum_exp_div(s_mid, 0.0, 3, -1);
            const double q_up_half = qc::mc::detail::scale_exact_sum_exp_div(s_up, 0.0, 3, -1);
            const double q_dn_half = qc::mc::detail::scale_exact_sum_exp_div(s_dn, 0.0, 3, -1);
            const double q_mid_dbl = qc::mc::detail::scale_exact_sum_exp_div(s_mid, 0.0, 3, 1);
            const double q_up_dbl = qc::mc::detail::scale_exact_sum_exp_div(s_up, 0.0, 3, 1);
            const double q_dn_dbl = qc::mc::detail::scale_exact_sum_exp_div(s_dn, 0.0, 3, 1);
            CHECK(q_mid == 1.0 && q_up == std::nextafter(1.0, 2.0) && q_dn == 1.0 &&
                  q_mid_half == 0.5 && q_up_half == std::nextafter(0.5, 1.0) && q_dn_half == 0.5 &&
                  q_mid_dbl == 2.0 && q_up_dbl == std::nextafter(2.0, 4.0) && q_dn_dbl == 2.0,
                  "NC-03 scale_exact_sum_exp_div non-pow2 midpoint failed (0=%.17g/%.17g/%.17g -1=%.17g/%.17g/%.17g +1=%.17g/%.17g/%.17g)",
                  q_mid, q_up, q_dn, q_mid_half, q_up_half, q_dn_half, q_mid_dbl, q_up_dbl, q_dn_dbl);
          }

          // Large cancelling log_scale + extra_exp (|p_est| > 1e6, combined exponent near 0) AND
          // INT_MIN / INT_MAX signed-shift UB guards under UBSan:
          {
            qc::mc::detail::ExactSum s_pos, s_neg;
            s_pos.add(1.0);
            s_neg.add(-1.0);
            // Positive & negative cancelling exponents at non-power-of-two 2^21 + 1 = 2097153
            // (so hi_err = fma(p_f, kLn2Hi, -p_f*kLn2Hi) == -4.2009173917278986e-11 is strictly nonzero,
            // distinguishing TwoProd FMA reduction from no-FMA by > 4e-11 vs 1e-14 tolerance):
            const int sh21 = (1 << 21) + 1;
            const double ls_pos = double(sh21) * std::numbers::ln2;
            const double ls_neg = -ls_pos;
            const double hi_err_chk = std::fma(double(sh21), std::numbers::ln2, -ls_pos);
            REQUIRE(std::fabs(hi_err_chk) > 1e-11, "NC-03 non-pow2 TwoProd residual unexpectedly tiny (%g)", hi_err_chk);
            // Independently precomputed via Python 100-digit decimal.Decimal:
            //   sh = (1 << 21) + 1; ls_pos = float(sh) * math.log(2.0)
            //   want_pos = float(Decimal.from_float(ls_pos).exp() / (Decimal(2) ** sh))
            //   want_neg = float(Decimal.from_float(-ls_pos).exp() * (Decimal(2) ** sh))
            const double want_pos = 0x1.fffffffff16e9p-1;  // 0.99999999999337519 (no-FMA differs by 4.20e-11)
            const double want_neg = 0x1.000000000748bp+0;  // 1.0000000000066247  (no-FMA differs by 4.20e-11)
            const double r_pos = qc::mc::detail::scale_exact_sum_exp_div(s_pos, ls_pos, 1, -sh21);
            const double r_neg = qc::mc::detail::scale_exact_sum_exp_div(s_pos, ls_neg, 1, sh21);
            double om_p = 0.0, om_n = 0.0;
            int oe_p = 0, oe_n = 0;
            const bool ok_p = qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_pos, ls_pos, 1, -sh21, 1.0, om_p, oe_p);
            const bool ok_n = qc::mc::detail::exact_sum_exp_div_to_mant_exp(s_pos, ls_neg, 1, sh21, 1.0, om_n, oe_n);
            CHECK(std::isfinite(r_pos) && std::fabs(r_pos - want_pos) <= 1e-14 &&
                  std::isfinite(r_neg) && std::fabs(r_neg - want_neg) <= 1e-14 &&
                  ok_p && std::fabs(std::ldexp(om_p, oe_p) - want_pos) <= 1e-14 &&
                  ok_n && std::fabs(std::ldexp(om_n, oe_n) - want_neg) <= 1e-14,
                  "NC-03 non-pow2 TwoProd cancelling log_scale/extra_exp failed (pos=%.17g want=%.17g neg=%.17g want=%.17g)",
                  r_pos, want_pos, r_neg, want_neg);

            // INT_MIN and INT_MAX extra_exp with log_scale=0 (m=1,2,3) PLUS direct int64_t INT64_MIN/INT64_MAX
            // value_at_shift endpoints for both positive and negative sums under UBSan:
            const int kIntMin = std::numeric_limits<int>::min();
            const int kIntMax = std::numeric_limits<int>::max();
            for (size_t dm : {size_t(1), size_t(2), size_t(3)}) {
              const double z_p = qc::mc::detail::scale_exact_sum_exp_div(s_pos, 0.0, dm, kIntMin);
              const double z_n = qc::mc::detail::scale_exact_sum_exp_div(s_neg, 0.0, dm, kIntMin);
              const double i_p = qc::mc::detail::scale_exact_sum_exp_div(s_pos, 0.0, dm, kIntMax);
              const double i_n = qc::mc::detail::scale_exact_sum_exp_div(s_neg, 0.0, dm, kIntMax);
              CHECK(z_p == 0.0 && !std::signbit(z_p) && z_n == 0.0 && std::signbit(z_n) &&
                    std::isinf(i_p) && i_p > 0.0 && std::isinf(i_n) && i_n < 0.0,
                    "NC-03 INT_MIN/INT_MAX shift guard failed for m=%zu (z=%g/%g i=%g/%g)", dm, z_p, z_n, i_p, i_n);
            }
            const int64_t kI64Min = std::numeric_limits<int64_t>::min();
            const int64_t kI64Max = std::numeric_limits<int64_t>::max();
            const double i64_min_p = s_pos.value_at_shift(kI64Min);
            const double i64_min_n = s_neg.value_at_shift(kI64Min);
            const double i64_max_p = s_pos.value_at_shift(kI64Max);
            const double i64_max_n = s_neg.value_at_shift(kI64Max);
            CHECK(std::isinf(i64_min_p) && i64_min_p > 0.0 && std::isinf(i64_min_n) && i64_min_n < 0.0 &&
                  i64_max_p == 0.0 && !std::signbit(i64_max_p) && i64_max_n == 0.0 && std::signbit(i64_max_n),
                  "NC-03 value_at_shift INT64_MIN/INT64_MAX guard failed (min=%g/%g max=%g/%g)",
                  i64_min_p, i64_min_n, i64_max_p, i64_max_n);

            // ExactSum infinity presence-flag UBSan guard: 40 self-doublings of +inf and -inf
            // (which would overflow a 32-bit signed int counter at 31 doublings), followed by
            // opposite-sign merge -> quiet_NaN.
            {
              const double inf = std::numeric_limits<double>::infinity();
              qc::mc::detail::ExactSum sp_inf, sn_inf;
              sp_inf.add(inf);
              sn_inf.add(-inf);
              for (int k = 0; k < 40; ++k) {
                sp_inf.merge_from(sp_inf);
                sn_inf.merge_from(sn_inf);
              }
              const double vp_inf = sp_inf.value();
              const double vn_inf = sn_inf.value();
              sp_inf.merge_from(sn_inf);
              const double v_indet = sp_inf.value();
              CHECK(std::isinf(vp_inf) && vp_inf > 0.0 && std::isinf(vn_inf) && vn_inf < 0.0 && std::isnan(v_indet),
                    "NC-03 ExactSum infinity flag repeated-merge guard failed (p=%g n=%g indet=%g)",
                    vp_inf, vn_inf, v_indet);

              // Finite multi-component self-merge aliasing control under ASan: must NOT invalidate
              // bucket vector iterators when `this == &o` and must match merging an independent copy.
              qc::mc::detail::ExactSum s_self, s_copy, s_ref;
              for (double term : {1.0, std::ldexp(1.0, -53), std::ldexp(1.0, -106), std::ldexp(1.0, -159)}) {
                s_self.add(term);
                s_copy.add(term);
              }
              s_ref = s_copy;
              s_self.merge_from(s_self);
              s_ref.merge_from(s_copy);
              const double v_self = s_self.value();
              const double v_ref = s_ref.value();
              s_self.add(-2.0);
              s_ref.add(-2.0);
              const double r_self = s_self.value();
              const double r_ref = s_ref.value();
              const double want_v = std::nextafter(2.0, 3.0);
              const double want_rem = std::nextafter(std::ldexp(1.0, -52), 1.0);
              CHECK(v_self == v_ref && v_self == want_v && r_self == r_ref && r_self == want_rem,
                    "NC-03 ExactSum finite self-merge aliasing check failed (v=%.17g/%.17g want=%.17g rem=%.17g/%.17g want=%.17g)",
                    v_self, v_ref, want_v, r_self, r_ref, want_rem);

              // Global-magnitude extraction across buckets after higher-bucket cancellation:
              // 2^511 + (-nextafter(2^511, +inf)) leaves -2^459 in the higher bucket while +2^510 sits
              // in the lower bucket. `extract_top_exact_terms(..., max_terms=1)` MUST pick +2^510 first
              // and certify a dropped upper bound strictly exceeding |-2^459|; `exact_sum_mul_bounded`
              // with max_terms=1 must enclose the truncated product error across both factors.
              qc::mc::detail::ExactSum s_cross;
              const double p511 = std::ldexp(1.0, 511);
              s_cross.add(p511);
              s_cross.add(-std::nextafter(p511, std::numeric_limits<double>::infinity()));
              s_cross.add(std::ldexp(1.0, 510));
              std::vector<std::pair<double, int>> top1;
              bool has_drop1 = false;
              int64_t drop_ub1 = -10000;
              qc::mc::detail::extract_top_exact_terms(s_cross, 1, top1, has_drop1, drop_ub1);
              const double lead_val = top1.empty() ? 0.0 : std::ldexp(top1[0].first, top1[0].second);
              CHECK(top1.size() == 1 && lead_val == std::ldexp(1.0, 510) && has_drop1 &&
                    drop_ub1 >= 460 && drop_ub1 <= 462,
                    "NC-03 extract_top_exact_terms cross-bucket cancellation ordering failed (sz=%zu lead=%.17g drop=%d ub=%lld)",
                    top1.size(), lead_val, int(has_drop1), static_cast<long long>(drop_ub1));

              qc::mc::detail::ExactSum mul_p;
              bool mul_has_err = false;
              int64_t mul_err_ub = -10000;
              qc::mc::detail::exact_sum_mul_bounded(s_cross, s_cross, 1, mul_p, mul_has_err, mul_err_ub);
              // Exact product = (2^510 - 2^459)^2 = 2^1020 - 2^970 + 2^918; truncated term is 2^1020,
              // so true truncation error is |2^970 - 2^918| in (2^969, 2^970). Bound 2^mul_err_ub MUST
              // tightly enclose 2^970 (both lower AND upper bound verified)!
              const double mul_lead = mul_p.value();
              CHECK(mul_lead == std::ldexp(1.0, 1020) && mul_has_err &&
                    mul_err_ub >= 971 && mul_err_ub <= 976,
                    "NC-03 exact_sum_mul_bounded cross-bucket truncation enclosure failed (lead=%.17g err=%d ub=%lld)",
                    mul_lead, int(mul_has_err), static_cast<long long>(mul_err_ub));

              // Multi-kept AND multi-dropped count-correction enclosure test:
              // Construct `s_multi` with 2 kept components in adjacent buckets (+0.9*2^461 in bucket 6,
              // +0.5*2^461 via cancellation residual in bucket 7 -> sum = 1.4*2^461 > 2^461) and 2 dropped
              // components in adjacent buckets (+0.9*2^-563 in bucket 4, +0.5*2^-563 via cancellation residual
              // in bucket 5 -> sum = 1.4*2^-563 > 2^-563). Without `ceil_log2_size(drop_cnt)`, `drop_ub`
              // would under-bound 1.4*2^-563; without kept-count and multi-source corrections, the product
              // truncation error `2*(1.4*2^461)*(1.4*2^-563) + (1.4*2^-563)^2 ~= 3.92*2^-102 > 2^-101`
              // would exceed `2^(lead_a + max_drop_e + 1) = 2^-101`!
              {
                qc::mc::detail::ExactSum s_multi;
                const double p512 = std::ldexp(1.0, 512);
                s_multi.add(std::nextafter(p512, std::numeric_limits<double>::infinity()));
                s_multi.add(-p512);  // +2^460 = +0.5*2^461 in bucket 7 (shift 512)
                s_multi.add(0.9 * std::ldexp(1.0, 461));  // +0.9*2^461 in bucket 6 (shift 0)
                const double pm512 = std::ldexp(1.0, -512);
                s_multi.add(std::nextafter(pm512, 1.0));
                s_multi.add(-pm512);  // +2^-564 = +0.5*2^-563 in bucket 5 (shift -512)
                s_multi.add(0.9 * std::ldexp(1.0, -563));  // +0.9*2^-563 in bucket 4 (shift -1024)
                std::vector<std::pair<double, int>> top2;
                bool hd2 = false;
                int64_t dub2 = -10000;
                qc::mc::detail::extract_top_exact_terms(s_multi, 2, top2, hd2, dub2);
                // max_drop_e = -563, drop_cnt = 2 -> ceil_log2_size(2) = 1 -> exact dub2 == -561!
                const double c0_want = 0.9 * std::ldexp(1.0, 461);
                const double c1_want = std::ldexp(1.0, 460);
                const double d0_want = 0.9 * std::ldexp(1.0, -563);
                const double d1_want = std::ldexp(1.0, -564);
                CHECK(top2.size() == 2 && hd2 && dub2 == -561 &&
                      std::ldexp(top2[0].first, top2[0].second) == c0_want &&
                      std::ldexp(top2[1].first, top2[1].second) == c1_want,
                      "NC-03 extract_top_exact_terms multi-dropped count/identity check failed (sz=%zu hd=%d ub=%lld want=-561)",
                      top2.size(), int(hd2), static_cast<long long>(dub2));
                qc::mc::detail::ExactSum mp2;
                bool mhe2 = false;
                int64_t meu2 = -10000;
                qc::mc::detail::exact_sum_mul_bounded(s_multi, s_multi, 2, mp2, mhe2, meu2);
                // Verify mp2 equals the independently expanded exact square (c0 + c1)^2:
                qc::mc::detail::ExactSum mp2_diff = mp2;
                mp2_diff.add_scaled_product(-c0_want, c0_want, 0);
                mp2_diff.add_scaled_product(-2.0 * c0_want, c1_want, 0);
                mp2_diff.add_scaled_product(-c1_want, c1_want, 0);
                // Independently compute exact full-product residual s_multi^2 - (c0+c1)^2 = 2*(c0+c1)*(d0+d1) + (d0+d1)^2:
                qc::mc::detail::ExactSum res_slack;
                res_slack.add_scaled_product(1.0, 1.0, static_cast<int>(meu2));
                res_slack.add_scaled_product(-2.0 * c0_want, d0_want, 0);
                res_slack.add_scaled_product(-2.0 * c0_want, d1_want, 0);
                res_slack.add_scaled_product(-2.0 * c1_want, d0_want, 0);
                res_slack.add_scaled_product(-2.0 * c1_want, d1_want, 0);
                res_slack.add_scaled_product(-d0_want, d0_want, 0);
                res_slack.add_scaled_product(-2.0 * d0_want, d1_want, 0);
                res_slack.add_scaled_product(-d1_want, d1_want, 0);
                // lead=461, sum_ub=462 (kept-count +1), dea=-561 -> dea+sum_ub=-99, 3 err sources -> +2+1 = -96 (exact pin):
                const bool mp2_diff_ok = !mp2_diff.exact_expansion().is_special && mp2_diff.exact_sign() == 0;
                const bool res_slack_ok = !res_slack.exact_expansion().is_special && res_slack.exact_sign() > 0;
                CHECK(mhe2 && meu2 == -96 && mp2_diff_ok && res_slack_ok,
                      "NC-03 exact_sum_mul_bounded multi-kept/multi-dropped exact product/enclosure failed (err=%d ub=%lld diff_ok=%d slack_ok=%d)",
                      int(mhe2), static_cast<long long>(meu2), int(mp2_diff_ok), int(res_slack_ok));
              }

              // Unrepresentable product (2^3360 * 2^400 = 2^3760) & zero-budget (max_terms=0) controls:
              {
                qc::mc::detail::ExactSum s_big_a, s_big_b, prod_big;
                s_big_a.add_scaled_product(1.0, 1.0, 3360);
                s_big_b.add_scaled_product(1.0, 1.0, 400);
                bool big_err = false;
                int64_t big_ub = -10000;
                qc::mc::detail::exact_sum_mul_bounded(s_big_a, s_big_b, 8, prod_big, big_err, big_ub);
                CHECK(big_err && big_ub >= 3761 && big_ub <= 3765 &&
                      !prod_big.exact_expansion().is_special && prod_big.exact_sign() == 0,
                      "NC-03 exact_sum_mul_bounded 2^3360*2^400 overflow guard failed (err=%d ub=%lld sp=%d)",
                      int(big_err), static_cast<long long>(big_ub), int(prod_big.exact_expansion().is_special));

                qc::mc::detail::ExactSum s_one, prod_z;
                s_one.add(1.0);
                bool z_err = false;
                int64_t z_ub = -10000;
                qc::mc::detail::exact_sum_mul_bounded(s_one, s_one, 0, prod_z, z_err, z_ub);
                CHECK(z_err && z_ub >= 2 && z_ub <= 6 &&
                      !prod_z.exact_expansion().is_special && prod_z.exact_sign() == 0,
                      "NC-03 exact_sum_mul_bounded max_terms==0 non-zero guard failed (err=%d ub=%lld sp=%d)",
                      int(z_err), static_cast<long long>(z_ub), int(prod_z.exact_expansion().is_special));
              }

              // Exact formula & shift-translation controls on `discarded_dd_exp_err_exp_ub`,
              // `dd_exp_err_exp_ub`, and `ceil_log2_size` (including >2^63 and SIZE_MAX):
              CHECK(qc::mc::detail::discarded_dd_exp_err_exp_ub(-3401) == -3383 &&
                    qc::mc::detail::discarded_dd_exp_err_exp_ub(-3500) == -3482 &&
                    qc::mc::detail::dd_exp_err_exp_ub(0, 3900.0) == -78 &&
                    qc::mc::detail::dd_exp_err_exp_ub(0, 0.5) == -90 &&
                    qc::mc::detail::dd_exp_err_exp_ub(-200, 3900.0) == -278 &&
                    qc::mc::detail::dd_exp_err_exp_ub(-200, 0.5) == -290,
                    "NC-03 dd_exp error bound helpers exact formula/shift check failed");
              constexpr unsigned kSizeDigits = static_cast<unsigned>(std::numeric_limits<size_t>::digits);
              const size_t kHighBit = size_t(1) << (kSizeDigits - 1);
              CHECK(qc::mc::detail::ceil_log2_size(0) == 0 &&
                    qc::mc::detail::ceil_log2_size(1) == 0 &&
                    qc::mc::detail::ceil_log2_size(2) == 1 &&
                    qc::mc::detail::ceil_log2_size(3) == 2 &&
                    qc::mc::detail::ceil_log2_size(kHighBit) == kSizeDigits - 1 &&
                    qc::mc::detail::ceil_log2_size(kHighBit + 1) == kSizeDigits &&
                    qc::mc::detail::ceil_log2_size(std::numeric_limits<size_t>::max()) == kSizeDigits,
                    "NC-03 ceil_log2_size full-domain check failed");

              // ExactScaledPos controls:
              //   (1) Order-independence on 1 + 4*2^-54 == 1 + 2^-52;
              //   (2) Positive midpoint tie-breaker across >3,400-bit gap: 1 + 2^-53 + 2^-4000 == nextafter(1, 2)
              //       in forward, reverse (re-anchoring), and middle-drop insertion orders;
              //   (3) Full int64_t exponent endpoints under UBSan (INT64_MIN / INT64_MAX in both orders + overflow/underflow failure).
              {
                qc::mc::detail::ExactScaledPos fwd, rev;
                fwd.add(1.0, -2000);
                for (int k = 0; k < 4; ++k) fwd.add(std::ldexp(1.0, -54), -2000);
                for (int k = 0; k < 4; ++k) rev.add(std::ldexp(1.0, -54), -2000);
                rev.add(1.0, -2000);
                double mf = 0.0, mr = 0.0;
                int64_t ef = 0, er = 0;
                const bool okf = fwd.to_mant_exp(mf, ef);
                const bool okr = rev.to_mant_exp(mr, er);
                const double want_m = 0.5 + std::ldexp(1.0, -53);  // (1 + 2^-52) / 2
                CHECK(okf && okr && ef == -1999 && er == -1999 && mf == want_m && mr == want_m,
                      "NC-03 ExactScaledPos 1+4*2^-54 order-independence failed (f=%.17g/%lld r=%.17g/%lld want=%.17g)",
                      mf, static_cast<long long>(ef), mr, static_cast<long long>(er), want_m);

                // All 6 permutations of {(1, 0), (1, -53), (1, -4000)} including direct re-anchoring at 1:
                const int64_t tie_exps[3] = {-4000, -53, 0};
                int perm[3] = {0, 1, 2};
                int perm_cnt = 0;
                do {
                  qc::mc::detail::ExactScaledPos acc;
                  for (int idx : perm) acc.add(1.0, tie_exps[idx]);
                  double m_tp = 0.0;
                  int64_t e_tp = 0;
                  const bool ok_tp = acc.to_mant_exp(m_tp, e_tp);
                  CHECK(ok_tp && e_tp == 1 && m_tp == want_m,
                        "NC-03 ExactScaledPos 1+2^-53+2^-4000 perm %d (%d,%d,%d) failed (ok=%d m=%.17g e=%lld want=%.17g/1)",
                        perm_cnt, perm[0], perm[1], perm[2], int(ok_tp), m_tp, static_cast<long long>(e_tp), want_m);
                  ++perm_cnt;
                } while (std::next_permutation(perm, perm + 3));
                REQUIRE(perm_cnt == 6, "NC-03 ExactScaledPos expected all 6 permutations");

                // Deep carry across a midpoint (>3,400-bit depth) + below-midpoint companion across
                // 3 distinct insertion orders (descending, perturbation-first+ascending, ascending+leading-1+perturbation):
                //   Base sum = 1 + sum_{j=54..3400} 2^-j = 1 + 2^-53 - 2^-3400 (strictly below midpoint 1 + 2^-53).
                //   (a) Adding 8 copies of 2^-3402 (= 2^-3399) crosses midpoint -> 1 + 2^-53 + 2^-3400 -> rounds UP to nextafter(1, 2);
                //   (b) Adding 1 copy  of 2^-3402 stays strictly below midpoint -> 1 + 2^-53 - 3*2^-3402 -> rounds DOWN to 1.0.
                for (int ord = 0; ord < 3; ++ord) {
                  qc::mc::detail::ExactScaledPos cross_up, stay_dn;
                  auto add_pert = [&](qc::mc::detail::ExactScaledPos& u, qc::mc::detail::ExactScaledPos& d) {
                    for (int k = 0; k < 8; ++k) u.add(1.0, -3402);
                    d.add(1.0, -3402);
                  };
                  if (ord == 0) {
                    cross_up.add(1.0, 0); stay_dn.add(1.0, 0);
                    for (int j = 54; j <= 3400; ++j) { cross_up.add(1.0, -j); stay_dn.add(1.0, -j); }
                    add_pert(cross_up, stay_dn);
                  } else if (ord == 1) {
                    add_pert(cross_up, stay_dn);
                    for (int j = 3400; j >= 54; --j) { cross_up.add(1.0, -j); stay_dn.add(1.0, -j); }
                    cross_up.add(1.0, 0); stay_dn.add(1.0, 0);
                  } else {
                    for (int j = 3400; j >= 54; --j) { cross_up.add(1.0, -j); stay_dn.add(1.0, -j); }
                    cross_up.add(1.0, 0); stay_dn.add(1.0, 0);
                    add_pert(cross_up, stay_dn);
                  }
                  double m_up = 0.0, m_dn = 0.0;
                  int64_t e_up = 0, e_dn = 0;
                  const bool ok_up = cross_up.to_mant_exp(m_up, e_up);
                  const bool ok_dn = stay_dn.to_mant_exp(m_dn, e_dn);
                  CHECK(ok_up && e_up == 1 && m_up == want_m,
                        "NC-03 ExactScaledPos deep-carry midpoint crossing (+8*2^-3402, ord=%d) failed (ok=%d m=%.17g e=%lld want=%.17g/1)",
                        ord, int(ok_up), m_up, static_cast<long long>(e_up), want_m);
                  CHECK(ok_dn && e_dn == 1 && m_dn == 0.5,
                        "NC-03 ExactScaledPos below-midpoint companion (+1*2^-3402, ord=%d) failed (ok=%d m=%.17g e=%lld want=0.5/1)",
                        ord, int(ok_dn), m_dn, static_cast<long long>(e_dn));
                }

                // Single-slab 3-term midpoint tie (2^510 + 2^457 + 1 in all 6 insertion orders) + exact midpoint
                // companion (2^510 + 2^457 in both orders -> tie-to-even 0.5*2^511) + mixed non-finite latching:
                {
                  const double want_up = std::nextafter(0.5, 1.0);
                  const int64_t slab_exps[3] = {0, 457, 510};
                  int sp_perm[3] = {0, 1, 2};
                  int sp_cnt = 0;
                  do {
                    qc::mc::detail::ExactScaledPos acc;
                    for (int idx : sp_perm) acc.add(1.0, slab_exps[idx]);
                    double ms = 0.0;
                    int64_t es = 0;
                    const bool oks = acc.to_mant_exp(ms, es);
                    CHECK(oks && es == 511 && ms == want_up,
                          "NC-03 ExactScaledPos 2^510+2^457+1 perm %d failed (ok=%d m=%.17g e=%lld want=%.17g/511)",
                          sp_cnt, int(oks), ms, static_cast<long long>(es), want_up);
                    ++sp_cnt;
                  } while (std::next_permutation(sp_perm, sp_perm + 3));
                  REQUIRE(sp_cnt == 6, "NC-03 ExactScaledPos expected all 6 single-slab permutations");
                  for (int rev_ord = 0; rev_ord < 2; ++rev_ord) {
                    qc::mc::detail::ExactScaledPos mid;
                    if (rev_ord == 0) { mid.add(1.0, 510); mid.add(1.0, 457); }
                    else { mid.add(1.0, 457); mid.add(1.0, 510); }
                    double mm = 0.0;
                    int64_t em = 0;
                    const bool okm = mid.to_mant_exp(mm, em);
                    CHECK(okm && em == 511 && mm == 0.5,
                          "NC-03 ExactScaledPos exact midpoint 2^510+2^457 ord %d failed (ok=%d m=%.17g e=%lld)",
                          rev_ord, int(okm), mm, static_cast<long long>(em));
                  }
                  qc::mc::detail::ExactScaledPos mix_inf, mix_nan;
                  mix_inf.add(1.0, 0);
                  mix_inf.add(std::numeric_limits<double>::infinity(), 0);
                  mix_nan.add(1.0, 0);
                  mix_nan.add(std::numeric_limits<double>::quiet_NaN(), 0);
                  double m_nf = 0.0;
                  int64_t e_nf = 0;
                  CHECK(!mix_inf.to_mant_exp(m_nf, e_nf) && !mix_nan.to_mant_exp(m_nf, e_nf),
                        "NC-03 ExactScaledPos mixed finite + inf/NaN must fail closed");
                }

                constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
                constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
                qc::mc::detail::ExactScaledPos ep_ovf, ep_unf, ep_min, ep_carry, ep_mm1, ep_mm2;
                ep_ovf.add(1.0, kI64Max);     // 0.5 * 2^(INT64_MAX + 1) -> must fail closed
                ep_unf.add(0.25, kI64Min);    // 0.5 * 2^(INT64_MIN - 1) -> must fail closed
                ep_min.add(0.5, kI64Min);     // 0.5 * 2^(INT64_MIN) -> exact min endpoint
                ep_carry.add(0.5, kI64Max);
                ep_carry.add(0.5, kI64Max);   // 0.5 * 2^(INT64_MAX + 1) -> carry overflow must fail closed
                ep_mm1.add(0.5, kI64Min); ep_mm1.add(0.5, kI64Max);
                ep_mm2.add(0.5, kI64Max); ep_mm2.add(0.5, kI64Min);
                double mo = 0.0, mu = 0.0, mmin = 0.0, mc = 0.0, m1 = 0.0, m2 = 0.0;
                int64_t eo = 0, eu = 0, emin = 0, ec = 0, e1 = 0, e2 = 0;
                CHECK(!ep_ovf.to_mant_exp(mo, eo) &&
                      !ep_unf.to_mant_exp(mu, eu) &&
                      !ep_carry.to_mant_exp(mc, ec) &&
                      ep_min.to_mant_exp(mmin, emin) && mmin == 0.5 && emin == kI64Min &&
                      ep_mm1.to_mant_exp(m1, e1) && m1 == 0.5 && e1 == kI64Max &&
                      ep_mm2.to_mant_exp(m2, e2) && m2 == 0.5 && e2 == kI64Max,
                      "NC-03 ExactScaledPos int64_t endpoint/overflow check failed");
              }

              // Bridged suffix vega tight-cancellation control:
              // T=9, spot=2^-950, strike=rate=0, vol=1+3u, z=3+8u (u=2^-52):
              // exact local derivative 3*z - 9*vol == -3*u (whereas rounded -vol*dt + z*sqrt(dt) == 0).
              {
                const double u52 = std::ldexp(1.0, -52);
                const double sp_bv = std::ldexp(1.0, -950);
                const double vol_bv = 1.0 + 3.0 * u52;
                const double z_bv = 3.0 + 8.0 * u52;
                const double diff_bv = 3.0 * vol_bv;
                const double want_v_bv = (-3.0 * u52) * sp_bv * std::exp(diff_bv * (z_bv - 0.5 * diff_bv));
                REQUIRE(want_v_bv < 0.0 && std::isfinite(want_v_bv) && std::fabs(want_v_bv) > 1e-305,
                        "NC-03 bridged suffix vega oracle invalid");
                double va_bv = 0.0, vn_bv = 0.0;
                qc::mc::detail::ObsLoopKind la_bv = qc::mc::detail::ObsLoopKind::None;
                qc::mc::detail::ObsLoopKind ln_bv = qc::mc::detail::ObsLoopKind::None;
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  AD sp(sp_bv), vl(vol_bv), rt(0.0);
                  sp.make_input(); vl.make_input(); rt.make_input();
                  qc::mc::detail::obs_loop_probe = &la_bv;
                  AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_bv, 1), 0.0);
                  qc::mc::detail::obs_loop_probe = nullptr;
                  if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                  va_bv = vl.adjoint();
                }
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  NV sp(sp_bv), vl(vol_bv), rt(0.0);
                  sp.make_input(); vl.make_input(); rt.make_input();
                  qc::mc::detail::obs_loop_probe = &ln_bv;
                  NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_bv, 1), 0.0);
                  qc::mc::detail::obs_loop_probe = nullptr;
                  if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                  vn_bv = vl.adjoint();
                }
                CHECK(la_bv == qc::mc::detail::ObsLoopKind::ExtremeObs &&
                      ln_bv == qc::mc::detail::ObsLoopKind::ExtremeObs &&
                      std::fabs(va_bv - want_v_bv) <= 1e-12 * std::fabs(want_v_bv) &&
                      std::fabs(vn_bv - want_v_bv) <= 1e-12 * std::fabs(want_v_bv),
                      "NC-03 bridged suffix tight-cancellation vega failed (ad=%.17g nv=%.17g want=%.17g)",
                      va_bv, vn_bv, want_v_bv);
              }

              // Dual-operand normalization control in ExactSum::add_scaled_product: tiny r * huge q * 2^e
              // whose true product is finite normal (e.g. -2^-42 * 2^782 * 2^-1023 == -2^-283) must NOT
              // overflow the target bucket when q's exponent is large.
              qc::mc::detail::ExactSum s_dual;
              s_dual.add_scaled_product(-std::ldexp(1.0, -42), std::ldexp(1.0, 782), -1023);
              CHECK(s_dual.value() == -std::ldexp(1.0, -283),
                    "NC-03 ExactSum::add_scaled_product dual-operand normalization failed (got %.17g want %.17g)",
                    s_dual.value(), -std::ldexp(1.0, -283));
            }
          }

          // Combined-exponent tie payoff & subnormal midpoint tie-breaking without pre-rounded avg_v reuse:
          // (a) spot=2^-1000, strike=1, T=1, vol=0, rate=2100 -> exact price == 2^-1000, delta == 1.0;
          // (b) d=denorm_min(), T=2, spot=3d, strike=d, vol={0,100}, rate={1000,0} AND rate={2000,0} (where
          //     arg_0 > 1700 triggers unambiguous_itm): exact payoff < 1.5d -> MUST round to d across all 3 types;
          // (c) Unresolved omitted-tail comparison (< 1.0 log gap below -3400): T=2, spot=3d, strike=d,
          //     rate={1660,0}, vol={0,64} with z={0, 32-1661/64} (3/e - 2 < 0 -> d), z={0, 32-1660.40625/64}
          //     (3*exp(-13/32) - 2 < 0 -> d), and z={0, 32-1660.375/64} (3*exp(-12/32) - 2 > 0 -> 2d);
          // (d) Zero-strike positive-tail rounding: T=2, spot=d, strike=0, vol={0,100}, rate={0,0}, z={0,0} ->
          //     exact avg = d*(1+exp(-5000))/2 > d/2 -> MUST round to d across double, AD, and NV!
          {
            const double sp1000 = std::ldexp(1.0, -1000);
            qc::mc::AsianMarket mk_c;
            mk_c.spot = sp1000; mk_c.strike = 1.0; mk_c.maturity = 1.0;
            mk_c.vol = {0.0}; mk_c.rate = {2100.0};
            const double p_c = qc::mc::price(mk_c, 4, 1);
            auto ga_c = qc::mc::price_and_greeks<AD>(mk_c, 4, 1);
            auto gn_c = qc::mc::price_and_greeks<NV>(mk_c, 4, 1);
            CHECK(p_c == sp1000 && ga_c.price == sp1000 && gn_c.price == sp1000 &&
                  ga_c.dspot == 1.0 && gn_c.dspot == 1.0,
                  "NC-03 combined-exponent tie payoff (spot=2^-1000, rate=2100) failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                  p_c, ga_c.price, gn_c.price, ga_c.dspot, gn_c.dspot);

            auto eval_3types = [](double spot_v, const std::vector<double>& vol_v,
                                  const std::vector<double>& rate_v, double mat_v,
                                  std::span<const double> zv, double strike_v,
                                  double& pd, double& pa, double& pn) {
              pd = qc::mc::path_payoff(qc::mc::make_setup<double>(spot_v, vol_v, rate_v, mat_v), zv, strike_v);
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(spot_v); sp.make_input();
                std::vector<AD> vv, rv;
                for (double x : vol_v) { vv.emplace_back(x); vv.back().make_input(); }
                for (double x : rate_v) { rv.emplace_back(x); rv.back().make_input(); }
                pa = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vv, rv, mat_v), zv, strike_v).value();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(spot_v); sp.make_input();
                std::vector<NV> vv, rv;
                for (double x : vol_v) { vv.emplace_back(x); vv.back().make_input(); }
                for (double x : rate_v) { rv.emplace_back(x); rv.back().make_input(); }
                pn = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vv, rv, mat_v), zv, strike_v).v;
              }
            };

            const double z_sub[2] = {0.0, 0.0};
            for (double r0_sub : {1000.0, 2000.0}) {
              double pd_sub = -1.0, pa_sub = -1.0, pn_sub = -1.0;
              eval_3types(3.0 * kDenorm, {0.0, 100.0}, {r0_sub, 0.0}, 2.0, z_sub, kDenorm, pd_sub, pa_sub, pn_sub);
              CHECK(pd_sub == kDenorm && pa_sub == kDenorm && pn_sub == kDenorm,
                    "NC-03 subnormal midpoint tie payoff (rate0=%g) failed (got %.17g/%.17g/%.17g want %.17g)",
                    r0_sub, pd_sub, pa_sub, pn_sub, kDenorm);
            }

            // Omitted-tail log-scale comparison controls (all below -3400 binary exponent, |log gap| < 1):
            struct TailCase { double z1; double want; const char* tag; };
            const TailCase tail_cases[] = {
                {32.0 - 1661.0 / 64.0, kDenorm, "neg_3_over_e_minus_2"},
                {32.0 - 1660.40625 / 64.0, kDenorm, "neg_close_13_32"},
                {32.0 - 1660.375 / 64.0, 2.0 * kDenorm, "pos_close_12_32"},
            };
            for (const auto& tc : tail_cases) {
              const double z_tc[2] = {0.0, tc.z1};
              double pd_tc = -1.0, pa_tc = -1.0, pn_tc = -1.0;
              eval_3types(3.0 * kDenorm, {0.0, 64.0}, {1660.0, 0.0}, 2.0, z_tc, kDenorm, pd_tc, pa_tc, pn_tc);
              CHECK(pd_tc == tc.want && pa_tc == tc.want && pn_tc == tc.want,
                    "NC-03 omitted-tail midpoint comparison (%s) failed (got %.17g/%.17g/%.17g want %.17g)",
                    tc.tag, pd_tc, pa_tc, pn_tc, tc.want);
            }

            // Zero-strike positive-tail & negative-deviation subnormal rounding controls:
            //   (a) vol={0, 100} -> avg = d*(1 + exp(-5000))/2 > d/2 -> rounds UP to d;
            //   (b) vol={d, 100} -> avg = d*exp(-d^2/2)*(1 + exp(-5000))/2 < d/2 (d^2/2 >> exp(-5000)) -> rounds DOWN to 0!
            {
              double pd_z0 = -1.0, pa_z0 = -1.0, pn_z0 = -1.0;
              eval_3types(kDenorm, {0.0, 100.0}, {0.0, 0.0}, 2.0, z_sub, 0.0, pd_z0, pa_z0, pn_z0);
              CHECK(pd_z0 == kDenorm && pa_z0 == kDenorm && pn_z0 == kDenorm,
                    "NC-03 zero-strike positive-tail subnormal rounding failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_z0, pa_z0, pn_z0, kDenorm);
              double pd_zn = -1.0, pa_zn = -1.0, pn_zn = -1.0;
              eval_3types(kDenorm, {kDenorm, 100.0}, {0.0, 0.0}, 2.0, z_sub, 0.0, pd_zn, pa_zn, pn_zn);
              CHECK(pd_zn == 0.0 && pa_zn == 0.0 && pn_zn == 0.0,
                    "NC-03 zero-strike negative-deviation (vol[0]=d) subnormal companion failed (got %.17g/%.17g/%.17g want 0)",
                    pd_zn, pa_zn, pn_zn);

              // Common-frame exact SubLinTerm TwoProd residual sign-flip control (100% bit-exact stored draws):
              // S_int = 3828059683264921 (odd), spot = 2*S_int*d (m_sp0 ~= 0.85), m = 4, T = 4*d (dt = d):
              // obs 0..2 retain direct_sum = 3*spot -> 3*spot/4 = (5742089524897381.5)*d (exact midpoint between
              // odd lower neighbor and even upper neighbor). Stored draws z_sl[0..2] represent exact cumulative
              // linear coefficients c0 = 0.625 + 31u, c1 = 0.625 + 18u, c2 = -2*(0.625 + 25u) (u = 2^-53):
              // exact sum = m_sp0*(c0 + c1 + c2) = -0.85*u < 0 (must round DOWN to odd 5742089524897381*d),
              // whereas separately rounded fl(m_sp0*c0) + fl(m_sp0*c1) + fl(m_sp0*c2) = +1.0*u > 0 (WRONG upper neighbor!).
              {
                constexpr uint64_t kSInt = 3828059683264921ull;  // odd: int(0.85 * 2^52) | 1
                const double sp_sl = double(2ull * kSInt) * kDenorm;
                const double want_lo = double((3ull * kSInt - 1ull) / 2ull) * kDenorm;
                const double u53 = std::ldexp(1.0, -53);
                const double a1 = 0.625 + 31.0 * u53;
                const double a2 = 0.625 + 18.0 * u53;
                const double cc = 0.625 + 25.0 * u53;
                const double v_lo = std::ldexp(1.0, -900);
                const double v_omit = 200.0 * std::ldexp(1.0, 537);
                const double z_sl[4] = {
                    std::ldexp(a1, -963),
                    std::ldexp(a2 - a1, -963),
                    std::ldexp(-2.0 * cc - a2, -963),
                    0.0,
                };
                // Derive BOTH the exact reference and the old rounded-product sign DIRECTLY from stored z_sl[0..2]:
                const double s0 = std::ldexp(z_sl[0], 963);
                const double s1 = std::ldexp(z_sl[1], 963);
                const double s2 = std::ldexp(z_sl[2], 963);
                const double c0_st = s0;
                const double c1_st = s0 + s1;
                const double c2_st = c1_st + s2;  // exact -2*cc
                int e_chk = 0;
                const double m_chk = std::frexp(sp_sl, &e_chk);
                qc::mc::detail::ExactSum ex_ref, rnd_ref;
                ex_ref.add_scaled_product(m_chk, c0_st, 0);
                ex_ref.add_scaled_product(m_chk, c1_st, 0);
                ex_ref.add_scaled_product(m_chk, c2_st, 0);
                rnd_ref.add(m_chk * c0_st);
                rnd_ref.add(m_chk * c1_st);
                rnd_ref.add(m_chk * c2_st);
                REQUIRE(c0_st == a1 && c1_st == a2 && c2_st == -2.0 * cc &&
                        !ex_ref.exact_expansion().is_special && ex_ref.exact_sign() < 0 &&
                        !rnd_ref.exact_expansion().is_special && rnd_ref.exact_sign() > 0,
                        "NC-03 SubLinTerm stored-draw sign-flip precondition invalid (ex=%d rnd=%d)",
                        ex_ref.exact_sign(), rnd_ref.exact_sign());
                const std::vector<double> r_sl = {0.0, 0.0, 3.0 * std::ldexp(1.0, -226), -2.0 * std::ldexp(1.0, -226)};
                double pd_sl = -1.0, pa_sl = -1.0, pn_sl = -1.0;
                eval_3types(sp_sl, {v_lo, v_lo, v_lo, v_omit}, r_sl, 4.0 * kDenorm, z_sl, 0.0, pd_sl, pa_sl, pn_sl);
                CHECK(pd_sl == want_lo && pa_sl == want_lo && pn_sl == want_lo,
                      "NC-03 SubLinTerm exact TwoProd residual sign-flip failed (got %.17g/%.17g/%.17g want %.17g)",
                      pd_sl, pa_sl, pn_sl, want_lo);
              }

              // In-window degree-4 Taylor cancellation control + a=0 companion (zero-strike midpoint):
              // T=4, spot=d, strike=0, vol={a,0,100,0}, rate={0,-2a,a,0}, z={0,0,0,0}:
              //   - a = 2^-60: obs 0,1 exponents are +a-a^2/2 and -a-a^2/2 -> mean growth = exp(-a^2/2)*cosh(a)
              //     = 1 - a^4/12 + O(a^6) < 1; suppressed obs 2,3 (~exp(-5000)) cannot offset -a^4/12 ->
              //     true avg < d/2 -> MUST round DOWN to 0 across double, AD, NV!
              //   - a = 0 companion: obs 0,1 == d exactly, obs 2,3 > 0 -> true avg > d/2 -> MUST round UP to d!
              {
                const double a60_h1 = std::ldexp(1.0, -60);
                const double z4_zero[4] = {0.0, 0.0, 0.0, 0.0};
                double pd_h1 = -1.0, pa_h1 = -1.0, pn_h1 = -1.0;
                eval_3types(kDenorm, {a60_h1, 0.0, 100.0, 0.0}, {0.0, -2.0 * a60_h1, a60_h1, 0.0},
                            4.0, z4_zero, 0.0, pd_h1, pa_h1, pn_h1);
                CHECK(pd_h1 == 0.0 && pa_h1 == 0.0 && pn_h1 == 0.0,
                      "NC-03 zero-strike in-window deg-4 Taylor (-a^4/12) midpoint failed (got %.17g/%.17g/%.17g want 0)",
                      pd_h1, pa_h1, pn_h1);
                double pd_h1c = -1.0, pa_h1c = -1.0, pn_h1c = -1.0;
                eval_3types(kDenorm, {0.0, 0.0, 100.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                            4.0, z4_zero, 0.0, pd_h1c, pa_h1c, pn_h1c);
                CHECK(pd_h1c == kDenorm && pa_h1c == kDenorm && pn_h1c == kDenorm,
                      "NC-03 zero-strike in-window deg-4 Taylor a=0 companion failed (got %.17g/%.17g/%.17g want %.17g)",
                      pd_h1c, pa_h1c, pn_h1c, kDenorm);
              }

              // Positive-strike degree-4 Taylor OTM controls across ALL THREE near-tie branches
              // (unit spot -> SmallDelta; spot=strike=2^1023, a=2^-510 -> ScaledRate;
              //  spot=strike=denorm_min(), a=2^-60 -> ExtremeNearTie):
              //   deltas are (+a - a^2/2) and (-a - a^2/2), so unfloored payoff has sign
              //   exp(-a^2/2)*cosh(a) - 1 = -a^4/12 + O(a^6) < 0 (strictly OTM).
              // Verify ALL THREE branches assert exact `(branch, CertifiedNonExercise)` AND `obs_loop_probe`,
              // exact 0.0 price across double/AD/NV, AND passive zero payoffs with zero spot delta on both tapes!
              {
                using qc::mc::detail::MoneynessBranch;
                using qc::mc::detail::MoneynessCert;
                using qc::mc::detail::ObsLoopKind;
                struct CertBranchProbeGuard {
                  MoneynessBranch* pb = qc::mc::detail::moneyness_branch_probe;
                  MoneynessCert* pc = qc::mc::detail::moneyness_cert_probe;
                  ObsLoopKind* pl = qc::mc::detail::obs_loop_probe;
                  CertBranchProbeGuard(MoneynessBranch* b, MoneynessCert* c, ObsLoopKind* l = nullptr) {
                    qc::mc::detail::moneyness_branch_probe = b;
                    qc::mc::detail::moneyness_cert_probe = c;
                    if (l) qc::mc::detail::obs_loop_probe = l;
                  }
                  ~CertBranchProbeGuard() {
                    qc::mc::detail::moneyness_branch_probe = pb;
                    qc::mc::detail::moneyness_cert_probe = pc;
                    qc::mc::detail::obs_loop_probe = pl;
                  }
                };
                auto check_deg4_otm = [&](const char* label, double spot_k, double a_val,
                                          MoneynessBranch want_br, ObsLoopKind want_loop) {
                  const double z2_zero[2] = {0.0, 0.0};
                  const std::vector<double> vp = {a_val, 0.0};
                  const std::vector<double> rp = {a_val, -2.0 * a_val};
                  MoneynessBranch br_d = MoneynessBranch::None, br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_d = MoneynessCert::NotApplicable, ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  ObsLoopKind lk_d = ObsLoopKind::None, lk_a = ObsLoopKind::None, lk_n = ObsLoopKind::None;
                  const auto sd_p = qc::mc::make_setup<double>(spot_k, vp, rp, 2.0);
                  double pd_pos = -1.0;
                  {
                    CertBranchProbeGuard g(&br_d, &ct_d, &lk_d);
                    pd_pos = qc::mc::path_payoff(sd_p, z2_zero, spot_k);
                  }
                  double pa_pos = -1.0, pn_pos = -1.0;
                  double dspot_a = -1.0, dspot_n = -1.0;
                  bool ad_passive = false, nv_passive = false;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(spot_k); sp.make_input();
                    std::vector<AD> vs = {AD(vp[0]), AD(vp[1])}, rs = {AD(rp[0]), AD(rp[1])};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 2.0);
                    AD py;
                    {
                      CertBranchProbeGuard g(&br_a, &ct_a, &lk_a);
                      py = qc::mc::path_payoff(st, z2_zero, spot_k);
                    }
                    pa_pos = py.value();
                    ad_passive = !py.active();
                    if (py.active()) { py.adjoint() = 1.0; t.propagate_all(); }
                    dspot_a = sp.adjoint();
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(spot_k); sp.make_input();
                    std::vector<NV> vs = {NV(vp[0]), NV(vp[1])}, rs = {NV(rp[0]), NV(rp[1])};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 2.0);
                    NV py;
                    {
                      CertBranchProbeGuard g(&br_n, &ct_n, &lk_n);
                      py = qc::mc::path_payoff(st, z2_zero, spot_k);
                    }
                    pn_pos = py.v;
                    nv_passive = !py.active();
                    if (py.active()) { py.adjoint() = 1.0; t.propagate_all(); }
                    dspot_n = sp.adjoint();
                  }
                  CHECK(pd_pos == 0.0 && pa_pos == 0.0 && pn_pos == 0.0 &&
                        ad_passive && nv_passive && dspot_a == 0.0 && dspot_n == 0.0 &&
                        lk_d == want_loop && lk_a == want_loop && lk_n == want_loop &&
                        br_d == want_br && br_a == want_br && br_n == want_br &&
                        ct_d == MoneynessCert::CertifiedNonExercise &&
                        ct_a == MoneynessCert::CertifiedNonExercise &&
                        ct_n == MoneynessCert::CertifiedNonExercise,
                        "NC-03 positive-strike deg-4 OTM (%s) failed (p=%.17g/%.17g/%.17g passive=%d/%d ds=%.17g/%.17g br=%d/%d/%d ct=%d/%d/%d lk=%d/%d/%d)",
                        label, pd_pos, pa_pos, pn_pos, int(ad_passive), int(nv_passive),
                        dspot_a, dspot_n, int(br_d), int(br_a), int(br_n),
                        int(ct_d), int(ct_a), int(ct_n), int(lk_d), int(lk_a), int(lk_n));
                };
                check_deg4_otm("unit-spot SmallDelta a=2^-60", 1.0, std::ldexp(1.0, -60), MoneynessBranch::SmallDelta, ObsLoopKind::Ordinary);
                check_deg4_otm("huge-spot ScaledRate a=2^-510", std::ldexp(1.0, 1023), std::ldexp(1.0, -510), MoneynessBranch::ScaledRate, ObsLoopKind::Ordinary);
                check_deg4_otm("subnormal-spot ExtremeNearTie a=2^-60", kDenorm, std::ldexp(1.0, -60), MoneynessBranch::ExtremeNearTie, ObsLoopKind::ExtremeObs);

                // Certified ITM non-tiny-delta primal & tape-activity consistency controls:
                // (1) ExtremeNearTie: T=1, spot=1, strike=1.5, vol={0}, rate={0x1.9f323ecbf984cp-2}, z={0}.
                //     rate - ln(1.5) = +0x1.a92e513217f5cp-59 ~= +2.8811380259626426e-18 > 0 ->
                //     payoff = 1 - 1.5*exp(-rate) ~= 2.8811380259626426e-18, spot delta = 1.0 across both tapes!
                {
                  const double r_ln15 = 0x1.9f323ecbf984cp-2;
                  // Independent reference: ln(1.5) = 0x1.9f323ecbf984cp-2 - 0x1.a92e513217f5cp-59 (exact to < 1e-34),
                  // so 1 - 1.5*exp(-r_ln15) = r_ln15 - ln(1.5) + O(1e-35) = +0x1.a92e513217f5cp-59 ~= 2.8811380259626426e-18:
                  const double ref_ln15 = 0x1.a92e513217f5cp-59;
                  REQUIRE(ref_ln15 > 2.88e-18 && ref_ln15 < 2.89e-18, "NC-03 ln(1.5) reference sanity failed");
                  const double z1_0[1] = {0.0};
                  MoneynessBranch br_d = MoneynessBranch::None, br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_d = MoneynessCert::NotApplicable, ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  const auto sd_15 = qc::mc::make_setup<double>(1.0, {0.0}, {r_ln15}, 1.0);
                  double pd_15 = 0.0, pa_15 = 0.0, pn_15 = 0.0, da_15 = 0.0, dn_15 = 0.0;
                  bool act_a15 = false, act_n15 = false;
                  { CertBranchProbeGuard g(&br_d, &ct_d); pd_15 = qc::mc::path_payoff(sd_15, z1_0, 1.5); }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.0), v0(0.0), r0(r_ln15); sp.make_input(); v0.make_input(); r0.make_input();
                    const auto st = qc::mc::make_setup<AD>(sp, {v0}, {r0}, 1.0);
                    AD py; { CertBranchProbeGuard g(&br_a, &ct_a); py = qc::mc::path_payoff(st, z1_0, 1.5); }
                    pa_15 = py.value();
                    act_a15 = py.active();
                    if (act_a15) { py.adjoint() = 1.0; t.propagate_all(); da_15 = sp.adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.0), v0(0.0), r0(r_ln15); sp.make_input(); v0.make_input(); r0.make_input();
                    const auto st = qc::mc::make_setup<NV>(sp, {v0}, {r0}, 1.0);
                    NV py; { CertBranchProbeGuard g(&br_n, &ct_n); py = qc::mc::path_payoff(st, z1_0, 1.5); }
                    pn_15 = py.v;
                    act_n15 = py.active();
                    if (act_n15) { py.adjoint() = 1.0; t.propagate_all(); dn_15 = sp.adjoint(); }
                  }
                  CHECK(br_d == MoneynessBranch::ExtremeNearTie && br_a == MoneynessBranch::ExtremeNearTie && br_n == MoneynessBranch::ExtremeNearTie &&
                        ct_d == MoneynessCert::CertifiedITM && ct_a == MoneynessCert::CertifiedITM && ct_n == MoneynessCert::CertifiedITM &&
                        act_a15 && act_n15 &&
                        pd_15 > 0.0 && pa_15 > 0.0 && pn_15 > 0.0 &&
                        std::fabs(pd_15 - ref_ln15) <= 1e-12 * ref_ln15 &&
                        std::fabs(pa_15 - ref_ln15) <= 1e-12 * ref_ln15 &&
                        std::fabs(pn_15 - ref_ln15) <= 1e-12 * ref_ln15 &&
                        std::fabs(da_15 - 1.0) <= 1e-12 && std::fabs(dn_15 - 1.0) <= 1e-12,
                        "NC-03 ExtremeNearTie CertifiedITM ln(1.5) primal/delta failed (p=%.17g/%.17g/%.17g ref=%.17g act=%d/%d ds=%.17g/%.17g br=%d/%d/%d ct=%d/%d/%d)",
                        pd_15, pa_15, pn_15, ref_ln15, int(act_a15), int(act_n15), da_15, dn_15,
                        int(br_d), int(br_a), int(br_n), int(ct_d), int(ct_a), int(ct_n));
                }

                // (2) SmallDelta non-tiny-delta (abs(delta) = 2^-39 >= 2^-40) CertifiedITM control:
                //     spot=strike=1, m=2, T=2, vol={0,0}, rate={2^-39, -2*2^-39}, z={0,0}:
                //     payoff = exp(a) * (cosh(a) - 1) = 0.5 * expm1(a)^2 ~= 2^-79 > 0,
                //     analytic spot delta = 0.5 * (exp(2*a) + 1) across both tapes!
                {
                  const double a39 = std::ldexp(1.0, -39);
                  const double ref_39 = std::exp(a39) * 0.5 * a39 * a39;
                  const double ref_dspot39 = 0.5 * (std::exp(2.0 * a39) + 1.0);
                  const double z2_0[2] = {0.0, 0.0};
                  MoneynessBranch br_d = MoneynessBranch::None, br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_d = MoneynessCert::NotApplicable, ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  const auto sd_39 = qc::mc::make_setup<double>(1.0, {0.0, 0.0}, {a39, -2.0 * a39}, 2.0);
                  double pd_39 = 0.0, pa_39 = 0.0, pn_39 = 0.0, da_39 = 0.0, dn_39 = 0.0;
                  bool act_a39 = false, act_n39 = false;
                  { CertBranchProbeGuard g(&br_d, &ct_d); pd_39 = qc::mc::path_payoff(sd_39, z2_0, 1.0); }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.0); sp.make_input();
                    std::vector<AD> vs = {AD(0.0), AD(0.0)}, rs = {AD(a39), AD(-2.0 * a39)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 2.0);
                    AD py; { CertBranchProbeGuard g(&br_a, &ct_a); py = qc::mc::path_payoff(st, z2_0, 1.0); }
                    pa_39 = py.value();
                    act_a39 = py.active();
                    if (act_a39) { py.adjoint() = 1.0; t.propagate_all(); da_39 = sp.adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.0); sp.make_input();
                    std::vector<NV> vs = {NV(0.0), NV(0.0)}, rs = {NV(a39), NV(-2.0 * a39)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 2.0);
                    NV py; { CertBranchProbeGuard g(&br_n, &ct_n); py = qc::mc::path_payoff(st, z2_0, 1.0); }
                    pn_39 = py.v;
                    act_n39 = py.active();
                    if (act_n39) { py.adjoint() = 1.0; t.propagate_all(); dn_39 = sp.adjoint(); }
                  }
                  CHECK(br_d == MoneynessBranch::SmallDelta && br_a == MoneynessBranch::SmallDelta && br_n == MoneynessBranch::SmallDelta &&
                        ct_d == MoneynessCert::CertifiedITM && ct_a == MoneynessCert::CertifiedITM && ct_n == MoneynessCert::CertifiedITM &&
                        act_a39 && act_n39 &&
                        pd_39 > 0.0 && pa_39 > 0.0 && pn_39 > 0.0 &&
                        std::fabs(pd_39 - ref_39) <= 1e-12 * ref_39 &&
                        std::fabs(pa_39 - ref_39) <= 1e-12 * ref_39 &&
                        std::fabs(pn_39 - ref_39) <= 1e-12 * ref_39 &&
                        std::fabs(da_39 - ref_dspot39) <= 1e-12 && std::fabs(dn_39 - ref_dspot39) <= 1e-12,
                        "NC-03 SmallDelta abs(delta)=2^-39 CertifiedITM primal/delta failed (p=%.17g/%.17g/%.17g ref=%.17g act=%d/%d ds=%.17g/%.17g ref_ds=%.17g br=%d/%d/%d ct=%d/%d/%d)",
                        pd_39, pa_39, pn_39, ref_39, int(act_a39), int(act_n39), da_39, dn_39, ref_dspot39,
                        int(br_d), int(br_a), int(br_n), int(ct_d), int(ct_a), int(ct_n));
                }

                // (2b) Cancelling rate-bracket prefix Greek control:
                //      T=2, spot=1.5, strike=1.125, vol={0,0}, z={0,0}, rate={0x1.9f323ecbf984cp-2, 0}.
                //      Payoff = 0.75*exp(-r1) + 0.75 - 1.125*exp(-r0-r1) is ITM (~0.75), while
                //      d(Payoff)/d(r1) = 1.125*exp(-r0) - 0.75 = 0.75*expm1(ln(1.5) - r0)
                //                      = 0.75*expm1(-0x1.a92e513217f5cp-59) ~= -2.160853519471982e-18!
                //      Must retain 106-bit exponential residual in prefix bk_sums[1] across both tapes.
                {
                  const double r_ln15 = 0x1.9f323ecbf984cp-2;
                  const double ref_dr1 = 0.75 * std::expm1(-0x1.a92e513217f5cp-59);
                  REQUIRE(ref_dr1 < -2.15e-18 && ref_dr1 > -2.17e-18, "NC-03 cancelling drate[1] oracle sanity failed");
                  const double z2_0[2] = {0.0, 0.0};
                  double dra_1 = 0.0, drn_1 = 0.0;
                  bool act_a = false, act_n = false;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.5); sp.make_input();
                    std::vector<AD> vs = {AD(0.0), AD(0.0)}, rs = {AD(r_ln15), AD(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 2.0);
                    const AD py = qc::mc::path_payoff(st, z2_0, 1.125);
                    act_a = py.active();
                    if (act_a) { py.adjoint() = 1.0; t.propagate_all(); dra_1 = rs[1].adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.5); sp.make_input();
                    std::vector<NV> vs = {NV(0.0), NV(0.0)}, rs = {NV(r_ln15), NV(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 2.0);
                    const NV py = qc::mc::path_payoff(st, z2_0, 1.125);
                    act_n = py.active();
                    if (act_n) { py.adjoint() = 1.0; t.propagate_all(); drn_1 = rs[1].adjoint(); }
                  }
                  CHECK(act_a && act_n &&
                        dra_1 < 0.0 && drn_1 < 0.0 &&
                        std::fabs(dra_1 - ref_dr1) <= 1e-12 * std::fabs(ref_dr1) &&
                        std::fabs(drn_1 - ref_dr1) <= 1e-12 * std::fabs(ref_dr1),
                        "NC-03 cancelling rate-bracket drate[1] failed (dra1=%.17g drn1=%.17g ref=%.17g act=%d/%d)",
                        dra_1, drn_1, ref_dr1, int(act_a), int(act_n));
                }

                // (2c) Sub-denorm_min nonzero exact delta (-2^-1075 rounding to -0.0 in binary64) rate-bracket control:
                //      T=2, spot=2^1023, strike=2^1022, vol={2^-537, 0}, rate={0, 0}, z={0, 0}.
                //      Step 0 exact log increment is -0.5 * (2^-537)^2 = -2^-1075 (rounds to -0.0 in binary64).
                //      Exact analytic drate[1] = -2^1022 * expm1(-2^-1075) = 2^-53 - 0.5*2^-1128 + ...,
                //      which rounds in binary64 to EXACT +2^-53 (asserted directly without binary64 2^-1075)!
                {
                  const double big_s = std::ldexp(1.0, 1023);
                  const double big_k = std::ldexp(1.0, 1022);
                  const double v537 = std::ldexp(1.0, -537);
                  const double want_dr1_exact = std::ldexp(1.0, -53);
                  const double z2_0[2] = {0.0, 0.0};
                  double dra_1 = 0.0, drn_1 = 0.0;
                  bool act_a = false, act_n = false;
                  MoneynessBranch br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  ObsLoopKind lk_a = ObsLoopKind::None, lk_n = ObsLoopKind::None;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(big_s); sp.make_input();
                    std::vector<AD> vs = {AD(v537), AD(0.0)}, rs = {AD(0.0), AD(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 2.0);
                    AD py;
                    { CertBranchProbeGuard g(&br_a, &ct_a, &lk_a); py = qc::mc::path_payoff(st, z2_0, big_k); }
                    act_a = py.active();
                    if (act_a) { py.adjoint() = 1.0; t.propagate_all(); dra_1 = rs[1].adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(big_s); sp.make_input();
                    std::vector<NV> vs = {NV(v537), NV(0.0)}, rs = {NV(0.0), NV(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 2.0);
                    NV py;
                    { CertBranchProbeGuard g(&br_n, &ct_n, &lk_n); py = qc::mc::path_payoff(st, z2_0, big_k); }
                    act_n = py.active();
                    if (act_n) { py.adjoint() = 1.0; t.propagate_all(); drn_1 = rs[1].adjoint(); }
                  }
                  CHECK(act_a && act_n && dra_1 == want_dr1_exact && drn_1 == want_dr1_exact &&
                        br_a == MoneynessBranch::ExtremeNearTie && br_n == MoneynessBranch::ExtremeNearTie &&
                        ct_a == MoneynessCert::CertifiedITM && ct_n == MoneynessCert::CertifiedITM &&
                        lk_a == ObsLoopKind::Ordinary && lk_n == ObsLoopKind::Ordinary,
                        "NC-03 sub-denorm_min (-2^-1075) prefix rate Greek failed (dra1=%.17g drn1=%.17g want=%.17g act=%d/%d br=%d/%d ct=%d/%d lk=%d/%d)",
                        dra_1, drn_1, want_dr1_exact, int(act_a), int(act_n),
                        int(br_a), int(br_n), int(ct_a), int(ct_n), int(lk_a), int(lk_n));
                }

                // (2d) Residual-preserving quadratic Taylor prefix control (non-power-of-two mantissa):
                //      d = (1 + 2^-27) * 2^-31 -> exact d^2 = (1 + 2^-26)*2^-62 + 2^-116, whereas binary64
                //      fl(d * d) = q = (1 + 2^-26)*2^-62 drops the 2^-116 bit!
                //      m=5, T=5 (dt=1), spot=1.25, strike=1.0 (exact dyadic 4*spot = m*strike = 5.0),
                //      vol={0..0}, z={0..0}, rate={d, -2*d, d, -q, 0.5}:
                //      Prefix j < 4 sums 1.25*(exp(+d)+exp(-d)+1+exp(-q)) = 5.0 + 1.25*(2^-116 + 0.5*q^2 + d^4/12 + ...)
                //      -> bk_sums[4] = -1.25*(2^-116 + 0.5*q^2 + d^4/12), giving
                //      drate[4] = exp(q - 0.5) * (-0.25 * (2^-116 + 0.5*q^2 + d^4/12)) (~-1.83e-36).
                //      Pre-rounded dm_hi*dm_hi drops 2^-116 and errs by ~440x!
                {
                  const double d_np = (1.0 + std::ldexp(1.0, -27)) * std::ldexp(1.0, -31);
                  const double q_np = d_np * d_np;
                  REQUIRE(q_np == (1.0 + std::ldexp(1.0, -26)) * std::ldexp(1.0, -62),
                          "NC-03 non-power-of-two d^2 pre-rounding sanity failed");
                  const double d2_lo = std::ldexp(1.0, -116);
                  const double d4_12 = (q_np * q_np) / 12.0;
                  const double ref_dr4 = std::exp(q_np - 0.5) * (-0.25 * (d2_lo + 0.5 * q_np * q_np + d4_12));
                  const double wrong_dr4 = std::exp(q_np - 0.5) * (-0.25 * (0.5 * q_np * q_np + d4_12));
                  REQUIRE(std::fabs(ref_dr4) > 100.0 * std::fabs(wrong_dr4),
                          "NC-03 quadratic residual separation sanity failed");
                  const double z5_0[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                  double dra_4 = 0.0, drn_4 = 0.0;
                  bool act_a = false, act_n = false;
                  MoneynessBranch br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  ObsLoopKind lk_a = ObsLoopKind::None, lk_n = ObsLoopKind::None;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.25); sp.make_input();
                    std::vector<AD> vs(5, AD(0.0));
                    std::vector<AD> rs = {AD(d_np), AD(-2.0 * d_np), AD(d_np), AD(-q_np), AD(0.5)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 5.0);
                    AD py;
                    { CertBranchProbeGuard g(&br_a, &ct_a, &lk_a); py = qc::mc::path_payoff(st, z5_0, 1.0); }
                    act_a = py.active();
                    if (act_a) { py.adjoint() = 1.0; t.propagate_all(); dra_4 = rs[4].adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.25); sp.make_input();
                    std::vector<NV> vs(5, NV(0.0));
                    std::vector<NV> rs = {NV(d_np), NV(-2.0 * d_np), NV(d_np), NV(-q_np), NV(0.5)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 5.0);
                    NV py;
                    { CertBranchProbeGuard g(&br_n, &ct_n, &lk_n); py = qc::mc::path_payoff(st, z5_0, 1.0); }
                    act_n = py.active();
                    if (act_n) { py.adjoint() = 1.0; t.propagate_all(); drn_4 = rs[4].adjoint(); }
                  }
                  CHECK(act_a && act_n &&
                        std::fabs(dra_4 - ref_dr4) <= 1e-10 * std::fabs(ref_dr4) &&
                        std::fabs(drn_4 - ref_dr4) <= 1e-10 * std::fabs(ref_dr4) &&
                        br_a == MoneynessBranch::ExtremeNearTie && br_n == MoneynessBranch::ExtremeNearTie &&
                        ct_a == MoneynessCert::CertifiedITM && ct_n == MoneynessCert::CertifiedITM &&
                        lk_a == ObsLoopKind::Ordinary && lk_n == ObsLoopKind::Ordinary,
                        "NC-03 residual-preserving d^2 prefix drate[4] failed (dra4=%.17g drn4=%.17g ref=%.17g wrong=%.17g act=%d/%d br=%d/%d ct=%d/%d lk=%d/%d)",
                        dra_4, drn_4, ref_dr4, wrong_dr4, int(act_a), int(act_n),
                        int(br_a), int(br_n), int(ct_a), int(ct_n), int(lk_a), int(lk_n));
                }

                // (2e) Degree-6 adaptive prefix-cancellation rate-Greek control:
                //      m=T=8 (dt=1), spot=8, strike=7, vol={0..0}, z={0..0}, d=3*2^-34, q=d^2=9*2^-68,
                //      h=-7*d^4/12=-189*2^-138 (all exact binary64!), rate={d,-2*d,d,-q,q,h,-h,0}.
                //      First 7 cumulative rates = {d,-d,0,-q,0,h,0}; linear, quadratic, and quartic terms
                //      cancel identically, leaving leading degree-6 Taylor approximation
                //      ref_dr7 = +59*d^6/360 = (43011/360)*2^-204. Expanding all 7 composite arguments in
                //      powers of d, the order-8 terms are d^8/24 (from exp(-q)), 49*d^8/288 (from exp(h)),
                //      and 2*d^8/8! (from exp(d)+exp(-d)), summing to (1/24 + 49/288 + 1/20160)*d^8
                //      < 0.212*d^8, with all order >= 10 terms contributing < 0.008*d^8; hence the total
                //      omitted remainder is bounded by 0.22*d^8 < 4.5e-20 * ref_dr7 << 1e-12 * ref_dr7,
                //      justifying the 1e-12 relative tolerance while fixed degree-4 Taylor errs by 1.69%.
                {
                  const double d6 = 3.0 * std::ldexp(1.0, -34);
                  const double q6 = d6 * d6;                        // exact 9 * 2^-68
                  const double h6 = -189.0 * std::ldexp(1.0, -138); // exact -7 * d^4 / 12
                  REQUIRE(q6 == 9.0 * std::ldexp(1.0, -68), "NC-03 deg-6 q exactness sanity failed");
                  const double ref_dr7 = (43011.0 / 360.0) * std::ldexp(1.0, -204);
                  const double wrong_deg4 = (729.0 / 6.0) * std::ldexp(1.0, -204);
                  REQUIRE(std::fabs(wrong_deg4 - ref_dr7) > 0.01 * ref_dr7, "NC-03 deg-6 separation sanity failed");
                  const double z8_0[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                  double dra_7 = 0.0, drn_7 = 0.0;
                  bool act_a = false, act_n = false;
                  MoneynessBranch br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  ObsLoopKind lk_a = ObsLoopKind::None, lk_n = ObsLoopKind::None;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(8.0); sp.make_input();
                    std::vector<AD> vs(8, AD(0.0));
                    std::vector<AD> rs = {AD(d6), AD(-2.0 * d6), AD(d6), AD(-q6), AD(q6), AD(h6), AD(-h6), AD(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 8.0);
                    AD py;
                    { CertBranchProbeGuard g(&br_a, &ct_a, &lk_a); py = qc::mc::path_payoff(st, z8_0, 7.0); }
                    act_a = py.active();
                    if (act_a) { py.adjoint() = 1.0; t.propagate_all(); dra_7 = rs[7].adjoint(); }
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(8.0); sp.make_input();
                    std::vector<NV> vs(8, NV(0.0));
                    std::vector<NV> rs = {NV(d6), NV(-2.0 * d6), NV(d6), NV(-q6), NV(q6), NV(h6), NV(-h6), NV(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 8.0);
                    NV py;
                    { CertBranchProbeGuard g(&br_n, &ct_n, &lk_n); py = qc::mc::path_payoff(st, z8_0, 7.0); }
                    act_n = py.active();
                    if (act_n) { py.adjoint() = 1.0; t.propagate_all(); drn_7 = rs[7].adjoint(); }
                  }
                  CHECK(act_a && act_n &&
                        std::fabs(dra_7 - ref_dr7) <= 1e-12 * ref_dr7 &&
                        std::fabs(drn_7 - ref_dr7) <= 1e-12 * ref_dr7 &&
                        br_a == MoneynessBranch::ExtremeNearTie && br_n == MoneynessBranch::ExtremeNearTie &&
                        ct_a == MoneynessCert::CertifiedITM && ct_n == MoneynessCert::CertifiedITM &&
                        lk_a == ObsLoopKind::Ordinary && lk_n == ObsLoopKind::Ordinary,
                        "NC-03 degree-6 adaptive prefix drate[7] failed (dra7=%.17g drn7=%.17g ref=%.17g wrong=%.17g act=%d/%d br=%d/%d ct=%d/%d lk=%d/%d)",
                        dra_7, drn_7, ref_dr7, wrong_deg4, int(act_a), int(act_n),
                        int(br_a), int(br_n), int(ct_a), int(ct_n), int(lk_a), int(lk_n));
                }

                // (2f) Uncertified rate-sensitivity fail-closed control:
                //      m=2, T=2, spot=1.5, strike=1.5, vol={2^-28, 0}, z={(kLn2_1 + 2^-57)*2^28, 0}, rate={kLn2_0, 0}.
                //      Payoff is unambiguously ITM (1.5 - 0.75 = 0.75), while prefix bk_sums[1] = 2*1.5 - 1.5*exp(ln(2) - O(2^-111))
                //      cancels inside dd_exp error bound (~2^-98) -> must fail closed with std::overflow_error
                //      ("rate sensitivity could not be certified") and RAII tape rollback on BOTH AD and naive::Var!
                {
                  constexpr double kL2_0 = 0x1.62e42fefa39efp-1;
                  constexpr double kL2_1 = 0x1.abc9e3b39803fp-56;
                  const double v_ur = std::ldexp(1.0, -28);
                  const double z_ur[2] = {(kL2_1 + std::ldexp(1.0, -57)) * std::ldexp(1.0, 28), 0.0};
                  bool th_a = false, th_n = false, rb_a = false, rb_n = false;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.5); sp.make_input();
                    std::vector<AD> vs = {AD(v_ur), AD(0.0)}, rs = {AD(kL2_0), AD(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 2.0);
                    sp.adjoint() = 3.25;
                    const TapeSnap sb = snap(t);
                    qc::aad::Tape::RewindCapProbe rp1{}, rp2{};
                    qc::aad::Tape::rewind_cap_probe() = &rp1;
                    th_a = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z_ur, 1.5); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa = snap(t);
                    qc::aad::Tape::rewind_cap_probe() = &rp2;
                    const bool th_a2 = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z_ur, 1.5); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa2 = snap(t);
                    rb_a = th_a2 && rp1.fired && rp2.fired &&
                           rp1.after == rp1.before && sa.caps == rp1.after &&
                           rp2.before == rp1.after && rp2.after == rp2.before && sa2.caps == sa.caps &&
                           sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                           sa.ids == sb.ids && sa.adj == sb.adj && sp.adjoint() == 3.25 && sa2 == sa;
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.5); sp.make_input();
                    std::vector<NV> vs = {NV(v_ur), NV(0.0)}, rs = {NV(kL2_0), NV(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 2.0);
                    sp.adjoint() = 3.25;
                    const TapeSnap sb = snap(t);
                    qc::aad::Tape::RewindCapProbe rp1{}, rp2{};
                    qc::aad::Tape::rewind_cap_probe() = &rp1;
                    th_n = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z_ur, 1.5); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa = snap(t);
                    qc::aad::Tape::rewind_cap_probe() = &rp2;
                    const bool th_n2 = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z_ur, 1.5); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa2 = snap(t);
                    rb_n = th_n2 && rp1.fired && rp2.fired &&
                           rp1.after == rp1.before && sa.caps == rp1.after &&
                           rp2.before == rp1.after && rp2.after == rp2.before && sa2.caps == sa.caps &&
                           sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                           sa.ids == sb.ids && sa.adj == sb.adj && sp.adjoint() == 3.25 && sa2 == sa;
                  }
                  CHECK(th_a && th_n && rb_a && rb_n,
                        "NC-03 UncertifiedRateGreek fail-closed control failed (th=%d/%d rb=%d/%d)",
                        int(th_a), int(th_n), int(rb_a), int(rb_n));
                }

                // (2f2) Adaptive Taylor refinement to degree 12 control:
                //       d = 3*2^-32 (e_d = -30), 5 paired expm1 limbs cancelling S = exp(d)+exp(-d)-2
                //       down to ~2^-347 (past degree-8 remainder ~2^-288, inside degree-12 remainder ~2^-423).
                //       m=14, T=14 (dt=1), spot=14, strike=13 -> drate[13] = 2.5114471510100982e-105.
                {
                  constexpr double d12 = 0x1.8000000000000p-31;
                  constexpr double l12[5] = {
                      -0x1.2000000000000p-61, -0x1.7a00000000000p-123, 0x1.dde6666666666p-186,
                      0x1.942b9e4924925p-240, -0x1.b6daf2b423d71p-294,
                  };
                  std::vector<double> r12_d = {d12, -2.0 * d12, d12};
                  for (double lk : l12) {
                    r12_d.push_back(lk);
                    r12_d.push_back(-lk);
                  }
                  r12_d.push_back(0.0);  // m = 14
                  const std::vector<double> z12(14, 0.0);
                  constexpr double ref_dr13 = 2.5114471510100982e-105;
                  int deg_a = 0, deg_n = 0;
                  double dra_13 = 0.0, drn_13 = 0.0;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(14.0); sp.make_input();
                    std::vector<AD> vs(14, AD(0.0)), rs;
                    for (auto& x : vs) { x.make_input(); }
                    for (double rv : r12_d) { rs.emplace_back(rv); rs.back().make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 14.0);
                    qc::mc::detail::tie_taylor_deg_probe = &deg_a;
                    AD pay = qc::mc::path_payoff(st, z12, 13.0);
                    qc::mc::detail::tie_taylor_deg_probe = nullptr;
                    if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                    dra_13 = rs[13].adjoint();
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(14.0); sp.make_input();
                    std::vector<NV> vs(14, NV(0.0)), rs;
                    for (auto& x : vs) { x.make_input(); }
                    for (double rv : r12_d) { rs.emplace_back(rv); rs.back().make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 14.0);
                    qc::mc::detail::tie_taylor_deg_probe = &deg_n;
                    NV pay = qc::mc::path_payoff(st, z12, 13.0);
                    qc::mc::detail::tie_taylor_deg_probe = nullptr;
                    if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                    drn_13 = rs[13].adjoint();
                  }
                  CHECK(deg_a == 12 && deg_n == 12 &&
                        std::fabs(dra_13 - ref_dr13) <= 1e-12 * std::fabs(ref_dr13) &&
                        std::fabs(drn_13 - ref_dr13) <= 1e-12 * std::fabs(ref_dr13),
                        "NC-03 degree-12 adaptive refinement failed (deg=%d/%d dr13=%.17g/%.17g want=%.17g)",
                        deg_a, deg_n, dra_13, drn_13, ref_dr13);
                }

                // (2f3) Tiny-delta degree-16 exhaustion fail-closed UncertifiedRateGreek control:
                //       d = 3*2^-32, 10 paired expm1 limbs cancelling down to ~2^-619 (past degree-16
                //       remainder ~2^-561) with spot=24*2^600, strike=23*2^600 -> must refine to degree 16,
                //       throw std::overflow_error("rate sensitivity could not be certified"), and roll back!
                {
                  constexpr double d16 = 0x1.8000000000000p-31;
                  constexpr double l16[10] = {
                      -0x1.2000000000000p-61, -0x1.7a00000000000p-123, 0x1.dde6666666666p-186,
                      0x1.942b9e4924925p-240, -0x1.b6daf2b423d71p-294, 0x1.70a3d968e0464p-348,
                      0x1.5ad48660d64f0p-402, 0x1.429dd8e09c957p-456, -0x1.0fd3e973f70b7p-511,
                      0x1.b811855175384p-565,
                  };
                  std::vector<double> r16_d = {d16, -2.0 * d16, d16};
                  for (double lk : l16) {
                    r16_d.push_back(lk);
                    r16_d.push_back(-lk);
                  }
                  r16_d.push_back(0.0);  // m = 24
                  const std::vector<double> z16(24, 0.0);
                  const double sp16 = std::ldexp(24.0, 600);
                  const double k16 = std::ldexp(23.0, 600);
                  int deg_a = 0, deg_n = 0;
                  bool th_a = false, th_n = false, rb_a = false, rb_n = false;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(sp16); sp.make_input();
                    std::vector<AD> vs(24, AD(0.0)), rs;
                    for (auto& x : vs) { x.make_input(); }
                    for (double rv : r16_d) { rs.emplace_back(rv); rs.back().make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 24.0);
                    sp.adjoint() = 3.25;
                    const TapeSnap sb = snap(t);
                    qc::aad::Tape::RewindCapProbe rp1{}, rp2{};
                    qc::aad::Tape::rewind_cap_probe() = &rp1;
                    qc::mc::detail::tie_taylor_deg_probe = &deg_a;
                    th_a = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z16, k16); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::mc::detail::tie_taylor_deg_probe = nullptr;
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa = snap(t);
                    qc::aad::Tape::rewind_cap_probe() = &rp2;
                    const bool th_a2 = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z16, k16); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa2 = snap(t);
                    rb_a = th_a2 && rp1.fired && rp2.fired &&
                           rp1.after == rp1.before && sa.caps == rp1.after &&
                           rp2.before == rp1.after && rp2.after == rp2.before && sa2.caps == sa.caps &&
                           sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                           sa.ids == sb.ids && sa.adj == sb.adj && sp.adjoint() == 3.25 && sa2 == sa;
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(sp16); sp.make_input();
                    std::vector<NV> vs(24, NV(0.0)), rs;
                    for (auto& x : vs) { x.make_input(); }
                    for (double rv : r16_d) { rs.emplace_back(rv); rs.back().make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 24.0);
                    sp.adjoint() = 3.25;
                    const TapeSnap sb = snap(t);
                    qc::aad::Tape::RewindCapProbe rp1{}, rp2{};
                    qc::aad::Tape::rewind_cap_probe() = &rp1;
                    qc::mc::detail::tie_taylor_deg_probe = &deg_n;
                    th_n = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z16, k16); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::mc::detail::tie_taylor_deg_probe = nullptr;
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa = snap(t);
                    qc::aad::Tape::rewind_cap_probe() = &rp2;
                    const bool th_n2 = throws_ex_exact_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(st, z16, k16); },
                        "mc_asian: rate sensitivity could not be certified");
                    qc::aad::Tape::rewind_cap_probe() = nullptr;
                    const TapeSnap sa2 = snap(t);
                    rb_n = th_n2 && rp1.fired && rp2.fired &&
                           rp1.after == rp1.before && sa.caps == rp1.after &&
                           rp2.before == rp1.after && rp2.after == rp2.before && sa2.caps == sa.caps &&
                           sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                           sa.ids == sb.ids && sa.adj == sb.adj && sp.adjoint() == 3.25 && sa2 == sa;
                  }
                  CHECK(deg_a == 16 && deg_n == 16 && th_a && th_n && rb_a && rb_n,
                        "NC-03 degree-16 tiny-delta UncertifiedRateGreek control failed (deg=%d/%d th=%d/%d rb=%d/%d)",
                        deg_a, deg_n, int(th_a), int(th_n), int(rb_a), int(rb_n));
                }

                // (2f4) Per-prefix omitted-observation error-bound enclosure control:
                //       m=3, T=3 (dt=1), spot=3.0, strike=1.0, vol={0, 70, 1}, z={0, 0, 2451}, rate={0, 0, 0}.
                //       obs_0 = 3.0 cancels m*K = 3.0; obs_1 has arg_1 = -2450 + ln(3) <= -2400 (omitted!),
                //       while obs_2 = 3*exp(0.5) makes the payoff ITM. Per-prefix bounds MUST keep prefixes
                //       0 and 1 at the sentinel INT64_MIN while prefix 2 encloses exp(-2450 + ln(3)).
                {
                  constexpr int64_t kSent = std::numeric_limits<int64_t>::min();
                  const double z_om[3] = {0.0, 0.0, 2451.0};
                  std::vector<int64_t> tub_a, tub_n;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(3.0); sp.make_input();
                    std::vector<AD> vs = {AD(0.0), AD(70.0), AD(1.0)}, rs = {AD(0.0), AD(0.0), AD(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 3.0);
                    qc::mc::detail::bk_tail_exp_ub_probe = &tub_a;
                    AD pay = qc::mc::path_payoff(st, z_om, 1.0);
                    qc::mc::detail::bk_tail_exp_ub_probe = nullptr;
                    REQUIRE(pay.value() > 0.0, "NC-03 omitted-obs control AD payoff not positive");
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(3.0); sp.make_input();
                    std::vector<NV> vs = {NV(0.0), NV(70.0), NV(1.0)}, rs = {NV(0.0), NV(0.0), NV(0.0)};
                    for (auto& x : vs) { x.make_input(); }
                    for (auto& x : rs) { x.make_input(); }
                    const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 3.0);
                    qc::mc::detail::bk_tail_exp_ub_probe = &tub_n;
                    NV pay = qc::mc::path_payoff(st, z_om, 1.0);
                    qc::mc::detail::bk_tail_exp_ub_probe = nullptr;
                    REQUIRE(pay.v > 0.0, "NC-03 omitted-obs control NV payoff not positive");
                  }
                  const int64_t true_exp_ceil = static_cast<int64_t>(std::ceil((-2450.0 + std::log(3.0)) / std::numbers::ln2));
                  CHECK(tub_a.size() == 3 && tub_n.size() == 3 &&
                        tub_a[0] == kSent && tub_a[1] == kSent &&
                        tub_n[0] == kSent && tub_n[1] == kSent &&
                        tub_a[2] >= true_exp_ceil && tub_a[2] <= true_exp_ceil + 6 &&
                        tub_n[2] >= true_exp_ceil && tub_n[2] <= true_exp_ceil + 6,
                        "NC-03 per-prefix omitted-observation bound check failed (size=%zu/%zu tub2=%lld/%lld want>=%lld)",
                        tub_a.size(), tub_n.size(),
                        tub_a.size() == 3 ? static_cast<long long>(tub_a[2]) : 0LL,
                        tub_n.size() == 3 ? static_cast<long long>(tub_n[2]) : 0LL,
                        static_cast<long long>(true_exp_ceil));
                }

                // (2f5) Direct production rate-prefix certification-gate controls (`detail::certify_rate_prefix`):
                //       directly exercises the omitted-tail certification decision across EVERY threshold boundary
                //       (sentinel pass, relative-fail + absolute-pass, relative-pass + absolute-fail,
                //       relative-fail + absolute-fail -> UncertifiedRateGreek for both zero and nonzero bk_sum,
                //       non-finite neg_tr_tie -> UncertifiedRateGreek, and bk_uncert != 0 -> UncertifiedRateGreek)
                //       so deleting or weakening the tail-rejection check fails immediately!
                {
                  using PS = qc::mc::detail::PayoffStatus;
                  constexpr int64_t kSent = std::numeric_limits<int64_t>::min();
                  qc::mc::detail::ExactSum zero_sum, zero_err, small_sum, large_sum;
                  small_sum.add(24.0 * std::ldexp(1.0, -500));  // scaled by 24 -> unscaled ~2^-500
                  large_sum.add(24.0 * std::ldexp(1.0, -400));  // scaled by 24 -> unscaled ~2^-400
                  int e_sc = 0, e_m = 0;
                  (void)std::frexp(24.0, &e_sc);
                  (void)std::frexp(3.0, &e_m);
                  // 1. Sentinel INT64_MIN + zero err -> Ok
                  const PS st_sent = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, kSent, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 2. Zero bk_sum (relative fail) + tail_exp_ub = -500, e_k_disc = 0, e_dt = 0, q_dt = 1.0 (e_q = 1):
                  //    abs_tail_e = -500 + 0 + 0 + 1 + 0 + 2 = -497 >= -1075 -> UncertifiedRateGreek!
                  const PS st_zero_fail = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -500, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 3. Exact relative-comparison boundary on small_sum (e_val_unscaled = -500, e_m = 2 ->
                  //    threshold is tail + 2 > -524, i.e. tail > -526):
                  //    tail = -526 MUST return Ok (equality), tail = -525 MUST return UncertifiedRateGreek!
                  const PS st_rel_eq_ok = qc::mc::detail::certify_rate_prefix(
                      small_sum, zero_err, 0u, -526, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  const PS st_rel_gt_fail = qc::mc::detail::certify_rate_prefix(
                      small_sum, zero_err, 0u, -525, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 4. Nonzero bk_sum (~2^-400) + tail_exp_ub = -510: -510 + 2 = -508 <= -400 - 24 = -424 (relative PASS!) -> Ok
                  const PS st_rel_pass = qc::mc::detail::certify_rate_prefix(
                      large_sum, zero_err, 0u, -510, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 5. Zero bk_sum (relative fail) + tail_exp_ub = -1079 -> abs_tail_e = -1079 + 1 + 2 = -1076 < -1075 -> Ok
                  const PS st_abs_pass = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -1079, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 6. Exact boundary tail_exp_ub = -1078 -> abs_tail_e = -1078 + 1 + 2 = -1075 >= -1075 -> UncertifiedRateGreek!
                  const PS st_abs_edge = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -1078, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  // 7. Non-finite neg_tr_tie (+inf, -inf, NaN) with zero bracket -> ALL MUST fail via !std::isfinite(abs_tail_e)!
                  const PS st_nf_pos = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -3500, e_sc, e_m, 3, 0, 0, 1.0, 24.0, std::numeric_limits<double>::infinity());
                  const PS st_nf_neg = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -3500, e_sc, e_m, 3, 0, 0, 1.0, 24.0, -std::numeric_limits<double>::infinity());
                  const PS st_nf_nan = qc::mc::detail::certify_rate_prefix(
                      zero_sum, zero_err, 0u, -3500, e_sc, e_m, 3, 0, 0, 1.0, 24.0, std::numeric_limits<double>::quiet_NaN());
                  // 8. bk_uncert != 0 -> UncertifiedRateGreek!
                  const PS st_uncert_fail = qc::mc::detail::certify_rate_prefix(
                      large_sum, zero_err, 1u, kSent, e_sc, e_m, 3, 0, 0, 1.0, 24.0, 0.0);
                  CHECK(st_sent == PS::Ok &&
                        st_zero_fail == PS::UncertifiedRateGreek &&
                        st_rel_eq_ok == PS::Ok &&
                        st_rel_gt_fail == PS::UncertifiedRateGreek &&
                        st_rel_pass == PS::Ok &&
                        st_abs_pass == PS::Ok &&
                        st_abs_edge == PS::UncertifiedRateGreek &&
                        st_nf_pos == PS::UncertifiedRateGreek &&
                        st_nf_neg == PS::UncertifiedRateGreek &&
                        st_nf_nan == PS::UncertifiedRateGreek &&
                        st_uncert_fail == PS::UncertifiedRateGreek,
                        "NC-03 certify_rate_prefix omitted-tail gate failed (%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d)",
                        int(st_sent), int(st_zero_fail), int(st_rel_eq_ok), int(st_rel_gt_fail), int(st_rel_pass),
                        int(st_abs_pass), int(st_abs_edge), int(st_nf_pos), int(st_nf_neg), int(st_nf_nan),
                        int(st_uncert_fail));
                }

                // (2g) Recovered-vega diffusion-coefficient consistency control (`sdt * (z - vol * sdt)`):
                //      T=2, m=1, vol={1}, rate={0}, spot=2^-950, strike=0 (selects ExtremeObs bridged vega).
                //      Stored sdt = fl(sqrt(2)) has sdt^2 != 2 by ~0.5 ULP; primal exponent is (vol*sdt)*z - 0.5*(vol*sdt)^2,
                //      so exact d/d(vol) is EXACT 0.0 at z == sdt, strictly positive at nextafter(sdt,+inf),
                //      and strictly negative at nextafter(sdt,-inf) across BOTH AD and naive::Var!
                {
                  const double sp_v = std::ldexp(1.0, -950);
                  const double sdt2 = std::sqrt(2.0);
                  const double z_hi = std::nextafter(sdt2, std::numeric_limits<double>::infinity());
                  const double z_lo = std::nextafter(sdt2, -std::numeric_limits<double>::infinity());
                  const double dz_hi = z_hi - sdt2;
                  const double dz_lo = z_lo - sdt2;
                  const double ref_hi = sp_v * std::exp(sdt2 * z_hi - 0.5 * sdt2 * sdt2) * sdt2 * dz_hi;
                  const double ref_lo = sp_v * std::exp(sdt2 * z_lo - 0.5 * sdt2 * sdt2) * sdt2 * dz_lo;
                  auto eval_vega = [&](double z_in, double& va, double& vn, ObsLoopKind& lka, ObsLoopKind& lkn) {
                    const double zv[1] = {z_in};
                    {
                      qc::aad::Tape t; qc::aad::UseTape u(t);
                      AD sp(sp_v), v0(1.0), r0(0.0); sp.make_input(); v0.make_input(); r0.make_input();
                      const auto st = qc::mc::make_setup<AD>(sp, {v0}, {r0}, 2.0);
                      AD py;
                      { CertBranchProbeGuard g(nullptr, nullptr, &lka); py = qc::mc::path_payoff(st, zv, 0.0); }
                      py.adjoint() = 1.0; t.propagate_all(); va = v0.adjoint();
                    }
                    {
                      qc::aad::Tape t; qc::aad::UseTape u(t);
                      NV sp(sp_v), v0(1.0), r0(0.0); sp.make_input(); v0.make_input(); r0.make_input();
                      const auto st = qc::mc::make_setup<NV>(sp, {v0}, {r0}, 2.0);
                      NV py;
                      { CertBranchProbeGuard g(nullptr, nullptr, &lkn); py = qc::mc::path_payoff(st, zv, 0.0); }
                      py.adjoint() = 1.0; t.propagate_all(); vn = v0.adjoint();
                    }
                  };
                  double va0 = -1.0, vn0 = -1.0, vahi = 0.0, vnhi = 0.0, valo = 0.0, vnlo = 0.0;
                  ObsLoopKind la0 = ObsLoopKind::None, ln0 = ObsLoopKind::None;
                  ObsLoopKind lahi = ObsLoopKind::None, lnhi = ObsLoopKind::None;
                  ObsLoopKind lalo = ObsLoopKind::None, lnlo = ObsLoopKind::None;
                  eval_vega(sdt2, va0, vn0, la0, ln0);
                  eval_vega(z_hi, vahi, vnhi, lahi, lnhi);
                  eval_vega(z_lo, valo, vnlo, lalo, lnlo);
                  CHECK(la0 == ObsLoopKind::ExtremeObs && ln0 == ObsLoopKind::ExtremeObs &&
                        lahi == ObsLoopKind::ExtremeObs && lnhi == ObsLoopKind::ExtremeObs &&
                        lalo == ObsLoopKind::ExtremeObs && lnlo == ObsLoopKind::ExtremeObs &&
                        va0 == 0.0 && vn0 == 0.0 &&
                        vahi > 0.0 && vnhi > 0.0 && valo < 0.0 && vnlo < 0.0 &&
                        std::fabs(vahi - ref_hi) <= 1e-12 * std::fabs(ref_hi) &&
                        std::fabs(vnhi - ref_hi) <= 1e-12 * std::fabs(ref_hi) &&
                        std::fabs(valo - ref_lo) <= 1e-12 * std::fabs(ref_lo) &&
                        std::fabs(vnlo - ref_lo) <= 1e-12 * std::fabs(ref_lo),
                        "NC-03 bridged-vega sdt*(z-vol*sdt) zero-crossing failed (v0=%.17g/%.17g vhi=%.17g/%.17g ref=%.17g vlo=%.17g/%.17g ref=%.17g lk=%d/%d)",
                        va0, vn0, vahi, vnhi, ref_hi, valo, vnlo, ref_lo, int(la0), int(ln0));
                }

                // (3) Manual Setup (empty vol & rate vectors) separate-suffix ExactSum control:
                //     spot=strike=1, total_rate=2^-60, rem_rate={1, 0}, diff={1, 1}, vdrift={-0.5, -0.5}, z={1.5, -0.5}.
                //     Both discounted observation exponents are exact 0 -> true payoff = -expm1(-2^-60) > 0, delta = 1.0!
                {
                  const double r60 = std::ldexp(1.0, -60);
                  const double ref_m = -std::expm1(-r60);
                  const double z_man[2] = {1.5, -0.5};
                  qc::mc::Setup<double> sm_d;
                  sm_d.spot = 1.0; sm_d.total_rate = r60;
                  sm_d.rem_rate = {1.0, 0.0}; sm_d.diff = {1.0, 1.0}; sm_d.vdrift = {-0.5, -0.5};
                  const double pd_m = qc::mc::path_payoff(sm_d, z_man, 1.0);
                  double pa_m = 0.0, pn_m = 0.0, da_m = 0.0, dn_m = 0.0;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.0); sp.make_input();
                    qc::mc::Setup<AD> sm_a;
                    sm_a.spot = sp; sm_a.total_rate = AD(r60);
                    sm_a.rem_rate = {AD(1.0), AD(0.0)}; sm_a.diff = {AD(1.0), AD(1.0)}; sm_a.vdrift = {AD(-0.5), AD(-0.5)};
                    const AD py = qc::mc::path_payoff(sm_a, z_man, 1.0);
                    pa_m = py.value();
                    py.adjoint() = 1.0; t.propagate_all(); da_m = sp.adjoint();
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.0); sp.make_input();
                    qc::mc::Setup<NV> sm_n;
                    sm_n.spot = sp; sm_n.total_rate = NV(r60);
                    sm_n.rem_rate = {NV(1.0), NV(0.0)}; sm_n.diff = {NV(1.0), NV(1.0)}; sm_n.vdrift = {NV(-0.5), NV(-0.5)};
                    const NV py = qc::mc::path_payoff(sm_n, z_man, 1.0);
                    pn_m = py.v;
                    py.adjoint() = 1.0; t.propagate_all(); dn_m = sp.adjoint();
                  }
                  CHECK(pd_m > 0.0 && pa_m > 0.0 && pn_m > 0.0 &&
                        std::fabs(pd_m - ref_m) <= 1e-12 * ref_m &&
                        std::fabs(pa_m - ref_m) <= 1e-12 * ref_m &&
                        std::fabs(pn_m - ref_m) <= 1e-12 * ref_m &&
                        std::fabs(da_m - 1.0) <= 1e-12 && std::fabs(dn_m - 1.0) <= 1e-12,
                        "NC-03 manual Setup separate-suffix ExactSum failed (p=%.17g/%.17g/%.17g ref=%.17g d=%.17g/%.17g)",
                        pd_m, pa_m, pn_m, ref_m, da_m, dn_m);
                }

                // (4) Inconclusive moneyness-enclosure fail-closed control:
                //     m=1, T=1, spot=1, strike=2, vol={2^-28}, z={(kLn2_1 + 2^-57)*2^28}, rate={kLn2_0}:
                //     delta_0 = kLn2_0 + kLn2_1 = ln(2) - O(2^-111), inside dd_exp error bound (~2^-90) ->
                //     cert == MoneynessCert::Inconclusive -> throws std::overflow_error("payoff exercise sign could not be certified")
                //     across all 3 types with RAII tape rollback on both AD and naive::Var!
                {
                  constexpr double kL2_0 = 0x1.62e42fefa39efp-1;
                  constexpr double kL2_1 = 0x1.abc9e3b39803fp-56;
                  const double v_inc = std::ldexp(1.0, -28);
                  const double z_inc[1] = {(kL2_1 + std::ldexp(1.0, -57)) * std::ldexp(1.0, 28)};
                  MoneynessBranch br_d = MoneynessBranch::None, br_a = MoneynessBranch::None, br_n = MoneynessBranch::None;
                  MoneynessCert ct_d = MoneynessCert::NotApplicable, ct_a = MoneynessCert::NotApplicable, ct_n = MoneynessCert::NotApplicable;
                  const auto sd_inc = qc::mc::make_setup<double>(1.0, {v_inc}, {kL2_0}, 1.0);
                  bool th_d = false, th_a = false, th_n = false;
                  {
                    CertBranchProbeGuard g(&br_d, &ct_d);
                    th_d = throws_ex_msg<std::overflow_error>(
                        [&] { (void)qc::mc::path_payoff(sd_inc, z_inc, 2.0); },
                        "payoff exercise sign could not be certified");
                  }
                  bool rb_a = false, rb_n = false;
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    AD sp(1.0), v0(v_inc), r0(kL2_0); sp.make_input(); v0.make_input(); r0.make_input();
                    const auto st = qc::mc::make_setup<AD>(sp, {v0}, {r0}, 1.0);
                    const TapeSnap sb = snap(t);
                    {
                      CertBranchProbeGuard g(&br_a, &ct_a);
                      th_a = throws_ex_msg<std::overflow_error>(
                          [&] { (void)qc::mc::path_payoff(st, z_inc, 2.0); },
                          "payoff exercise sign could not be certified");
                    }
                    const TapeSnap sa = snap(t);
                    rb_a = (sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                            sa.ids == sb.ids && sa.adj == sb.adj);
                  }
                  {
                    qc::aad::Tape t; qc::aad::UseTape u(t);
                    NV sp(1.0), v0(v_inc), r0(kL2_0); sp.make_input(); v0.make_input(); r0.make_input();
                    const auto st = qc::mc::make_setup<NV>(sp, {v0}, {r0}, 1.0);
                    const TapeSnap sb = snap(t);
                    {
                      CertBranchProbeGuard g(&br_n, &ct_n);
                      th_n = throws_ex_msg<std::overflow_error>(
                          [&] { (void)qc::mc::path_payoff(st, z_inc, 2.0); },
                          "payoff exercise sign could not be certified");
                    }
                    const TapeSnap sa = snap(t);
                    rb_n = (sa.nodes == sb.nodes && sa.entries == sb.entries && sa.bytes == sb.bytes &&
                            sa.ids == sb.ids && sa.adj == sb.adj);
                  }
                  CHECK(th_d && th_a && th_n && rb_a && rb_n &&
                        br_d == MoneynessBranch::ExtremeNearTie && br_a == MoneynessBranch::ExtremeNearTie && br_n == MoneynessBranch::ExtremeNearTie &&
                        ct_d == MoneynessCert::Inconclusive && ct_a == MoneynessCert::Inconclusive && ct_n == MoneynessCert::Inconclusive,
                        "NC-03 Inconclusive moneyness fail-closed control failed (th=%d/%d/%d rb=%d/%d br=%d/%d/%d ct=%d/%d/%d)",
                        int(th_d), int(th_a), int(th_n), int(rb_a), int(rb_n),
                        int(br_d), int(br_a), int(br_n), int(ct_d), int(ct_a), int(ct_n));
                }

                // (5) Non-finite normal draw rejection (-inf, +inf, NaN) at public path_payoff boundary
                //     across all 3 types, on BOTH 1-step (z[0]) AND 2-step (finite z[0], bad last slot z[1]),
                //     leaving active TapeSnap (incl. allocated_bytes) untouched!
                {
                  const double bad_zs[3] = {
                      -std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN(),
                  };
                  const auto sd_nf1 = qc::mc::make_setup<double>(1.0, {1.0}, {0.0}, 1.0);
                  const auto sd_nf2 = qc::mc::make_setup<double>(1.0, {1.0, 1.0}, {0.0, 0.0}, 1.0);
                  for (int bi = 0; bi < 3; ++bi) {
                    const double zv1[1] = {bad_zs[bi]};
                    const double zv2[2] = {0.5, bad_zs[bi]};
                    CHECK(throws_ex_msg<std::invalid_argument>(
                              [&] { (void)qc::mc::path_payoff(sd_nf1, zv1, 0.0); },
                              "normal draws must be finite") &&
                              throws_ex_msg<std::invalid_argument>(
                                  [&] { (void)qc::mc::path_payoff(sd_nf2, zv2, 0.0); },
                                  "normal draws must be finite"),
                          "NC-03 non-finite draw[%d] (double, 1-step/2-step) not rejected", bi);
                    {
                      qc::aad::Tape t; qc::aad::UseTape u(t);
                      AD sp(1.0), v0(1.0), r0(0.0); sp.make_input(); v0.make_input(); r0.make_input();
                      const auto st1 = qc::mc::make_setup<AD>(sp, {v0}, {r0}, 1.0);
                      const TapeSnap sb1 = snap(t);
                      const bool th1 = throws_ex_msg<std::invalid_argument>(
                          [&] { (void)qc::mc::path_payoff(st1, zv1, 0.0); },
                          "normal draws must be finite");
                      const TapeSnap sa1 = snap(t);
                      std::vector<AD> v2 = {AD(1.0), AD(1.0)}, r2 = {AD(0.0), AD(0.0)};
                      for (auto& x : v2) { x.make_input(); }
                      for (auto& x : r2) { x.make_input(); }
                      const auto st2 = qc::mc::make_setup<AD>(sp, v2, r2, 1.0);
                      const TapeSnap sb2 = snap(t);
                      const bool th2 = throws_ex_msg<std::invalid_argument>(
                          [&] { (void)qc::mc::path_payoff(st2, zv2, 0.0); },
                          "normal draws must be finite");
                      const TapeSnap sa2 = snap(t);
                      CHECK(th1 && sa1 == sb1 && th2 && sa2 == sb2,
                            "NC-03 non-finite draw[%d] (AD, 1-step/2-step) failed rejection or mutated TapeSnap", bi);
                    }
                    {
                      qc::aad::Tape t; qc::aad::UseTape u(t);
                      NV sp(1.0), v0(1.0), r0(0.0); sp.make_input(); v0.make_input(); r0.make_input();
                      const auto st1 = qc::mc::make_setup<NV>(sp, {v0}, {r0}, 1.0);
                      const TapeSnap sb1 = snap(t);
                      const bool th1 = throws_ex_msg<std::invalid_argument>(
                          [&] { (void)qc::mc::path_payoff(st1, zv1, 0.0); },
                          "normal draws must be finite");
                      const TapeSnap sa1 = snap(t);
                      std::vector<NV> v2 = {NV(1.0), NV(1.0)}, r2 = {NV(0.0), NV(0.0)};
                      for (auto& x : v2) { x.make_input(); }
                      for (auto& x : r2) { x.make_input(); }
                      const auto st2 = qc::mc::make_setup<NV>(sp, v2, r2, 1.0);
                      const TapeSnap sb2 = snap(t);
                      const bool th2 = throws_ex_msg<std::invalid_argument>(
                          [&] { (void)qc::mc::path_payoff(st2, zv2, 0.0); },
                          "normal draws must be finite");
                      const TapeSnap sa2 = snap(t);
                      CHECK(th1 && sa1 == sb1 && th2 && sa2 == sb2,
                            "NC-03 non-finite draw[%d] (NV, 1-step/2-step) failed rejection or mutated TapeSnap", bi);
                    }
                  }
                }
              }

              // Mid-path exception-unwinding tape rollback control (bounded Tape capacity overflow):
              // Tape has room for setup PLUS 2 path nodes, NOT the full path.
              //   1. Seed a nonzero prefix adjoint so clearing adjoints cannot pass as preservation;
              //   2. Verify via monotone Tape node IDs (never rolled back by rewind()) that path_payoff
              //      ACTUALLY committed exactly `setup + 2` nodes before the 3rd-node overflow threw
              //      (proving rollback ran rather than a zero-node preflight throw);
              //   3. Verify TapeRollbackGuard restores nodes, entries, bytes, live IDs, and nonzero adjoints
              //      on BOTH AD and naive::Var!
              {
                const double z_cap[4] = {0.1, -0.2, 0.3, -0.1};
                size_t ad_setup_n = 0, ad_full_n = 0, nv_setup_n = 0, nv_full_n = 0;
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  AD sp(100.0); sp.make_input();
                  std::vector<AD> vs(4, AD(0.2)), rs(4, AD(0.03));
                  for (auto& x : vs) x.make_input();
                  for (auto& x : rs) x.make_input();
                  const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 1.0);
                  ad_setup_n = t.nodes();
                  (void)qc::mc::path_payoff(st, z_cap, 95.0);
                  ad_full_n = t.nodes();
                }
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  NV sp(100.0); sp.make_input();
                  std::vector<NV> vs(4, NV(0.2)), rs(4, NV(0.03));
                  for (auto& x : vs) x.make_input();
                  for (auto& x : rs) x.make_input();
                  const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 1.0);
                  nv_setup_n = t.nodes();
                  (void)qc::mc::path_payoff(st, z_cap, 95.0);
                  nv_full_n = t.nodes();
                }
                REQUIRE(ad_full_n > ad_setup_n + 2 && nv_full_n > nv_setup_n + 2,
                        "NC-03 mid-path capacity rollback preconditions invalid");
                {
                  qc::aad::Tape t(ad_setup_n + 2, qc::aad::Tape::kMaxEntries);
                  qc::aad::UseTape u(t);
                  AD sp(100.0); sp.make_input();
                  std::vector<AD> vs(4, AD(0.2)), rs(4, AD(0.03));
                  for (auto& x : vs) x.make_input();
                  for (auto& x : rs) x.make_input();
                  const auto st = qc::mc::make_setup<AD>(sp, vs, rs, 1.0);
                  t.adjoint(sp.node(), sp.id()) = 42.5;  // nonzero prefix adjoint must survive rollback
                  const TapeSnap sb = snap(t);
                  REQUIRE(!sb.ids.empty() && sb.adj[size_t(sp.node())] == 42.5,
                          "NC-03 AD rollback precondition: seeded adjoint missing");
                  const uint64_t last_setup_id = sb.ids.back();
                  const bool th = throws_ex<std::overflow_error>([&] { (void)qc::mc::path_payoff(st, z_cap, 95.0); });
                  const TapeSnap sa = snap(t);
                  AD probe(1.0); probe.make_input();  // succeeds in reclaimed slot; ID jump proves committed path nodes
                  const uint64_t committed_before_throw = probe.id() - last_setup_id - 1ull;
                  CHECK(th && committed_before_throw == 2ull &&
                        sa.nodes == sb.nodes && sa.entries == sb.entries &&
                        sa.bytes == sb.bytes && sa.ids == sb.ids && sa.adj == sb.adj &&
                        sa.adj[size_t(sp.node())] == 42.5,
                        "NC-03 mid-path exception-unwinding rollback (AD) failed (th=%d pre_n=%llu n=%zu/%zu adj=%.17g)",
                        int(th), static_cast<unsigned long long>(committed_before_throw),
                        sa.nodes, sb.nodes, sa.adj.empty() ? 0.0 : sa.adj[size_t(sp.node())]);
                }
                {
                  qc::aad::Tape t(nv_setup_n + 2, qc::aad::Tape::kMaxEntries);
                  qc::aad::UseTape u(t);
                  NV sp(100.0); sp.make_input();
                  std::vector<NV> vs(4, NV(0.2)), rs(4, NV(0.03));
                  for (auto& x : vs) x.make_input();
                  for (auto& x : rs) x.make_input();
                  const auto st = qc::mc::make_setup<NV>(sp, vs, rs, 1.0);
                  t.adjoint(sp.n, sp.id) = -17.25;  // nonzero prefix adjoint must survive rollback
                  const TapeSnap sb = snap(t);
                  REQUIRE(!sb.ids.empty() && sb.adj[size_t(sp.n)] == -17.25,
                          "NC-03 NV rollback precondition: seeded adjoint missing");
                  const uint64_t last_setup_id = sb.ids.back();
                  const bool th = throws_ex<std::overflow_error>([&] { (void)qc::mc::path_payoff(st, z_cap, 95.0); });
                  const TapeSnap sa = snap(t);
                  NV probe(1.0); probe.make_input();
                  const uint64_t committed_before_throw = probe.id - last_setup_id - 1ull;
                  CHECK(th && committed_before_throw == 2ull &&
                        sa.nodes == sb.nodes && sa.entries == sb.entries &&
                        sa.bytes == sb.bytes && sa.ids == sb.ids && sa.adj == sb.adj &&
                        sa.adj[size_t(sp.n)] == -17.25,
                        "NC-03 mid-path exception-unwinding rollback (NV) failed (th=%d pre_n=%llu n=%zu/%zu adj=%.17g)",
                        int(th), static_cast<unsigned long long>(committed_before_throw),
                        sa.nodes, sb.nodes, sa.adj.empty() ? 0.0 : sa.adj[size_t(sp.n)]);
                }
              }

              // Uncertified tail midpoint fail-closed control + off-midpoint companion:
              // m=2, T=2*2^-1000 (dt=2^-1000), strike=d, rate={6200*2^1000, 0} (total_rate=6200, strike_sub_log2~=-10018),
              // vol={d, 66*2^500}, z={0, 0}: obs 0 produces a below-(-3400) negative expm1 deviation (log2~=-4222,
              // has_sub_dev_neg=true, has_sub_dev_pos=false) and obs 1 is omitted (log2~=-4216, has_sub_pos=true).
              // Neither dominance shortcut fires, and eval_tail_pass hits dev_rel ~= +5796 > 2400 -> returns false ->
              // routes directly to resolve_uncertified_tail:
              //   (a) spot = d (exact midpoint d/2): MUST throw std::overflow_error("payoff rounding could not be certified")
              //       across double, AD, and NV with logical TapeSnap state unchanged on first failure and no
              //       further backing-capacity growth (`sa2 == sa1`) on repeat;
              //   (b) spot = 2*d (exact non-midpoint d, v_lo == v_hi == d): MUST succeed and return exact d.
              {
                const double t_uc = std::ldexp(2.0, -1000);
                const double r0_uc = 6200.0 * std::ldexp(1.0, 1000);
                const double v1_uc = 66.0 * std::ldexp(1.0, 500);
                const std::vector<double> v_uc = {kDenorm, v1_uc};
                const std::vector<double> r_uc = {r0_uc, 0.0};
                const auto s_uc_d = qc::mc::make_setup<double>(kDenorm, v_uc, r_uc, t_uc);
                CHECK(throws_ex_msg<std::overflow_error>(
                          [&] { (void)qc::mc::path_payoff(s_uc_d, z_sub, kDenorm); },
                          "payoff rounding could not be certified"),
                      "NC-03 uncertified midpoint tail (double) did not fail closed with UncertifiedRounding");
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  AD sp(kDenorm), v0(kDenorm), v1(v1_uc), r0(r0_uc), r1(0.0);
                  sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                  const auto s_uc_a = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, t_uc);
                  const TapeSnap sb1 = snap(t);
                  const bool th1 = throws_ex_msg<std::overflow_error>(
                      [&] { (void)qc::mc::path_payoff(s_uc_a, z_sub, kDenorm); },
                      "payoff rounding could not be certified");
                  const TapeSnap sa1 = snap(t);
                  const bool th2 = throws_ex_msg<std::overflow_error>(
                      [&] { (void)qc::mc::path_payoff(s_uc_a, z_sub, kDenorm); },
                      "payoff rounding could not be certified");
                  const TapeSnap sa2 = snap(t);
                  CHECK(th1 && th2 &&
                        sa1.nodes == sb1.nodes && sa1.entries == sb1.entries && sa1.bytes == sb1.bytes &&
                        sa1.ids == sb1.ids && sa1.adj == sb1.adj && sa2 == sa1,
                        "NC-03 uncertified midpoint tail (AD) failed throw or TapeSnap preservation");
                }
                {
                  qc::aad::Tape t; qc::aad::UseTape u(t);
                  NV sp(kDenorm), v0(kDenorm), v1(v1_uc), r0(r0_uc), r1(0.0);
                  sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                  const auto s_uc_n = qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, t_uc);
                  const TapeSnap sb1 = snap(t);
                  const bool th1 = throws_ex_msg<std::overflow_error>(
                      [&] { (void)qc::mc::path_payoff(s_uc_n, z_sub, kDenorm); },
                      "payoff rounding could not be certified");
                  const TapeSnap sa1 = snap(t);
                  const bool th2 = throws_ex_msg<std::overflow_error>(
                      [&] { (void)qc::mc::path_payoff(s_uc_n, z_sub, kDenorm); },
                      "payoff rounding could not be certified");
                  const TapeSnap sa2 = snap(t);
                  CHECK(th1 && th2 &&
                        sa1.nodes == sb1.nodes && sa1.entries == sb1.entries && sa1.bytes == sb1.bytes &&
                        sa1.ids == sb1.ids && sa1.adj == sb1.adj && sa2 == sa1,
                        "NC-03 uncertified midpoint tail (NV) failed throw or TapeSnap preservation");
                }
                double pd_ok = -1.0, pa_ok = -1.0, pn_ok = -1.0;
                eval_3types(2.0 * kDenorm, v_uc, r_uc, t_uc, z_sub, kDenorm, pd_ok, pa_ok, pn_ok);
                CHECK(pd_ok == kDenorm && pa_ok == kDenorm && pn_ok == kDenorm,
                      "NC-03 uncertified tail non-midpoint companion failed (got %.17g/%.17g/%.17g want %.17g)",
                      pd_ok, pa_ok, pn_ok, kDenorm);
              }
            }

            // Finite ExactSum positive-overflowing total_rate vs zero-strike companion:
            // T=4, spot=3d, rate={DBL_MAX, 0} (exact total_r = 2*DBL_MAX), vol={0, 2^513}, z={0, 0}:
            //   - strike=d: obs_1 has log -2^1026 vs strike -2*DBL_MAX -> obs_1 < 2*disc_strike -> payoff < 1.5d -> d!
            //   - strike=0: obs_1 > 0 with no strike -> avg > 1.5d -> 2d!
            {
              const double v513 = std::ldexp(1.0, 513);
              double pd_f = -1.0, pa_f = -1.0, pn_f = -1.0;
              eval_3types(3.0 * kDenorm, {0.0, v513}, {std::numeric_limits<double>::max(), 0.0}, 4.0, z_sub, kDenorm, pd_f, pa_f, pn_f);
              CHECK(pd_f == kDenorm && pa_f == kDenorm && pn_f == kDenorm,
                    "NC-03 finite overflowing total_rate strike-vs-obs comparison failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_f, pa_f, pn_f, kDenorm);
              double pd_f0 = -1.0, pa_f0 = -1.0, pn_f0 = -1.0;
              eval_3types(3.0 * kDenorm, {0.0, v513}, {std::numeric_limits<double>::max(), 0.0}, 4.0, z_sub, 0.0, pd_f0, pa_f0, pn_f0);
              CHECK(pd_f0 == 2.0 * kDenorm && pa_f0 == 2.0 * kDenorm && pn_f0 == 2.0 * kDenorm,
                    "NC-03 finite overflowing total_rate zero-strike companion failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_f0, pa_f0, pn_f0, 2.0 * kDenorm);
            }

            // Four-step higher-order omitted-tail cancellation controls:
            // (1) a=2^-60, T=4, spot=2d, strike=d, rate={a, -2a, -2000, 4000}, vol={a, 0, 0, a}, z={0, 0, 0, a}:
            //     last obs = 2d (exact midpoint d/2); first two omitted obs sum to 4d*exp(-a^2/2)*cosh(a)
            //     = 4d*(1 - a^4/12 + ...) < 4d -> exact payoff < d/2 -> rounds to 0;
            // (2) Non-trivial midpoint companion spot=6d, strike=3d: retained obs_3/4 = 1.5d rounds to 2d
            //     WITHOUT omitted-tail comparison, MUST round to d WITH negative omitted-tail sign;
            // (3) Non-power-of-two exact TwoProd companion strike=(2^51+13)*d, spot=2*strike: kFact8*m_sp0
            //     would round up by 0.0078125 ULP and falsely overpower -a^4/12 if pre-rounded to double;
            //     exact payoff < (2^50+6.5)*d -> MUST round to (2^50+6)*d (NOT (2^50+7)*d)!
            {
              const double a60 = std::ldexp(1.0, -60);
              const double z4a[4] = {0.0, 0.0, 0.0, a60};
              double pd_4s = -1.0, pa_4s = -1.0, pn_4s = -1.0;
              eval_3types(2.0 * kDenorm, {a60, 0.0, 0.0, a60}, {a60, -2.0 * a60, -2000.0, 4000.0}, 4.0, z4a, kDenorm, pd_4s, pa_4s, pn_4s);
              CHECK(pd_4s == 0.0 && pa_4s == 0.0 && pn_4s == 0.0,
                    "NC-03 4-step higher-order omitted-tail cancellation (2d/d) failed (got %.17g/%.17g/%.17g want 0)",
                    pd_4s, pa_4s, pn_4s);

              double pd_6d = -1.0, pa_6d = -1.0, pn_6d = -1.0;
              eval_3types(6.0 * kDenorm, {a60, 0.0, 0.0, a60}, {a60, -2.0 * a60, -2000.0, 4000.0}, 4.0, z4a, 3.0 * kDenorm, pd_6d, pa_6d, pn_6d);
              CHECK(pd_6d == kDenorm && pa_6d == kDenorm && pn_6d == kDenorm,
                    "NC-03 4-step higher-order omitted-tail midpoint companion (6d/3d) failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_6d, pa_6d, pn_6d, kDenorm);

              const double k_npt = double((1ull << 51) + 13ull) * kDenorm;
              const double want_npt = double((1ull << 50) + 6ull) * kDenorm;
              double pd_np = -1.0, pa_np = -1.0, pn_np = -1.0;
              eval_3types(2.0 * k_npt, {a60, 0.0, 0.0, a60}, {a60, -2.0 * a60, -2000.0, 4000.0}, 4.0, z4a, k_npt, pd_np, pa_np, pn_np);
              CHECK(pd_np == want_npt && pa_np == want_npt && pn_np == want_npt,
                    "NC-03 4-step non-power-of-two exact TwoProd cancellation ((2^51+13)d) failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_np, pa_np, pn_np, want_npt);

              // Odd-side non-power-of-two midpoint companion: strike=(2^51+15)*d, spot=2*strike ->
              // retained midpoint (2^50+7.5)*d rounds UP to even (2^50+8)*d without tail certification,
              // MUST round DOWN to odd (2^50+7)*d WITH certified negative omitted-tail sign!
              const double k_npt_odd = double((1ull << 51) + 15ull) * kDenorm;
              const double want_npt_odd = double((1ull << 50) + 7ull) * kDenorm;
              double pd_npo = -1.0, pa_npo = -1.0, pn_npo = -1.0;
              eval_3types(2.0 * k_npt_odd, {a60, 0.0, 0.0, a60}, {a60, -2.0 * a60, -2000.0, 4000.0}, 4.0, z4a, k_npt_odd, pd_npo, pa_npo, pn_npo);
              CHECK(pd_npo == want_npt_odd && pa_npo == want_npt_odd && pn_npo == want_npt_odd,
                    "NC-03 4-step non-power-of-two odd-midpoint cancellation ((2^51+15)d) failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_npo, pa_npo, pn_npo, want_npt_odd);
            }

            // Below-(-3400) positive expm1(g) deviation dominating an omitted negative strike:
            // d=denorm_min(), spot=strike=d, dt=2^-1000, T=2*dt, rate={4000/dt, 0}, vol={d, DBL_MAX}, z={d, 0}.
            // Step 0 has g_0 = d^2*2^-500 - 0.5*d^2*2^-1000 ~= +2^-2648 -> d*expm1(g_0) ~= +2^-3722
            // (below -3400 cutoff), which overwhelms omitted strike 2*d*exp(-4000) ~= 2^-6844 -> exact
            // payoff > d/2 -> MUST round to d (NOT 0) across all 3 numeric types!
            {
              const double dt_s = std::ldexp(1.0, -1000);
              const double r0_s = 4000.0 / dt_s;
              const double z_ev[2] = {kDenorm, 0.0};
              double pd_ev = -1.0, pa_ev = -1.0, pn_ev = -1.0;
              eval_3types(kDenorm, {kDenorm, std::numeric_limits<double>::max()}, {r0_s, 0.0}, 2.0 * dt_s,
                          z_ev, kDenorm, pd_ev, pa_ev, pn_ev);
              CHECK(pd_ev == kDenorm && pa_ev == kDenorm && pn_ev == kDenorm,
                    "NC-03 below-3400 positive expm1 vs omitted strike failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_ev, pa_ev, pn_ev, kDenorm);
            }

            // Closely matched below-(-3400) zero-strike tail competition (common-scaled-frame check):
            // d=denorm_min(), dt=2^-1000, T=2*dt, spot=d, strike=0, rate={0,0}, vol={d, 64*2^500}:
            //   - z={0, -134/64}: obs_0 = d*exp(-2^-3149), obs_1 = d*exp(-2^-3149 - 2182).
            //     Since exp(-2182) ~= 2^-3147.96 > expm1(2^-3149) (within 1.1 bits!), avg > d/2 -> MUST round to d!
            //   - z={0, -136/64}: exp(-2184) ~= 2^-3150.85 < expm1(2^-3149) (within 1.9 bits!), avg < d/2 -> MUST round to 0!
            {
              const double dt_z0 = std::ldexp(1.0, -1000);
              const double v1_z0 = std::ldexp(64.0, 500);
              const double z_up[2] = {0.0, -134.0 / 64.0};
              const double z_dn[2] = {0.0, -136.0 / 64.0};
              double pd_zu = -1.0, pa_zu = -1.0, pn_zu = -1.0;
              eval_3types(kDenorm, {kDenorm, v1_z0}, {0.0, 0.0}, 2.0 * dt_z0, z_up, 0.0, pd_zu, pa_zu, pn_zu);
              CHECK(pd_zu == kDenorm && pa_zu == kDenorm && pn_zu == kDenorm,
                    "NC-03 zero-strike close below-3400 tail (z=-134/64 -> d) failed (got %.17g/%.17g/%.17g want %.17g)",
                    pd_zu, pa_zu, pn_zu, kDenorm);
              double pd_zd = -1.0, pa_zd = -1.0, pn_zd = -1.0;
              eval_3types(kDenorm, {kDenorm, v1_z0}, {0.0, 0.0}, 2.0 * dt_z0, z_dn, 0.0, pd_zd, pa_zd, pn_zd);
              CHECK(pd_zd == 0.0 && pa_zd == 0.0 && pn_zd == 0.0,
                    "NC-03 zero-strike close below-3400 tail (z=-136/64 -> 0) failed (got %.17g/%.17g/%.17g want 0)",
                    pd_zd, pa_zd, pn_zd);
            }
          }

          // Multi-scale tiny-rate prefix accumulation control (must NOT subtract rounded suffixes):
          // spot=strike=1, T=3, vol=0, rate={a, b, -2b} with b=2^-510:
          // exact payoff difference = 3*a + b^2 + 3*a*b - 1.5*a^2 + O(b^3).
          // For a = -2^-600, linear 3*a dominates +b^2 = 2^-1020 -> OTM (price == 0, delta == 0).
          // For a = +2^-600, ITM with price == 2^-600 and spot delta == 1.0 across both tapes.
          {
            const double b510 = std::ldexp(1.0, -510);
            const double a600 = std::ldexp(1.0, -600);
            const double z30[3] = {0.0, 0.0, 0.0};
            for (int sign_a : {-1, 1}) {
              const double a_val = double(sign_a) * a600;
              const double pd_ms = qc::mc::path_payoff(
                  qc::mc::make_setup<double>(1.0, {0.0, 0.0, 0.0}, {a_val, b510, -2.0 * b510}, 3.0), z30, 1.0);
              double pa_ms = -1.0, da_ms = -1.0, pn_ms = -1.0, dn_ms = -1.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(1.0), v0(0.0), v1(0.0), v2(0.0), r0(a_val), r1(b510), r2(-2.0 * b510);
                sp.make_input(); v0.make_input(); v1.make_input(); v2.make_input();
                r0.make_input(); r1.make_input(); r2.make_input();
                AD pay = qc::mc::path_payoff(
                    qc::mc::make_setup<AD>(sp, {v0, v1, v2}, {r0, r1, r2}, 3.0), z30, 1.0);
                pa_ms = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                da_ms = sp.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(1.0), v0(0.0), v1(0.0), v2(0.0), r0(a_val), r1(b510), r2(-2.0 * b510);
                sp.make_input(); v0.make_input(); v1.make_input(); v2.make_input();
                r0.make_input(); r1.make_input(); r2.make_input();
                NV pay = qc::mc::path_payoff(
                    qc::mc::make_setup<NV>(sp, {v0, v1, v2}, {r0, r1, r2}, 3.0), z30, 1.0);
                pn_ms = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                dn_ms = sp.adjoint();
              }
              if (sign_a < 0) {
                CHECK(pd_ms == 0.0 && pa_ms == 0.0 && pn_ms == 0.0 && da_ms == 0.0 && dn_ms == 0.0,
                      "NC-03 multi-scale tiny-rate OTM {a=-2^-600,b=2^-510,-2b} failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                      pd_ms, pa_ms, pn_ms, da_ms, dn_ms);
              } else {
                CHECK(pd_ms == a600 && pa_ms == a600 && pn_ms == a600 &&
                      std::fabs(da_ms - 1.0) <= 1e-12 && std::fabs(dn_ms - 1.0) <= 1e-12,
                      "NC-03 multi-scale tiny-rate ITM {a=+2^-600,b=2^-510,-2b} failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                      pd_ms, pa_ms, pn_ms, da_ms, dn_ms);
              }
            }
          }

          // Well-in-the-money call with cancelling rate partial: spot=2, strike=1, T=2, vol={0,0},
          // rate={a, 0} with a=2^-60. Payoff ~= 1 (NOT near-tie), yet drate[1] = exp(-a) - 1 = expm1(-a)
          // cancels to 0.0 on the ordinary tape graph. Both tapes MUST recover expm1(-a) to relative < 1e-12
          // with NO absolute tolerance floor.
          {
            const double a60 = std::ldexp(1.0, -60);
            const double z20[2] = {0.0, 0.0};
            const double want_r1 = std::expm1(-a60);
            REQUIRE(want_r1 < 0.0 && std::isfinite(want_r1), "NC-03 well-ITM rate partial oracle invalid");
            double r0a = 0.0, r1a = 0.0, da = 0.0, pa = 0.0;
            double r0n = 0.0, r1n = 0.0, dn = 0.0, pn = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z20, 1.0);
              pa = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da = sp.adjoint(); r0a = r0.adjoint(); r1a = r1.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z20, 1.0);
              pn = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn = sp.adjoint(); r0n = r0.adjoint(); r1n = r1.adjoint();
            }
            CHECK(std::fabs(pa - 1.0) <= 1e-12 && std::fabs(pn - 1.0) <= 1e-12 &&
                  std::fabs(da - 1.0) <= 1e-12 && std::fabs(dn - 1.0) <= 1e-12 &&
                  std::fabs(r0a - 1.0) <= 1e-12 && std::fabs(r0n - 1.0) <= 1e-12 &&
                  std::fabs(r1a - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                  std::fabs(r1n - want_r1) <= 1e-12 * std::fabs(want_r1),
                  "NC-03 well-ITM rate partial cancellation failed (r1=%.17g/%.17g want=%.17g r0=%.17g/%.17g)",
                  r1a, r1n, want_r1, r0a, r0n);

            // Empty-Setup::rate companion: clearing Setup::rate after make_setup MUST still recover
            // drate[1] == expm1(-2^-60) via verified construction provenance to <= 1e-12 relative error
            // (with NO absolute tolerance floor) on BOTH AD and naive::Var!
            {
              double cr1a = 0.0, cr1n = 0.0, cr0a = 0.0, cr0n = 0.0, cpa = 0.0, cpn = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.rate.clear();
                AD pay = qc::mc::path_payoff(st, z20, 1.0);
                cpa = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                cr0a = r0.adjoint(); cr1a = r1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.rate.clear();
                NV pay = qc::mc::path_payoff(st, z20, 1.0);
                cpn = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                cr0n = r0.adjoint(); cr1n = r1.adjoint();
              }
              CHECK(std::fabs(cpa - 1.0) <= 1e-12 && std::fabs(cpn - 1.0) <= 1e-12 &&
                    std::fabs(cr0a - 1.0) <= 1e-12 && std::fabs(cr0n - 1.0) <= 1e-12 &&
                    std::fabs(cr1a - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    std::fabs(cr1n - want_r1) <= 1e-12 * std::fabs(want_r1),
                    "NC-03 well-ITM empty-rate partial cancellation failed (r1=%.17g/%.17g want=%.17g r0=%.17g/%.17g)",
                    cr1a, cr1n, want_r1, cr0a, cr0n);
            }

            // Empty-Setup::vol companion: clearing optional Setup::vol after make_setup MUST still recover
            // the exact nonzero analytic rate Greek drate[1] == expm1(-2^-60) (AND active dvol via diff/vdrift)
            // on BOTH AD and naive::Var rather than falling back to cancelled avg - disc_strike!
            {
              double er0a = 0.0, er1a = 0.0, eda = 0.0, ev0a = 0.0;
              double er0n = 0.0, er1n = 0.0, edn = 0.0, ev0n = 0.0;
              const double z_ev[2] = {1.0, 0.0};
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.vol.clear();
                AD pay = qc::mc::path_payoff(st, z20, 1.0);
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                eda = sp.adjoint(); er0a = r0.adjoint(); er1a = r1.adjoint();
                t.zero_adjoints();
                AD pay2 = qc::mc::path_payoff(st, z_ev, 1.0);
                if (pay2.active()) { pay2.adjoint() = 1.0; t.propagate_all(); }
                ev0a = v0.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(2.0), v0(0.0), v1(0.0), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.vol.clear();
                NV pay = qc::mc::path_payoff(st, z20, 1.0);
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                edn = sp.adjoint(); er0n = r0.adjoint(); er1n = r1.adjoint();
                t.zero_adjoints();
                NV pay2 = qc::mc::path_payoff(st, z_ev, 1.0);
                if (pay2.active()) { pay2.adjoint() = 1.0; t.propagate_all(); }
                ev0n = v0.adjoint();
              }
              // At z={1,0}, vol={0,0}, rate={a60,0}, spot=2, dt=1: d/dv0 = 0.5*(2 + 2)*1 = 2.0
              CHECK(std::fabs(eda - 1.0) <= 1e-12 && std::fabs(edn - 1.0) <= 1e-12 &&
                    std::fabs(er0a - 1.0) <= 1e-12 && std::fabs(er0n - 1.0) <= 1e-12 &&
                    std::fabs(er1a - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    std::fabs(er1n - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    std::fabs(ev0a - 2.0) <= 1e-12 && std::fabs(ev0n - 2.0) <= 1e-12,
                    "NC-03 empty-vol rate/vol recovery companion failed (r1=%.17g/%.17g want=%.17g v0=%.17g/%.17g)",
                    er1a, er1n, want_r1, ev0a, ev0n);

              // Empty-Setup::vol factored-step (-inf vdrift) recovery control:
              // T=2, spot=2, strike=1, rate={2^-60, 0}, vol={0, 2^513}, z={0, 2^512}, vol cleared.
              // Stored vdrift[1] is -inf while factored step increment is exact 0. Recovery MUST avoid
              // centering non-finite vdrift[1] and return finite payoff ~= 1, drate[1] == expm1(-2^-60),
              // and dvol[1] == -2^512 on BOTH AD and naive::Var (never NaN)!
              const double v_big513 = std::ldexp(1.0, 513);
              const double z_f512[2] = {0.0, std::ldexp(1.0, 512)};
              const double want_dv1 = -std::ldexp(1.0, 512);
              bool du2_a = false, du2_n = false;
              double fpa = 0.0, fpn = 0.0, fr1a = 0.0, fr1n = 0.0, fv1a = 0.0, fv1n = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(2.0), v0(0.0), v1(v_big513), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.vol.clear();
                qc::mc::detail::tie_direct_unit_probe = &du2_a;
                AD pay = qc::mc::path_payoff(st, z_f512, 1.0);
                qc::mc::detail::tie_direct_unit_probe = nullptr;
                fpa = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                fr1a = r1.adjoint(); fv1a = v1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(2.0), v0(0.0), v1(v_big513), r0(a60), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                auto st = qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0);
                st.vol.clear();
                qc::mc::detail::tie_direct_unit_probe = &du2_n;
                NV pay = qc::mc::path_payoff(st, z_f512, 1.0);
                qc::mc::detail::tie_direct_unit_probe = nullptr;
                fpn = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                fr1n = r1.adjoint(); fv1n = v1.adjoint();
              }
              CHECK(du2_a && du2_n && std::isfinite(fpa) && std::isfinite(fpn) && fpa == 1.0 && fpn == 1.0 &&
                    std::fabs(fr1a - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    std::fabs(fr1n - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    fv1a == want_dv1 && fv1n == want_dv1,
                    "NC-03 empty-vol factored-step (-inf vdrift) recovery failed (du=%d/%d p=%.17g/%.17g r1=%.17g/%.17g v1=%.17g/%.17g)",
                    int(du2_a), int(du2_n), fpa, fpn, fr1a, fr1n, fv1a, fv1n);

              // Three-step empty-Setup::vol scaled-fallback factored-step companion:
              // T=3, spot=3, strike=1, rate={2^-60, 0, 0}, vol={0, 2^513, 70}, z={0, 2^512, 0}, vol cleared.
              // Last observation exponent is -2450 (<= -2000), forcing direct_unit_ok == false (scaled fallback)
              // while step 1 retains exact factored dvol[1] == -2^512 and cancelling drate[1] == expm1(-2^-60)!
              const double z3_f512[3] = {0.0, std::ldexp(1.0, 512), 0.0};
              bool du3_a = true, du3_n = true;
              double f3pa = 0.0, f3pn = 0.0, f3r1a = 0.0, f3r1n = 0.0, f3v1a = 0.0, f3v1n = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(3.0), v0(0.0), v1(v_big513), v2(70.0), r0(a60), r1(0.0), r2(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); v2.make_input();
                r0.make_input(); r1.make_input(); r2.make_input();
                auto st = qc::mc::make_setup<AD>(sp, {v0, v1, v2}, {r0, r1, r2}, 3.0);
                st.vol.clear();
                qc::mc::detail::tie_direct_unit_probe = &du3_a;
                AD pay = qc::mc::path_payoff(st, z3_f512, 1.0);
                qc::mc::detail::tie_direct_unit_probe = nullptr;
                f3pa = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                f3r1a = r1.adjoint(); f3v1a = v1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(3.0), v0(0.0), v1(v_big513), v2(70.0), r0(a60), r1(0.0), r2(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); v2.make_input();
                r0.make_input(); r1.make_input(); r2.make_input();
                auto st = qc::mc::make_setup<NV>(sp, {v0, v1, v2}, {r0, r1, r2}, 3.0);
                st.vol.clear();
                qc::mc::detail::tie_direct_unit_probe = &du3_n;
                NV pay = qc::mc::path_payoff(st, z3_f512, 1.0);
                qc::mc::detail::tie_direct_unit_probe = nullptr;
                f3pn = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                f3r1n = r1.adjoint(); f3v1n = v1.adjoint();
              }
              CHECK(!du3_a && !du3_n && std::isfinite(f3pa) && std::isfinite(f3pn) &&
                    f3pa == 1.0 && f3pn == 1.0 &&
                    std::fabs(f3r1a - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    std::fabs(f3r1n - want_r1) <= 1e-12 * std::fabs(want_r1) &&
                    f3v1a == want_dv1 && f3v1n == want_dv1,
                    "NC-03 3-step empty-vol scaled-fallback factored recovery failed (du=%d/%d p=%.17g/%.17g r1=%.17g/%.17g v1=%.17g/%.17g)",
                    int(du3_a), int(du3_n), f3pa, f3pn, f3r1a, f3r1n, f3v1a, f3v1n);
            }

            // Scaled near-DBL_MAX companions covering ALL THREE evaluation loops (ordinary, exact_cum_needed,
            // and extreme_obs): two-step dt=1, spot=2*K, vol={0,2}, z={0, 1+0.5*b} (exact step-1 log
            // increment = -0.5*4 + 2*(1+0.5*b) = b), rate={a,-b}, a=2^-60.
            //   - obs_0 = 2*K*exp(b), obs_1 = 2*K*exp(b) -> avg = 2*K*exp(b), disc_strike ~= K*exp(b)
            //   - payoff gap (avg - ds) / avg ~= 0.5 >> 1e-6 (so the ordinary payoff-gap predicate CANNOT
            //     trigger recovery; ONLY the per-loop prefix-tie detector enters exact differentiation!)
            //   - obs_1 is independent of r1 (rem_rate[1]=0), so drate[1] = K*exp(b)*expm1(-a) exactly.
            struct LoopRhoCase { int k_exp; double b_rate; qc::mc::detail::ObsLoopKind want_loop; const char* tag; };
            const LoopRhoCase loop_cases[] = {
                {1020, 1.0, qc::mc::detail::ObsLoopKind::Ordinary, "ordinary"},
                {997, 17.0, qc::mc::detail::ObsLoopKind::ExactCum, "exact_cum"},
                {10, 701.0, qc::mc::detail::ObsLoopKind::ExtremeObs, "extreme_obs"},
            };
            for (size_t li = 0; li < 3; ++li) {
              const auto& lc = loop_cases[li];
              const double st_hi = std::ldexp(1.0, lc.k_exp);
              const double sp_hi = 2.0 * st_hi;
              const double z_lc[2] = {0.0, 1.0 + 0.5 * lc.b_rate};
              const double avg_ref_hi = std::exp(double(lc.k_exp + 1) * std::numbers::ln2 + lc.b_rate);
              const double ds_ref_hi = std::exp(double(lc.k_exp) * std::numbers::ln2 + lc.b_rate - a60);
              const double want_pay = avg_ref_hi - ds_ref_hi;
              const double want_r1_hi = -std::exp(double(lc.k_exp) * std::numbers::ln2 + lc.b_rate + std::log(-std::expm1(-a60)));
              REQUIRE(std::isfinite(avg_ref_hi) && std::isfinite(ds_ref_hi) &&
                      std::isfinite(want_pay) && want_pay > 1e-3 * avg_ref_hi &&
                      want_r1_hi < 0.0 && std::isfinite(want_r1_hi),
                      "NC-03 scaled well-ITM rho oracle/payoff-gap invalid for %s", lc.tag);
              double pha = 0.0, phn = 0.0, r1ha = 0.0, r1hn = 0.0;
              qc::mc::detail::ObsLoopKind loop_ad = qc::mc::detail::ObsLoopKind::None;
              qc::mc::detail::ObsLoopKind loop_nv = qc::mc::detail::ObsLoopKind::None;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(sp_hi), v0(0.0), v1(2.0), r0(a60), r1(-lc.b_rate);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                const auto setup_lc = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0);
                qc::mc::detail::obs_loop_probe = &loop_ad;
                AD pay = qc::mc::path_payoff(setup_lc, z_lc, st_hi);
                qc::mc::detail::obs_loop_probe = nullptr;
                pha = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                r1ha = r1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(sp_hi), v0(0.0), v1(2.0), r0(a60), r1(-lc.b_rate);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                qc::mc::detail::obs_loop_probe = &loop_nv;
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z_lc, st_hi);
                qc::mc::detail::obs_loop_probe = nullptr;
                phn = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                r1hn = r1.adjoint();
              }
              CHECK(loop_ad == lc.want_loop && loop_nv == lc.want_loop &&
                    std::isfinite(pha) && std::isfinite(phn) &&
                    std::fabs(pha - want_pay) <= 1e-12 * want_pay &&
                    std::fabs(phn - want_pay) <= 1e-12 * want_pay &&
                    std::fabs(r1ha - want_r1_hi) <= 1e-12 * std::fabs(want_r1_hi) &&
                    std::fabs(r1hn - want_r1_hi) <= 1e-12 * std::fabs(want_r1_hi),
                    "NC-03 scaled well-ITM rate partial (%s) failed (loop=%u/%u want=%u pay=%.17g/%.17g want=%.17g r1=%.17g/%.17g want=%.17g)",
                    lc.tag, unsigned(loop_ad), unsigned(loop_nv), unsigned(lc.want_loop),
                    pha, phn, want_pay, r1ha, r1hn, want_r1_hi);
            }
          }

          // Exact 64-bit count precision in merge_mean: (2^53 + 1)*d + 2^53*(2*d) / (2^54 + 1)
          // is strictly < 1.5*d -> MUST round to d (in BOTH operand orders), while equal-count
          // companion (2^53, 2^53) is exact midpoint 1.5*d -> rounds to even 2*d.
          const uint64_t c53 = 1ull << 53;
          const uint64_t c53p1 = c53 + 1ull;
          CHECK(qc::mc::merge_mean(kDenorm, c53p1, 2.0 * kDenorm, c53) == kDenorm &&
                qc::mc::merge_mean(2.0 * kDenorm, c53, kDenorm, c53p1) == kDenorm &&
                qc::mc::merge_mean(kDenorm, c53, 2.0 * kDenorm, c53) == 2.0 * kDenorm,
                "NC-03 merge_mean 64-bit count midpoint precision failed");
        }

        // Huge-strike ITM ATM call where an intermediate strike*exp or strike*expm1 product overflows DBL_MAX:
        //  (a) rate={2^-600,0}, z={0.5+log(1.5), 0.5+log(0.500001/1.5)} (tiny-rate branch);
        //  (b) rate={0,0}, z={0.5+log(1.6), 0.5+log(0.400001/1.6)} (exact zero-rate small-delta branch where
        //      strike*expm1(-delta) ~= 1.5*strike overflows before multiplying by growth ~0.4).
        // Both must recover finite payoff ~5e-7*spot and taped delta ~1.0000005 across all 3 types.
        for (int zrc = 0; zrc < 2; ++zrc) {
          const double big_sk = 0.8 * std::numeric_limits<double>::max();
          const double g0 = (zrc == 0) ? 1.5 : 1.6;
          const double g1 = (zrc == 0) ? 0.500001 : 0.400001;
          const double z_big[2] = {0.5 + std::log(g0), 0.5 + std::log(g1 / g0)};
          const double r0_in = (zrc == 0) ? std::ldexp(1.0, -600) : 0.0;
          const double want_p = 0.5 * (g0 + g1 - 2.0) * big_sk;
          const double want_d = 0.5 * (g0 + g1);
          const double pd_b = qc::mc::path_payoff(
              qc::mc::make_setup<double>(big_sk, {1.0, 1.0}, {r0_in, 0.0}, 2.0), z_big, big_sk);
          double pa_b = 0.0, da_b = 0.0, pn_b = 0.0, dn_b = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(big_sk); sp.make_input();
            std::vector<AD> vl{AD(1.0), AD(1.0)}, rt{AD(r0_in), AD(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z_big, big_sk);
            pa_b = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_b = sp.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(big_sk); sp.make_input();
            std::vector<NV> vl{NV(1.0), NV(1.0)}, rt{NV(r0_in), NV(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z_big, big_sk);
            pn_b = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_b = sp.adjoint();
          }
          CHECK(pd_b > 0.0 && pa_b > 0.0 && pn_b > 0.0 &&
                std::fabs(pd_b - want_p) <= 1e-8 * want_p &&
                std::fabs(pa_b - want_p) <= 1e-8 * want_p &&
                std::fabs(pn_b - want_p) <= 1e-8 * want_p &&
                std::fabs(da_b - want_d) <= 1e-12 &&
                std::fabs(dn_b - want_d) <= 1e-12,
                "NC-03 huge-strike 0.8*DBL_MAX ITM ATM call failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g want_d=%.17g)",
                pd_b, pa_b, pn_b, want_p, da_b, dn_b, want_d);
        }
      }
    }
}

static void nc03_part3a_scaled_atm_and_provenance() {
  using AD = qc::aad::AD;
  using NV = qc::aad::naive::Var;
  constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
      // Below-subnormal per-step rates with huge ATM spot/strike:
      // d = denorm_min(), T=1, vol={0,0}, rate={d,d}, spot=strike=2^1023 -> each rate*dt = d/2
      // (below binary64 subnormal), total_rate = d, exact payoff = 0.75 * 2^-51, delta = 1.0.
      {
        qc::mc::AsianMarket mk_sub_atm;
        mk_sub_atm.maturity = 1.0;
        mk_sub_atm.spot = std::ldexp(1.0, 1023);
        mk_sub_atm.strike = std::ldexp(1.0, 1023);
        mk_sub_atm.vol = {0.0, 0.0};
        mk_sub_atm.rate = {kDenorm, kDenorm};
        const double want_sub_p = 0.75 * std::ldexp(1.0, -51);
        const double psa = qc::mc::price(mk_sub_atm, 1, 1);
        const auto gsa = qc::mc::price_and_greeks<AD>(mk_sub_atm, 1, 1);
        const auto nsa = qc::mc::price_and_greeks<NV>(mk_sub_atm, 1, 1);
        CHECK(psa == want_sub_p && gsa.price == want_sub_p && nsa.price == want_sub_p &&
              gsa.dspot == 1.0 && nsa.dspot == 1.0,
              "NC-03 below-subnormal ATM call failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g)",
              psa, gsa.price, nsa.price, want_sub_p, gsa.dspot, nsa.dspot);

        // Scaled ATM call with small spot/strike (2^-100) and tiny rate (2^-600): separate
        // significand/exponent scaling prevents premature strike underflow, recovering exact
        // price 2^-700, delta 1.0, and rho 2^-100 across double, AD, and naive::Var.
        qc::mc::AsianMarket mk_small_atm;
        mk_small_atm.maturity = 1.0;
        mk_small_atm.spot = std::ldexp(1.0, -100);
        mk_small_atm.strike = std::ldexp(1.0, -100);
        mk_small_atm.vol = {0.0};
        mk_small_atm.rate = {std::ldexp(1.0, -600)};
        const double want_sm_p = std::ldexp(1.0, -700);
        const double want_sm_r = std::ldexp(1.0, -100);
        const double psm = qc::mc::price(mk_small_atm, 1, 1);
        const auto gsm = qc::mc::price_and_greeks<AD>(mk_small_atm, 1, 1);
        const auto nsm = qc::mc::price_and_greeks<NV>(mk_small_atm, 1, 1);
        CHECK(psm == want_sm_p && gsm.price == want_sm_p && nsm.price == want_sm_p &&
              gsm.dspot == 1.0 && nsm.dspot == 1.0 &&
              gsm.drate[0] == want_sm_r && nsm.drate[0] == want_sm_r,
              "NC-03 small-spot scaled ATM call failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g r=%.17g/%.17g)",
              psm, gsm.price, nsm.price, want_sm_p, gsm.dspot, nsm.dspot, gsm.drate[0], nsm.drate[0]);

        // Strictly ITM subnormal ATM call whose exact payoff d*(1-exp(-0.1)) rounds to 0.0:
        // moneyness is determined before rounding so price==0.0 AND delta==1.0 on both tapes.
        qc::mc::AsianMarket mk_itm0;
        mk_itm0.maturity = 1.0;
        mk_itm0.spot = kDenorm;
        mk_itm0.strike = kDenorm;
        mk_itm0.vol = {0.0};
        mk_itm0.rate = {0.1};
        const double pitm0 = qc::mc::price(mk_itm0, 1, 1);
        const auto gitm0 = qc::mc::price_and_greeks<AD>(mk_itm0, 1, 1);
        const auto nitm0 = qc::mc::price_and_greeks<NV>(mk_itm0, 1, 1);
        CHECK(pitm0 == 0.0 && gitm0.price == 0.0 && nitm0.price == 0.0 &&
              gitm0.dspot == 1.0 && nitm0.dspot == 1.0,
              "NC-03 strictly-ITM subnormal ATM call lost delta (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
              pitm0, gitm0.price, nitm0.price, gitm0.dspot, nitm0.dspot);

        // Strictly ITM unequal-spot/strike subnormal rounded tie: spot=2d, strike=d, T=1, vol=0,
        // rate=-0.5. Discounted strike exp(0.5)*d rounds to 2d == avg, so rounded price==0.0,
        // yet unrounded 2d > exp(0.5)*d is strictly ITM and exact pathwise delta MUST be 1.0.
        // Companion rate=-0.7 gives exp(0.7)*d (~2.01375d -> rounds to 2d) strictly OTM: delta==0.0.
        qc::mc::AsianMarket mk_itm_uneq;
        mk_itm_uneq.maturity = 1.0;
        mk_itm_uneq.spot = 2.0 * kDenorm;
        mk_itm_uneq.strike = kDenorm;
        mk_itm_uneq.vol = {0.0};
        mk_itm_uneq.rate = {-0.5};
        const double piu = qc::mc::price(mk_itm_uneq, 1, 1);
        const auto giu = qc::mc::price_and_greeks<AD>(mk_itm_uneq, 1, 1);
        const auto niu = qc::mc::price_and_greeks<NV>(mk_itm_uneq, 1, 1);
        CHECK(piu == 0.0 && giu.price == 0.0 && niu.price == 0.0 &&
              giu.dspot == 1.0 && niu.dspot == 1.0,
              "NC-03 unequal-spot/strike subnormal ITM tie lost delta (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
              piu, giu.price, niu.price, giu.dspot, niu.dspot);

        qc::mc::AsianMarket mk_otm_uneq = mk_itm_uneq;
        mk_otm_uneq.rate = {-0.7};
        const double pou = qc::mc::price(mk_otm_uneq, 1, 1);
        const auto gou = qc::mc::price_and_greeks<AD>(mk_otm_uneq, 1, 1);
        const auto nou = qc::mc::price_and_greeks<NV>(mk_otm_uneq, 1, 1);
        CHECK(pou == 0.0 && gou.price == 0.0 && nou.price == 0.0 &&
              gou.dspot == 0.0 && nou.dspot == 0.0,
              "NC-03 unequal-spot/strike subnormal OTM tie had nonzero delta (d=%.17g/%.17g)",
              gou.dspot, nou.dspot);

        // Underflowing-observation representable vega: direct one-step path spot=1, T=1, strike=0,
        // rate=0, vol=sqrt(1492), z=0 has observation exponent -746 (exp(-746) underflows to 0),
        // yet exact vega = -vol * exp(-vol^2 / 2) rounds to ~ -8 * denorm_min() != 0.
        // Scaled analytic oracle shifts by +1074*ln(2) before calling exp() (never evaluates exp(-746)).
        {
          const double vol_u = std::sqrt(1492.0);
          const double z0 = 0.0;
          const double want_vega =
              -std::ldexp(vol_u * std::exp(-0.5 * vol_u * vol_u + 1074.0 * std::numbers::ln2), -1074);
          REQUIRE(want_vega < 0.0 && std::fabs(want_vega) >= 7.0 * kDenorm && std::fabs(want_vega) <= 9.0 * kDenorm,
                  "NC-03 scaled analytic underflow-vega oracle unexpected (%.17g)", want_vega);
          const auto sd_u = qc::mc::make_setup<double>(1.0, {vol_u}, {0.0}, 1.0);
          const double pd_u = qc::mc::path_payoff(sd_u, std::span<const double>(&z0, 1), 0.0);
          double pa_u = -1.0, va_u = 0.0, pn_u = -1.0, vn_u = 0.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(1.0), vl(vol_u), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z0, 1), 0.0);
            pa_u = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            va_u = vl.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(1.0), vl(vol_u), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z0, 1), 0.0);
            pn_u = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            vn_u = vl.adjoint();
          }
          CHECK(pd_u == 0.0 && pa_u == 0.0 && pn_u == 0.0 &&
                va_u < 0.0 && vn_u < 0.0 &&
                std::fabs(va_u - want_vega) <= kDenorm &&
                std::fabs(vn_u - want_vega) <= kDenorm,
                "NC-03 underflowing observation erased representable vega (p=%.17g/%.17g/%.17g vega=%.17g/%.17g want=%.17g)",
                pd_u, pa_u, pn_u, va_u, vn_u, want_vega);

          // Repeat underflowing-observation vega check with optional Setup::vol cleared on BOTH tapes:
          double pa_ev = -1.0, va_ev = 0.0, pn_ev = -1.0, vn_ev = 0.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(1.0), vl(vol_u), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
            sa.vol.clear();
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z0, 1), 0.0);
            pa_ev = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            va_ev = vl.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(1.0), vl(vol_u), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
            sn.vol.clear();
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z0, 1), 0.0);
            pn_ev = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            vn_ev = vl.adjoint();
          }
          CHECK(pa_ev == 0.0 && pn_ev == 0.0 &&
                va_ev < 0.0 && vn_ev < 0.0 &&
                std::fabs(va_ev - want_vega) <= kDenorm &&
                std::fabs(vn_ev - want_vega) <= kDenorm,
                "NC-03 empty-Setup::vol underflowing observation erased representable vega (p=%.17g/%.17g vega=%.17g/%.17g want=%.17g)",
                pa_ev, pn_ev, va_ev, vn_ev, want_vega);
        }

        // Representable subnormal payoff hidden behind a rounded tie: spot=2d, strike=d, T=1,
        // vol=1, z=0.7, rate=-0.45 -> obs ~= 2.443d and disc_strike ~= 1.568d both round to 2d,
        // while their true difference (~0.8745d) rounds to exact d across double, AD, and naive::Var.
        {
          const double z_tie = 0.7;
          const auto sd_t = qc::mc::make_setup<double>(2.0 * kDenorm, {1.0}, {-0.45}, 1.0);
          const double pd_t = qc::mc::path_payoff(sd_t, std::span<const double>(&z_tie, 1), kDenorm);
          double pa_t = -1.0, pn_t = -1.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(2.0 * kDenorm), vl(1.0), rt(-0.45);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
            pa_t = qc::mc::path_payoff(sa, std::span<const double>(&z_tie, 1), kDenorm).value();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(2.0 * kDenorm), vl(1.0), rt(-0.45);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
            pn_t = qc::mc::path_payoff(sn, std::span<const double>(&z_tie, 1), kDenorm).v;
          }
          CHECK(pd_t == kDenorm && pa_t == kDenorm && pn_t == kDenorm,
                "NC-03 representable rounded-tie payoff lost (d=%.17g AD=%.17g naive=%.17g want=%.17g)",
                pd_t, pa_t, pn_t, kDenorm);
        }

        // Subnormal unequal-rounded-operand payoff rounding to zero while staying strictly ITM:
        // spot=strike=d, T=vol=z=1, rate=-0.3 -> obs=exp(0.5)d (~1.649d->2d), disc_strike=exp(0.3)d
        // (~1.350d->d), true difference ~0.299d rounds to 0.0 (NOT d) with nonzero ITM delta=exp(0.5).
        {
          const double z_one = 1.0;
          const double want_delta = std::exp(0.5);
          const auto sd_sub = qc::mc::make_setup<double>(kDenorm, {1.0}, {-0.3}, 1.0);
          const double pd_sub = qc::mc::path_payoff(sd_sub, std::span<const double>(&z_one, 1), kDenorm);
          double pa_sub = -1.0, da_sub = 0.0, pn_sub = -1.0, dn_sub = 0.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(kDenorm), vl(1.0), rt(-0.3);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z_one, 1), kDenorm);
            pa_sub = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_sub = sp.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(kDenorm), vl(1.0), rt(-0.3);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z_one, 1), kDenorm);
            pn_sub = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_sub = sp.adjoint();
          }
          CHECK(pd_sub == 0.0 && pa_sub == 0.0 && pn_sub == 0.0 &&
                da_sub > 0.0 && dn_sub > 0.0 &&
                std::fabs(da_sub - want_delta) <= 1e-12 * want_delta &&
                std::fabs(dn_sub - want_delta) <= 1e-12 * want_delta,
                "NC-03 subnormal unequal-rounded payoff wrong (p=%.17g/%.17g/%.17g d=%.17g/%.17g want_d=%.17g)",
                pd_sub, pa_sub, pn_sub, da_sub, dn_sub, want_delta);
        }

        // Exact non-power-of-two tiny normal payoff (K = 1.5*2^-1000, S = nextafter(K, +inf),
        // T=0.5, vol=0, rate=0 -> exact S - K = 2^-1052, never 1.5*2^-1052 from rounded S/K),
        // plus power-of-two boundary (K = nextafter(2^-1000, 0), S = 2^-1000 -> exact 2^-1053).
        {
          const double k_tiny = std::ldexp(1.5, -1000);
          const double s_tiny = std::nextafter(k_tiny, std::numeric_limits<double>::infinity());
          const double want_tiny = std::ldexp(1.0, -1052);
          REQUIRE(s_tiny - k_tiny == want_tiny, "NC-03 expected exact S-K == 2^-1052");
          const double z0 = 0.0;
          const auto sd_k = qc::mc::make_setup<double>(s_tiny, {0.0}, {0.0}, 0.5);
          const double pd_k = qc::mc::path_payoff(sd_k, std::span<const double>(&z0, 1), k_tiny);
          double pa_k = -1.0, da_k = 0.0, pn_k = -1.0, dn_k = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(s_tiny), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.5);
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z0, 1), k_tiny);
            pa_k = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_k = sp.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(s_tiny), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.5);
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z0, 1), k_tiny);
            pn_k = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_k = sp.adjoint();
          }
          CHECK(pd_k == want_tiny && pa_k == want_tiny && pn_k == want_tiny &&
                da_k == 1.0 && dn_k == 1.0,
                "NC-03 exact tiny-normal S-K=2^-1052 mispriced (d=%.17g AD=%.17g naive=%.17g want=%.17g delta=%.17g/%.17g)",
                pd_k, pa_k, pn_k, want_tiny, da_k, dn_k);

          // Power-of-two boundary across e_ratio = +1: K = nextafter(2^-1000, 0), S = 2^-1000.
          const double s_pow2 = std::ldexp(1.0, -1000);
          const double k_pow2 = std::nextafter(s_pow2, 0.0);
          const double want_pow2 = std::ldexp(1.0, -1053);
          REQUIRE(s_pow2 - k_pow2 == want_pow2, "NC-03 expected exact pow2-boundary S-K == 2^-1053");
          const auto sd_p2 = qc::mc::make_setup<double>(s_pow2, {0.0}, {0.0}, 0.5);
          const double pd_p2 = qc::mc::path_payoff(sd_p2, std::span<const double>(&z0, 1), k_pow2);
          double pa_p2 = -1.0, pn_p2 = -1.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(s_pow2), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            pa_p2 = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.5), std::span<const double>(&z0, 1), k_pow2).value();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(s_pow2), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            pn_p2 = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.5), std::span<const double>(&z0, 1), k_pow2).v;
          }
          CHECK(pd_p2 == want_pow2 && pa_p2 == want_pow2 && pn_p2 == want_pow2,
                "NC-03 pow2-boundary tiny-normal S-K=2^-1053 mispriced (d=%.17g AD=%.17g naive=%.17g want=%.17g)",
                pd_p2, pa_p2, pn_p2, want_pow2);
        }

        // Factored zero-net-increment overflow cancellation: T=1, vol=2^513, z=2^512, rate=0,
        // strike=0 -> separate -0.5*vol^2 = -inf and vol*z = +inf cancel to exact 0.0 via
        // diff*(z - 0.5*diff), yielding exact price=spot, dspot=1.0, and finite dvol=-spot*2^512.
        {
          const double v_big = std::ldexp(1.0, 513);
          const double z_half = std::ldexp(1.0, 512);
          const double spot_f = 100.0;
          const double want_vf = -spot_f * z_half;
          REQUIRE(std::isinf((-0.5 * v_big) * v_big) && std::isinf(v_big * z_half),
                  "NC-03 expected separate products to overflow at vol=2^513, z=2^512");
          const auto sd_f = qc::mc::make_setup<double>(spot_f, {v_big}, {0.0}, 1.0);
          const double pd_f = qc::mc::path_payoff(sd_f, std::span<const double>(&z_half, 1), 0.0);
          double pa_f = -1.0, da_f = 0.0, va_f = 0.0, pn_f = -1.0, dn_f = 0.0, vn_f = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(spot_f), vl(v_big), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z_half, 1), 0.0);
            pa_f = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_f = sp.adjoint();
            va_f = vl.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(spot_f), vl(v_big), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z_half, 1), 0.0);
            pn_f = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_f = sp.adjoint();
            vn_f = vl.adjoint();
          }
          CHECK(pd_f == spot_f && pa_f == spot_f && pn_f == spot_f &&
                da_f == 1.0 && dn_f == 1.0 &&
                va_f == want_vf && vn_f == want_vf,
                "NC-03 factored vol=2^513,z=2^512 exact cancellation failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g v=%.17g/%.17g want_v=%.17g)",
                pd_f, pa_f, pn_f, da_f, dn_f, va_f, vn_f, want_vf);
        }

        // Finite near-cancelling nonzero step increment (Sterbenz range):
        // T=spot=1, strike=rate=0, vol=1.5*2^30, z=nextafter(vol/2, +inf).
        // Separate products are both finite but their sum rounds to 256 (error of 64 -> exp(64)
        // mispricing), whereas the factored form gives exact 192 -> exp(192) across all 3 types.
        {
          const double v_nc = 1.5 * std::ldexp(1.0, 30);
          const double z_nc = std::nextafter(0.5 * v_nc, std::numeric_limits<double>::infinity());
          const double naive_sum = ((-0.5 * v_nc) * v_nc) + (v_nc * z_nc);
          REQUIRE(std::isfinite((-0.5 * v_nc) * v_nc) && std::isfinite(v_nc * z_nc) && naive_sum == 256.0,
                  "NC-03 expected finite separate products to round to 256 at vol=1.5*2^30");
          const double want_p192 = std::exp(192.0);
          const double want_v192 = want_p192 * (z_nc - v_nc);
          const double pd_nc = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {v_nc}, {0.0}, 1.0), std::span<const double>(&z_nc, 1), 0.0);
          double pa_nc = -1.0, va_nc = 0.0, pn_nc = -1.0, vn_nc = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0), vl(v_nc), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z_nc, 1), 0.0);
            pa_nc = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            va_nc = vl.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0), vl(v_nc), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z_nc, 1), 0.0);
            pn_nc = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            vn_nc = vl.adjoint();
          }
          CHECK(std::fabs(pd_nc - want_p192) <= 1e-13 * want_p192 &&
                std::fabs(pa_nc - want_p192) <= 1e-13 * want_p192 &&
                std::fabs(pn_nc - want_p192) <= 1e-13 * want_p192 &&
                std::fabs(va_nc - want_v192) <= 1e-12 * std::fabs(want_v192) &&
                std::fabs(vn_nc - want_v192) <= 1e-12 * std::fabs(want_v192),
                "NC-03 finite near-cancelling step increment failed (p=%.17g/%.17g/%.17g want=%.17g v=%.17g/%.17g want_v=%.17g)",
                pd_nc, pa_nc, pn_nc, want_p192, va_nc, vn_nc, want_v192);
        }

        // Sub-unit timestep (e_dt < 0) subnormal strike rho rounding pair:
        // T=0.75, m=1, spot=1, strike=d, vol=0:
        //   - rate=2/3: exact rho = 0.75 * exp(-0.5) * d ≈ 0.4549*d < 0.5*d -> rounds to 0.0
        //   - rate=0.1: exact rho = 0.75 * exp(-0.075) * d ≈ 0.6958*d > 0.5*d -> rounds to d
        {
          const double z0 = 0.0;
          const struct { double r; double want_rho; const char* tag; } sub_cases[] = {
              {2.0 / 3.0, 0.0, "T=0.75 rate=2/3 rho->0"},
              {0.1, kDenorm, "T=0.75 rate=0.1 rho->d"},
          };
          for (const auto& sc : sub_cases) {
            double pa_s = -1.0, ra_s = -1.0, pn_s = -1.0, rn_s = -1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(0.0), rt(sc.r);
              sp.make_input(); vl.make_input(); rt.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.75), std::span<const double>(&z0, 1), kDenorm);
              pa_s = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              ra_s = rt.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(0.0), rt(sc.r);
              sp.make_input(); vl.make_input(); rt.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.75), std::span<const double>(&z0, 1), kDenorm);
              pn_s = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              rn_s = rt.adjoint();
            }
            CHECK(pa_s == 1.0 && pn_s == 1.0 && ra_s == sc.want_rho && rn_s == sc.want_rho,
                  "NC-03 negative-e_dt subnormal rho failed (%s: AD=%.17g naive=%.17g want=%.17g)",
                  sc.tag, ra_s, rn_s, sc.want_rho);
          }
        }

        // Prefix-summed subnormal curve rho across multiple bridged observations:
        // spot=d, strike=0, m=4, vol={0,0,0,0}, rate={0,0,0,0}, T=4 (dt=1) -> each obs=d,
        // each obs/m = d/4 rounds individually to 0, yet rate[3] discounts observations 0..2 so
        // exact drate[3] = -3d/4 -> rounds to -d across both AD and naive::Var (price == d).
        {
          qc::mc::AsianMarket mk_rho4;
          mk_rho4.maturity = 4.0;
          mk_rho4.spot = kDenorm;
          mk_rho4.strike = 0.0;
          mk_rho4.vol = {0.0, 0.0, 0.0, 0.0};
          mk_rho4.rate = {0.0, 0.0, 0.0, 0.0};
          const double pr4 = qc::mc::price(mk_rho4, 1, 1);
          const auto ga4 = qc::mc::price_and_greeks<AD>(mk_rho4, 1, 1);
          const auto na4 = qc::mc::price_and_greeks<NV>(mk_rho4, 1, 1);
          CHECK(pr4 == kDenorm && ga4.price == kDenorm && na4.price == kDenorm &&
                ga4.dspot == 1.0 && na4.dspot == 1.0 &&
                ga4.drate.size() == 4 && na4.drate.size() == 4 &&
                ga4.drate[3] == -kDenorm && na4.drate[3] == -kDenorm,
                "NC-03 multi-step subnormal curve rho lost (p=%.17g/%.17g/%.17g dr3=%.17g/%.17g want=-d)",
                pr4, ga4.price, na4.price,
                ga4.drate.size() == 4 ? ga4.drate[3] : 0.0,
                na4.drate.size() == 4 ? na4.drate[3] : 0.0);
          // Repeat with branch-probed PublicRate, OriginalRate (make_setup + rate.clear()), and
          // ManualSuffix (truly manual Setup built from public fields with independent suffix handles):
          using qc::mc::detail::DroppedRateBridgeKind;
          const double z4_0[4] = {0.0, 0.0, 0.0, 0.0};
          DroppedRateBridgeKind kp_a = DroppedRateBridgeKind::None, kp_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind ko_a = DroppedRateBridgeKind::None, ko_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind km1_a = DroppedRateBridgeKind::None, km1_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind km4_a = DroppedRateBridgeKind::None, km4_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind kmc1_a = DroppedRateBridgeKind::None, kmc1_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind kmc4_a = DroppedRateBridgeKind::None, kmc4_n = DroppedRateBridgeKind::None;
          double dr3_pub_a = 0.0, dr3_pub_n = 0.0, dr3_clr_a = 0.0, dr3_clr_n = 0.0;
          double ms1_a[3] = {1.0, 1.0, 1.0}, ms1_n[3] = {1.0, 1.0, 1.0};
          double ms4_a[3] = {0.0, 0.0, 0.0}, ms4_n[3] = {0.0, 0.0, 0.0};
          double msc1_a[3] = {1.0, 1.0, 1.0}, msc1_n[3] = {1.0, 1.0, 1.0};
          double msc4_a[3] = {0.0, 0.0, 0.0}, msc4_n[3] = {0.0, 0.0, 0.0};
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm); sp.make_input();
            std::vector<AD> vs(4, AD(0.0)), rs(4, AD(0.0));
            for (auto& x : vs) x.make_input();
            for (auto& x : rs) x.make_input();
            auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kp_a;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr3_pub_a = rs[3].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm); sp.make_input();
            std::vector<NV> vs(4, NV(0.0)), rs(4, NV(0.0));
            for (auto& x : vs) x.make_input();
            for (auto& x : rs) x.make_input();
            auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kp_n;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr3_pub_n = rs[3].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm); sp.make_input();
            std::vector<AD> vs(4, AD(0.0)), rs(4, AD(0.0));
            for (auto& x : vs) x.make_input();
            for (auto& x : rs) x.make_input();
            auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
            st.rate.clear();
            qc::mc::detail::dropped_rate_bridge_probe = &ko_a;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr3_clr_a = rs[3].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm); sp.make_input();
            std::vector<NV> vs(4, NV(0.0)), rs(4, NV(0.0));
            for (auto& x : vs) x.make_input();
            for (auto& x : rs) x.make_input();
            auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
            st.rate.clear();
            qc::mc::detail::dropped_rate_bridge_probe = &ko_n;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr3_clr_n = rs[3].adjoint();
          }
          // Shared-handle rate aliasing across all 4 slots (PublicRate and OriginalRate with rate.clear()):
          // exact sum across slots 0..3 is 0 + (-d/4) + (-d/2) + (-3d/4) = -1.5*d -> rounds to -2*d
          // (rounding each slot independently before recording gives only -d).
          DroppedRateBridgeKind ksa_p = DroppedRateBridgeKind::None, ksn_p = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind ksa_o = DroppedRateBridgeKind::None, ksn_o = DroppedRateBridgeKind::None;
          double dr_sh_pub_a = 0.0, dr_sh_pub_n = 0.0, dr_sh_clr_a = 0.0, dr_sh_clr_n = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm), r_sh(0.0); sp.make_input(); r_sh.make_input();
            std::vector<AD> vs(4, AD(0.0));
            for (auto& x : vs) x.make_input();
            std::vector<AD> rs = {r_sh, r_sh, r_sh, r_sh};
            auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
            qc::mc::detail::dropped_rate_bridge_probe = &ksa_p;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr_sh_pub_a = r_sh.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm), r_sh(0.0); sp.make_input(); r_sh.make_input();
            std::vector<NV> vs(4, NV(0.0));
            for (auto& x : vs) x.make_input();
            std::vector<NV> rs = {r_sh, r_sh, r_sh, r_sh};
            auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
            qc::mc::detail::dropped_rate_bridge_probe = &ksn_p;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr_sh_pub_n = r_sh.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm), r_sh(0.0); sp.make_input(); r_sh.make_input();
            std::vector<AD> vs(4, AD(0.0));
            for (auto& x : vs) x.make_input();
            std::vector<AD> rs = {r_sh, r_sh, r_sh, r_sh};
            auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
            st.rate.clear();
            qc::mc::detail::dropped_rate_bridge_probe = &ksa_o;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr_sh_clr_a = r_sh.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm), r_sh(0.0); sp.make_input(); r_sh.make_input();
            std::vector<NV> vs(4, NV(0.0));
            for (auto& x : vs) x.make_input();
            std::vector<NV> rs = {r_sh, r_sh, r_sh, r_sh};
            auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
            st.rate.clear();
            qc::mc::detail::dropped_rate_bridge_probe = &ksn_o;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            dr_sh_clr_n = r_sh.adjoint();
          }
          CHECK(ksa_p == DroppedRateBridgeKind::PublicRate && ksn_p == DroppedRateBridgeKind::PublicRate &&
                ksa_o == DroppedRateBridgeKind::OriginalRate && ksn_o == DroppedRateBridgeKind::OriginalRate &&
                dr_sh_pub_a == -2.0 * kDenorm && dr_sh_pub_n == -2.0 * kDenorm &&
                dr_sh_clr_a == -2.0 * kDenorm && dr_sh_clr_n == -2.0 * kDenorm,
                "NC-03 shared active zero-rate handle rho wrong (pub=%.17g/%.17g clr=%.17g/%.17g want=-2d)",
                dr_sh_pub_a, dr_sh_pub_n, dr_sh_clr_a, dr_sh_clr_n);

          // Manual Setup with 3 INDEPENDENT suffixes (built from public fields only):
          //   uncentered spot = d   -> each independent suffix has exact partial -d/4 -> rounds to 0 (NEVER -d on s2!)
          //   uncentered spot = 4*d -> each independent suffix has exact partial -d
          //   centered with SEPARATE active handles in rem_rate vs rem_rate_centered and e_dt = 1:
          //     spot = 4*d -> selected centered handles get -2*d and unselected uncentered handles get 0!
          double msc4_u_a[3] = {1.0, 1.0, 1.0}, msc4_u_n[3] = {1.0, 1.0, 1.0};
          double msc1_u_a[3] = {1.0, 1.0, 1.0}, msc1_u_n[3] = {1.0, 1.0, 1.0};
          auto run_manual_suffix_ad = [&](double sp_val, bool centered, int e_dt_val,
                                          DroppedRateBridgeKind& kind_out, double out3[3], double* uncel3) {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(sp_val), s0(0.0), s1(0.0), s2(0.0), c0(0.0), c1(0.0), c2(0.0);
            sp.make_input(); s0.make_input(); s1.make_input(); s2.make_input();
            c0.make_input(); c1.make_input(); c2.make_input();
            qc::mc::Setup<AD> st;
            st.spot = sp;
            st.vdrift.assign(4, AD(0.0));
            st.diff.assign(4, AD(0.0));
            st.rem_rate = {s0, s1, s2, AD(0.0)};
            st.total_rate = AD(0.0);
            if (centered) {
              st.e_dt = e_dt_val; st.q_dt = 1.0; st.has_rate_centered = true;
              st.rem_rate_centered = {c0, c1, c2, AD(0.0)};
              st.total_rate_centered = AD(0.0);
            }
            qc::mc::detail::dropped_rate_bridge_probe = &kind_out;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            if (centered) {
              out3[0] = c0.adjoint(); out3[1] = c1.adjoint(); out3[2] = c2.adjoint();
              if (uncel3) { uncel3[0] = s0.adjoint(); uncel3[1] = s1.adjoint(); uncel3[2] = s2.adjoint(); }
            } else {
              out3[0] = s0.adjoint(); out3[1] = s1.adjoint(); out3[2] = s2.adjoint();
            }
          };
          auto run_manual_suffix_nv = [&](double sp_val, bool centered, int e_dt_val,
                                          DroppedRateBridgeKind& kind_out, double out3[3], double* uncel3) {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(sp_val), s0(0.0), s1(0.0), s2(0.0), c0(0.0), c1(0.0), c2(0.0);
            sp.make_input(); s0.make_input(); s1.make_input(); s2.make_input();
            c0.make_input(); c1.make_input(); c2.make_input();
            qc::mc::Setup<NV> st;
            st.spot = sp;
            st.vdrift.assign(4, NV(0.0));
            st.diff.assign(4, NV(0.0));
            st.rem_rate = {s0, s1, s2, NV(0.0)};
            st.total_rate = NV(0.0);
            if (centered) {
              st.e_dt = e_dt_val; st.q_dt = 1.0; st.has_rate_centered = true;
              st.rem_rate_centered = {c0, c1, c2, NV(0.0)};
              st.total_rate_centered = NV(0.0);
            }
            qc::mc::detail::dropped_rate_bridge_probe = &kind_out;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            if (centered) {
              out3[0] = c0.adjoint(); out3[1] = c1.adjoint(); out3[2] = c2.adjoint();
              if (uncel3) { uncel3[0] = s0.adjoint(); uncel3[1] = s1.adjoint(); uncel3[2] = s2.adjoint(); }
            } else {
              out3[0] = s0.adjoint(); out3[1] = s1.adjoint(); out3[2] = s2.adjoint();
            }
          };
          run_manual_suffix_ad(kDenorm, false, 0, km1_a, ms1_a, nullptr);
          run_manual_suffix_nv(kDenorm, false, 0, km1_n, ms1_n, nullptr);
          run_manual_suffix_ad(4.0 * kDenorm, false, 0, km4_a, ms4_a, nullptr);
          run_manual_suffix_nv(4.0 * kDenorm, false, 0, km4_n, ms4_n, nullptr);
          run_manual_suffix_ad(kDenorm, true, 0, kmc1_a, msc1_a, msc1_u_a);
          run_manual_suffix_nv(kDenorm, true, 0, kmc1_n, msc1_n, msc1_u_n);
          run_manual_suffix_ad(4.0 * kDenorm, true, 1, kmc4_a, msc4_a, msc4_u_a);
          run_manual_suffix_nv(4.0 * kDenorm, true, 1, kmc4_n, msc4_n, msc4_u_n);
          // Manual-suffix alias-combination rule: rem_rate={h,h,h,passive_zero} at spot=d with 4 equal obs.
          // Three separately rounded -d/4 terms give 0; combined exact -3d/4 rounds to -d on both tapes,
          // for both uncentered and centered (with separate unselected uncentered handle staying 0).
          DroppedRateBridgeKind kal_u_a = DroppedRateBridgeKind::None, kal_u_n = DroppedRateBridgeKind::None;
          DroppedRateBridgeKind kal_c_a = DroppedRateBridgeKind::None, kal_c_n = DroppedRateBridgeKind::None;
          double al_u_a = 0.0, al_u_n = 0.0, al_c_a = 0.0, al_c_n = 0.0, al_cu_a = 1.0, al_cu_n = 1.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
            qc::mc::Setup<AD> st;
            st.spot = sp; st.vdrift.assign(4, AD(0.0)); st.diff.assign(4, AD(0.0));
            st.rem_rate = {h, h, h, AD(0.0)}; st.total_rate = AD(0.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kal_u_a;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            al_u_a = h.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
            qc::mc::Setup<NV> st;
            st.spot = sp; st.vdrift.assign(4, NV(0.0)); st.diff.assign(4, NV(0.0));
            st.rem_rate = {h, h, h, NV(0.0)}; st.total_rate = NV(0.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kal_u_n;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            al_u_n = h.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(kDenorm), hu(0.0), hc(0.0); sp.make_input(); hu.make_input(); hc.make_input();
            qc::mc::Setup<AD> st;
            st.spot = sp; st.vdrift.assign(4, AD(0.0)); st.diff.assign(4, AD(0.0));
            st.rem_rate = {hu, hu, hu, AD(0.0)}; st.total_rate = AD(0.0);
            st.e_dt = 0; st.q_dt = 1.0; st.has_rate_centered = true;
            st.rem_rate_centered = {hc, hc, hc, AD(0.0)}; st.total_rate_centered = AD(0.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kal_c_a;
            AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            al_c_a = hc.adjoint(); al_cu_a = hu.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(kDenorm), hu(0.0), hc(0.0); sp.make_input(); hu.make_input(); hc.make_input();
            qc::mc::Setup<NV> st;
            st.spot = sp; st.vdrift.assign(4, NV(0.0)); st.diff.assign(4, NV(0.0));
            st.rem_rate = {hu, hu, hu, NV(0.0)}; st.total_rate = NV(0.0);
            st.e_dt = 0; st.q_dt = 1.0; st.has_rate_centered = true;
            st.rem_rate_centered = {hc, hc, hc, NV(0.0)}; st.total_rate_centered = NV(0.0);
            qc::mc::detail::dropped_rate_bridge_probe = &kal_c_n;
            NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
            qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            pay.adjoint() = 1.0; t.propagate_all();
            al_c_n = hc.adjoint(); al_cu_n = hu.adjoint();
          }
          CHECK(kp_a == DroppedRateBridgeKind::PublicRate && kp_n == DroppedRateBridgeKind::PublicRate &&
                ko_a == DroppedRateBridgeKind::OriginalRate && ko_n == DroppedRateBridgeKind::OriginalRate &&
                km1_a == DroppedRateBridgeKind::ManualSuffix && km1_n == DroppedRateBridgeKind::ManualSuffix &&
                km4_a == DroppedRateBridgeKind::ManualSuffix && km4_n == DroppedRateBridgeKind::ManualSuffix &&
                kmc1_a == DroppedRateBridgeKind::ManualSuffix && kmc1_n == DroppedRateBridgeKind::ManualSuffix &&
                kmc4_a == DroppedRateBridgeKind::ManualSuffix && kmc4_n == DroppedRateBridgeKind::ManualSuffix &&
                kal_u_a == DroppedRateBridgeKind::ManualSuffix && kal_u_n == DroppedRateBridgeKind::ManualSuffix &&
                kal_c_a == DroppedRateBridgeKind::ManualSuffix && kal_c_n == DroppedRateBridgeKind::ManualSuffix &&
                dr3_pub_a == -kDenorm && dr3_pub_n == -kDenorm &&
                dr3_clr_a == -kDenorm && dr3_clr_n == -kDenorm &&
                ms1_a[0] == 0.0 && ms1_a[1] == 0.0 && ms1_a[2] == 0.0 &&
                ms1_n[0] == 0.0 && ms1_n[1] == 0.0 && ms1_n[2] == 0.0 &&
                ms4_a[0] == -kDenorm && ms4_a[1] == -kDenorm && ms4_a[2] == -kDenorm &&
                ms4_n[0] == -kDenorm && ms4_n[1] == -kDenorm && ms4_n[2] == -kDenorm &&
                msc1_a[0] == 0.0 && msc1_a[1] == 0.0 && msc1_a[2] == 0.0 &&
                msc1_n[0] == 0.0 && msc1_n[1] == 0.0 && msc1_n[2] == 0.0 &&
                msc1_u_a[0] == 0.0 && msc1_u_a[1] == 0.0 && msc1_u_a[2] == 0.0 &&
                msc1_u_n[0] == 0.0 && msc1_u_n[1] == 0.0 && msc1_u_n[2] == 0.0 &&
                msc4_a[0] == -2.0 * kDenorm && msc4_a[1] == -2.0 * kDenorm && msc4_a[2] == -2.0 * kDenorm &&
                msc4_n[0] == -2.0 * kDenorm && msc4_n[1] == -2.0 * kDenorm && msc4_n[2] == -2.0 * kDenorm &&
                msc4_u_a[0] == 0.0 && msc4_u_a[1] == 0.0 && msc4_u_a[2] == 0.0 &&
                msc4_u_n[0] == 0.0 && msc4_u_n[1] == 0.0 && msc4_u_n[2] == 0.0 &&
                al_u_a == -kDenorm && al_u_n == -kDenorm &&
                al_c_a == -kDenorm && al_c_n == -kDenorm &&
                al_cu_a == 0.0 && al_cu_n == 0.0,
                "NC-03 dropped-rate bridge controls failed (pub=%.17g/%.17g orig=%.17g/%.17g msc4=%.17g/%.17g al=%.17g/%.17g/%.17g/%.17g)",
                dr3_pub_a, dr3_pub_n, dr3_clr_a, dr3_clr_n, msc4_a[0], msc4_n[0], al_u_a, al_u_n, al_c_a, al_c_n);

          // ExactScaledPos self-addition, limb-erasure, INT64_MIN shift, and aliased subtract_signed controls:
          {
            qc::mc::detail::ExactScaledPos sp_self;
            sp_self.add(1.0, 0);
            sp_self.add(1.0, 63);  // bit 63 of limb 0 -> doubling leaves word 2 and carries into limb 1
            sp_self.add_from(sp_self);
            double sm_out = 0.0;
            int64_t se_out = 0;
            CHECK(sp_self.to_mant_exp(sm_out, se_out) &&
                  sp_self.limbs.size() == 2 &&
                  sp_self.limbs.at(0) == 2ull &&
                  sp_self.limbs.at(1) == 1ull &&
                  sm_out == 0.5 && se_out == 65,
                  "NC-03 ExactScaledPos::add_from(self) carry-propagation failed (limbs=%zu m=%.17g e=%lld)",
                  sp_self.limbs.size(), sm_out, static_cast<long long>(se_out));

            // Pure 2^63 limb erasure on self-addition (iterated limb 0 sums to 0 and is erased):
            qc::mc::detail::ExactScaledPos sp_erase;
            sp_erase.add(1.0, 63);
            sp_erase.add_from(sp_erase);
            double em_out = 0.0;
            int64_t ee_out = 0;
            CHECK(sp_erase.to_mant_exp(em_out, ee_out) &&
                  sp_erase.limbs.size() == 1 &&
                  sp_erase.limbs.find(0) == sp_erase.limbs.end() &&
                  sp_erase.limbs.at(1) == 1ull &&
                  em_out == 0.5 && ee_out == 65,
                  "NC-03 ExactScaledPos::add_from(self) limb-erasure failed (limbs=%zu m=%.17g e=%lld)",
                  sp_erase.limbs.size(), em_out, static_cast<long long>(ee_out));

            // Extreme INT64_MAX + INT64_MIN shift quotient without signed-overflow UB:
            qc::mc::detail::ExactScaledPos sp_imax;
            sp_imax.add(2.0, std::numeric_limits<int64_t>::max());
            double q_min_shift = 0.0;
            CHECK(sp_imax.div_u64_pow2_to_double(1ull, 1.0, std::numeric_limits<int64_t>::min(), q_min_shift) &&
                  q_min_shift == 1.0,
                  "NC-03 ExactScaledPos::div_u64_pow2_to_double INT64_MIN shift failed (got=%.17g)", q_min_shift);

            // Aliased subtract_signed controls (mag_out aliasing EITHER big OR smaller operand, finite & non-finite):
            {
              qc::mc::detail::ExactScaledPos a_pos, a_neg;
              a_pos.add(2.0, 0);
              a_neg.add(1.0, 0);
              int sgn1 = 0;
              double q1 = 0.0;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(a_pos, a_neg, sgn1, a_pos) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::Ok &&
                    sgn1 == 1 && a_pos.div_u64_pow2_to_double(1ull, 1.0, 0, q1) && q1 == 1.0,
                    "NC-03 ExactScaledPos::subtract_signed(pos, neg, pos) alias failed (sgn=%d q=%.17g)", sgn1, q1);
            }
            {
              qc::mc::detail::ExactScaledPos a2_pos, a2_neg;
              a2_pos.add(2.0, 0);
              a2_neg.add(1.0, 0);
              int sgn1b = 0;
              double q1b = 0.0, q1b_pos = 0.0;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(a2_pos, a2_neg, sgn1b, a2_neg) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::Ok &&
                    sgn1b == 1 &&
                    a2_neg.div_u64_pow2_to_double(1ull, 1.0, 0, q1b) && q1b == 1.0 &&
                    a2_pos.div_u64_pow2_to_double(1ull, 1.0, 0, q1b_pos) && q1b_pos == 2.0,
                    "NC-03 ExactScaledPos::subtract_signed(2, 1, neg) smaller-operand alias failed (sgn=%d q=%.17g pos=%.17g)",
                    sgn1b, q1b, q1b_pos);
            }
            {
              qc::mc::detail::ExactScaledPos b_pos, b_neg;
              b_pos.add(1.0, 0);
              b_neg.add(2.0, 0);
              int sgn2 = 0;
              double q2 = 0.0;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(b_pos, b_neg, sgn2, b_neg) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::Ok &&
                    sgn2 == -1 && b_neg.div_u64_pow2_to_double(1ull, 1.0, 0, q2) && q2 == 1.0,
                    "NC-03 ExactScaledPos::subtract_signed(pos, neg, neg) alias failed (sgn=%d q=%.17g)", sgn2, q2);
            }
            {
              qc::mc::detail::ExactScaledPos b2_pos, b2_neg;
              b2_pos.add(1.0, 0);
              b2_neg.add(2.0, 0);
              int sgn2b = 0;
              double q2b = 0.0, q2b_neg = 0.0;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(b2_pos, b2_neg, sgn2b, b2_pos) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::Ok &&
                    sgn2b == -1 &&
                    b2_pos.div_u64_pow2_to_double(1ull, 1.0, 0, q2b) && q2b == 1.0 &&
                    b2_neg.div_u64_pow2_to_double(1ull, 1.0, 0, q2b_neg) && q2b_neg == 2.0,
                    "NC-03 ExactScaledPos::subtract_signed(1, 2, pos) smaller-operand alias failed (sgn=%d q=%.17g neg=%.17g)",
                    sgn2b, q2b, q2b_neg);
            }
            // Widely separated two-limb gap-free signed difference & midpoint rounding control:
            //   pos = 2^(64 * 10^12), neg = 1 -> zero gap allocation (limbs.size() == 1 each),
            //   rounded quotient at shift -(64 * 10^12) == 1.0; adding 2^(N-54) to neg creates
            //   exact 1 - 2^-54 - 2^-N strictly below midpoint -> rounds to nextafter(1.0, 0.0)
            //   (vs exact 1 - 2^-54 without the 2^0 borrow -> rounds to even 1.0).
            {
              constexpr int64_t kWideExp = 64000000000000LL;
              qc::mc::detail::ExactScaledPos w_pos, w_neg_1, w_neg_mid, w_neg_below;
              w_pos.add(1.0, kWideExp);
              w_neg_1.add(1.0, 0);
              w_neg_mid.add(1.0, kWideExp - 54);
              w_neg_below.add(1.0, kWideExp - 54);
              w_neg_below.add(1.0, 0);
              int ws1 = 0, ws2 = 0, ws3 = 0;
              double wq1 = 0.0, wq2 = 0.0, wq3 = 0.0;
              const bool ok1 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  w_pos, w_neg_1, 0ull, 1ull, -kWideExp, ws1, wq1);
              const bool ok2 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  w_pos, w_neg_mid, 0ull, 1ull, -kWideExp, ws2, wq2);
              const bool ok3 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  w_pos, w_neg_below, 0ull, 1ull, -kWideExp, ws3, wq3);
              CHECK(ok1 && ws1 == 1 && wq1 == 1.0 &&
                    ok2 && ws2 == 1 && wq2 == 1.0 &&
                    ok3 && ws3 == 1 && wq3 == std::nextafter(1.0, 0.0) &&
                    w_pos.limbs.size() == 1 && w_neg_1.limbs.size() == 1 && w_neg_below.limbs.size() == 2,
                    "NC-03 wide-gap gap-free signed diff rounding failed (q1=%.17g q2=%.17g q3=%.17g limbs=%zu/%zu/%zu)",
                    wq1, wq2, wq3, w_pos.limbs.size(), w_neg_1.limbs.size(), w_neg_below.limbs.size());
            }
            // Dense borrow-chain control for single-pass O(#limbs) diff_top_limb:
            //   B = 2^64, n = 256: B^n - (B^n - 1) == 1 and (B^n - 1) - B^n == -1,
            //   plus B^n - (B^n - 3) == 3 across 256 contiguous UINT64_MAX limbs.
            {
              constexpr int64_t kDenseN = 256;
              qc::mc::detail::ExactScaledPos d_pos, d_neg_1, d_neg_3;
              d_pos.limbs[kDenseN] = 1ull;
              for (int64_t k = 0; k < kDenseN; ++k) {
                d_neg_1.limbs[k] = ~uint64_t(0);
                d_neg_3.limbs[k] = (k == 0) ? (~uint64_t(0) - 2ull) : ~uint64_t(0);
              }
              int ds1 = 0, ds2 = 0, ds3 = 0;
              double dq1 = 0.0, dq2 = 0.0, dq3 = 0.0;
              const bool dok1 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  d_pos, d_neg_1, 0ull, 1ull, 0, ds1, dq1);
              const bool dok2 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  d_neg_1, d_pos, 0ull, 1ull, 0, ds2, dq2);
              const bool dok3 = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  d_pos, d_neg_3, 0ull, 1ull, 0, ds3, dq3);
              CHECK(dok1 && ds1 == 1 && dq1 == 1.0 &&
                    dok2 && ds2 == -1 && dq2 == 1.0 &&
                    dok3 && ds3 == 1 && dq3 == 3.0,
                    "NC-03 dense borrow-chain signed diff failed (s=%d/%d/%d q=%.17g/%.17g/%.17g)",
                    ds1, ds2, ds3, dq1, dq2, dq3);
            }
            // Two-word denominator (d_hi != 0) exact midpoint & adjacent-numerator controls:
            //   D = 2^64 + 1 (d_hi = 1, d_lo = 1), N = D * (2^53 + 1) = 2^117 + 2^64 + 2^53 + 1,
            //   shift = -53:
            //     (N - 1) / (D * 2^53) < 1 + 2^-53 -> 1.0,
            //     N       / (D * 2^53) == 1 + 2^-53 (exact tie to even 1.0) -> 1.0,
            //     (N + 1) / (D * 2^53) > 1 + 2^-53 -> nextafter(1.0, 2.0),
            //   verified in both operand orders (sgn == +1 and -1) and with a common high-limb
            //   cancellation offset (2^256) so both non-trivial subtraction and d_hi != 0 execute.
            {
              auto make_num_with_offset = [](uint64_t low_delta, bool add_off) {
                qc::mc::detail::ExactScaledPos x;
                x.limbs[0] = (1ull << 53) + low_delta;
                x.limbs[1] = (1ull << 53) + 1ull;  // 2^117 + 2^64
                if (add_off) x.limbs[4] = 1ull;    // + 2^256
                return x;
              };
              const auto n_m1 = make_num_with_offset(0ull, false);
              const auto n_ex = make_num_with_offset(1ull, false);
              const auto n_p1 = make_num_with_offset(2ull, false);
              const qc::mc::detail::ExactScaledPos zero_p;
              const auto off_n_m1 = make_num_with_offset(0ull, true);
              const auto off_n_ex = make_num_with_offset(1ull, true);
              const auto off_n_p1 = make_num_with_offset(2ull, true);
              qc::mc::detail::ExactScaledPos off_only;
              off_only.limbs[4] = 1ull;
              const double next1 = std::nextafter(1.0, 2.0);
              auto check_u128_case = [&](const qc::mc::detail::ExactScaledPos& a,
                                         const qc::mc::detail::ExactScaledPos& b,
                                         int want_sgn, double want_q, const char* tag) {
                int sgn = 0;
                double q = 0.0;
                const bool ok_d = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                    a, b, 1ull, 1ull, -53, sgn, q);
                CHECK(ok_d && sgn == want_sgn && q == want_q,
                      "NC-03 two-word denom %s failed (ok=%d sgn=%d want_sgn=%d q=%.17g want=%.17g)",
                      tag, int(ok_d), sgn, want_sgn, q, want_q);
              };
              check_u128_case(n_m1, zero_p, 1, 1.0, "N-1 pos");
              check_u128_case(zero_p, n_m1, -1, 1.0, "N-1 neg");
              check_u128_case(n_ex, zero_p, 1, 1.0, "N exact pos");
              check_u128_case(zero_p, n_ex, -1, 1.0, "N exact neg");
              check_u128_case(n_p1, zero_p, 1, next1, "N+1 pos");
              check_u128_case(zero_p, n_p1, -1, next1, "N+1 neg");
              check_u128_case(off_n_m1, off_only, 1, 1.0, "offset N-1 pos");
              check_u128_case(off_only, off_n_m1, -1, 1.0, "offset N-1 neg");
              check_u128_case(off_n_ex, off_only, 1, 1.0, "offset N exact pos");
              check_u128_case(off_only, off_n_ex, -1, 1.0, "offset N exact neg");
              check_u128_case(off_n_p1, off_only, 1, next1, "offset N+1 pos");
              check_u128_case(off_only, off_n_p1, -1, next1, "offset N+1 neg");
            }
            {
              qc::mc::detail::ExactScaledPos c_pos, c_neg;
              c_pos.add(2.0, 0);
              c_neg.add(2.0, 0);
              int sgn3 = 1;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(c_pos, c_neg, sgn3, c_pos) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::Ok &&
                    sgn3 == 0 && c_pos.empty(),
                    "NC-03 ExactScaledPos::subtract_signed equal alias failed");
            }
            {
              qc::mc::detail::ExactScaledPos nf_pos, fin_neg;
              nf_pos.add(std::numeric_limits<double>::infinity(), 0);
              fin_neg.add(1.0, 0);
              int sgn4 = 1;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(nf_pos, fin_neg, sgn4, nf_pos) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::NonFinite &&
                    sgn4 == 0 && nf_pos.has_nonfinite,
                    "NC-03 ExactScaledPos::subtract_signed non-finite pos alias failed");
            }
            {
              qc::mc::detail::ExactScaledPos fin_pos, nf_neg;
              fin_pos.add(1.0, 0);
              nf_neg.add(std::numeric_limits<double>::quiet_NaN(), 0);
              int sgn5 = 1;
              CHECK(qc::mc::detail::ExactScaledPos::subtract_signed(fin_pos, nf_neg, sgn5, nf_neg) ==
                        qc::mc::detail::ExactScaledPos::SubtractStatus::NonFinite &&
                    sgn5 == 0 && nf_neg.has_nonfinite,
                    "NC-03 ExactScaledPos::subtract_signed non-finite neg alias failed");
            }
            // Documented borrow-span materialization boundary for finite operands:
            //   span == 4096 -> SubtractStatus::Ok (4096 materialized limbs, !has_nonfinite);
            //   span == 4097 -> SubtractStatus::BorrowSpanExceeded (NOT NonFinite, !has_nonfinite),
            //   while div_signed_diff_u128_pow2_to_double still evaluates the exact rounded quotient.
            {
              constexpr int64_t kLim = qc::mc::detail::ExactScaledPos::kMaxSubtractBorrowSpan;
              qc::mc::detail::ExactScaledPos ok_pos, over_pos, unit_neg, mag_out;
              ok_pos.limbs[kLim] = 1ull;
              over_pos.limbs[kLim + 1] = 1ull;
              unit_neg.limbs[0] = 1ull;
              int sgn_ok = 0, sgn_over = 1, sgn_div = 0;
              double q_div = 0.0;
              const auto st_ok = qc::mc::detail::ExactScaledPos::subtract_signed(ok_pos, unit_neg, sgn_ok, mag_out);
              const bool ok_limbs = (mag_out.limbs.size() == static_cast<size_t>(kLim) && !mag_out.has_nonfinite);
              const auto st_over = qc::mc::detail::ExactScaledPos::subtract_signed(over_pos, unit_neg, sgn_over, mag_out);
              const bool ok_div = qc::mc::detail::ExactScaledPos::div_signed_diff_u128_pow2_to_double(
                  over_pos, unit_neg, 0ull, 1ull, -64 * (kLim + 1), sgn_div, q_div);
              CHECK(st_ok == qc::mc::detail::ExactScaledPos::SubtractStatus::Ok && sgn_ok == 1 && ok_limbs &&
                    st_over == qc::mc::detail::ExactScaledPos::SubtractStatus::BorrowSpanExceeded &&
                    sgn_over == 0 && mag_out.empty() && !mag_out.has_nonfinite &&
                    ok_div && sgn_div == 1 && q_div == 1.0,
                    "NC-03 ExactScaledPos::subtract_signed borrow-span boundary failed (st_ok=%d st_over=%d nf=%d q=%.17g)",
                    int(st_ok), int(st_over), int(mag_out.has_nonfinite), q_div);
            }
          }

          // Single-rounding limb-quotient midpoint controls (no 53-bit truncation before division):
          //   spot=2d, m=4, strike=0, diff=0, vdrift={0,-64,0,0}, rem_rate={h,h,0,0} ->
          //   exact |partial| = 2d*(1 + exp(-64))/4 > d/2 -> rounds to -d (NOT 0!).
          //   Companion exact midpoint (vdrift={0,0,0,0}, rem_rate={h,0,0,0} -> exact -d/2) rounds to even 0.
          {
            double mp_above_a = 0.0, mp_above_n = 0.0, mp_exact_a = 1.0, mp_exact_n = 1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0 * kDenorm), h(0.0); sp.make_input(); h.make_input();
              qc::mc::Setup<AD> st;
              st.spot = sp; st.diff.assign(4, AD(0.0));
              st.vdrift = {AD(0.0), AD(-64.0), AD(0.0), AD(0.0)};
              st.rem_rate = {h, h, AD(0.0), AD(0.0)}; st.total_rate = AD(0.0);
              AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mp_above_a = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0 * kDenorm), h(0.0); sp.make_input(); h.make_input();
              qc::mc::Setup<NV> st;
              st.spot = sp; st.diff.assign(4, NV(0.0));
              st.vdrift = {NV(0.0), NV(-64.0), NV(0.0), NV(0.0)};
              st.rem_rate = {h, h, NV(0.0), NV(0.0)}; st.total_rate = NV(0.0);
              NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mp_above_n = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0 * kDenorm), h(0.0); sp.make_input(); h.make_input();
              qc::mc::Setup<AD> st;
              st.spot = sp; st.diff.assign(4, AD(0.0));
              st.vdrift.assign(4, AD(0.0));
              st.rem_rate = {h, AD(0.0), AD(0.0), AD(0.0)}; st.total_rate = AD(0.0);
              AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mp_exact_a = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0 * kDenorm), h(0.0); sp.make_input(); h.make_input();
              qc::mc::Setup<NV> st;
              st.spot = sp; st.diff.assign(4, NV(0.0));
              st.vdrift.assign(4, NV(0.0));
              st.rem_rate = {h, NV(0.0), NV(0.0), NV(0.0)}; st.total_rate = NV(0.0);
              NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mp_exact_n = h.adjoint();
            }
            CHECK(mp_above_a == -kDenorm && mp_above_n == -kDenorm &&
                  mp_exact_a == 0.0 && mp_exact_n == 0.0,
                  "NC-03 single-rounding limb-quotient midpoint control failed (above=%.17g/%.17g exact=%.17g/%.17g)",
                  mp_above_a, mp_above_n, mp_exact_a, mp_exact_n);
          }

          // Consistent derivative source for manual centered setups across loop switches:
          // same distinct handles in rem_rate={u0,u1,u2,0} vs rem_rate_centered={c0,c1,c2,0} with e_dt=1
          // MUST differentiate c0,c1,c2 (and leave u0,u1,u2 at 0) on Ordinary (spot=1), ExactCum (spot=1,
          // vdrift={20,-20,0,0}), AND Bridged ExtremeObs (spot=4d, already checked above) on both tapes!
          {
            using qc::mc::detail::ObsLoopKind;
            auto check_manual_centered_loop = [&](const double vd4[4], ObsLoopKind want_loop, const char* lbl) {
              ObsLoopKind lp_a = ObsLoopKind::None, lp_n = ObsLoopKind::None;
              double ca[3] = {0, 0, 0}, ua[3] = {1, 1, 1}, cn[3] = {0, 0, 0}, un[3] = {1, 1, 1};
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(1.0), u0(0.0), u1(0.0), u2(0.0), c0(0.0), c1(0.0), c2(0.0);
                sp.make_input(); u0.make_input(); u1.make_input(); u2.make_input();
                c0.make_input(); c1.make_input(); c2.make_input();
                qc::mc::Setup<AD> st;
                st.spot = sp; st.diff.assign(4, AD(0.0));
                st.vdrift = {AD(vd4[0]), AD(vd4[1]), AD(vd4[2]), AD(vd4[3])};
                st.rem_rate = {u0, u1, u2, AD(0.0)}; st.total_rate = AD(0.0);
                st.e_dt = 1; st.q_dt = 1.0; st.has_rate_centered = true;
                st.rem_rate_centered = {c0, c1, c2, AD(0.0)}; st.total_rate_centered = AD(0.0);
                qc::mc::detail::obs_loop_probe = &lp_a;
                AD pay = qc::mc::path_payoff(st, z4_0, 0.0);
                qc::mc::detail::obs_loop_probe = nullptr;
                pay.adjoint() = 1.0; t.propagate_all();
                ca[0] = c0.adjoint(); ca[1] = c1.adjoint(); ca[2] = c2.adjoint();
                ua[0] = u0.adjoint(); ua[1] = u1.adjoint(); ua[2] = u2.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(1.0), u0(0.0), u1(0.0), u2(0.0), c0(0.0), c1(0.0), c2(0.0);
                sp.make_input(); u0.make_input(); u1.make_input(); u2.make_input();
                c0.make_input(); c1.make_input(); c2.make_input();
                qc::mc::Setup<NV> st;
                st.spot = sp; st.diff.assign(4, NV(0.0));
                st.vdrift = {NV(vd4[0]), NV(vd4[1]), NV(vd4[2]), NV(vd4[3])};
                st.rem_rate = {u0, u1, u2, NV(0.0)}; st.total_rate = NV(0.0);
                st.e_dt = 1; st.q_dt = 1.0; st.has_rate_centered = true;
                st.rem_rate_centered = {c0, c1, c2, NV(0.0)}; st.total_rate_centered = NV(0.0);
                qc::mc::detail::obs_loop_probe = &lp_n;
                NV pay = qc::mc::path_payoff(st, z4_0, 0.0);
                qc::mc::detail::obs_loop_probe = nullptr;
                pay.adjoint() = 1.0; t.propagate_all();
                cn[0] = c0.adjoint(); cn[1] = c1.adjoint(); cn[2] = c2.adjoint();
                un[0] = u0.adjoint(); un[1] = u1.adjoint(); un[2] = u2.adjoint();
              }
              const double w0 = -0.5 * std::exp(vd4[0]);
              const double w1 = -0.5 * std::exp(vd4[0] + vd4[1]);
              const double w2 = -0.5 * std::exp(vd4[0] + vd4[1] + vd4[2]);
              const double tol = 8.0 * std::numeric_limits<double>::epsilon();
              CHECK(lp_a == want_loop && lp_n == want_loop &&
                    std::fabs(ca[0] - w0) <= tol * std::fabs(w0) && std::fabs(cn[0] - w0) <= tol * std::fabs(w0) &&
                    std::fabs(ca[1] - w1) <= tol * std::fabs(w1) && std::fabs(cn[1] - w1) <= tol * std::fabs(w1) &&
                    std::fabs(ca[2] - w2) <= tol * std::fabs(w2) && std::fabs(cn[2] - w2) <= tol * std::fabs(w2) &&
                    ua[0] == 0.0 && ua[1] == 0.0 && ua[2] == 0.0 &&
                    un[0] == 0.0 && un[1] == 0.0 && un[2] == 0.0,
                    "NC-03 manual centered loop-consistency failed (%s: c=%.17g/%.17g u=%.17g/%.17g)",
                    lbl, ca[1], cn[1], ua[1], un[1]);
            };
            const double vd_ord[4] = {0.0, 0.0, 0.0, 0.0};
            const double vd_ex[4] = {20.0, -20.0, 0.0, 0.0};
            check_manual_centered_loop(vd_ord, ObsLoopKind::Ordinary, "Ordinary");
            check_manual_centered_loop(vd_ex, ObsLoopKind::ExactCum, "ExactCum");
          }

          // Shared volatility handle in bridged ExtremeObs: spot=d, m=T=4, strike=0, rate=0, z={0.5,0.5,0.5,0.5}:
          // Same active zero vol handle across all 4 slots has exact sum d/2 + 3d/8 + d/4 + d/8 = 5d/4 -> d;
          // independent handles each have <= d/2 -> all four round to 0 on both tapes.
          {
            const double z4_half[4] = {0.5, 0.5, 0.5, 0.5};
            double v_sh_a = 0.0, v_sh_n = 0.0;
            double v_ind_a[4] = {1, 1, 1, 1}, v_ind_n[4] = {1, 1, 1, 1};
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm), v_sh(0.0); sp.make_input(); v_sh.make_input();
              std::vector<AD> vs = {v_sh, v_sh, v_sh, v_sh}, rs(4, AD(0.0));
              auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
              AD pay = qc::mc::path_payoff(st, z4_half, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              v_sh_a = v_sh.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm), v_sh(0.0); sp.make_input(); v_sh.make_input();
              std::vector<NV> vs = {v_sh, v_sh, v_sh, v_sh}, rs(4, NV(0.0));
              auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
              NV pay = qc::mc::path_payoff(st, z4_half, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              v_sh_n = v_sh.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm); sp.make_input();
              std::vector<AD> vs(4, AD(0.0)), rs(4, AD(0.0));
              for (auto& x : vs) x.make_input();
              auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
              AD pay = qc::mc::path_payoff(st, z4_half, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              for (int k = 0; k < 4; ++k) v_ind_a[k] = vs[k].adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm); sp.make_input();
              std::vector<NV> vs(4, NV(0.0)), rs(4, NV(0.0));
              for (auto& x : vs) x.make_input();
              auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
              NV pay = qc::mc::path_payoff(st, z4_half, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              for (int k = 0; k < 4; ++k) v_ind_n[k] = vs[k].adjoint();
            }
            CHECK(v_sh_a == kDenorm && v_sh_n == kDenorm &&
                  v_ind_a[0] == 0.0 && v_ind_a[1] == 0.0 && v_ind_a[2] == 0.0 && v_ind_a[3] == 0.0 &&
                  v_ind_n[0] == 0.0 && v_ind_n[1] == 0.0 && v_ind_n[2] == 0.0 && v_ind_n[3] == 0.0,
                  "NC-03 shared-vol bridged vega control failed (sh=%.17g/%.17g want=d ind0=%.17g/%.17g)",
                  v_sh_a, v_sh_n, v_ind_a[0], v_ind_n[0]);
          }

          // Unified single-rounding bridged control when ONE active handle is shared across BOTH
          // rates and vols (d=denorm_min(), spot=d, strike=0, m=T=4, z={0.375,0,0,0}):
          //   rate contribution = -1.5d, vol contribution = +0.375d -> net = -1.125d -> rounds to -d
          //   (separate rounding would yield -2d + 0 = -2d). Companion with distinct rate/vol handles
          //   yields drate=-2d and dvol=0. Also verify mixed uncentered + centered manual suffix
          //   aliasing onto one handle (-d/4 + -2d/4 = -3d/4 -> -d, vs 0 + 0 = 0 if split by map).
          {
            const double z4_mix[4] = {0.375, 0.0, 0.0, 0.0};
            double sh_rv_a = 0.0, sh_rv_n = 0.0;
            double sep_r_a = 0.0, sep_v_a = 1.0, sep_r_n = 0.0, sep_v_n = 1.0;
            double mix_cu_a = 0.0, mix_cu_n = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
              std::vector<AD> vs(4, h), rs(4, h);
              auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
              AD pay = qc::mc::path_payoff(st, z4_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              sh_rv_a = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
              std::vector<NV> vs(4, h), rs(4, h);
              auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
              NV pay = qc::mc::path_payoff(st, z4_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              sh_rv_n = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm), vh(0.0), rh(0.0); sp.make_input(); vh.make_input(); rh.make_input();
              std::vector<AD> vs(4, vh), rs(4, rh);
              auto st = qc::mc::make_setup<AD>(sp, vs, rs, 4.0);
              AD pay = qc::mc::path_payoff(st, z4_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              sep_r_a = rh.adjoint(); sep_v_a = vh.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm), vh(0.0), rh(0.0); sp.make_input(); vh.make_input(); rh.make_input();
              std::vector<NV> vs(4, vh), rs(4, rh);
              auto st = qc::mc::make_setup<NV>(sp, vs, rs, 4.0);
              NV pay = qc::mc::path_payoff(st, z4_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              sep_r_n = rh.adjoint(); sep_v_n = vh.adjoint();
            }
            // Mixed uncentered rem_rate[0]=h (scale 1) + centered rem_rate_centered[1]=h (e_dt=1 -> scale 2):
            // at spot=d, m=4, z=0 -> (-d - 2d)/4 = -0.75d -> rounds to -d on both tapes.
            const double z4_zero_mix[4] = {0.0, 0.0, 0.0, 0.0};
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0), AD(0.0), AD(0.0), AD(0.0)},
                                               {AD(0.0), AD(0.0), AD(0.0), AD(0.0)}, 8.0);  // dt=2 -> e_dt=1, has_rate_centered=true
              st.rate.clear();
              st.rem_rate[0] = h;           // mutated -> suffix_uses_centered(0) == false -> uncentered (-d/4)
              st.rem_rate_centered[1] = h;  // rem_rate[1] unchanged -> suffix_uses_centered(1) == true -> centered (-2d/4)
              AD pay = qc::mc::path_payoff(st, z4_zero_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mix_cu_a = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm), h(0.0); sp.make_input(); h.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0), NV(0.0), NV(0.0), NV(0.0)},
                                               {NV(0.0), NV(0.0), NV(0.0), NV(0.0)}, 8.0);
              st.rate.clear();
              st.rem_rate[0] = h;
              st.rem_rate_centered[1] = h;
              NV pay = qc::mc::path_payoff(st, z4_zero_mix, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              mix_cu_n = h.adjoint();
            }
            CHECK(sh_rv_a == -kDenorm && sh_rv_n == -kDenorm &&
                  sep_r_a == -2.0 * kDenorm && sep_v_a == 0.0 &&
                  sep_r_n == -2.0 * kDenorm && sep_v_n == 0.0 &&
                  mix_cu_a == -kDenorm && mix_cu_n == -kDenorm,
                  "NC-03 unified cross-role bridged rounding failed (sh=%.17g/%.17g sep=%.17g,%.17g/%.17g,%.17g mix_cu=%.17g/%.17g)",
                  sh_rv_a, sh_rv_n, sep_r_a, sep_v_a, sep_r_n, sep_v_n, mix_cu_a, mix_cu_n);
          }

          // Aliased spot + diff exact common-denominator bridged rounding control:
          //   1-step manual setup: active h = 3d, spot = diff[0] = h, passive vdrift[0] = 3d,
          //   z = {-1}, strike = 0, rem_rate = {0}, total_rate = 0 -> log increment = 0,
          //   exact d(pay)/dh = 1 - 3d -> rounds to exact 1.0 (NOT nextafter(1, 0) from 0.75*fl(1/0.75)).
          {
            const double z1_m1[1] = {-1.0};
            double dh_sp_a = 0.0, dh_sp_n = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD h(3.0 * kDenorm); h.make_input();
              qc::mc::Setup<AD> st;
              st.spot = h; st.diff = {h}; st.vdrift = {AD(3.0 * kDenorm)};
              st.rem_rate = {AD(0.0)}; st.total_rate = AD(0.0);
              AD pay = qc::mc::path_payoff(st, z1_m1, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              dh_sp_a = h.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV h(3.0 * kDenorm); h.make_input();
              qc::mc::Setup<NV> st;
              st.spot = h; st.diff = {h}; st.vdrift = {NV(3.0 * kDenorm)};
              st.rem_rate = {NV(0.0)}; st.total_rate = NV(0.0);
              NV pay = qc::mc::path_payoff(st, z1_m1, 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              dh_sp_n = h.adjoint();
            }
            CHECK(dh_sp_a == 1.0 && dh_sp_n == 1.0,
                  "NC-03 aliased spot+diff common-denominator rounding failed (got=%.17g/%.17g want=1.0)",
                  dh_sp_a, dh_sp_n);
          }

          // Partial-stale scaled-rate 2-step control:
          //   d = denorm_min(), spot = strike = 2^1023, T = 1, m = 2, vol = {0,0}, rate = {0, d} ->
          //   unscaled total_rate and rem_rate[0] round to 0 while total_rate_scaled retains d/2.
          //   Replacing ONLY rem_rate[0] with active -d must keep the still-valid scaled total d/2
          //   and price spot*((exp(d)+1)/2 - exp(-d/2)) -> exact 2^-51 across all 3 numeric types
          //   with replacement sensitivity d/d(rep) ~= -2^1022 on both tapes.
          {
            const double sp_hi = std::ldexp(1.0, 1023);
            const double want_p51 = std::ldexp(1.0, -51);
            const double want_drep = -std::ldexp(1.0, 1022);
            const double z2_0[2] = {0.0, 0.0};
            auto sd_ps = qc::mc::make_setup<double>(sp_hi, {0.0, 0.0}, {0.0, kDenorm}, 1.0);
            REQUIRE(sd_ps.rate_shift < -500 && sd_ps.total_rate == 0.0 && sd_ps.rem_rate[0] == 0.0,
                    "NC-03 partial-stale scaled fixture preconditions unexpected");
            sd_ps.rem_rate[0] = -kDenorm;
            const double pd_ps = qc::mc::path_payoff(sd_ps, z2_0, sp_hi);
            double pa_ps = 0.0, pn_ps = 0.0, drep_ps_a = 0.0, drep_ps_n = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(sp_hi), r0(0.0), r1(kDenorm), rep(-kDenorm);
              sp.make_input(); r0.make_input(); r1.make_input(); rep.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0), AD(0.0)}, {r0, r1}, 1.0);
              st.rem_rate[0] = rep;
              AD pay = qc::mc::path_payoff(st, z2_0, sp_hi);
              pa_ps = pay.value(); pay.adjoint() = 1.0; t.propagate_all();
              drep_ps_a = rep.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(sp_hi), r0(0.0), r1(kDenorm), rep(-kDenorm);
              sp.make_input(); r0.make_input(); r1.make_input(); rep.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0), NV(0.0)}, {r0, r1}, 1.0);
              st.rem_rate[0] = rep;
              NV pay = qc::mc::path_payoff(st, z2_0, sp_hi);
              pn_ps = pay.v; pay.adjoint() = 1.0; t.propagate_all();
              drep_ps_n = rep.adjoint();
            }
            CHECK(pd_ps == want_p51 && pa_ps == want_p51 && pn_ps == want_p51 &&
                  std::fabs(drep_ps_a - want_drep) <= 1e-12 * std::fabs(want_drep) &&
                  std::fabs(drep_ps_n - want_drep) <= 1e-12 * std::fabs(want_drep),
                  "NC-03 partial-stale scaled-rate 2-step control failed (p=%.17g/%.17g/%.17g want=%.17g drep=%.17g/%.17g want=%.17g)",
                  pd_ps, pa_ps, pn_ps, want_p51, drep_ps_a, drep_ps_n, want_drep);
          }

          // Zero-strike midpoint refiner with still-valid scaled suffix:
          //   d = denorm_min(), spot = d, strike = 0, T = 1, vol = {0, 128}, rate = {0, d}, z = {0, 0}:
          //   obs0 = d * exp(-d/2), obs1 = d * exp(-4096) << d^2 -> mean < d/2 -> rounds to exact 0.0.
          //   Replacing ONLY total_rate with 1.0 disables whole-curve recovery while leaving
          //   rem_rate_scaled[0] valid; at strike == 0 this replacement MUST keep price == 0.0
          //   across double, AD, and naive::Var (whereas replacing rem_rate[0] with -d makes
          //   obs0 = d * exp(+d) > d -> mean > d/2 -> exact d).
          {
            const double z2_0[2] = {0.0, 0.0};
            auto sd_z0 = qc::mc::make_setup<double>(kDenorm, {0.0, 128.0}, {0.0, kDenorm}, 1.0);
            REQUIRE(sd_z0.rate_shift < -500 && sd_z0.rem_rate[0] == 0.0 && sd_z0.rem_rate_scaled[0] > 0.0,
                    "NC-03 zero-strike scaled-suffix fixture preconditions unexpected");
            const double pd_unch = qc::mc::path_payoff(sd_z0, z2_0, 0.0);
            auto sd_mut_tr = sd_z0;
            sd_mut_tr.total_rate = 1.0;
            const double pd_mut_tr = qc::mc::path_payoff(sd_mut_tr, z2_0, 0.0);
            auto sd_mut_suf = sd_z0;
            sd_mut_suf.rem_rate[0] = -kDenorm;
            const double pd_mut_suf = qc::mc::path_payoff(sd_mut_suf, z2_0, 0.0);
            double pa_unch = 1.0, pa_mut_tr = 1.0, pa_mut_suf = 0.0;
            double pn_unch = 1.0, pn_mut_tr = 1.0, pn_mut_suf = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(kDenorm), v0(0.0), v1(128.0), r0(0.0), r1(kDenorm);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 1.0);
              pa_unch = qc::mc::path_payoff(st, z2_0, 0.0).value();
              auto st_tr = st; st_tr.total_rate = AD(1.0);
              pa_mut_tr = qc::mc::path_payoff(st_tr, z2_0, 0.0).value();
              auto st_sf = st; st_sf.rem_rate[0] = AD(-kDenorm);
              pa_mut_suf = qc::mc::path_payoff(st_sf, z2_0, 0.0).value();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(kDenorm), v0(0.0), v1(128.0), r0(0.0), r1(kDenorm);
              sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 1.0);
              pn_unch = qc::mc::path_payoff(st, z2_0, 0.0).v;
              auto st_tr = st; st_tr.total_rate = NV(1.0);
              pn_mut_tr = qc::mc::path_payoff(st_tr, z2_0, 0.0).v;
              auto st_sf = st; st_sf.rem_rate[0] = NV(-kDenorm);
              pn_mut_suf = qc::mc::path_payoff(st_sf, z2_0, 0.0).v;
            }
            CHECK(pd_unch == 0.0 && pa_unch == 0.0 && pn_unch == 0.0 &&
                  pd_mut_tr == 0.0 && pa_mut_tr == 0.0 && pn_mut_tr == 0.0 &&
                  pd_mut_suf == kDenorm && pa_mut_suf == kDenorm && pn_mut_suf == kDenorm,
                  "NC-03 zero-strike still-valid scaled-suffix refiner failed (unch=%.17g/%.17g/%.17g mut_tr=%.17g/%.17g/%.17g mut_suf=%.17g/%.17g/%.17g)",
                  pd_unch, pa_unch, pn_unch, pd_mut_tr, pa_mut_tr, pn_mut_tr, pd_mut_suf, pa_mut_suf, pn_mut_suf);
          }

          // Independent active scaled-rate controls (manual scaled Setup, rate_shift = -600):
          //   (a) 1-step ATM (spot = strike = 1): active unscaled total_rate = 0 (unselected) and
          //       independent active total_rate_scaled = 1 (selected) -> payoff = 2^-600,
          //       d/d(total_rate_scaled) == 2^-600, d/d(total_rate) == 0.0 on both tapes.
          //   (b) 2-step ATM (spot = strike = 1): active unscaled total_rate/rem_rate[0] = 0 and
          //       independent active total_rate_scaled = 3, rem_rate_scaled[0] = 1 ->
          //       payoff = 2.5 * 2^-600, d/d(total_rate_scaled) == 2^-600,
          //       d/d(rem_rate_scaled[0]) == -2^-601, unselected unscaled adjoints == 0.0.
          //   (c) 2-step deep-ITM (spot = 2, strike = 1, Ordinary + disc_strike path): independent
          //       active total_rate_scaled = 3, rem_rate_scaled[0] = 1 ->
          //       d/d(total_rate_scaled) == +2^-600, d/d(rem_rate_scaled[0]) == -2^-600,
          //       unselected unscaled adjoints == 0.0 on both tapes.
          {
            const double s600 = std::ldexp(1.0, -600);
            const double z1_0[1] = {0.0};
            const double z2_0[2] = {0.0, 0.0};
            qc::mc::Setup<double> md1;
            md1.spot = 1.0; md1.vdrift = {0.0}; md1.diff = {0.0};
            md1.rem_rate = {0.0}; md1.total_rate = 0.0;
            md1.rate_shift = -600; md1.rem_rate_scaled = {0.0}; md1.total_rate_scaled = 1.0;
            const double pd_m1 = qc::mc::path_payoff(md1, z1_0, 1.0);
            qc::mc::Setup<double> md2;
            md2.spot = 1.0; md2.vdrift = {0.0, 0.0}; md2.diff = {0.0, 0.0};
            md2.rem_rate = {0.0, 0.0}; md2.total_rate = 0.0;
            md2.rate_shift = -600; md2.rem_rate_scaled = {1.0, 0.0}; md2.total_rate_scaled = 3.0;
            const double pd_m2 = qc::mc::path_payoff(md2, z2_0, 1.0);
            CHECK(pd_m1 == s600 && pd_m2 == 2.5 * s600,
                  "NC-03 manual scaled-rate double primal failed (m1=%.17g m2=%.17g)", pd_m1, pd_m2);
            auto check_manual_scaled_tape = [&](auto tag_val, const char* tl) {
              using TV = decltype(tag_val);
              using qc::aad::value;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                TV tot_u(0.0), tot_s(1.0);
                tot_u.make_input(); tot_s.make_input();
                qc::mc::Setup<TV> st;
                st.spot = TV(1.0); st.vdrift = {TV(0.0)}; st.diff = {TV(0.0)};
                st.rem_rate = {TV(0.0)}; st.total_rate = tot_u;
                st.rate_shift = -600; st.rem_rate_scaled = {TV(0.0)}; st.total_rate_scaled = tot_s;
                TV pay = qc::mc::path_payoff(st, z1_0, 1.0);
                pay.adjoint() = 1.0; t.propagate_all();
                CHECK(value(pay) == s600 &&
                      std::fabs(tot_s.adjoint() - s600) <= 1e-12 * s600 &&
                      tot_u.adjoint() == 0.0,
                      "NC-03 manual 1-step scaled-total<%s> failed (p=%.17g ds=%.17g du=%.17g)",
                      tl, value(pay), tot_s.adjoint(), tot_u.adjoint());
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                TV tot_u(0.0), suf_u(0.0), tot_s(3.0), suf_s(1.0);
                tot_u.make_input(); suf_u.make_input(); tot_s.make_input(); suf_s.make_input();
                qc::mc::Setup<TV> st;
                st.spot = TV(1.0); st.vdrift = {TV(0.0), TV(0.0)}; st.diff = {TV(0.0), TV(0.0)};
                st.rem_rate = {suf_u, TV(0.0)}; st.total_rate = tot_u;
                st.rate_shift = -600; st.rem_rate_scaled = {suf_s, TV(0.0)}; st.total_rate_scaled = tot_s;
                TV pay = qc::mc::path_payoff(st, z2_0, 1.0);
                pay.adjoint() = 1.0; t.propagate_all();
                CHECK(value(pay) == 2.5 * s600 &&
                      std::fabs(tot_s.adjoint() - s600) <= 1e-12 * s600 &&
                      std::fabs(suf_s.adjoint() - (-0.5 * s600)) <= 1e-12 * s600 &&
                      tot_u.adjoint() == 0.0 && suf_u.adjoint() == 0.0,
                      "NC-03 manual 2-step ATM scaled-rate<%s> failed (p=%.17g dtot_s=%.17g dsuf_s=%.17g dtot_u=%.17g dsuf_u=%.17g)",
                      tl, value(pay), tot_s.adjoint(), suf_s.adjoint(), tot_u.adjoint(), suf_u.adjoint());
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                TV tot_u(0.0), suf_u(0.0), tot_s(3.0), suf_s(1.0);
                tot_u.make_input(); suf_u.make_input(); tot_s.make_input(); suf_s.make_input();
                qc::mc::Setup<TV> st;
                st.spot = TV(2.0); st.vdrift = {TV(0.0), TV(0.0)}; st.diff = {TV(0.0), TV(0.0)};
                st.rem_rate = {suf_u, TV(0.0)}; st.total_rate = tot_u;
                st.rate_shift = -600; st.rem_rate_scaled = {suf_s, TV(0.0)}; st.total_rate_scaled = tot_s;
                TV pay = qc::mc::path_payoff(st, z2_0, 1.0);
                pay.adjoint() = 1.0; t.propagate_all();
                CHECK(value(pay) == 1.0 &&
                      std::fabs(tot_s.adjoint() - s600) <= 1e-12 * s600 &&
                      std::fabs(suf_s.adjoint() - (-s600)) <= 1e-12 * s600 &&
                      tot_u.adjoint() == 0.0 && suf_u.adjoint() == 0.0,
                      "NC-03 manual 2-step ITM scaled-rate<%s> failed (p=%.17g dtot_s=%.17g dsuf_s=%.17g dtot_u=%.17g dsuf_u=%.17g)",
                      tl, value(pay), tot_s.adjoint(), suf_s.adjoint(), tot_u.adjoint(), suf_u.adjoint());
              }
            };
            check_manual_scaled_tape(AD(0.0), "AD");
            check_manual_scaled_tape(NV(0.0), "naive::Var");
          }

          // Stale scaled-rate provenance gating control (1-step spot=strike=T=1, vol=0, rate={2^-600}):
          // (a) Replace only s.total_rate with -a -> OTM (max(1 - exp(a), 0) = 0); must return exact
          //     0.0 across double/AD/naive::Var and passive zero on both tapes (not stale positive ITM).
          // (b) Positive companion: replace only s.total_rate with active +2*a -> ITM payoff ~= 2*a,
          //     differentiating the replacement handle (~1.0) with zero derivative on original rate[0].
          {
            const double a_tiny = std::ldexp(1.0, -600);
            const double z1_0[1] = {0.0};
            auto sd_neg = qc::mc::make_setup<double>(1.0, {0.0}, {a_tiny}, 1.0);
            REQUIRE(sd_neg.rate_shift < -500 && sd_neg.rem_rate_scaled.size() == 1,
                    "NC-03 stale scaled-rate fixture must trigger scaled rates");
            sd_neg.total_rate = -a_tiny;
            const double pd_neg = qc::mc::path_payoff(sd_neg, z1_0, 1.0);
            auto sd_pos = qc::mc::make_setup<double>(1.0, {0.0}, {a_tiny}, 1.0);
            sd_pos.total_rate = 2.0 * a_tiny;
            const double pd_pos = qc::mc::path_payoff(sd_pos, z1_0, 1.0);
            double pa_neg = 1.0, pn_neg = 1.0;
            bool act_neg_a = true, act_neg_n = true;
            double pa_pos = 0.0, pn_pos = 0.0;
            double drep_a = 0.0, dorig_a = 1.0, drep_n = 0.0, dorig_n = 1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), r0(a_tiny), rep_neg(-a_tiny);
              sp.make_input(); r0.make_input(); rep_neg.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0)}, {r0}, 1.0);
              st.total_rate = rep_neg;
              AD pay = qc::mc::path_payoff(st, z1_0, 1.0);
              pa_neg = pay.value();
              act_neg_a = pay.active();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), r0(a_tiny), rep_neg(-a_tiny);
              sp.make_input(); r0.make_input(); rep_neg.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0)}, {r0}, 1.0);
              st.total_rate = rep_neg;
              NV pay = qc::mc::path_payoff(st, z1_0, 1.0);
              pn_neg = pay.v;
              act_neg_n = pay.active();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), r0(a_tiny), rep_pos(2.0 * a_tiny);
              sp.make_input(); r0.make_input(); rep_pos.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0)}, {r0}, 1.0);
              st.total_rate = rep_pos;
              AD pay = qc::mc::path_payoff(st, z1_0, 1.0);
              pa_pos = pay.value();
              pay.adjoint() = 1.0; t.propagate_all();
              drep_a = rep_pos.adjoint(); dorig_a = r0.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), r0(a_tiny), rep_pos(2.0 * a_tiny);
              sp.make_input(); r0.make_input(); rep_pos.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0)}, {r0}, 1.0);
              st.total_rate = rep_pos;
              NV pay = qc::mc::path_payoff(st, z1_0, 1.0);
              pn_pos = pay.v;
              pay.adjoint() = 1.0; t.propagate_all();
              drep_n = rep_pos.adjoint(); dorig_n = r0.adjoint();
            }
            const double want_pos_p = 2.0 * a_tiny;
            CHECK(pd_neg == 0.0 && pa_neg == 0.0 && pn_neg == 0.0 && !act_neg_a && !act_neg_n &&
                  std::fabs(pd_pos - want_pos_p) <= 1e-12 * want_pos_p &&
                  std::fabs(pa_pos - want_pos_p) <= 1e-12 * want_pos_p &&
                  std::fabs(pn_pos - want_pos_p) <= 1e-12 * want_pos_p &&
                  std::fabs(drep_a - 1.0) <= 1e-12 && std::fabs(drep_n - 1.0) <= 1e-12 &&
                  dorig_a == 0.0 && dorig_n == 0.0,
                  "NC-03 stale scaled-rate sign-flip control failed (neg=%.17g/%.17g/%.17g act=%d/%d pos=%.17g/%.17g/%.17g drep=%.17g/%.17g dorig=%.17g/%.17g)",
                  pd_neg, pa_neg, pn_neg, int(act_neg_a), int(act_neg_n),
                  pd_pos, pa_pos, pn_pos, drep_a, drep_n, dorig_a, dorig_n);
          }

          // Provenance-gated effective_rate_vec controls (mutated rem_rate and mutated rate):
          // (a) make_setup(1, {0,0}, {0,0}, 2.0), replace rem_rate[0] with independent active 17.0 ->
          //     exact price = (1 + exp(-17))/2 across double/AD/naive::Var and d/d(rep) = -exp(-17)/2.
          // (b) make_setup(1, {0,0}, {0,17}, 2.0), mutate s.rate[1] = 0.0 ->
          //     exact price = (1 + exp(-17))/2 across double/AD/naive::Var (NOT 1.0!), and bridged
          //     probe does NOT select PublicRate.
          {
            const double z2_0[2] = {0.0, 0.0};
            const double want_p17 = 0.5 * (1.0 + std::exp(-17.0));
            const double want_dr17 = -0.5 * std::exp(-17.0);
            const double tol17 = 8.0 * std::numeric_limits<double>::epsilon();
            auto sd_a = qc::mc::make_setup<double>(1.0, {0.0, 0.0}, {0.0, 0.0}, 2.0);
            sd_a.rem_rate[0] = 17.0;
            const double pd_a = qc::mc::path_payoff(sd_a, z2_0, 0.0);
            auto sd_b = qc::mc::make_setup<double>(1.0, {0.0, 0.0}, {0.0, 17.0}, 2.0);
            sd_b.rate[1] = 0.0;
            const double pd_b = qc::mc::path_payoff(sd_b, z2_0, 0.0);
            double pa_a = 0, dra_a = 0, dr0a_a = 1, dr1a_a = 1, pn_a = 0, drn_a = 0, dr0n_a = 1, dr1n_a = 1;
            double pa_b = 0, pn_b = 0;
            DroppedRateBridgeKind kb_a = DroppedRateBridgeKind::PublicRate, kb_n = DroppedRateBridgeKind::PublicRate;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), r0(0.0), r1(0.0), rep(17.0);
              sp.make_input(); r0.make_input(); r1.make_input(); rep.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0), AD(0.0)}, {r0, r1}, 2.0);
              st.rem_rate[0] = rep;
              AD pay = qc::mc::path_payoff(st, z2_0, 0.0);
              pa_a = pay.value(); pay.adjoint() = 1.0; t.propagate_all();
              dra_a = rep.adjoint(); dr0a_a = r0.adjoint(); dr1a_a = r1.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), r0(0.0), r1(0.0), rep(17.0);
              sp.make_input(); r0.make_input(); r1.make_input(); rep.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0), NV(0.0)}, {r0, r1}, 2.0);
              st.rem_rate[0] = rep;
              NV pay = qc::mc::path_payoff(st, z2_0, 0.0);
              pn_a = pay.v; pay.adjoint() = 1.0; t.propagate_all();
              drn_a = rep.adjoint(); dr0n_a = r0.adjoint(); dr1n_a = r1.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), r0(0.0), r1(17.0); sp.make_input(); r0.make_input(); r1.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {AD(0.0), AD(0.0)}, {r0, r1}, 2.0);
              st.rate[1] = AD(0.0);
              AD pay = qc::mc::path_payoff(st, z2_0, 0.0);
              pa_b = pay.value();
              auto st_br = qc::mc::make_setup<AD>(AD(kDenorm), {AD(0.0), AD(0.0)}, {r0, r1}, 2.0);
              st_br.rate[1] = AD(0.0);
              qc::mc::detail::dropped_rate_bridge_probe = &kb_a;
              (void)qc::mc::path_payoff(st_br, z2_0, 0.0);
              qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), r0(0.0), r1(17.0); sp.make_input(); r0.make_input(); r1.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {NV(0.0), NV(0.0)}, {r0, r1}, 2.0);
              st.rate[1] = NV(0.0);
              NV pay = qc::mc::path_payoff(st, z2_0, 0.0);
              pn_b = pay.v;
              auto st_br = qc::mc::make_setup<NV>(NV(kDenorm), {NV(0.0), NV(0.0)}, {r0, r1}, 2.0);
              st_br.rate[1] = NV(0.0);
              qc::mc::detail::dropped_rate_bridge_probe = &kb_n;
              (void)qc::mc::path_payoff(st_br, z2_0, 0.0);
              qc::mc::detail::dropped_rate_bridge_probe = nullptr;
            }
            CHECK(std::fabs(pd_a - want_p17) <= tol17 && std::fabs(pa_a - want_p17) <= tol17 &&
                  std::fabs(pn_a - want_p17) <= tol17 &&
                  std::fabs(dra_a - want_dr17) <= tol17 * std::fabs(want_dr17) &&
                  std::fabs(drn_a - want_dr17) <= tol17 * std::fabs(want_dr17) &&
                  dr0a_a == 0.0 && dr1a_a == 0.0 && dr0n_a == 0.0 && dr1n_a == 0.0 &&
                  std::fabs(pd_b - want_p17) <= tol17 && std::fabs(pa_b - want_p17) <= tol17 &&
                  std::fabs(pn_b - want_p17) <= tol17 &&
                  kb_a == DroppedRateBridgeKind::ManualSuffix && kb_n == DroppedRateBridgeKind::ManualSuffix,
                  "NC-03 mutated rem_rate/rate provenance control failed (pa=%.17g/%.17g/%.17g pb=%.17g/%.17g/%.17g dr=%.17g/%.17g)",
                  pd_a, pa_a, pn_a, pd_b, pa_b, pn_b, dra_a, drn_a);
          }
        }
      }
}

static void nc03_part3b_bridged_greeks_and_subnormal_rho() {
  using AD = qc::aad::AD;
  using NV = qc::aad::naive::Var;
  constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
        // Subnormal-spot zero-ex extreme-path vega: spot=denorm_min() (obs_log2 < -900 routes to
        // extreme_obs), strike=rate=vol=0, T=2^100, z=0.25 -> exact vega = 2^-1026 on both tapes
        // BOTH with Setup::vol populated AND with Setup::vol cleared!
        {
          const double T100 = std::ldexp(1.0, 100);
          const double z_q = 0.25;
          const double want_v = std::ldexp(1.0, -1026);
          double va_o = 0.0, vn_o = 0.0, va_clr = 0.0, vn_clr = 0.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(kDenorm), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, T100);
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z_q, 1), 0.0);
            pay.adjoint() = 1.0;
            t.propagate_all();
            va_o = vl.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(kDenorm), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, T100);
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z_q, 1), 0.0);
            pay.adjoint() = 1.0;
            t.propagate_all();
            vn_o = vl.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(kDenorm), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            auto sa = qc::mc::make_setup<AD>(sp, {vl}, {rt}, T100);
            sa.vol.clear();
            AD pay = qc::mc::path_payoff(sa, std::span<const double>(&z_q, 1), 0.0);
            pay.adjoint() = 1.0;
            t.propagate_all();
            va_clr = vl.adjoint();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(kDenorm), vl(0.0), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            auto sn = qc::mc::make_setup<NV>(sp, {vl}, {rt}, T100);
            sn.vol.clear();
            NV pay = qc::mc::path_payoff(sn, std::span<const double>(&z_q, 1), 0.0);
            pay.adjoint() = 1.0;
            t.propagate_all();
            vn_clr = vl.adjoint();
          }
          CHECK(va_o == want_v && vn_o == want_v && va_clr == want_v && vn_clr == want_v,
                "NC-03 subnormal-spot zero-ex vega lost (AD=%.17g naive=%.17g clr=%.17g/%.17g want=%.17g)",
                va_o, vn_o, va_clr, vn_clr, want_v);
        }

        // Manual independent-input (vdrift, diff) empty-vol control:
        // spot=2^-950, strike=z=0, rem_rate={0}, independently registered diff=1.0 and vdrift=-0.5.
        // Primal evaluates vdrift + diff*z (NOT factored), so exact partials wrt (vdrift, diff) are
        // (W, 0) where W = 2^-950 * exp(-0.5) (never (0, -W) inferred from vdrift == -0.5*diff^2).
        {
          const double sp_ind = std::ldexp(1.0, -950);
          const double z0_ind = 0.0;
          const double want_w = sp_ind * std::exp(-0.5);
          double dv_a = 0.0, dd_a = 0.0, dv_n = 0.0, dd_n = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(sp_ind), df(1.0), vd(-0.5);
            sp.make_input(); df.make_input(); vd.make_input();
            qc::mc::Setup<AD> s;
            s.spot = sp;
            s.diff = {df};
            s.vdrift = {vd};
            s.rem_rate = {AD(0.0)};
            s.total_rate = AD(0.0);
            AD pay = qc::mc::path_payoff(s, std::span<const double>(&z0_ind, 1), 0.0);
            pay.adjoint() = 1.0; t.propagate_all();
            dv_a = vd.adjoint(); dd_a = df.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(sp_ind), df(1.0), vd(-0.5);
            sp.make_input(); df.make_input(); vd.make_input();
            qc::mc::Setup<NV> s;
            s.spot = sp;
            s.diff = {df};
            s.vdrift = {vd};
            s.rem_rate = {NV(0.0)};
            s.total_rate = NV(0.0);
            NV pay = qc::mc::path_payoff(s, std::span<const double>(&z0_ind, 1), 0.0);
            pay.adjoint() = 1.0; t.propagate_all();
            dv_n = vd.adjoint(); dd_n = df.adjoint();
          }
          CHECK(std::fabs(dv_a - want_w) <= 4.0 * std::numeric_limits<double>::epsilon() * want_w &&
                std::fabs(dv_n - want_w) <= 4.0 * std::numeric_limits<double>::epsilon() * want_w &&
                dd_a == 0.0 && dd_n == 0.0,
                "NC-03 manual independent (vdrift,diff) control failed (dv=%.17g/%.17g want=%.17g dd=%.17g/%.17g)",
                dv_a, dv_n, want_w, dd_a, dd_n);

          // Manual Setup inside the Sterbenz factored window z = 0.5*diff (spot=1, diff=1, vdrift=-1,
          // rem_rate=0, z=0.5, strike=0): uncoupled manual setup MUST NOT substitute diff*(z - 0.5*diff)
          // (which would return 1 and drop vdrift); exact payoff is exp(-0.5) across double, AD, and
          // naive::Var with taped partials d/d(vdrift) = exp(-0.5) and d/d(diff) = 0.5*exp(-0.5).
          // Also verify a make_setup-created Setup whose vdrift[0] is mutated post-construction.
          {
            const double z_half = 0.5;
            const double want_p = std::exp(-0.5);
            const double want_dd = 0.5 * want_p;
            const double tol_p = 4.0 * std::numeric_limits<double>::epsilon() * want_p;
            qc::mc::Setup<double> sd_m;
            sd_m.spot = 1.0; sd_m.diff = {1.0}; sd_m.vdrift = {-1.0}; sd_m.rem_rate = {0.0}; sd_m.total_rate = 0.0;
            const double pd_m = qc::mc::path_payoff(sd_m, std::span<const double>(&z_half, 1), 0.0);
            auto sd_mut = qc::mc::make_setup<double>(1.0, {1.0}, {0.0}, 1.0);
            sd_mut.vdrift[0] = -1.0;
            const double pd_mut = qc::mc::path_payoff(sd_mut, std::span<const double>(&z_half, 1), 0.0);
            double pa_m = 0.0, dva_m = 0.0, dda_m = 0.0, pn_m = 0.0, dvn_m = 0.0, ddn_m = 0.0;
            double pa_mut = 0.0, dva_mut = 0.0, dda_mut = 0.0, pn_mut = 0.0, dvn_mut = 0.0, ddn_mut = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), df(1.0), vd(-1.0);
              sp.make_input(); df.make_input(); vd.make_input();
              qc::mc::Setup<AD> s;
              s.spot = sp; s.diff = {df}; s.vdrift = {vd}; s.rem_rate = {AD(0.0)}; s.total_rate = AD(0.0);
              AD pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              pa_m = pay.value(); pay.adjoint() = 1.0; t.propagate_all();
              dva_m = vd.adjoint(); dda_m = df.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), df(1.0), vd(-1.0);
              sp.make_input(); df.make_input(); vd.make_input();
              qc::mc::Setup<NV> s;
              s.spot = sp; s.diff = {df}; s.vdrift = {vd}; s.rem_rate = {NV(0.0)}; s.total_rate = NV(0.0);
              NV pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              pn_m = pay.v; pay.adjoint() = 1.0; t.propagate_all();
              dvn_m = vd.adjoint(); ddn_m = df.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(1.0), rt(0.0), vd_new(-1.0);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_new.make_input();
              auto s = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_new;
              AD pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              pa_mut = pay.value(); pay.adjoint() = 1.0; t.propagate_all();
              dva_mut = vd_new.adjoint(); dda_mut = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(1.0), rt(0.0), vd_new(-1.0);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_new.make_input();
              auto s = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_new;
              NV pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              pn_mut = pay.v; pay.adjoint() = 1.0; t.propagate_all();
              dvn_mut = vd_new.adjoint(); ddn_mut = vl.adjoint();
            }
            CHECK(std::fabs(pd_m - want_p) <= tol_p && std::fabs(pa_m - want_p) <= tol_p &&
                  std::fabs(pn_m - want_p) <= tol_p &&
                  std::fabs(dva_m - want_p) <= tol_p && std::fabs(dvn_m - want_p) <= tol_p &&
                  std::fabs(dda_m - want_dd) <= tol_p && std::fabs(ddn_m - want_dd) <= tol_p &&
                  std::fabs(pd_mut - want_p) <= tol_p && std::fabs(pa_mut - want_p) <= tol_p &&
                  std::fabs(pn_mut - want_p) <= tol_p &&
                  std::fabs(dva_mut - want_p) <= tol_p && std::fabs(dvn_mut - want_p) <= tol_p &&
                  std::fabs(dda_mut - want_dd) <= tol_p && std::fabs(ddn_mut - want_dd) <= tol_p,
                  "NC-03 manual/mutated factored-window (vdrift=-1, diff=1, z=0.5) control failed "
                  "(p=%.17g/%.17g/%.17g mut=%.17g/%.17g/%.17g want=%.17g dv=%.17g/%.17g dd=%.17g/%.17g)",
                  pd_m, pa_m, pn_m, pd_mut, pa_mut, pn_mut, want_p, dva_m, dvn_m, dda_m, ddn_m);

            // Independent handle-ID check (same primal value -0.5, new active handle at z=0.5) AND
            // independent effective_vol_ptr coupling gate (spot=2^-950, z=0 outside factored window,
            // bridged ExtremeObs with s.vol still populated and vdrift replaced by same-value handle):
            double id_pa = 0, id_dva = 0, id_dla = 0, id_pn = 0, id_dvn = 0, id_dln = 0;
            double ev_dva = 0, ev_dla = 1, ev_dvn = 0, ev_dln = 1;
            const double sp_br = std::ldexp(1.0, -950);
            const double z0_br = 0.0;
            const double want_w_br = sp_br * std::exp(-0.5);
            const double tol_br = 4.0 * std::numeric_limits<double>::epsilon() * want_w_br;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(1.0), rt(0.0), vd_same(-0.5);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_same.make_input();
              auto s = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_same;
              AD pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              id_pa = pay.value(); pay.adjoint() = 1.0; t.propagate_all();
              id_dva = vd_same.adjoint(); id_dla = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(1.0), rt(0.0), vd_same(-0.5);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_same.make_input();
              auto s = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_same;
              NV pay = qc::mc::path_payoff(s, std::span<const double>(&z_half, 1), 0.0);
              id_pn = pay.v; pay.adjoint() = 1.0; t.propagate_all();
              id_dvn = vd_same.adjoint(); id_dln = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(sp_br), vl(1.0), rt(0.0), vd_same(-0.5);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_same.make_input();
              auto s = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_same;  // s.vol remains populated; z=0 bypasses use_factored_step -> isolates effective_vol_ptr!
              AD pay = qc::mc::path_payoff(s, std::span<const double>(&z0_br, 1), 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              ev_dva = vd_same.adjoint(); ev_dla = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(sp_br), vl(1.0), rt(0.0), vd_same(-0.5);
              sp.make_input(); vl.make_input(); rt.make_input(); vd_same.make_input();
              auto s = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0);
              s.vdrift[0] = vd_same;
              NV pay = qc::mc::path_payoff(s, std::span<const double>(&z0_br, 1), 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              ev_dvn = vd_same.adjoint(); ev_dln = vl.adjoint();
            }
            CHECK(std::fabs(id_pa - 1.0) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(id_pn - 1.0) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(id_dva - 1.0) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(id_dvn - 1.0) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(id_dla - 0.5) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(id_dln - 0.5) <= 4.0 * std::numeric_limits<double>::epsilon() &&
                  std::fabs(ev_dva - want_w_br) <= tol_br && std::fabs(ev_dvn - want_w_br) <= tol_br &&
                  ev_dla == 0.0 && ev_dln == 0.0,
                  "NC-03 same-value vdrift ID / effective_vol_ptr gate control failed "
                  "(id_dv=%.17g/%.17g id_dl=%.17g/%.17g ev_dv=%.17g/%.17g ev_dl=%.17g/%.17g)",
                  id_dva, id_dvn, id_dla, id_dln, ev_dva, ev_dvn, ev_dla, ev_dln);
          }
        }

        // Exact-recovery per-step cancellation parity (large-vol step 1 cancels to 0):
        // dt=1 (T=2, m=2), spot=1, strike=0, rate={0,0}, vol={1, 2^30}, z={1.5, 2^29} ->
        // step 0 net=+1, step 1 net=(-2^59+2^59)=0 -> exact price = exp(1) across double, AD,
        // and naive::Var (never (1-2^59)+2^59 -> 0).
        {
          const double z_grp[2] = {1.5, std::ldexp(1.0, 29)};
          const double v1 = std::ldexp(1.0, 30);
          const double want_e = std::exp(1.0);
          const auto sd_g = qc::mc::make_setup<double>(1.0, {1.0, v1}, {0.0, 0.0}, 2.0);
          const double pd_g = qc::mc::path_payoff(sd_g, z_grp, 0.0);
          double pa_g = 0.0, pn_g = 0.0;
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(1.0), AD(v1)}, rt{AD(0.0), AD(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            const auto sa = qc::mc::make_setup<AD>(sp, vl, rt, 2.0);
            pa_g = qc::mc::path_payoff(sa, z_grp, 0.0).value();
          }
          {
            qc::aad::Tape t;
            qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(1.0), NV(v1)}, rt{NV(0.0), NV(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            const auto sn = qc::mc::make_setup<NV>(sp, vl, rt, 2.0);
            pn_g = qc::mc::path_payoff(sn, z_grp, 0.0).v;
          }
          CHECK(std::fabs(pd_g - want_e) <= 1e-14 * want_e &&
                std::fabs(pa_g - want_e) <= 1e-14 * want_e &&
                std::fabs(pn_g - want_e) <= 1e-14 * want_e,
                "NC-03 large-vol cancelling step lost exp(1) (d=%.17g AD=%.17g naive=%.17g want=%.17g)",
                pd_g, pa_g, pn_g, want_e);
        }

        // Cross-step cumulative-log cancellation oracle: T=3, dt=1, spot=1, strike=0,
        // rate={0,0,0}, vol={2^30, 1, 2^30}, z={-2^29, 1.5, 3*2^29} -> step increments
        // {-2^60, +1, +2^60}. Observations 0 and 1 underflow to 0 while observation 2 has exact
        // cumulative log +1 -> payoff = exp(1)/3, dspot = exp(1)/3, dvol[1] = 0.5*exp(1)/3 across
        // double, AD, and naive::Var (binary64 cum loses +1 and erroneously emits 1/3).
        {
          const double v_big = std::ldexp(1.0, 30);
          const double z_xstep[3] = {-std::ldexp(1.0, 29), 1.5, 3.0 * std::ldexp(1.0, 29)};
          const double want_p = std::exp(1.0) / 3.0;
          const double want_v1 = 0.5 * want_p;
          const double pd_x = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {v_big, 1.0, v_big}, {0.0, 0.0, 0.0}, 3.0), z_xstep, 0.0);
          double pa_x = 0.0, da_x = 0.0, v1a_x = 0.0, pn_x = 0.0, dn_x = 0.0, v1n_x = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(v_big), AD(1.0), AD(v_big)}, rt{AD(0.0), AD(0.0), AD(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 3.0), z_xstep, 0.0);
            pa_x = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            da_x = sp.adjoint(); v1a_x = vl[1].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(v_big), NV(1.0), NV(v_big)}, rt{NV(0.0), NV(0.0), NV(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 3.0), z_xstep, 0.0);
            pn_x = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            dn_x = sp.adjoint(); v1n_x = vl[1].adjoint();
          }
          CHECK(std::fabs(pd_x - want_p) <= 1e-14 * want_p &&
                std::fabs(pa_x - want_p) <= 1e-14 * want_p &&
                std::fabs(pn_x - want_p) <= 1e-14 * want_p &&
                std::fabs(da_x - want_p) <= 1e-14 * want_p &&
                std::fabs(dn_x - want_p) <= 1e-14 * want_p &&
                std::fabs(v1a_x - want_v1) <= 1e-14 * want_v1 &&
                std::fabs(v1n_x - want_v1) <= 1e-14 * want_v1,
                "NC-03 cross-step log cancellation lost exp(1)/3 (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g v1=%.17g/%.17g)",
                pd_x, pa_x, pn_x, want_p, da_x, dn_x, v1a_x, v1n_x);
        }

        // Unrounded suffix-rate cancellation oracle: H = 2^60, T = 3 (dt = 1), spot = 1,
        // strike = 0, vol = {2^30, 2^30, 0}, z = {1.5*2^30, -2^29, 0}, rate = {0, H, 1}.
        // Rounded rem_rate[0] = fl(H + 1) = H drops +1 and makes obs 0 equal 1 instead of
        // exp(-1); exact running sum ex_run preserves -1 on obs 0 and obs 1 -> exact payoff
        // (1 + 2*exp(-1))/3, exact dspot = payoff, exact drate[1] = -exp(-1)/3, drate[2] = -2*exp(-1)/3.
        {
          const double H = std::ldexp(1.0, 60);
          const double v30 = std::ldexp(1.0, 30);
          const double z_suf[3] = {1.5 * v30, -0.5 * v30, 0.0};
          const double e_m1 = std::exp(-1.0);
          const double want_p = (1.0 + 2.0 * e_m1) / 3.0;
          const double want_r1 = -e_m1 / 3.0;
          const double want_r2 = -(2.0 * e_m1) / 3.0;
          const double pd_sr = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {v30, v30, 0.0}, {0.0, H, 1.0}, 3.0), z_suf, 0.0);
          double pa_sr = 0.0, da_sr = 0.0, r1a = 0.0, r2a = 0.0;
          double pn_sr = 0.0, dn_sr = 0.0, r1n = 0.0, r2n = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(v30), AD(v30), AD(0.0)}, rt{AD(0.0), AD(H), AD(1.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 3.0), z_suf, 0.0);
            pa_sr = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            da_sr = sp.adjoint(); r1a = rt[1].adjoint(); r2a = rt[2].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(v30), NV(v30), NV(0.0)}, rt{NV(0.0), NV(H), NV(1.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 3.0), z_suf, 0.0);
            pn_sr = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            dn_sr = sp.adjoint(); r1n = rt[1].adjoint(); r2n = rt[2].adjoint();
          }
          CHECK(std::fabs(pd_sr - want_p) <= 1e-14 * want_p &&
                std::fabs(pa_sr - want_p) <= 1e-14 * want_p &&
                std::fabs(pn_sr - want_p) <= 1e-14 * want_p &&
                std::fabs(da_sr - want_p) <= 1e-14 * want_p &&
                std::fabs(dn_sr - want_p) <= 1e-14 * want_p &&
                std::fabs(r1a - want_r1) <= 1e-13 * std::fabs(want_r1) &&
                std::fabs(r1n - want_r1) <= 1e-13 * std::fabs(want_r1) &&
                std::fabs(r2a - want_r2) <= 1e-13 * std::fabs(want_r2) &&
                std::fabs(r2n - want_r2) <= 1e-13 * std::fabs(want_r2),
                "NC-03 unrounded suffix-rate cancellation failed (p=%.17g/%.17g/%.17g want=%.17g r1=%.17g/%.17g r2=%.17g/%.17g)",
                pd_sr, pa_sr, pn_sr, want_p, r1a, r1n, r2a, r2n);
        }

        // Large-exponent finite step cancellation above 2^2000: V = 2^1001, T = 2 (dt = 1),
        // spot = 1, strike = 0, vol = {V, V}, z = {-V/2, 1.5*V}, rate = {0, 0}.
        // Step 0 = -V^2 = -2^2002 (obs 0 -> 0), step 1 = +V^2 = +2^2002 -> exact cum_1 = 0 ->
        // payoff = 0.5, dspot = 0.5, dvol[0] = -0.75*V, dvol[1] = +0.25*V across all 3 types
        // (must never convert finite +/-2^2002 into +/-inf -> NaN).
        {
          const double V = std::ldexp(1.0, 1001);
          const double z_v2[2] = {-0.5 * V, 1.5 * V};
          const double want_v0 = -0.75 * V;
          const double want_v1 = 0.25 * V;
          const double pd_v2 = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {V, V}, {0.0, 0.0}, 2.0), z_v2, 0.0);
          double pa_v2 = 0.0, da_v2 = 0.0, v0a = 0.0, v1a = 0.0;
          double pn_v2 = 0.0, dn_v2 = 0.0, v0n = 0.0, v1n = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(V), AD(V)}, rt{AD(0.0), AD(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z_v2, 0.0);
            pa_v2 = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            da_v2 = sp.adjoint(); v0a = vl[0].adjoint(); v1a = vl[1].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(V), NV(V)}, rt{NV(0.0), NV(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z_v2, 0.0);
            pn_v2 = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            dn_v2 = sp.adjoint(); v0n = vl[0].adjoint(); v1n = vl[1].adjoint();
          }
          CHECK(pd_v2 == 0.5 && pa_v2 == 0.5 && pn_v2 == 0.5 &&
                da_v2 == 0.5 && dn_v2 == 0.5 &&
                std::fabs(v0a - want_v0) <= 1e-13 * std::fabs(want_v0) &&
                std::fabs(v0n - want_v0) <= 1e-13 * std::fabs(want_v0) &&
                std::fabs(v1a - want_v1) <= 1e-13 * std::fabs(want_v1) &&
                std::fabs(v1n - want_v1) <= 1e-13 * std::fabs(want_v1),
                "NC-03 large-exponent +/-V^2 cancellation failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g v0=%.17g/%.17g v1=%.17g/%.17g)",
                pd_v2, pa_v2, pn_v2, da_v2, dn_v2, v0a, v0n, v1a, v1n);
        }

        // Overflowing local vega (`-2V = -2^1024`) with representable weighted payoff vega (`-2V/3`):
        // V = 2^1023, T = 3 (dt = 1), spot = 1, strike = 0, vol = {V, V, V}, z = {-V, 1.5*V, V},
        // rate = {0, 0, 0}. Log increments {-1.5*V^2, +V^2, +0.5*V^2} cancel to 0 on obs 2 ->
        // price = 1/3, dspot = 1/3, and dvol[0] = -2*V/3 (finite!) across both AD and naive::Var.
        {
          const double V3 = std::ldexp(1.0, 1023);
          const double z_v3[3] = {-V3, 1.5 * V3, V3};
          const double want_p3 = 1.0 / 3.0;
          const double want_v0_3 = -(2.0 / 3.0) * V3;
          const double pd_v3 = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {V3, V3, V3}, {0.0, 0.0, 0.0}, 3.0), z_v3, 0.0);
          double pa_v3 = 0.0, da_v3 = 0.0, v0a_3 = 0.0;
          double pn_v3 = 0.0, dn_v3 = 0.0, v0n_3 = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(V3), AD(V3), AD(V3)}, rt{AD(0.0), AD(0.0), AD(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 3.0), z_v3, 0.0);
            pa_v3 = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            da_v3 = sp.adjoint(); v0a_3 = vl[0].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(V3), NV(V3), NV(V3)}, rt{NV(0.0), NV(0.0), NV(0.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 3.0), z_v3, 0.0);
            pn_v3 = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            dn_v3 = sp.adjoint(); v0n_3 = vl[0].adjoint();
          }
          CHECK(std::fabs(pd_v3 - want_p3) <= 1e-14 &&
                std::fabs(pa_v3 - want_p3) <= 1e-14 &&
                std::fabs(pn_v3 - want_p3) <= 1e-14 &&
                std::fabs(da_v3 - want_p3) <= 1e-14 &&
                std::fabs(dn_v3 - want_p3) <= 1e-14 &&
                std::fabs(v0a_3 - want_v0_3) <= 1e-13 * std::fabs(want_v0_3) &&
                std::fabs(v0n_3 - want_v0_3) <= 1e-13 * std::fabs(want_v0_3),
                "NC-03 overflowing local vega (-2V/3) failed (p=%.17g/%.17g/%.17g v0=%.17g/%.17g want=%.17g)",
                pd_v3, pa_v3, pn_v3, v0a_3, v0n_3, want_v0_3);
        }

        // Exact cancellation of overflowing cumulative log & overflowing suffix rate preserving rho:
        // T = 8, m = 2 (dt = 4), spot = 1, strike = 0, vol = {2^512, 0}, rate = {0, -2^1023}, z = {0, 0}.
        // Both cum_0 and rem_rate[0] equal -2^1025 (-inf in binary64); their exact difference is 0 ->
        // obs 0 contributes 0.5 to price and drate[1] = -0.5 * dt = -2.0 across both AD and naive::Var.
        {
          const double v512 = std::ldexp(1.0, 512);
          const double r_neg = -std::ldexp(1.0, 1023);
          const double z00[2] = {0.0, 0.0};
          const double pd_or = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {v512, 0.0}, {0.0, r_neg}, 8.0), z00, 0.0);
          double pa_or = 0.0, da_or = 0.0, r1a_or = 0.0;
          double pn_or = 0.0, dn_or = 0.0, r1n_or = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(v512), AD(0.0)}, rt{AD(0.0), AD(r_neg)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 8.0), z00, 0.0);
            pa_or = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            da_or = sp.adjoint(); r1a_or = rt[1].adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(v512), NV(0.0)}, rt{NV(0.0), NV(r_neg)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 8.0), z00, 0.0);
            pn_or = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            dn_or = sp.adjoint(); r1n_or = rt[1].adjoint();
          }
          CHECK(pd_or == 0.5 && pa_or == 0.5 && pn_or == 0.5 &&
                da_or == 0.5 && dn_or == 0.5 &&
                r1a_or == -2.0 && r1n_or == -2.0,
                "NC-03 overflowing cum/suffix cancellation lost rho=-2 (p=%.17g/%.17g/%.17g r1=%.17g/%.17g)",
                pd_or, pa_or, pn_or, r1a_or, r1n_or);
        }

        // Strictly ITM ATM convexity cancellation at a = 2^-60 (rate = {a, -2a}, spot = strike = 1):
        // exact payoff = (exp(2a) + 1)/2 - exp(a) = 0.5 * expm1(a)^2 -> rounds to 2^-121, with ITM
        // delta = 1.0 on both tapes (rounding exp(2a) -> 1 before multiplying loses +expm1(2a)*a
        // and misclassifies the call as OTM).
        {
          const double a60 = std::ldexp(1.0, -60);
          const double want_p60 = std::ldexp(1.0, -121);
          const double z00[2] = {0.0, 0.0};
          const double pd_60 = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {0.0, 0.0}, {a60, -2.0 * a60}, 2.0), z00, 1.0);
          double pa_60 = 0.0, da_60 = 0.0, pn_60 = 0.0, dn_60 = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(0.0), AD(0.0)}, rt{AD(a60), AD(-2.0 * a60)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z00, 1.0);
            pa_60 = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_60 = sp.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(0.0), NV(0.0)}, rt{NV(a60), NV(-2.0 * a60)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z00, 1.0);
            pn_60 = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_60 = sp.adjoint();
          }
          CHECK(pd_60 == want_p60 && pa_60 == want_p60 && pn_60 == want_p60 &&
                da_60 == 1.0 && dn_60 == 1.0,
                "NC-03 ATM convexity rate={2^-60,-2^-59} failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g)",
                pd_60, pa_60, pn_60, want_p60, da_60, dn_60);

          // Subnormal-spot companion on the extreme_obs branch: spot = strike = denorm_min(),
          // rate = {2^-60, -2^-59}. Price rounds to 0, but analytical payoff is strictly positive ->
          // delta MUST be 1.0 on both AD and naive::Var (never passive OTM 0).
          {
            const double d_sub = std::numeric_limits<double>::denorm_min();
            const double pd_s60 = qc::mc::path_payoff(
                qc::mc::make_setup<double>(d_sub, {0.0, 0.0}, {a60, -2.0 * a60}, 2.0), z00, d_sub);
            double pa_s60 = -1.0, da_s60 = 0.0, pn_s60 = -1.0, dn_s60 = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(d_sub); sp.make_input();
              std::vector<AD> vl{AD(0.0), AD(0.0)}, rt{AD(a60), AD(-2.0 * a60)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z00, d_sub);
              pa_s60 = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_s60 = sp.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(d_sub); sp.make_input();
              std::vector<NV> vl{NV(0.0), NV(0.0)}, rt{NV(a60), NV(-2.0 * a60)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z00, d_sub);
              pn_s60 = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_s60 = sp.adjoint();
            }
            CHECK(pd_s60 == 0.0 && pa_s60 == 0.0 && pn_s60 == 0.0 &&
                  da_s60 == 1.0 && dn_s60 == 1.0,
                  "NC-03 subnormal-spot ATM convexity failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                  pd_s60, pa_s60, pn_s60, da_s60, dn_s60);
          }

          // Single-step exact denorm_min() payoff without premature half-scale subnormal rounding:
          // spot = strike = T = 1, rate = 0, vol = 2^-537, z = 1.5*vol -> log increment = +2^-1074 = d ->
          // exact payoff = d across double, AD, and naive::Var (must never round to 0 or 2d).
          {
            const double d_1 = std::numeric_limits<double>::denorm_min();
            const double v537 = std::ldexp(1.0, -537);
            const double z537 = 1.5 * v537;
            const double pd_d1 = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {v537}, {0.0}, 1.0), std::span<const double>(&z537, 1), 1.0);
            double pa_d1 = 0.0, pn_d1 = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(v537), rt(0.0); sp.make_input(); vl.make_input(); rt.make_input();
              pa_d1 = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z537, 1), 1.0).value();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(v537), rt(0.0); sp.make_input(); vl.make_input(); rt.make_input();
              pn_d1 = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 1.0), std::span<const double>(&z537, 1), 1.0).v;
            }
            CHECK(pd_d1 == d_1 && pa_d1 == d_1 && pn_d1 == d_1,
                  "NC-03 single-step denorm_min() payoff rounding failed (p=%.17g/%.17g/%.17g want=%.17g)",
                  pd_d1, pa_d1, pn_d1, d_1);
          }

          // Sub-denorm_min() local vega weighted by huge spot: T=0.25, spot=2^1023, strike=rate=z=0,
          // vol=denorm_min() -> local d(step)/d(vol) = -denorm_min()*0.25 underflows binary64, yet
          // exact payoff vega = 2^1023 * (-2^-1076) = -2^-53 across both AD and naive::Var.
          {
            const double sp_hi = std::ldexp(1.0, 1023);
            const double d_min = std::numeric_limits<double>::denorm_min();
            const double z0 = 0.0;
            const double want_v53 = -std::ldexp(1.0, -53);
            double va_53 = 0.0, vn_53 = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(sp_hi), vl(d_min), rt(0.0); sp.make_input(); vl.make_input(); rt.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z0, 1), 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              va_53 = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(sp_hi), vl(d_min), rt(0.0); sp.make_input(); vl.make_input(); rt.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z0, 1), 0.0);
              pay.adjoint() = 1.0; t.propagate_all();
              vn_53 = vl.adjoint();
            }
            CHECK(va_53 == want_v53 && vn_53 == want_v53,
                  "NC-03 sub-denorm_min() local vega weighted by 2^1023 failed (AD=%.17g naive=%.17g want=%.17g)",
                  va_53, vn_53, want_v53);
          }

          // Finite ExactSum log rounding to -inf breaks an exact tie to ITM:
          // T=2, spot=2, strike=1, rate={0,0}, z={0,0}, vol={0, 2^513}. Obs 0 = 2 offsets strike 1
          // after averaging; obs 1 = 2*exp(-2^1025) > 0 makes the call strictly ITM -> price = 0,
          // delta = 0.5 on both AD and naive::Var.
          {
            const double v513 = std::ldexp(1.0, 513);
            const double pd_ft = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0, {0.0, v513}, {0.0, 0.0}, 2.0), z00, 1.0);
            double pa_ft = -1.0, da_ft = 0.0, pn_ft = -1.0, dn_ft = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0); sp.make_input();
              std::vector<AD> vl{AD(0.0), AD(v513)}, rt{AD(0.0), AD(0.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z00, 1.0);
              pa_ft = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_ft = sp.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0); sp.make_input();
              std::vector<NV> vl{NV(0.0), NV(v513)}, rt{NV(0.0), NV(0.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z00, 1.0);
              pn_ft = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_ft = sp.adjoint();
            }
            CHECK(pd_ft == 0.0 && pa_ft == 0.0 && pn_ft == 0.0 &&
                  da_ft == 0.5 && dn_ft == 0.5,
                  "NC-03 finite ExactSum -2^1025 tail tie-break failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                  pd_ft, pa_ft, pn_ft, da_ft, dn_ft);
          }
        }

        // Exact quadratic TwoProd residual (`-0.5 * m_lo^2`) preservation oracle:
        // T = 2.0, m = 4 -> dt = 0.5 (exact power of two), sqrt(dt) = sqrt(0.5) (irrational).
        // Choose v0 near 2^56 so diff = d_hi + d_lo has d_lo > 0.5 and z0 = 0.5 * d_hi.
        // Then step_0 = -0.5 * d_hi * d_lo - 0.5 * d_lo^2. Putting exact TwoProd(-0.5*d_hi*d_lo)
        // = -(c_hi + c_lo) into rate[2..3] * dt cancels -0.5*d_hi*d_lo exactly on obs 0 and obs 1,
        // leaving ONLY ex_0 = ex_1 = -0.5 * d_lo^2 while obs 2 and obs 3 underflow to 0 ->
        // exact payoff = 0.5 * exp(-0.5 * d_lo^2) (dropping -0.5*m_lo^2 erroneously emits 0.5).
        {
          const auto s_probe = qc::mc::make_setup<double>(1.0, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, 2.0);
          double v_res = std::ldexp(1.5, 55);
          double d_hi = 0.0, d_lo = 0.0;
          for (int k = 0; k < 256; ++k) {
            int ev = 0;
            const double mv = std::frexp(v_res, &ev);
            const double p_hi = mv * s_probe.sdt_man;
            const double p_lo = std::fma(mv, s_probe.sdt_man, -p_hi);
            int em = 0;
            const double m_hi = std::frexp(p_hi, &em);
            const double m_lo = std::ldexp(p_lo, -em);
            const int e_df = ev + s_probe.sdt_exp + em;
            d_hi = std::ldexp(m_hi, e_df);
            d_lo = std::ldexp(m_lo, e_df);
            if (d_lo >= 0.75 && d_lo <= 3.0) break;
            v_res = std::nextafter(v_res, std::numeric_limits<double>::infinity());
          }
          REQUIRE(d_lo >= 0.75 && d_lo <= 3.0, "NC-03 failed to locate positive d_lo residual fixture");
          const double half_hi = 0.5 * d_hi;
          const double c_hi = half_hi * d_lo;
          const double c_lo = std::fma(half_hi, d_lo, -c_hi);
          const double z_res[4] = {half_hi, 0.0, 0.0, 0.0};
          const double want_res = 0.5 * std::exp(-0.5 * d_lo * d_lo);
          REQUIRE(want_res < 0.4, "NC-03 quadratic residual oracle must separate cleanly from 0.5");
          const double pd_res = qc::mc::path_payoff(
              qc::mc::make_setup<double>(1.0, {v_res, 0.0, 0.0, 0.0}, {0.0, 0.0, -2.0 * c_hi, -2.0 * c_lo}, 2.0),
              z_res, 0.0);
          double pa_res = 0.0, pn_res = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(v_res), AD(0.0), AD(0.0), AD(0.0)};
            std::vector<AD> rt{AD(0.0), AD(0.0), AD(-2.0 * c_hi), AD(-2.0 * c_lo)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            pa_res = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z_res, 0.0).value();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(v_res), NV(0.0), NV(0.0), NV(0.0)};
            std::vector<NV> rt{NV(0.0), NV(0.0), NV(-2.0 * c_hi), NV(-2.0 * c_lo)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            pn_res = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z_res, 0.0).v;
          }
          CHECK(std::fabs(pd_res - want_res) <= 1e-13 * want_res &&
                std::fabs(pa_res - want_res) <= 1e-13 * want_res &&
                std::fabs(pn_res - want_res) <= 1e-13 * want_res,
                "NC-03 quadratic -0.5*m_lo^2 residual lost (d=%.17g AD=%.17g naive=%.17g want=%.17g d_lo=%.17g)",
                pd_res, pa_res, pn_res, want_res, d_lo);
        }

        // Exact-recovery unfactored step control (triggers exact_cum_needed via large rate):
        // T=3, m=3 (dt=1), spot=1, strike=0, vol={2, 2^27, 0}, z={0.5, 2^24, 0},
        // rate={0, 3*2^51, -3*2^51} -> remaining-rate suffixes are {0, -3*2^51, 0}.
        // Step 0 gives cum_0 = -1.0; step 1 has z = 2^24 < 0.25 * 2^27 (unfactored),
        // vdrift = -2^53, dz = +2^51 -> exact obs_0 = exp(-1), obs_1 = exp(-1), obs_2 = 0 ->
        // exact average = (2/3)*exp(-1).
        {
          const double v_ug = std::ldexp(1.0, 27);
          const double z_ug[3] = {0.5, std::ldexp(1.0, 24), 0.0};
          const double r2 = -3.0 * std::ldexp(1.0, 51);
          const auto sd_ug = qc::mc::make_setup<double>(1.0, {2.0, v_ug, 0.0}, {0.0, -r2, r2}, 3.0);
          REQUIRE(!qc::mc::detail::use_factored_step(sd_ug, 1, z_ug[1]),
                  "NC-03 expected unfactored step on m=3 cancelling-rate fixture");
          const double want_grp = (2.0 * std::exp(-1.0)) / 3.0;
          const double pd_ug = qc::mc::path_payoff(sd_ug, z_ug, 0.0);
          double pa_ug = 0.0, pn_ug = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(2.0), AD(v_ug), AD(0.0)}, rt{AD(0.0), AD(-r2), AD(r2)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            pa_ug = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 3.0), z_ug, 0.0).value();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(2.0), NV(v_ug), NV(0.0)}, rt{NV(0.0), NV(-r2), NV(r2)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            pn_ug = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 3.0), z_ug, 0.0).v;
          }
          CHECK(std::fabs(pd_ug - want_grp) <= 1e-13 * want_grp &&
                std::fabs(pa_ug - want_grp) <= 1e-13 * want_grp &&
                std::fabs(pn_ug - want_grp) <= 1e-13 * want_grp,
                "NC-03 exact-recovery unfactored fixture failed (d=%.17g AD=%.17g naive=%.17g want=%.17g)",
                pd_ug, pa_ug, pn_ug, want_grp);
        }

        // Ordinary-path unfactored step-grouping control (`!extreme_obs && !exact_cum_needed &&
        // !use_factored_step`): T=2, m=2 (dt=1), spot=1, strike=0, rate={0, 10}, vol={1, 4},
        // z={0.5 - 2^-50, 0.9375}. All step/cum/rem_rate magnitudes stay <= 10 (ordinary path),
        // step 1 is unfactored (0.9375 < 0.25*4), vdrift=-8, diff*z=+3.75: grouped
        // `-2^-50 + (-8 + 3.75)` preserves the -2^-50 bit (exact -4.25 - 2^-50 in [4, 8)),
        // whereas ungrouped `(-2^-50 + -8) + 3.75` rounds the half-ULP -2^-50 away in [8, 16) at
        // even -8.0 -> -4.25 (distinct by ~7 ULPs in payoff). Also verifies AD tape node count is
        // strictly lower than an exact_cum_needed companion (rate={0, 17}), proving the ordinary
        // recurrence branch executed.
        {
          const double eps50 = std::ldexp(1.0, -50);
          const double z_ord[2] = {0.5 - eps50, 0.9375};
          const auto sd_ord = qc::mc::make_setup<double>(1.0, {1.0, 4.0}, {0.0, 10.0}, 2.0);
          REQUIRE(!qc::mc::detail::use_factored_step(sd_ord, 1, z_ord[1]),
                  "NC-03 ordinary grouping fixture must be unfactored on step 1");
          const double c1_grouped = -eps50 + (sd_ord.vdrift[1] + sd_ord.diff[1] * z_ord[1]);
          const double c1_ungrouped = (-eps50 + sd_ord.vdrift[1]) + sd_ord.diff[1] * z_ord[1];
          REQUIRE(c1_grouped != c1_ungrouped && c1_ungrouped == -4.25,
                  "NC-03 ordinary grouping fixture did not separate grouped vs ungrouped cum_1");
          const double want_ord = 0.5 * (std::exp(-eps50 - 10.0) + std::exp(c1_grouped));
          const double wrong_ord = 0.5 * (std::exp(-eps50 - 10.0) + std::exp(c1_ungrouped));
          REQUIRE(want_ord != wrong_ord && std::fabs(want_ord - wrong_ord) > 4.0 * (std::nextafter(want_ord, 1.0) - want_ord),
                  "NC-03 ordinary grouping fixture payoff separation too narrow");
          using ObsLoopKind = qc::mc::detail::ObsLoopKind;
          struct LoopProbeGuard {
            ObsLoopKind* prev;
            explicit LoopProbeGuard(ObsLoopKind* dst) : prev(qc::mc::detail::obs_loop_probe) {
              qc::mc::detail::obs_loop_probe = dst;
            }
            ~LoopProbeGuard() { qc::mc::detail::obs_loop_probe = prev; }
          };
          ObsLoopKind lk_ord_d = ObsLoopKind::None, lk_ord_a = ObsLoopKind::None, lk_ord_n = ObsLoopKind::None;
          ObsLoopKind lk_exc_a = ObsLoopKind::None;
          double pd_ord = 0.0;
          { LoopProbeGuard g(&lk_ord_d); pd_ord = qc::mc::path_payoff(sd_ord, z_ord, 0.0); }
          double pa_ord = 0.0, pn_ord = 0.0;
          size_t ord_nodes = 0, exact_nodes = 0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(1.0), AD(4.0)}, rt{AD(0.0), AD(10.0)};
            for (auto& x : vl) { x.make_input(); }
            for (auto& x : rt) { x.make_input(); }
            const auto sa = qc::mc::make_setup<AD>(sp, vl, rt, 2.0);
            const size_t n0 = t.nodes();
            { LoopProbeGuard g(&lk_ord_a); pa_ord = qc::mc::path_payoff(sa, z_ord, 0.0).value(); }
            ord_nodes = t.nodes() - n0;
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(1.0), AD(4.0)}, rt{AD(0.0), AD(17.0)};
            for (auto& x : vl) { x.make_input(); }
            for (auto& x : rt) { x.make_input(); }
            const auto sa = qc::mc::make_setup<AD>(sp, vl, rt, 2.0);
            const size_t n0 = t.nodes();
            { LoopProbeGuard g(&lk_exc_a); (void)qc::mc::path_payoff(sa, z_ord, 0.0); }
            exact_nodes = t.nodes() - n0;
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(1.0), NV(4.0)}, rt{NV(0.0), NV(10.0)};
            for (auto& x : vl) { x.make_input(); }
            for (auto& x : rt) { x.make_input(); }
            const auto sn = qc::mc::make_setup<NV>(sp, vl, rt, 2.0);
            { LoopProbeGuard g(&lk_ord_n); pn_ord = qc::mc::path_payoff(sn, z_ord, 0.0).v; }
          }
          const double ulp_ord = std::nextafter(want_ord, 1.0) - want_ord;
          CHECK(lk_ord_d == ObsLoopKind::Ordinary && lk_ord_a == ObsLoopKind::Ordinary &&
                lk_ord_n == ObsLoopKind::Ordinary && lk_exc_a == ObsLoopKind::ExactCum &&
                ord_nodes > 0 && ord_nodes < exact_nodes &&
                std::fabs(pd_ord - want_ord) <= 2.0 * ulp_ord &&
                std::fabs(pa_ord - want_ord) <= 2.0 * ulp_ord &&
                std::fabs(pn_ord - want_ord) <= 2.0 * ulp_ord &&
                std::fabs(pd_ord - want_ord) < std::fabs(pd_ord - wrong_ord) &&
                std::fabs(pa_ord - want_ord) < std::fabs(pa_ord - wrong_ord) &&
                std::fabs(pn_ord - want_ord) < std::fabs(pn_ord - wrong_ord),
                "NC-03 ordinary unfactored grouping fixture failed (d=%.17g AD=%.17g naive=%.17g want=%.17g wrong=%.17g nodes=%zu/%zu lk=%d/%d/%d exc=%d)",
                pd_ord, pa_ord, pn_ord, want_ord, wrong_ord, ord_nodes, exact_nodes,
                int(lk_ord_d), int(lk_ord_a), int(lk_ord_n), int(lk_exc_a));
        }

        // Strict ITM cancellation across large-exponent observations:
        // spot=1, strike=0.5, T=2, m=2, vol={0,0}, rate={0,-600} -> discounted obs are exp(600) and 1,
        // discounted strike is 0.5*exp(600), so exact payoff is 0.5 and analytic delta is 0.5*(exp(600)+1).
        {
          const double z00[2] = {0.0, 0.0};
          const double want_d600 = 0.5 * std::exp(600.0);
          const double pd_c6 = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {0.0, 0.0}, {0.0, -600.0}, 2.0), z00, 0.5);
          double pa_c6 = -1.0, da_c6 = 0.0, pn_c6 = -1.0, dn_c6 = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0); sp.make_input();
            std::vector<AD> vl{AD(0.0), AD(0.0)}, rt{AD(0.0), AD(-600.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z00, 0.5);
            pa_c6 = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_c6 = sp.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0); sp.make_input();
            std::vector<NV> vl{NV(0.0), NV(0.0)}, rt{NV(0.0), NV(-600.0)};
            for (auto& x : vl) x.make_input();
            for (auto& x : rt) x.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z00, 0.5);
            pn_c6 = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_c6 = sp.adjoint();
          }
          CHECK(std::fabs(pd_c6 - 0.5) <= 1e-13 && std::fabs(pa_c6 - 0.5) <= 1e-13 && std::fabs(pn_c6 - 0.5) <= 1e-13 &&
                std::fabs(da_c6 - want_d600) <= 1e-12 * want_d600 &&
                std::fabs(dn_c6 - want_d600) <= 1e-12 * want_d600,
                "NC-03 large-exponent ITM tie cancellation failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g want_d=%.17g)",
                pd_c6, pa_c6, pn_c6, da_c6, dn_c6, want_d600);

          // Perturbed two-step cancellation (spot != strike, BOTH exact-tie avg == ds AND near-tie
          // avg != ds): spot=1, strike=0.5, T=2, rates={0,-600}, vols={1,0}, z0 = 0.5 + delta_p.
          // True payoff is 0.5 * (exp(600) * expm1(delta_p) + exp(delta_p)). Testing both
          // delta_p = 2^-50 and delta_p = 2^-43 + 2^-45 verifies cancellation-safe precision even
          // when avg_v != ds_v (raw avg - ds loses ~43 bits).
          for (double delta_p : {std::ldexp(1.0, -50), std::ldexp(1.0, -43) + std::ldexp(1.0, -45)}) {
            const double z_pert[2] = {0.5 + delta_p, 0.0};
            const double want_pert = 0.5 * (std::exp(600.0) * std::expm1(delta_p) + std::exp(delta_p));
            const double pd_pt = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {1.0, 0.0}, {0.0, -600.0}, 2.0), z_pert, 0.5);
            double pa_pt = -1.0, pn_pt = -1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0); sp.make_input();
              std::vector<AD> vl{AD(1.0), AD(0.0)}, rt{AD(0.0), AD(-600.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z_pert, 0.5);
              pa_pt = pay.value();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0); sp.make_input();
              std::vector<NV> vl{NV(1.0), NV(0.0)}, rt{NV(0.0), NV(-600.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z_pert, 0.5);
              pn_pt = pay.v;
            }
            CHECK(std::fabs(pd_pt - want_pert) <= 1e-12 * want_pert &&
                  std::fabs(pa_pt - want_pert) <= 1e-12 * want_pert &&
                  std::fabs(pn_pt - want_pert) <= 1e-12 * want_pert,
                  "NC-03 perturbed large-exponent cancellation failed (delta=%.17g p=%.17g/%.17g/%.17g want=%.17g)",
                  delta_p, pd_pt, pa_pt, pn_pt, want_pert);
          }

          // Multi-step spot/strike ratio 4x near-tie cancellation: spot=2.0, strike=0.5, T=4, m=4,
          // rates={0,-600,0,0}, vols={1,0,0,0}, z0 = 0.5 + 2^-43 + 2^-45.
          {
            const double delta_p4 = std::ldexp(1.0, -43) + std::ldexp(1.0, -45);
            const double z_p4[4] = {0.5 + delta_p4, 0.0, 0.0, 0.0};
            const double want_p4 = 0.5 * std::exp(600.0) * std::expm1(delta_p4) + 1.5 * std::exp(delta_p4);
            const double pd_p4 = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0, {1.0, 0.0, 0.0, 0.0}, {0.0, -600.0, 0.0, 0.0}, 4.0), z_p4, 0.5);
            double pa_p4 = -1.0, pn_p4 = -1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0); sp.make_input();
              std::vector<AD> vl{AD(1.0), AD(0.0), AD(0.0), AD(0.0)};
              std::vector<AD> rt{AD(0.0), AD(-600.0), AD(0.0), AD(0.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              pa_p4 = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 4.0), z_p4, 0.5).value();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0); sp.make_input();
              std::vector<NV> vl{NV(1.0), NV(0.0), NV(0.0), NV(0.0)};
              std::vector<NV> rt{NV(0.0), NV(-600.0), NV(0.0), NV(0.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              pn_p4 = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 4.0), z_p4, 0.5).v;
            }
            CHECK(std::fabs(pd_p4 - want_p4) <= 1e-12 * want_p4 &&
                  std::fabs(pa_p4 - want_p4) <= 1e-12 * want_p4 &&
                  std::fabs(pn_p4 - want_p4) <= 1e-12 * want_p4,
                  "NC-03 4x spot/strike ratio near-tie cancellation failed (p=%.17g/%.17g/%.17g want=%.17g)",
                  pd_p4, pa_p4, pn_p4, want_p4);
          }

          // Deep-exponent (-1400) secondary observation surviving dominant-observation cancellation:
          // d = denorm_min(), spot = 2d, strike = d, T = 2, vol = {0,0}, rate = {0, -1400}.
          // Discounted avg = d*exp(1400) + d, discounted strike = d*exp(1400) -> exact payoff = d
          // across double, AD, and naive::Var (a fixed -1350 cutoff would drop obs 1 and emit 0).
          {
            const double d_min = std::numeric_limits<double>::denorm_min();
            const double z00_14[2] = {0.0, 0.0};
            const double pd_14 = qc::mc::path_payoff(
                qc::mc::make_setup<double>(2.0 * d_min, {0.0, 0.0}, {0.0, -1400.0}, 2.0), z00_14, d_min);
            double pa_14 = -1.0, pn_14 = -1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(2.0 * d_min); sp.make_input();
              std::vector<AD> vl{AD(0.0), AD(0.0)}, rt{AD(0.0), AD(-1400.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              pa_14 = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, vl, rt, 2.0), z00_14, d_min).value();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(2.0 * d_min); sp.make_input();
              std::vector<NV> vl{NV(0.0), NV(0.0)}, rt{NV(0.0), NV(-1400.0)};
              for (auto& x : vl) x.make_input();
              for (auto& x : rt) x.make_input();
              pn_14 = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, vl, rt, 2.0), z00_14, d_min).v;
            }
            CHECK(pd_14 == d_min && pa_14 == d_min && pn_14 == d_min,
                  "NC-03 deep-exponent (-1400) subnormal survival failed (p=%.17g/%.17g/%.17g want=%.17g)",
                  pd_14, pa_14, pn_14, d_min);
          }

          // Hand-built Setup<double> validation: default-initialized spot (0.0) and negative spot
          // MUST be rejected fail-closed with std::invalid_argument by path_payoff.
          {
            qc::mc::Setup<double> s_def;
            s_def.vdrift = {0.0}; s_def.diff = {0.0}; s_def.rem_rate = {0.0};
            const double z1 = 0.0;
            CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(s_def, std::span<const double>(&z1, 1), 1.0); }),
                  "NC-03 default-initialized Setup<double> (spot=0) accepted by path_payoff");
            s_def.spot = -1.0;
            CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(s_def, std::span<const double>(&z1, 1), 1.0); }),
                  "NC-03 negative Setup<double>::spot accepted by path_payoff");
          }
        }

        // Overflowing diffusion scale with representable zero payoff:
        // T=4, m=1, vol=DBL_MAX, z=0, spot=1, rate=0, strike=0 -> vol*sqrt(dt) overflows,
        // yet exact increment is -inf, giving payoff=0 and all first derivatives=0 across all 3 types.
        {
          const double z0 = 0.0;
          const double v_max = std::numeric_limits<double>::max();
          const double pd_ov = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {v_max}, {0.0}, 4.0), std::span<const double>(&z0, 1), 0.0);
          double pa_ov = -1.0, da_ov = -1.0, va_ov = -1.0, ra_ov = -1.0;
          double pn_ov = -1.0, dn_ov = -1.0, vn_ov = -1.0, rn_ov = -1.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0), vl(v_max), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 4.0), std::span<const double>(&z0, 1), 0.0);
            pa_ov = pay.value();
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            da_ov = sp.adjoint(); va_ov = vl.adjoint(); ra_ov = rt.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0), vl(v_max), rt(0.0);
            sp.make_input(); vl.make_input(); rt.make_input();
            NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 4.0), std::span<const double>(&z0, 1), 0.0);
            pn_ov = pay.v;
            if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
            dn_ov = sp.adjoint(); vn_ov = vl.adjoint(); rn_ov = rt.adjoint();
          }
          CHECK(pd_ov == 0.0 && pa_ov == 0.0 && pn_ov == 0.0 &&
                da_ov == 0.0 && va_ov == 0.0 && ra_ov == 0.0 &&
                dn_ov == 0.0 && vn_ov == 0.0 && rn_ov == 0.0,
                "NC-03 overflowing diffusion scale zero payoff failed (p=%.17g/%.17g/%.17g)",
                pd_ov, pa_ov, pn_ov);

          // Exact cancelling overflowing diffusion step on BOTH normal and extreme branches:
          // T=4 (sqrt(dt)=2), vol=z=DBL_MAX, rate=strike=0 -> diff*(z - 0.5*diff) = 0 exactly,
          // so payoff == spot, delta == 1.0, and analytic vega == -spot * 2 * DBL_MAX.
          //   - spot = 0.25 (normal branch): price = 0.25, delta = 1.0, vega = -DBL_MAX / 2
          //   - spot = 2^-950 (extreme branch, obs_log2 < -900): price = 2^-950, delta = 1.0, vega = -2^-949 * DBL_MAX
          for (double sp_c : {0.25, std::ldexp(1.0, -950)}) {
            const double want_vc = -std::ldexp(v_max, 0) * (2.0 * sp_c);
            const double pd_c = qc::mc::path_payoff(qc::mc::make_setup<double>(sp_c, {v_max}, {0.0}, 4.0), std::span<const double>(&v_max, 1), 0.0);
            double pa_c = -1.0, da_c = 0.0, va_c = 0.0, pn_c = -1.0, dn_c = 0.0, vn_c = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(sp_c), vl(v_max), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 4.0), std::span<const double>(&v_max, 1), 0.0);
              pa_c = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_c = sp.adjoint(); va_c = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(sp_c), vl(v_max), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 4.0), std::span<const double>(&v_max, 1), 0.0);
              pn_c = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_c = sp.adjoint(); vn_c = vl.adjoint();
            }
            CHECK(pd_c == sp_c && pa_c == sp_c && pn_c == sp_c &&
                  da_c == 1.0 && dn_c == 1.0 &&
                  std::fabs(va_c - want_vc) <= 1e-13 * std::fabs(want_vc) &&
                  std::fabs(vn_c - want_vc) <= 1e-13 * std::fabs(want_vc),
                  "NC-03 cancelling overflowing diffusion failed (spot=%.17g p=%.17g/%.17g/%.17g d=%.17g/%.17g v=%.17g/%.17g want_v=%.17g)",
                  sp_c, pd_c, pa_c, pn_c, da_c, dn_c, va_c, vn_c, want_vc);
            // Repeat with Setup::vol cleared across double, AD, and naive::Var (verifies primal
            // classifier, exact accumulator, and taped evaluator all resolve verified provenance):
            auto sd_clr = qc::mc::make_setup<double>(sp_c, {v_max}, {0.0}, 4.0);
            sd_clr.vol.clear();
            const double pd_clr = qc::mc::path_payoff(sd_clr, std::span<const double>(&v_max, 1), 0.0);
            double pa_clr = -1.0, da_clr = 0.0, va_clr = 0.0, pn_clr = -1.0, dn_clr = 0.0, vn_clr = 0.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(sp_c), vl(v_max), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              auto st = qc::mc::make_setup<AD>(sp, {vl}, {rt}, 4.0);
              st.vol.clear();
              AD pay = qc::mc::path_payoff(st, std::span<const double>(&v_max, 1), 0.0);
              pa_clr = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_clr = sp.adjoint(); va_clr = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(sp_c), vl(v_max), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              auto st = qc::mc::make_setup<NV>(sp, {vl}, {rt}, 4.0);
              st.vol.clear();
              NV pay = qc::mc::path_payoff(st, std::span<const double>(&v_max, 1), 0.0);
              pn_clr = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_clr = sp.adjoint(); vn_clr = vl.adjoint();
            }
            CHECK(pd_clr == sp_c && pa_clr == sp_c && pn_clr == sp_c &&
                  da_clr == 1.0 && dn_clr == 1.0 &&
                  std::fabs(va_clr - want_vc) <= 1e-13 * std::fabs(want_vc) &&
                  std::fabs(vn_clr - want_vc) <= 1e-13 * std::fabs(want_vc),
                  "NC-03 cancelling overflowing diffusion empty-vol failed (spot=%.17g p=%.17g/%.17g/%.17g d=%.17g/%.17g v=%.17g/%.17g want_v=%.17g)",
                  sp_c, pd_clr, pa_clr, pn_clr, da_clr, dn_clr, va_clr, vn_clr, want_vc);
          }

          // Unrounded overflowing-diffusion classifier boundary (T=9, sqrt(dt)=3, sdt_man=0.75):
          // (a) Rounded-UP: vol = nextafter(2^1023, +inf), z = round(1.5*vol) > exact 1.5*vol -> +inf overflow
          // (b) Rounded-DOWN: vol = (1 + 3*2^-52)*2^1023, z = round(1.5*vol) < exact 1.5*vol -> -inf (payoff 0, vega 0)
          {
            const double base_v = std::ldexp(1.0, 1023);
            const double vol_up = std::nextafter(base_v, std::numeric_limits<double>::infinity());
            int ev_up = 0;
            const double mv_up = std::frexp(vol_up, &ev_up);
            const double prod_up = mv_up * 0.75;
            const double err_up = std::fma(mv_up, 0.75, -prod_up);
            const double z_up = std::ldexp(prod_up, ev_up + 1);
            REQUIRE(std::isfinite(z_up) && err_up < 0.0,
                    "NC-03 rounded-up overflowing-diffusion fixture sanity failed (err=%.17g)", err_up);
            auto check_up_ovf = [&](auto fn, const char* kind) {
              std::string msg;
              bool exact = false;
              try { fn(); } catch (const std::overflow_error& e) {
                exact = (typeid(e) == typeid(std::overflow_error));
                msg = e.what();
              } catch (...) { exact = false; }
              CHECK(exact && msg.find("non-finite discounted average") != std::string::npos,
                    "NC-03 rounded-up overflowing diffusion (%s) did not throw NonFiniteAvg (got '%s')", kind, msg.c_str());
            };
            check_up_ovf([&] {
              (void)qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {vol_up}, {0.0}, 9.0), std::span<const double>(&z_up, 1), 0.0);
            }, "double");
            check_up_ovf([&] {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(vol_up), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              (void)qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_up, 1), 0.0);
            }, "AD");
            check_up_ovf([&] {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(vol_up), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              (void)qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_up, 1), 0.0);
            }, "naive");

            const double vol_dn = std::ldexp(1.0 + 3.0 * std::ldexp(1.0, -52), 1023);
            int ev_dn = 0;
            const double mv_dn = std::frexp(vol_dn, &ev_dn);
            const double prod_dn = mv_dn * 0.75;
            const double err_dn = std::fma(mv_dn, 0.75, -prod_dn);
            const double z_dn = std::ldexp(prod_dn, ev_dn + 1);
            REQUIRE(std::isfinite(z_dn) && err_dn > 0.0,
                    "NC-03 rounded-down overflowing-diffusion fixture sanity failed (err=%.17g)", err_dn);
            const double pd_dn = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {vol_dn}, {0.0}, 9.0), std::span<const double>(&z_dn, 1), 0.0);
            double pa_dn = -1.0, da_dn = -1.0, va_dn = -1.0, pn_dn = -1.0, dn_dn = -1.0, vn_dn = -1.0;
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              AD sp(1.0), vl(vol_dn), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_dn, 1), 0.0);
              pa_dn = pay.value();
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              da_dn = sp.adjoint(); va_dn = vl.adjoint();
            }
            {
              qc::aad::Tape t; qc::aad::UseTape u(t);
              NV sp(1.0), vl(vol_dn), rt(0.0);
              sp.make_input(); vl.make_input(); rt.make_input();
              NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_dn, 1), 0.0);
              pn_dn = pay.v;
              if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
              dn_dn = sp.adjoint(); vn_dn = vl.adjoint();
            }
            CHECK(pd_dn == 0.0 && pa_dn == 0.0 && pn_dn == 0.0 &&
                  da_dn == 0.0 && va_dn == 0.0 && dn_dn == 0.0 && vn_dn == 0.0,
                  "NC-03 rounded-down overflowing diffusion must return exact 0 payoff/delta/vega (p=%.17g/%.17g/%.17g d=%.17g/%.17g v=%.17g/%.17g)",
                  pd_dn, pa_dn, pn_dn, da_dn, dn_dn, va_dn, vn_dn);

            // (c) Finite rounded-UP diffusion product near-cancellation (T=9, sqrt(dt)=3,
            // vol=nextafter(2^30, +inf), z=0.5*fl(3*vol)): stored diff rounds UP by 2^-22 so naive
            // factored `z - 0.5*diff == 0` would return 1.0, whereas exact `diff*(z - 0.5*diff) = 384 + 3*2^-45`.
            {
              const double vol_fin = std::nextafter(std::ldexp(1.0, 30), std::numeric_limits<double>::infinity());
              const double df_fin = vol_fin * 3.0;
              const double z_fin = 0.5 * df_fin;
              const double exact_inc = 384.0 + 3.0 * std::ldexp(1.0, -45);
              const double want_p_fin = std::exp(exact_inc);
              const double want_v_fin = (-1.5 * df_fin) * want_p_fin;
              const double pd_f = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {vol_fin}, {0.0}, 9.0), std::span<const double>(&z_fin, 1), 0.0);
              double pa_f = 0.0, da_f = 0.0, va_f = 0.0, pn_f = 0.0, dn_f = 0.0, vn_f = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(1.0), vl(vol_fin), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_fin, 1), 0.0);
                pa_f = pay.value();
                pay.adjoint() = 1.0; t.propagate_all();
                da_f = sp.adjoint(); va_f = vl.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(1.0), vl(vol_fin), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 9.0), std::span<const double>(&z_fin, 1), 0.0);
                pn_f = pay.v;
                pay.adjoint() = 1.0; t.propagate_all();
                dn_f = sp.adjoint(); vn_f = vl.adjoint();
              }
              CHECK(std::fabs(pd_f - want_p_fin) <= 1e-12 * want_p_fin &&
                    std::fabs(pa_f - want_p_fin) <= 1e-12 * want_p_fin &&
                    std::fabs(pn_f - want_p_fin) <= 1e-12 * want_p_fin &&
                    std::fabs(da_f - want_p_fin) <= 1e-12 * want_p_fin &&
                    std::fabs(dn_f - want_p_fin) <= 1e-12 * want_p_fin &&
                    std::fabs(va_f - want_v_fin) <= 1e-11 * std::fabs(want_v_fin) &&
                    std::fabs(vn_f - want_v_fin) <= 1e-11 * std::fabs(want_v_fin),
                    "NC-03 finite rounded diffusion cancellation failed (p=%.17g/%.17g/%.17g want=%.17g v=%.17g/%.17g want_v=%.17g)",
                    pd_f, pa_f, pn_f, want_p_fin, va_f, vn_f, want_v_fin);
            }

            // (d) Underflowing diffusion before multiplying by z (T=0.25, sqrt(dt)=0.5,
            // vol=denorm_min(), z=4, spot=strike=1, rate=0): exact log increment is 2*denorm_min(),
            // payoff = 2*denorm_min() (strictly ITM), delta = 1.0, vega = 2.0 across all 3 types.
            {
              const double z_uf = 4.0;
              const double want_p_uf = 2.0 * kDenorm;
              const double pd_u = qc::mc::path_payoff(qc::mc::make_setup<double>(1.0, {kDenorm}, {0.0}, 0.25), std::span<const double>(&z_uf, 1), 1.0);
              double pa_u = 0.0, da_u = 0.0, va_u = 0.0, pn_u = 0.0, dn_u = 0.0, vn_u = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(1.0), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_uf, 1), 1.0);
                pa_u = pay.value();
                pay.adjoint() = 1.0; t.propagate_all();
                da_u = sp.adjoint(); va_u = vl.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(1.0), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_uf, 1), 1.0);
                pn_u = pay.v;
                pay.adjoint() = 1.0; t.propagate_all();
                dn_u = sp.adjoint(); vn_u = vl.adjoint();
              }
              CHECK(pd_u == want_p_uf && pa_u == want_p_uf && pn_u == want_p_uf &&
                    da_u == 1.0 && dn_u == 1.0 &&
                    std::fabs(va_u - 2.0) <= 1e-13 && std::fabs(vn_u - 2.0) <= 1e-13,
                    "NC-03 underflowing diffusion before z multiply failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g v=%.17g/%.17g)",
                    pd_u, pa_u, pn_u, da_u, dn_u, va_u, vn_u);
            }

            // (d2) Sub-denorm_min() diffusion increment scaled by huge spot:
            // d=denorm_min(), spot=strike=2^1023, T=0.25, vol={d}, rate={0}, z={1}. Exact log
            // increment is d/2 - d^2/8 (rounds to 0 in binary64 before applying spot), yet exact
            // payoff = 2^1023 * expm1(d/2 - d^2/8) rounds to 2^-52, delta = 1.0, vega = 2^1022
            // across double, AD, and naive::Var; OTM companion z={0} gives exact 0 and delta 0.
            {
              const double sp_hi = std::ldexp(1.0, 1023);
              const double z_sub = 1.0;
              const double want_p_sub = std::ldexp(1.0, -52);
              const double want_v_sub = std::ldexp(1.0, 1022);
              const double pd_s = qc::mc::path_payoff(qc::mc::make_setup<double>(sp_hi, {kDenorm}, {0.0}, 0.25), std::span<const double>(&z_sub, 1), sp_hi);
              double pa_s = 0.0, da_s = 0.0, va_s = 0.0, pn_s = 0.0, dn_s = 0.0, vn_s = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(sp_hi), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_sub, 1), sp_hi);
                pa_s = pay.value();
                pay.adjoint() = 1.0; t.propagate_all();
                da_s = sp.adjoint(); va_s = vl.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(sp_hi), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_sub, 1), sp_hi);
                pn_s = pay.v;
                pay.adjoint() = 1.0; t.propagate_all();
                dn_s = sp.adjoint(); vn_s = vl.adjoint();
              }
              CHECK(pd_s == want_p_sub && pa_s == want_p_sub && pn_s == want_p_sub &&
                    da_s == 1.0 && dn_s == 1.0 &&
                    va_s == want_v_sub && vn_s == want_v_sub,
                    "NC-03 sub-denorm_min() diffusion increment failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g v=%.17g/%.17g)",
                    pd_s, pa_s, pn_s, want_p_sub, da_s, dn_s, va_s, vn_s);

              const double z_zero = 0.0;
              const double pd_z0 = qc::mc::path_payoff(qc::mc::make_setup<double>(sp_hi, {kDenorm}, {0.0}, 0.25), std::span<const double>(&z_zero, 1), sp_hi);
              double pa_z0 = 1.0, da_z0 = 1.0, pn_z0 = 1.0, dn_z0 = 1.0;
              bool passive_a_z0 = false, passive_n_z0 = false;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(sp_hi), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_zero, 1), sp_hi);
                pa_z0 = pay.value();
                passive_a_z0 = (pay.node() == qc::aad::Tape::kPassive);
                if (!passive_a_z0) {
                  pay.adjoint() = 1.0; t.propagate_all();
                }
                da_z0 = sp.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(sp_hi), vl(kDenorm), rt(0.0);
                sp.make_input(); vl.make_input(); rt.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {vl}, {rt}, 0.25), std::span<const double>(&z_zero, 1), sp_hi);
                pn_z0 = pay.v;
                passive_n_z0 = (pay.n == qc::aad::Tape::kPassive);
                if (!passive_n_z0) {
                  pay.adjoint() = 1.0; t.propagate_all();
                }
                dn_z0 = sp.adjoint();
              }
              CHECK(pd_z0 == 0.0 && pa_z0 == 0.0 && pn_z0 == 0.0 &&
                    passive_a_z0 && passive_n_z0 && da_z0 == 0.0 && dn_z0 == 0.0,
                    "NC-03 sub-denorm_min() OTM z=0 companion failed (p=%.17g/%.17g/%.17g passive=%d/%d d=%.17g/%.17g)",
                    pd_z0, pa_z0, pn_z0, int(passive_a_z0), int(passive_n_z0), da_z0, dn_z0);
            }

            // (e) Near-ATM prefix-rate + cumulative-log cancellation: T=2, spot=strike=1,
            // vol={0, 1}, z={0, 0}, rate={2^-60, 0.5}. Both discounted observation exponents are -0.5
            // and stored total_rate rounds to 0.5, yet exact delta_0 = delta_1 = 2^-60 > 0:
            // analytic price = exp(-0.5) * -expm1(-2^-60) > 0, spot delta = exp(-0.5),
            // vega[1] = -0.5 * exp(-0.5), drate[0] = exp(-0.5), drate[1] = 0.5 * exp(-0.5).
            {
              const double r_tiny = std::ldexp(1.0, -60);
              const double z_natm[2] = {0.0, 0.0};
              const double e_m05 = std::exp(-0.5);
              const double want_p_na = e_m05 * (-std::expm1(-r_tiny));
              const double pd_na = qc::mc::path_payoff(
                  qc::mc::make_setup<double>(1.0, {0.0, 1.0}, {r_tiny, 0.5}, 2.0), z_natm, 1.0);
              double pa_na = 0.0, da_na = 0.0, v1a_na = 0.0, r0a_na = 0.0, r1a_na = 0.0;
              double pn_na = 0.0, dn_na = 0.0, v1n_na = 0.0, r0n_na = 0.0, r1n_na = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(1.0), v0(0.0), v1(1.0), r0(r_tiny), r1(0.5);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z_natm, 1.0);
                pa_na = pay.value();
                pay.adjoint() = 1.0; t.propagate_all();
                da_na = sp.adjoint(); v1a_na = v1.adjoint(); r0a_na = r0.adjoint(); r1a_na = r1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(1.0), v0(0.0), v1(1.0), r0(r_tiny), r1(0.5);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z_natm, 1.0);
                pn_na = pay.v;
                pay.adjoint() = 1.0; t.propagate_all();
                dn_na = sp.adjoint(); v1n_na = v1.adjoint(); r0n_na = r0.adjoint(); r1n_na = r1.adjoint();
              }
              CHECK(pd_na > 0.0 && pa_na > 0.0 && pn_na > 0.0 &&
                    std::fabs(pd_na - want_p_na) <= 1e-13 * want_p_na &&
                    std::fabs(pa_na - want_p_na) <= 1e-13 * want_p_na &&
                    std::fabs(pn_na - want_p_na) <= 1e-13 * want_p_na &&
                    std::fabs(da_na - e_m05) <= 1e-13 * e_m05 &&
                    std::fabs(dn_na - e_m05) <= 1e-13 * e_m05 &&
                    std::fabs(v1a_na - (-0.5 * e_m05)) <= 1e-13 * e_m05 &&
                    std::fabs(v1n_na - (-0.5 * e_m05)) <= 1e-13 * e_m05 &&
                    std::fabs(r0a_na - e_m05) <= 1e-13 * e_m05 &&
                    std::fabs(r0n_na - e_m05) <= 1e-13 * e_m05 &&
                    std::fabs(r1a_na - 0.5 * e_m05) <= 1e-13 * e_m05 &&
                    std::fabs(r1n_na - 0.5 * e_m05) <= 1e-13 * e_m05,
                    "NC-03 near-ATM prefix+cum exact cancellation failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g v1=%.17g/%.17g r0=%.17g/%.17g r1=%.17g/%.17g)",
                    pd_na, pa_na, pn_na, want_p_na, da_na, dn_na, v1a_na, v1n_na, r0a_na, r0n_na, r1a_na, r1n_na);
            }

            // (f) Tiny-rate linear cancellation preserving quadratic remainder:
            // a = 2^-510, spot = strike = 2^1023, T = 2, vol = {0, 0}, rate = {a, -2a}.
            // Linear terms (+spot*a, -spot*a) cancel identically; quadratic remainder
            // spot * expm1(a)^2 / 2 rounds to exact 4.0, with spot delta rounding to 1.0.
            {
              const double a_q = std::ldexp(1.0, -510);
              const double sp_q = std::ldexp(1.0, 1023);
              const double z_q[2] = {0.0, 0.0};
              const double pd_q = qc::mc::path_payoff(
                  qc::mc::make_setup<double>(sp_q, {0.0, 0.0}, {a_q, -2.0 * a_q}, 2.0), z_q, sp_q);
              double pa_q = 0.0, da_q = 0.0, pn_q = 0.0, dn_q = 0.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(sp_q), v0(0.0), v1(0.0), r0(a_q), r1(-2.0 * a_q);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z_q, sp_q);
                pa_q = pay.value();
                pay.adjoint() = 1.0; t.propagate_all();
                da_q = sp.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(sp_q), v0(0.0), v1(0.0), r0(a_q), r1(-2.0 * a_q);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z_q, sp_q);
                pn_q = pay.v;
                pay.adjoint() = 1.0; t.propagate_all();
                dn_q = sp.adjoint();
              }
              CHECK(pd_q == 4.0 && pa_q == 4.0 && pn_q == 4.0 &&
                    da_q == 1.0 && dn_q == 1.0,
                    "NC-03 tiny-rate quadratic remainder through cancellation failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                    pd_q, pa_q, pn_q, da_q, dn_q);
            }

            // (g) Finite-expansion overflow OTM path: vol=2^513 produces mathematical increment
            // -2^1025 (finite inside ExactSum, binary64 value -inf) followed by a finite step (+2).
            // Must return exact 0 price and 0 Greeks across double, AD, and naive::Var.
            {
              const double z_otm[2] = {0.0, 2.5};
              const double v_big = std::ldexp(1.0, 513);
              const double pd_o = qc::mc::path_payoff(
                  qc::mc::make_setup<double>(kDenorm, {v_big, 1.0}, {0.0, 0.0}, 2.0), z_otm, kDenorm);
              double pa_o = -1.0, da_o = -1.0, v0a_o = -1.0, v1a_o = -1.0, r0a_o = -1.0, r1a_o = -1.0;
              double pn_o = -1.0, dn_o = -1.0, v0n_o = -1.0, v1n_o = -1.0, r0n_o = -1.0, r1n_o = -1.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(kDenorm), v0(v_big), v1(1.0), r0(0.0), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                AD pay = qc::mc::path_payoff(qc::mc::make_setup<AD>(sp, {v0, v1}, {r0, r1}, 2.0), z_otm, kDenorm);
                pa_o = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                da_o = sp.adjoint(); v0a_o = v0.adjoint(); v1a_o = v1.adjoint(); r0a_o = r0.adjoint(); r1a_o = r1.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(kDenorm), v0(v_big), v1(1.0), r0(0.0), r1(0.0);
                sp.make_input(); v0.make_input(); v1.make_input(); r0.make_input(); r1.make_input();
                NV pay = qc::mc::path_payoff(qc::mc::make_setup<NV>(sp, {v0, v1}, {r0, r1}, 2.0), z_otm, kDenorm);
                pn_o = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                dn_o = sp.adjoint(); v0n_o = v0.adjoint(); v1n_o = v1.adjoint(); r0n_o = r0.adjoint(); r1n_o = r1.adjoint();
              }
              CHECK(pd_o == 0.0 && pa_o == 0.0 && pn_o == 0.0 &&
                    da_o == 0.0 && v0a_o == 0.0 && v1a_o == 0.0 && r0a_o == 0.0 && r1a_o == 0.0 &&
                    dn_o == 0.0 && v0n_o == 0.0 && v1n_o == 0.0 && r0n_o == 0.0 && r1n_o == 0.0,
                    "NC-03 finite-expansion -2^1025 OTM path must return exact 0 price and 0 Greeks (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                    pd_o, pa_o, pn_o, da_o, dn_o);
            }

            // (h) True non-finite history (`cum_nonfinite = true`): supported manual Setup with
            // empty `vol` so `add_step_inc_exact` evaluates `step_inc_val`, returns `false` on step 0
            // (`vdrift=-1e308, diff=1e308, z=-10 -> -inf`), followed by finite step 1 (`+2.5`).
            // If `cum_nonfinite` were ignored and `delta_exact_tie` resumed, step 1 (+2.5) would
            // falsely report ITM; must return exact 0 price and 0 delta on all 3 types.
            {
              const double z_nf[2] = {-10.0, 2.5};
              qc::mc::Setup<double> s_nf_d;
              s_nf_d.spot = kDenorm;
              s_nf_d.total_rate = 0.0;
              s_nf_d.vdrift = {-1e308, 0.0};
              s_nf_d.diff = {1e308, 1.0};
              s_nf_d.rem_rate = {0.0, 0.0};
              qc::mc::detail::ExactSum probe_nf;
              REQUIRE(!qc::mc::detail::add_step_inc_exact(s_nf_d, 0, z_nf[0], probe_nf),
                      "NC-03 manual non-finite-history fixture step 0 must make add_step_inc_exact return false");
              qc::mc::detail::ExactSum probe_fin;
              REQUIRE(qc::mc::detail::add_step_inc_exact(s_nf_d, 1, z_nf[1], probe_fin),
                      "NC-03 manual non-finite-history fixture step 1 must be finite");
              const double pd_nf = qc::mc::path_payoff(s_nf_d, z_nf, kDenorm);
              double pa_nf = -1.0, da_nf = -1.0, pn_nf = -1.0, dn_nf = -1.0;
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                AD sp(kDenorm); sp.make_input();
                qc::mc::Setup<AD> s_nf_a;
                s_nf_a.spot = sp; s_nf_a.total_rate = AD(0.0);
                s_nf_a.vdrift = {AD(-1e308), AD(0.0)};
                s_nf_a.diff = {AD(1e308), AD(1.0)};
                s_nf_a.rem_rate = {AD(0.0), AD(0.0)};
                AD pay = qc::mc::path_payoff(s_nf_a, z_nf, kDenorm);
                pa_nf = pay.value();
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                da_nf = sp.adjoint();
              }
              {
                qc::aad::Tape t; qc::aad::UseTape u(t);
                NV sp(kDenorm); sp.make_input();
                qc::mc::Setup<NV> s_nf_n;
                s_nf_n.spot = sp; s_nf_n.total_rate = NV(0.0);
                s_nf_n.vdrift = {NV(-1e308), NV(0.0)};
                s_nf_n.diff = {NV(1e308), NV(1.0)};
                s_nf_n.rem_rate = {NV(0.0), NV(0.0)};
                NV pay = qc::mc::path_payoff(s_nf_n, z_nf, kDenorm);
                pn_nf = pay.v;
                if (pay.active()) { pay.adjoint() = 1.0; t.propagate_all(); }
                dn_nf = sp.adjoint();
              }
              CHECK(pd_nf == 0.0 && pa_nf == 0.0 && pn_nf == 0.0 &&
                    da_nf == 0.0 && dn_nf == 0.0,
                    "NC-03 true cum_nonfinite manual Setup fixture failed (p=%.17g/%.17g/%.17g d=%.17g/%.17g)",
                    pd_nf, pa_nf, pn_nf, da_nf, dn_nf);
            }
          }
        }

        // Ordinary integrated rate (total_r=1) paired with subnormal strike (denorm_min()) and
        // large maturity (T=2^100): disc_strike underflows, yet rho = 2^-974 * exp(-1) is normal.
        qc::mc::AsianMarket mk_sub_rho;
        mk_sub_rho.maturity = std::ldexp(1.0, 100);
        mk_sub_rho.spot = 1.0;
        mk_sub_rho.strike = kDenorm;
        mk_sub_rho.vol = {0.0};
        mk_sub_rho.rate = {std::ldexp(1.0, -100)};
        const double want_sub_rho = std::ldexp(std::exp(-1.0), -974);
        const double psr = qc::mc::price(mk_sub_rho, 1, 1);
        const auto gsr = qc::mc::price_and_greeks<AD>(mk_sub_rho, 1, 1);
        const auto nsr = qc::mc::price_and_greeks<NV>(mk_sub_rho, 1, 1);
        CHECK(psr == 1.0 && gsr.price == 1.0 && nsr.price == 1.0 &&
              want_sub_rho > 0.0 && gsr.drate[0] > 0.0 && nsr.drate[0] > 0.0 &&
              std::fabs(gsr.drate[0] - want_sub_rho) <= 1e-11 * want_sub_rho &&
              std::fabs(nsr.drate[0] - want_sub_rho) <= 1e-11 * want_sub_rho,
              "NC-03 subnormal-strike moderate-rate rho lost (AD=%.17g naive=%.17g want=%.17g)",
              gsr.drate[0], nsr.drate[0], want_sub_rho);
}

static void nc03_part4_boundary_rho_tapestats_and_validation() {
  using AD = qc::aad::AD;
  using NV = qc::aad::naive::Var;
  constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
      // Extreme-strike representable rho when discounted strike underflows to 0:
      // check across e_dt in {99, 100, 101} (no fixed timestep cutoff) AND e_dt = 1000,
      // plus dropped-observation negative rho and cancelling huge-rate centered bridge.
      {
        for (int e_dt : {99, 100, 101}) {
          qc::mc::AsianMarket mk_b;
          mk_b.maturity = std::ldexp(1.0, e_dt);
          mk_b.spot = 1.0; mk_b.strike = 1.0;
          mk_b.vol = {0.0};
          mk_b.rate = {std::ldexp(750.0, -e_dt)};
          const double want_b = std::exp(double(e_dt) * std::numbers::ln2 - 750.0);
          const double pb = qc::mc::price(mk_b, 1, 1);
          const auto gb = qc::mc::price_and_greeks<AD>(mk_b, 1, 1);
          const auto nb = qc::mc::price_and_greeks<NV>(mk_b, 1, 1);
          CHECK(pb == 1.0 && gb.price == 1.0 && nb.price == 1.0 &&
                want_b > 0.0 && gb.drate[0] > 0.0 && nb.drate[0] > 0.0 &&
                std::fabs(gb.drate[0] - want_b) <= 1e-11 * want_b &&
                std::fabs(nb.drate[0] - want_b) <= 1e-11 * want_b,
                "NC-03 boundary rho failed at e_dt=%d (AD=%.17g naive=%.17g want=%.17g)",
                e_dt, gb.drate[0], nb.drate[0], want_b);
        }

        qc::mc::AsianMarket mk_rho;
        mk_rho.maturity = std::ldexp(1.0, 1000);
        mk_rho.spot = 1.0; mk_rho.strike = 1.0;
        mk_rho.vol = {0.0};
        mk_rho.rate = {std::ldexp(800.0, -1000)};
        const double want_rho = std::exp(1000.0 * std::numbers::ln2 - 800.0);
        const double pr = qc::mc::price(mk_rho, 1, 1);
        const auto gr = qc::mc::price_and_greeks<AD>(mk_rho, 1, 1);
        const auto nr = qc::mc::price_and_greeks<NV>(mk_rho, 1, 1);
        CHECK(pr == 1.0 && gr.price == 1.0 && nr.price == 1.0 &&
              want_rho > 0.0 && gr.drate[0] > 0.0 && nr.drate[0] > 0.0 &&
              std::fabs(gr.drate[0] - want_rho) <= 1e-11 * want_rho &&
              std::fabs(nr.drate[0] - want_rho) <= 1e-11 * want_rho,
              "NC-03 extreme-strike representable rho lost (AD=%.17g naive=%.17g want=%.17g)",
              gr.drate[0], nr.drate[0], want_rho);

        // Omitted observation still retains its representable negative rate sensitivity:
        // m=2, T=2^101 (dt=2^100), vol={0,0}, rate={0, 800*2^-100}, spot=1, strike=0 ->
        // obs_0 = exp(-800), obs_1 = 1 -> price = 0.5, drate[1] = -exp(100*ln2 - 800) / 2.
        qc::mc::AsianMarket mk_drop;
        mk_drop.maturity = std::ldexp(1.0, 101);
        mk_drop.spot = 1.0; mk_drop.strike = 0.0;
        mk_drop.vol = {0.0, 0.0};
        mk_drop.rate = {0.0, std::ldexp(800.0, -100)};
        const double want_drop_rho = -0.5 * std::exp(100.0 * std::numbers::ln2 - 800.0);
        const double pd = qc::mc::price(mk_drop, 1, 1);
        const auto gd = qc::mc::price_and_greeks<AD>(mk_drop, 1, 1);
        const auto nd = qc::mc::price_and_greeks<NV>(mk_drop, 1, 1);
        CHECK(pd == 0.5 && gd.price == 0.5 && nd.price == 0.5 &&
              gd.dspot == 0.5 && nd.dspot == 0.5 &&
              gd.drate[0] == 0.0 && nd.drate[0] == 0.0 &&
              want_drop_rho < 0.0 && gd.drate[1] < 0.0 && nd.drate[1] < 0.0 &&
              std::fabs(gd.drate[1] - want_drop_rho) <= 1e-11 * std::fabs(want_drop_rho) &&
              std::fabs(nd.drate[1] - want_drop_rho) <= 1e-11 * std::fabs(want_drop_rho),
              "NC-03 omitted observation rate sensitivity lost (p=%.17g/%.17g/%.17g rho1=%.17g/%.17g want=%.17g)",
              pd, gd.price, nd.price, gd.drate[1], nd.drate[1], want_drop_rho);

        // Zero-primal centered rate bridge under cancelling +/-DBL_MAX rates at dt=2^200:
        // rate={-DBL_MAX,-DBL_MAX,DBL_MAX,DBL_MAX,800/dt} -> exact total=800, finite price=0.2,
        // drate[0]=dt*exp(-800), drate[4]=0.8*dt*exp(-800) with zero -inf-(-inf) NaN.
        const double dt200 = std::ldexp(1.0, 200);
        constexpr double kMaxR = std::numeric_limits<double>::max();
        qc::mc::AsianMarket mk_can200;
        mk_can200.maturity = 5.0 * dt200;
        mk_can200.spot = 1.0; mk_can200.strike = 1.0;
        mk_can200.vol = {0.0, 0.0, 0.0, 0.0, 0.0};
        mk_can200.rate = {-kMaxR, -kMaxR, kMaxR, kMaxR, 800.0 / dt200};
        const double want_r0 = std::exp(200.0 * std::numbers::ln2 - 800.0);
        const double want_r4 = 0.8 * want_r0;
        const double pc2 = qc::mc::price(mk_can200, 1, 1);
        const auto gc2 = qc::mc::price_and_greeks<AD>(mk_can200, 1, 1);
        const auto nc2 = qc::mc::price_and_greeks<NV>(mk_can200, 1, 1);
        CHECK(std::isfinite(pc2) && std::isfinite(gc2.price) && std::isfinite(nc2.price) &&
              std::fabs(pc2 - 0.2) <= 1e-14 && std::fabs(gc2.price - 0.2) <= 1e-14 && std::fabs(nc2.price - 0.2) <= 1e-14 &&
              want_r0 > 0.0 &&
              std::fabs(gc2.drate[0] - want_r0) <= 1e-11 * want_r0 &&
              std::fabs(nc2.drate[0] - want_r0) <= 1e-11 * want_r0 &&
              std::fabs(gc2.drate[4] - want_r4) <= 1e-11 * want_r4 &&
              std::fabs(nc2.drate[4] - want_r4) <= 1e-11 * want_r4,
              "NC-03 dt=2^200 cancelling DBL_MAX centered bridge failed (p=%.17g/%.17g/%.17g r0=%.17g/%.17g want=%.17g r4=%.17g/%.17g)",
              pc2, gc2.price, nc2.price, gc2.drate[0], nc2.drate[0], want_r0, gc2.drate[4], nc2.drate[4]);

        // Direct exercise of the underflowing discounted-strike fallback using `s.total_rate_centered`
        // when `s.rate` is empty and no make_setup rate provenance is present (`disc_strike = ds_primal
        // - coeff * s.total_rate_centered` in `path_payoff_eval`): construct a manual Setup from
        // public fields with `has_rate_centered` and `total_rate_centered`, and verify rho matches
        // `dt * strike * exp(-total_r)` on BOTH AD and naive::Var.
        {
          const double dt_fb = std::ldexp(1.0, 1000);
          const double r_fb = std::ldexp(800.0, -1000);
          const double z_fb = 0.0;
          const double want_fb_rho = std::exp(1000.0 * std::numbers::ln2 - 800.0);
          double pa_fb = 0.0, ra_fb = 0.0, pn_fb = 0.0, rn_fb = 0.0;
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            AD sp(1.0), rt(r_fb);
            sp.make_input(); rt.make_input();
            qc::mc::Setup<AD> sf;
            sf.spot = sp;
            sf.vdrift = {AD(0.0)};
            sf.diff = {AD(0.0)};
            sf.rem_rate = {AD(0.0)};
            sf.total_rate = rt * dt_fb;
            sf.e_dt = 1000;
            sf.q_dt = 1.0;
            sf.has_rate_centered = true;
            sf.rem_rate_centered = {AD(0.0)};
            sf.total_rate_centered = rt - r_fb;
            REQUIRE(sf.rate.empty() && sf.has_rate_centered, "NC-03 centered-fallback setup sanity failed");
            AD pay = qc::mc::path_payoff(sf, std::span<const double>(&z_fb, 1), 1.0);
            pa_fb = pay.value();
            pay.adjoint() = 1.0; t.propagate_all();
            ra_fb = rt.adjoint();
          }
          {
            qc::aad::Tape t; qc::aad::UseTape u(t);
            NV sp(1.0), rt(r_fb);
            sp.make_input(); rt.make_input();
            qc::mc::Setup<NV> sf;
            sf.spot = sp;
            sf.vdrift = {NV(0.0)};
            sf.diff = {NV(0.0)};
            sf.rem_rate = {NV(0.0)};
            sf.total_rate = rt * dt_fb;
            sf.e_dt = 1000;
            sf.q_dt = 1.0;
            sf.has_rate_centered = true;
            sf.rem_rate_centered = {NV(0.0)};
            sf.total_rate_centered = rt - r_fb;
            REQUIRE(sf.rate.empty() && sf.has_rate_centered, "NC-03 centered-fallback setup sanity failed (naive)");
            NV pay = qc::mc::path_payoff(sf, std::span<const double>(&z_fb, 1), 1.0);
            pn_fb = pay.v;
            pay.adjoint() = 1.0; t.propagate_all();
            rn_fb = rt.adjoint();
          }
          CHECK(pa_fb == 1.0 && pn_fb == 1.0 &&
                ra_fb > 0.0 && rn_fb > 0.0 &&
                std::fabs(ra_fb - want_fb_rho) <= 1e-11 * want_fb_rho &&
                std::fabs(rn_fb - want_fb_rho) <= 1e-11 * want_fb_rho,
                "NC-03 total_rate_centered fallback rho lost (p=%.17g/%.17g rho=%.17g/%.17g want=%.17g)",
                pa_fb, pn_fb, ra_fb, rn_fb, want_fb_rho);
        }
      }

      // ATM tiny-rate cancellation: m=1, T=1, spot=strike=100, vol=0, rate=1e-18.
      // Analytic price = -100 * expm1(-1e-18) > 0, delta = 1.0, rho = 100 * exp(-1e-18) = 100.0.
      {
        qc::mc::AsianMarket mk_atm;
        mk_atm.maturity = 1.0; mk_atm.spot = 100.0; mk_atm.strike = 100.0;
        mk_atm.vol = {0.0}; mk_atm.rate = {1e-18};
        const double ref_p = -100.0 * std::expm1(-1e-18);
        const double pa = qc::mc::price(mk_atm, 2, 1);
        const auto ga = qc::mc::price_and_greeks<AD>(mk_atm, 2, 1);
        const auto na = qc::mc::price_and_greeks<NV>(mk_atm, 2, 1);
        CHECK(ref_p > 0.0 && pa > 0.0 && ga.price > 0.0 && na.price > 0.0 &&
              std::fabs(pa - ref_p) <= 1e-12 * ref_p &&
              std::fabs(ga.price - ref_p) <= 1e-12 * ref_p &&
              std::fabs(na.price - ref_p) <= 1e-12 * ref_p &&
              std::fabs(ga.dspot - 1.0) <= 1e-14 && std::fabs(na.dspot - 1.0) <= 1e-14 &&
              std::fabs(ga.drate[0] - 100.0) <= 1e-12 * 100.0 &&
              std::fabs(na.drate[0] - 100.0) <= 1e-12 * 100.0,
              "NC-03 ATM tiny-rate cancellation failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g r=%.17g/%.17g)",
              pa, ga.price, na.price, ref_p, ga.dspot, na.dspot, ga.drate[0], na.drate[0]);
      }

      // Extreme-observation scaling:
      //   (a) spot = denorm_min(), m=2, T=2, vol={0,0}, rate={0, -701}, strike=0:
      //       obs_0 = denorm_min() * exp(+701), obs_1 = denorm_min(), delta = 0.5 * (exp(701) + 1).
      //   (b) spot = 1.0, m=2, T=2, vol={0,0}, rate={0, -709.5}, strike=0:
      //       obs_0 = exp(709.5) < DBL_MAX, price = 0.5 * exp(709.5).
      {
        qc::mc::AsianMarket mk_dn;
        mk_dn.maturity = 2.0; mk_dn.spot = kDenorm; mk_dn.strike = 0.0;
        mk_dn.vol = {0.0, 0.0}; mk_dn.rate = {0.0, -701.0};
        const double ref_dn_p = 0.5 * std::exp(701.0 - 1074.0 * std::numbers::ln2);
        const double ref_dn_d = 0.5 * std::exp(701.0);
        const double pdn = qc::mc::price(mk_dn, 1, 1);
        const auto gdn = qc::mc::price_and_greeks<AD>(mk_dn, 1, 1);
        const auto ndn = qc::mc::price_and_greeks<NV>(mk_dn, 1, 1);
        CHECK(std::isfinite(pdn) && std::isfinite(gdn.price) && std::isfinite(ndn.price) &&
              std::fabs(pdn - ref_dn_p) <= 1e-11 * ref_dn_p &&
              std::fabs(gdn.price - ref_dn_p) <= 1e-11 * ref_dn_p &&
              std::fabs(ndn.price - ref_dn_p) <= 1e-11 * ref_dn_p &&
              std::isfinite(gdn.dspot) && std::isfinite(ndn.dspot) &&
              std::fabs(gdn.dspot - ref_dn_d) <= 1e-11 * ref_dn_d &&
              std::fabs(ndn.dspot - ref_dn_d) <= 1e-11 * ref_dn_d,
              "NC-03 spot=denorm_min() ex=+701 failed (p=%.17g/%.17g/%.17g want=%.17g d=%.17g/%.17g want=%.17g)",
              pdn, gdn.price, ndn.price, ref_dn_p, gdn.dspot, ndn.dspot, ref_dn_d);

        qc::mc::AsianMarket mk_bigex;
        mk_bigex.maturity = 2.0; mk_bigex.spot = 1.0; mk_bigex.strike = 0.0;
        mk_bigex.vol = {0.0, 0.0}; mk_bigex.rate = {0.0, -709.5};
        const double ref_be = 0.5 * std::exp(709.5);
        const double pbe = qc::mc::price(mk_bigex, 1, 1);
        const auto gbe = qc::mc::price_and_greeks<AD>(mk_bigex, 1, 1);
        const auto nbe = qc::mc::price_and_greeks<NV>(mk_bigex, 1, 1);
        CHECK(std::isfinite(pbe) && std::isfinite(gbe.price) && std::isfinite(nbe.price) &&
              std::fabs(pbe - ref_be) <= 1e-11 * ref_be &&
              std::fabs(gbe.price - ref_be) <= 1e-11 * ref_be &&
              std::fabs(nbe.price - ref_be) <= 1e-11 * ref_be &&
              std::isfinite(gbe.dspot) && std::isfinite(nbe.dspot) &&
              std::fabs(gbe.dspot - ref_be) <= 1e-11 * ref_be &&
              std::fabs(nbe.dspot - ref_be) <= 1e-11 * ref_be,
              "NC-03 spot=1 ex=+709.5 failed (p=%.17g/%.17g/%.17g want=%.17g)",
              pbe, gbe.price, nbe.price, ref_be);
      }

      // Overflowing integrated rate parity across double, AD, and naive::Var:
      //   (a) m=1, T=2, rate={DBL_MAX}, spot=strike=100 -> disc_strike=0, price=100 on all 3 types.
      //   (b) m=2, T=4, rate={0, DBL_MAX}, spot=100, strike=0 -> obs_0=0, obs_1=100, price=50 on all 3 types.
      //   (c) m=2, T=4, rate={0, -DBL_MAX}, spot=100, strike=0 -> throws overflow_error on all 3 types.
      //   (d) m=2, T=4, rate={-DBL_MAX, DBL_MAX}, spot=100, strike=10 -> total_rate=0, price=40 on all 3 types.
      {
        qc::mc::AsianMarket mk_ov1;
        mk_ov1.maturity = 2.0; mk_ov1.spot = 100.0; mk_ov1.strike = 100.0;
        mk_ov1.vol = {0.0}; mk_ov1.rate = {std::numeric_limits<double>::max()};
        const double po1 = qc::mc::price(mk_ov1, 1, 1);
        const auto go1 = qc::mc::price_and_greeks<AD>(mk_ov1, 1, 1);
        const auto no1 = qc::mc::price_and_greeks<NV>(mk_ov1, 1, 1);
        CHECK(po1 == 100.0 && go1.price == 100.0 && no1.price == 100.0 &&
              go1.dspot == 1.0 && no1.dspot == 1.0 && go1.drate[0] == 0.0 && no1.drate[0] == 0.0,
              "NC-03 T=2 rate=DBL_MAX parity failed (p=%.17g/%.17g/%.17g)", po1, go1.price, no1.price);

        qc::mc::AsianMarket mk_ov2;
        mk_ov2.maturity = 4.0; mk_ov2.spot = 100.0; mk_ov2.strike = 0.0;
        mk_ov2.vol = {0.0, 0.0}; mk_ov2.rate = {0.0, std::numeric_limits<double>::max()};
        const double po2 = qc::mc::price(mk_ov2, 1, 1);
        const auto go2 = qc::mc::price_and_greeks<AD>(mk_ov2, 1, 1);
        const auto no2 = qc::mc::price_and_greeks<NV>(mk_ov2, 1, 1);
        CHECK(po2 == 50.0 && go2.price == 50.0 && no2.price == 50.0 &&
              go2.dspot == 0.5 && no2.dspot == 0.5,
              "NC-03 T=4 rate={0,DBL_MAX} parity failed (p=%.17g/%.17g/%.17g)", po2, go2.price, no2.price);

        qc::mc::AsianMarket mk_ov_neg = mk_ov2;
        mk_ov_neg.rate = {0.0, -std::numeric_limits<double>::max()};
        CHECK(throws_ex<std::overflow_error>([&] { (void)qc::mc::price(mk_ov_neg, 1, 1); }) &&
              throws_ex<std::overflow_error>([&] { (void)qc::mc::price_and_greeks<AD>(mk_ov_neg, 1, 1); }) &&
              throws_ex<std::overflow_error>([&] { (void)qc::mc::price_and_greeks<NV>(mk_ov_neg, 1, 1); }),
              "NC-03 T=4 rate={0,-DBL_MAX} did not fail closed across all 3 types");

        // Companion one-step negative-infinite rate: with strike=0 the single terminal observation
        // has an empty suffix and returns finite spot without inspecting total_rate; with a positive
        // strike, discounting the strike by exp(-(-inf)) throws std::overflow_error on all 3 types.
        qc::mc::AsianMarket mk_ov_neg1;
        mk_ov_neg1.maturity = 2.0; mk_ov_neg1.spot = 100.0; mk_ov_neg1.strike = 0.0;
        mk_ov_neg1.vol = {0.0}; mk_ov_neg1.rate = {-std::numeric_limits<double>::max()};
        const double pn1 = qc::mc::price(mk_ov_neg1, 1, 1);
        const auto gn1 = qc::mc::price_and_greeks<AD>(mk_ov_neg1, 1, 1);
        const auto nn1 = qc::mc::price_and_greeks<NV>(mk_ov_neg1, 1, 1);
        CHECK(pn1 == 100.0 && gn1.price == 100.0 && nn1.price == 100.0 &&
              gn1.dspot == 1.0 && nn1.dspot == 1.0 && gn1.drate[0] == 0.0 && nn1.drate[0] == 0.0,
              "NC-03 1-step zero-strike rate=-DBL_MAX parity failed (p=%.17g/%.17g/%.17g)", pn1, gn1.price, nn1.price);
        qc::mc::AsianMarket mk_ov_neg1_k = mk_ov_neg1;
        mk_ov_neg1_k.strike = 10.0;
        CHECK(throws_ex<std::overflow_error>([&] { (void)qc::mc::price(mk_ov_neg1_k, 1, 1); }) &&
              throws_ex<std::overflow_error>([&] { (void)qc::mc::price_and_greeks<AD>(mk_ov_neg1_k, 1, 1); }) &&
              throws_ex<std::overflow_error>([&] { (void)qc::mc::price_and_greeks<NV>(mk_ov_neg1_k, 1, 1); }),
              "NC-03 1-step positive-strike rate=-DBL_MAX did not throw overflow_error on all 3 types");

        qc::mc::AsianMarket mk_ov_can = mk_ov2;
        mk_ov_can.strike = 10.0;
        mk_ov_can.rate = {-std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
        const double poc = qc::mc::price(mk_ov_can, 1, 1);
        const auto goc = qc::mc::price_and_greeks<AD>(mk_ov_can, 1, 1);
        const auto noc = qc::mc::price_and_greeks<NV>(mk_ov_can, 1, 1);
        CHECK(poc == 40.0 && goc.price == 40.0 && noc.price == 40.0 &&
              goc.dspot == 0.5 && noc.dspot == 0.5,
              "NC-03 T=4 cancelling {-DBL_MAX,DBL_MAX} failed (p=%.17g/%.17g/%.17g)", poc, goc.price, noc.price);

        // Large-maturity finite product cancellation (T = 2^65, dt = 2^64): finite products
        // cancel cleanly before any infinity classification, returning exact 40.0 across all 3 types.
        qc::mc::AsianMarket mk_ov_can65 = mk_ov_can;
        mk_ov_can65.maturity = std::ldexp(1.0, 65);
        const double poc65 = qc::mc::price(mk_ov_can65, 1, 1);
        const auto goc65 = qc::mc::price_and_greeks<AD>(mk_ov_can65, 1, 1);
        const auto noc65 = qc::mc::price_and_greeks<NV>(mk_ov_can65, 1, 1);
        CHECK(poc65 == 40.0 && goc65.price == 40.0 && noc65.price == 40.0 &&
              goc65.dspot == 0.5 && noc65.dspot == 0.5,
              "NC-03 T=2^65 cancelling {-DBL_MAX,DBL_MAX} failed (p=%.17g/%.17g/%.17g)", poc65, goc65.price, noc65.price);
      }

      // Cross-bucket ExactSum unrounded cancellation residual + scaled-chain denorm_min() primal
      // preservation across double, AD, and naive::Var via make_setup():
      // H = 2^-513 (frexp exp -512 -> bucket_hi = 5, shift -512) and H/2 = 2^-514 (frexp exp -513
      // -> bucket_lo = 4, shift -1024) genuinely populate two adjacent buckets; verify BOTH
      // buckets are non-empty, neither alone equals u = 2^-565, and their cross-bucket merge
      // equals u.
      {
        const double H = std::ldexp(1.0, -513);
        const double u = std::ldexp(1.0, -565);
        const std::vector<double> r_bkt = {4.0 * H, H + u, -H, -0.5 * H, -0.5 * H, -0.5 * H, -0.5 * H, -0.5 * H, -0.5 * H, -0.5 * H, -0.5 * H};
        const std::vector<double> v_bkt(r_bkt.size(), 0.0);
        const double T_bkt = double(r_bkt.size());  // dt == 1.0 exactly (e_dt = 0, q_dt = 1.0)
        qc::mc::detail::ExactSum es_chk;
        for (double rv : r_bkt) es_chk.add_scaled_product(rv, 1.0, 0);
        const size_t bhi = qc::mc::detail::ExactSum::bucket_for_exp(-512);
        const size_t blo = qc::mc::detail::ExactSum::bucket_for_exp(-513);
        REQUIRE(bhi == blo + 1, "NC-03 expected adjacent buckets across exp -512/-513");
        const double bhi_only = std::ldexp(es_chk.buckets[bhi].compress_value(), qc::mc::detail::ExactSum::kShifts[bhi]);
        const double blo_only = std::ldexp(es_chk.buckets[blo].compress_value(), qc::mc::detail::ExactSum::kShifts[blo]);
        CHECK(!es_chk.buckets[bhi].e.empty() && !es_chk.buckets[blo].e.empty() &&
              bhi_only != u && blo_only != u && es_chk.value() == u,
              "NC-03 cross-bucket ExactSum did not genuinely exercise two buckets (bhi=%.17g blo=%.17g merged=%.17g want=%.17g)",
              bhi_only, blo_only, es_chk.value(), u);
        const auto sd = qc::mc::make_setup(100.0, v_bkt, r_bkt, T_bkt);
        CHECK(sd.total_rate == u, "NC-03 cross-bucket plain total_rate=%.17g (want u=%.17g)", sd.total_rate, u);
        {
          qc::aad::Tape t; qc::aad::UseTape ut(t);
          AD sp = 100.0; sp.make_input();
          std::vector<AD> vv(r_bkt.size()), rr(r_bkt.size());
          for (size_t i = 0; i < r_bkt.size(); ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = r_bkt[i]; rr[i].make_input(); }
          const auto sa = qc::mc::make_setup(sp, vv, rr, T_bkt);
          CHECK(sa.total_rate.value() == u, "NC-03 cross-bucket AD total_rate=%.17g (want u=%.17g)", sa.total_rate.value(), u);
          sa.total_rate.adjoint() = 1.0;
          t.propagate_all();
          for (size_t i = 0; i < r_bkt.size(); ++i)
            CHECK(rr[i].adjoint() == 1.0, "NC-03 cross-bucket AD drate[%zu]=%.17g (want 1)", i, rr[i].adjoint());
        }
        {
          qc::aad::Tape t; qc::aad::UseTape ut(t);
          NV sp = 100.0; sp.make_input();
          std::vector<NV> vv(r_bkt.size()), rr(r_bkt.size());
          for (size_t i = 0; i < r_bkt.size(); ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = r_bkt[i]; rr[i].make_input(); }
          const auto sn = qc::mc::make_setup(sp, vv, rr, T_bkt);
          CHECK(sn.total_rate.v == u, "NC-03 cross-bucket naive total_rate=%.17g (want u=%.17g)", sn.total_rate.v, u);
          sn.total_rate.adjoint() = 1.0;
          t.propagate_all();
          for (size_t i = 0; i < r_bkt.size(); ++i)
            CHECK(rr[i].adjoint() == 1.0, "NC-03 cross-bucket naive drate[%zu]=%.17g (want 1)", i, rr[i].adjoint());
        }

        // Positive-exponent cross-bucket boundary at Hp = 2^511 (exp 512 -> bucket 7, shift 512;
        // Hp/2 = 2^510 has exp 511 -> bucket 6, shift 0): assert both buckets are non-empty,
        // neither alone equals up = 2^459, and their cross-bucket merge equals up across all 3 types.
        {
          const double Hp = std::ldexp(1.0, 511);
          const double up = std::ldexp(1.0, 459);
          const std::vector<double> rp_bkt = {4.0 * Hp, Hp + up, -Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp, -0.5 * Hp};
          const std::vector<double> vp_bkt(rp_bkt.size(), 0.0);
          const double Tp_bkt = double(rp_bkt.size());
          qc::mc::detail::ExactSum esp;
          for (double rv : rp_bkt) esp.add_scaled_product(rv, 1.0, 0);
          const size_t phi = qc::mc::detail::ExactSum::bucket_for_exp(512);
          const size_t plo = qc::mc::detail::ExactSum::bucket_for_exp(511);
          REQUIRE(phi == plo + 1, "NC-03 expected adjacent buckets across exp 512/511");
          const double phi_only = std::ldexp(esp.buckets[phi].compress_value(), qc::mc::detail::ExactSum::kShifts[phi]);
          const double plo_only = std::ldexp(esp.buckets[plo].compress_value(), qc::mc::detail::ExactSum::kShifts[plo]);
          CHECK(!esp.buckets[phi].e.empty() && !esp.buckets[plo].e.empty() &&
                phi_only != up && plo_only != up && esp.value() == up,
                "NC-03 positive cross-bucket ExactSum (H=2^511) failed (phi=%.17g plo=%.17g merged=%.17g want=%.17g)",
                phi_only, plo_only, esp.value(), up);
          const auto sdp = qc::mc::make_setup(100.0, vp_bkt, rp_bkt, Tp_bkt);
          CHECK(sdp.total_rate == up, "NC-03 H=2^511 plain total_rate=%.17g (want %.17g)", sdp.total_rate, up);
          {
            qc::aad::Tape t; qc::aad::UseTape ut(t);
            AD sp = 100.0; sp.make_input();
            std::vector<AD> vv(rp_bkt.size()), rr(rp_bkt.size());
            for (size_t i = 0; i < rp_bkt.size(); ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = rp_bkt[i]; rr[i].make_input(); }
            const auto sap = qc::mc::make_setup(sp, vv, rr, Tp_bkt);
            CHECK(sap.total_rate.value() == up, "NC-03 H=2^511 AD total_rate=%.17g", sap.total_rate.value());
          }
          {
            qc::aad::Tape t; qc::aad::UseTape ut(t);
            NV sp = 100.0; sp.make_input();
            std::vector<NV> vv(rp_bkt.size()), rr(rp_bkt.size());
            for (size_t i = 0; i < rp_bkt.size(); ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = rp_bkt[i]; rr[i].make_input(); }
            const auto snp = qc::mc::make_setup(sp, vv, rr, Tp_bkt);
            CHECK(snp.total_rate.v == up, "NC-03 H=2^511 naive total_rate=%.17g", snp.total_rate.v);
          }
        }

        // ExactSum IEEE-754 round-to-nearest-even rounding: exact midpoints and positive/negative
        // perturbations across large exponent gaps (both normal and subnormal boundaries).
        {
          auto eval_es = [](std::initializer_list<double> xs) {
            qc::mc::detail::ExactSum es;
            for (double x : xs) es.add(x);
            return es.value();
          };
          const double h53 = std::ldexp(1.0, -53);
          const double h54 = std::ldexp(1.0, -54);
          const double eps1k = std::ldexp(1.0, -1000);
          const double one_up = std::nextafter(1.0, 2.0);
          const double one_dn = std::nextafter(1.0, 0.0);
          const double one_up2 = std::nextafter(one_up, 2.0);
          CHECK(eval_es({1.0, h53}) == 1.0, "NC-03 ExactSum midpoint 1+2^-53 did not round to even");
          CHECK(eval_es({1.0, h53, eps1k}) == one_up, "NC-03 ExactSum 1+2^-53+2^-1000 did not round up");
          CHECK(eval_es({1.0, h53, -eps1k}) == 1.0, "NC-03 ExactSum 1+2^-53-2^-1000 did not round down");
          // Perturbation below the early-stop gap (2^-1500 in bucket 3, shift -1536): tests lower_sign tie-break.
          {
            qc::mc::detail::ExactSum es_far;
            es_far.add(1.0);
            es_far.add(h53);
            es_far.add_scaled_product(1.0, 1.0, -1500);
            const size_t b_far = qc::mc::detail::ExactSum::bucket_for_exp(-1499);
            CHECK(b_far == 3 && !es_far.buckets[b_far].e.empty() && es_far.value() == one_up,
                  "NC-03 ExactSum 1+2^-53+2^-1500 lost lower_sign tie-break (b=%zu)", b_far);
            qc::mc::detail::ExactSum es_farn;
            es_farn.add(one_up);
            es_farn.add(h53);
            es_farn.add_scaled_product(-1.0, 1.0, -1500);
            CHECK(!es_farn.buckets[b_far].e.empty() && es_farn.value() == one_up,
                  "NC-03 ExactSum (1+2^-52)+2^-53-2^-1500 lost lower_sign tie-break");
          }
          CHECK(eval_es({one_up, h53}) == one_up2, "NC-03 ExactSum odd midpoint (1+2^-52)+2^-53 did not round to even");
          CHECK(eval_es({one_up, h53, -eps1k}) == one_up, "NC-03 ExactSum (1+2^-52)+2^-53-2^-1000 did not round down");
          CHECK(eval_es({one_up, h53, eps1k}) == one_up2, "NC-03 ExactSum (1+2^-52)+2^-53+2^-1000 did not round up");
          CHECK(eval_es({1.0, -h54}) == 1.0, "NC-03 ExactSum below-pow2 midpoint 1-2^-54 did not round to even");
          CHECK(eval_es({1.0, -h54, -eps1k}) == one_dn, "NC-03 ExactSum 1-2^-54-2^-1000 did not round down");
          CHECK(eval_es({1.0, -h54, eps1k}) == 1.0, "NC-03 ExactSum 1-2^-54+2^-1000 did not round up");
          // Subnormal rounding boundaries and IEEE signed-zero preservation on negative underflow.
          {
            qc::mc::detail::ExactSum s0, s0p, s0n, s1, s1m, neg_uf;
            s0.add_scaled_product(1.0, 1.0, -1075);
            s0p.add_scaled_product(1.0, 1.0, -1075); s0p.add_scaled_product(1.0, 1.0, -1500);
            s0n.add_scaled_product(-1.0, 1.0, -1075);
            s1.add_scaled_product(1.5, 1.0, -1074);
            s1m.add_scaled_product(1.5, 1.0, -1074); s1m.add_scaled_product(-1.0, 1.0, -1500);
            neg_uf.add_scaled_product(-1.0, 1.0, -1076);
            const double v0 = s0.value(), v0n = s0n.value(), vnuf = neg_uf.value();
            CHECK(v0 == 0.0 && !std::signbit(v0) && s0p.value() == kDenorm &&
                  v0n == 0.0 && std::signbit(v0n) &&
                  vnuf == 0.0 && std::signbit(vnuf) &&
                  s1.value() == 2.0 * kDenorm && s1m.value() == kDenorm,
                  "NC-03 ExactSum subnormal midpoint / signed-zero rounding failed");
          }
          // Combined retained-tail + lower-bucket cancellation at a normal midpoint
          // (2^-1025 in bucket 4, shift -1024 vs 2^-1026 in bucket 3, shift -1536):
          //   1 + 2^-53 + 2^-1025 + 4*(-2^-1026) < midpoint -> 1.0
          //   1 + 2^-53 - 2^-1025 + 4*(+2^-1026) > midpoint -> nextafter(1.0, 2.0)
          //   (1+2^-52) + 2^-53 - 2^-1025 + 4*(+2^-1026) > midpoint -> 1+2^-51
          {
            qc::mc::detail::ExactSum cmb_dn, cmb_up, cmb_odd;
            cmb_dn.add(1.0); cmb_dn.add(h53); cmb_dn.add(std::ldexp(1.0, -1025));
            for (int k = 0; k < 4; ++k) cmb_dn.add(std::ldexp(-1.0, -1026));
            const size_t b_c4 = qc::mc::detail::ExactSum::bucket_for_exp(-1024);
            const size_t b_c3 = qc::mc::detail::ExactSum::bucket_for_exp(-1025);
            CHECK(b_c4 == 4 && b_c3 == 3 && !cmb_dn.buckets[b_c4].e.empty() && !cmb_dn.buckets[b_c3].e.empty(),
                  "NC-03 ExactSum combined normal midpoint did not populate buckets 4 and 3");
            cmb_up.add(1.0); cmb_up.add(h53); cmb_up.add(std::ldexp(-1.0, -1025));
            for (int k = 0; k < 4; ++k) cmb_up.add(std::ldexp(1.0, -1026));
            cmb_odd.add(one_up); cmb_odd.add(h53); cmb_odd.add(std::ldexp(-1.0, -1025));
            for (int k = 0; k < 4; ++k) cmb_odd.add(std::ldexp(1.0, -1026));
            CHECK(cmb_dn.value() == 1.0 && cmb_up.value() == one_up && cmb_odd.value() == one_up2,
                  "NC-03 ExactSum combined retained+discarded midpoint tie-break failed (%.17g, %.17g, %.17g)",
                  cmb_dn.value(), cmb_up.value(), cmb_odd.value());
          }
          // Subnormal midpoint where retained lo (2^-2049 in bucket 2, shift -2048) and unmerged
          // lower bucket (2^-2050 in bucket 1, shift -2560) have opposite signs and bucket 1 outweighs lo:
          //   +2^-1075 + 2^-2049 + 4*(-2^-2050) < +2^-1075 -> +0.0 (not +denorm_min())
          //   -2^-1075 - 2^-2049 + 4*(+2^-2050) > -2^-1075 -> -0.0 (not -denorm_min())
          //   +2^-1075 - 2^-2049 + 4*(+2^-2050) > +2^-1075 -> +denorm_min()
          //   -2^-1075 + 2^-2049 + 4*(-2^-2050) < -2^-1075 -> -denorm_min()
          {
            qc::mc::detail::ExactSum sp_dn, sn_dn, sp_up, sn_up;
            sp_dn.add_scaled_product(1.0, 1.0, -1075);
            sp_dn.add_scaled_product(1.0, 1.0, -2049);
            for (int k = 0; k < 4; ++k) sp_dn.add_scaled_product(-1.0, 1.0, -2050);
            const size_t b_s2 = qc::mc::detail::ExactSum::bucket_for_exp(-2048);
            const size_t b_s1 = qc::mc::detail::ExactSum::bucket_for_exp(-2049);
            CHECK(b_s2 == 2 && b_s1 == 1 && !sp_dn.buckets[b_s2].e.empty() && !sp_dn.buckets[b_s1].e.empty(),
                  "NC-03 ExactSum subnormal midpoint did not populate buckets 2 and 1");

            sn_dn.add_scaled_product(-1.0, 1.0, -1075);
            sn_dn.add_scaled_product(-1.0, 1.0, -2049);
            for (int k = 0; k < 4; ++k) sn_dn.add_scaled_product(1.0, 1.0, -2050);

            sp_up.add_scaled_product(1.0, 1.0, -1075);
            sp_up.add_scaled_product(-1.0, 1.0, -2049);
            for (int k = 0; k < 4; ++k) sp_up.add_scaled_product(1.0, 1.0, -2050);

            sn_up.add_scaled_product(-1.0, 1.0, -1075);
            sn_up.add_scaled_product(1.0, 1.0, -2049);
            for (int k = 0; k < 4; ++k) sn_up.add_scaled_product(-1.0, 1.0, -2050);

            const double vp_dn = sp_dn.value(), vn_dn = sn_dn.value();
            const double vp_up = sp_up.value(), vn_up = sn_up.value();
            CHECK(vp_dn == 0.0 && !std::signbit(vp_dn) &&
                  vn_dn == 0.0 && std::signbit(vn_dn) &&
                  vp_up == kDenorm && vn_up == -kDenorm,
                  "NC-03 ExactSum subnormal midpoint lo-vs-lower-bucket tie-break failed (%.17g, %.17g, %.17g, %.17g)",
                  vp_dn, vn_dn, vp_up, vn_up);
          }
        }

        // Inactive expression branch short-circuit: max(sqrt(x*x), 1.0) at active x=0 must yield
        // exact gradient 0.0 (never 0 * (0.5 / 0) = NaN), while still rejecting a stale leaf
        // inside the inactive branch without mutating the active tape.
        {
          qc::aad::Tape t; qc::aad::UseTape ut(t);
          AD x = 0.0; x.make_input();
          AD y = qc::aad::max(qc::aad::sqrt(x * x), 1.0);
          CHECK(y.value() == 1.0, "NC-03 inactive branch max(sqrt(x*x),1) value=%.17g", y.value());
          y.adjoint() = 1.0;
          t.propagate_all();
          CHECK(x.adjoint() == 0.0 && !std::isnan(x.adjoint()),
                "NC-03 inactive branch max(sqrt(x*x),1) produced bad gradient %.17g", x.adjoint());
          const auto mk_stale = t.mark();
          AD stale = 0.0; stale.make_input();
          t.rewind(mk_stale);
          const TapeSnap before = snap(t);
          CHECK(throws_ex<std::logic_error>([&] {
                  AD bad = qc::aad::max(qc::aad::sqrt(stale * stale), 1.0);
                  (void)bad;
                }),
                "NC-03 inactive branch max(sqrt(stale*stale),1) did not reject stale leaf");
          CHECK(snap(t) == before, "NC-03 rejected inactive-branch stale leaf mutated active tape");
        }

        // Scaled-chain {denorm_min(), -DBL_MAX, DBL_MAX} at dt=1 preserves exact denorm_min()
        // primal AND exact unit derivatives on plain, AD, and naive::Var.
        const std::vector<double> r_dmx = {kDenorm, -std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
        const std::vector<double> v_dmx(3, 0.0);
        const auto sd2 = qc::mc::make_setup(100.0, v_dmx, r_dmx, 3.0);
        CHECK(sd2.total_rate == kDenorm, "NC-03 {denorm_min,-DBL_MAX,DBL_MAX} plain=%.17g (want denorm_min)", sd2.total_rate);
        {
          qc::aad::Tape t; qc::aad::UseTape ut(t);
          AD sp = 100.0; sp.make_input();
          std::vector<AD> vv(3), rr(3);
          for (size_t i = 0; i < 3; ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = r_dmx[i]; rr[i].make_input(); }
          const auto sa2 = qc::mc::make_setup(sp, vv, rr, 3.0);
          CHECK(sa2.total_rate.value() == kDenorm, "NC-03 {denorm_min,-DBL_MAX,DBL_MAX} AD=%.17g", sa2.total_rate.value());
          sa2.total_rate.adjoint() = 1.0;
          t.propagate_all();
          for (size_t i = 0; i < 3; ++i)
            CHECK(rr[i].adjoint() == 1.0, "NC-03 {denorm_min,-DBL_MAX,DBL_MAX} AD drate[%zu]=%.17g", i, rr[i].adjoint());
        }
        {
          qc::aad::Tape t; qc::aad::UseTape ut(t);
          NV sp = 100.0; sp.make_input();
          std::vector<NV> vv(3), rr(3);
          for (size_t i = 0; i < 3; ++i) { vv[i] = 0.0; vv[i].make_input(); rr[i] = r_dmx[i]; rr[i].make_input(); }
          const auto sn2 = qc::mc::make_setup(sp, vv, rr, 3.0);
          CHECK(sn2.total_rate.v == kDenorm, "NC-03 {denorm_min,-DBL_MAX,DBL_MAX} naive=%.17g", sn2.total_rate.v);
          sn2.total_rate.adjoint() = 1.0;
          t.propagate_all();
          for (size_t i = 0; i < 3; ++i)
            CHECK(rr[i].adjoint() == 1.0, "NC-03 {denorm_min,-DBL_MAX,DBL_MAX} naive drate[%zu]=%.17g", i, rr[i].adjoint());
        }
      }

      qc::mc::AsianMarket mk_sub;
      mk_sub.maturity = 1.0; mk_sub.spot = 1.0; mk_sub.strike = kDenorm;
      mk_sub.vol = {0.0}; mk_sub.rate = {0.0};
      const auto a1 = qc::mc::price_and_greeks<AD>(mk_sub, 1, 1);
      const auto a2_1 = qc::mc::price_and_greeks<AD>(mk_sub, 2, 1);
      const auto a2_2 = qc::mc::price_and_greeks<AD>(mk_sub, 2, 2);
      const auto n1 = qc::mc::price_and_greeks<NV>(mk_sub, 1, 1);
      const auto n2_1 = qc::mc::price_and_greeks<NV>(mk_sub, 2, 1);
      const auto n2_2 = qc::mc::price_and_greeks<NV>(mk_sub, 2, 2);
      CHECK(a1.drate[0] == kDenorm && a2_1.drate[0] == kDenorm && a2_2.drate[0] == kDenorm &&
            n1.drate[0] == kDenorm && n2_1.drate[0] == kDenorm && n2_2.drate[0] == kDenorm,
            "NC-03 subnormal rho erased: AD=(%.17g,%.17g,%.17g) naive=(%.17g,%.17g,%.17g)",
            a1.drate[0], a2_1.drate[0], a2_2.drate[0], n1.drate[0], n2_1.drate[0], n2_2.drate[0]);

      // Combined extreme scales on the same market: spot=DBL_MAX with >= 2 paths/worker
      // overflows the unscaled reverse accumulation of adj(vdrift[0]) (DBL_MAX + DBL_MAX = inf ->
      // inf * 0 = NaN on dvol[0]), forcing shifted replay while strike=denorm_min() requires exact
      // unscaled drate[0] == denorm_min(). Verify analytic ref_vega = spot * mean(z), explicit
      // TapeStats::shifted_workers (0 when 1 path/worker with |z|<1; 1 when 2 paths on 1 worker;
      // 4 when 8 paths across 4 workers), and simultaneous 4-worker concurrent replay under TSan.
      qc::mc::AsianMarket mk_combo;
      mk_combo.maturity = 1.0; mk_combo.spot = std::numeric_limits<double>::max();
      mk_combo.strike = kDenorm; mk_combo.vol = {0.0}; mk_combo.rate = {0.0};
      double z0 = 0.0, z1 = 0.0;
      qc::mc::normals(0, 1, &z0);
      qc::mc::normals(1, 1, &z1);
      const double mean_z2 = 0.5 * (z0 + z1);
      const double ref_vega2 = mk_combo.spot * mean_z2;
      CHECK(std::isfinite(ref_vega2) && std::fabs(ref_vega2) > 0.0 &&
            std::isfinite(mk_combo.spot * z0) && std::isfinite(mk_combo.spot * z1),
            "NC-03 combo 2-path analytic reference invalid (z0=%.6g z1=%.6g ref=%.17g)", z0, z1, ref_vega2);
      qc::mc::TapeStats st_ca1, st_ca2, st_cn1, st_cn2;
      const auto ca1 = qc::mc::price_and_greeks<AD>(mk_combo, 2, 1, &st_ca1);
      const auto ca2 = qc::mc::price_and_greeks<AD>(mk_combo, 2, 2, &st_ca2);
      const auto cn1 = qc::mc::price_and_greeks<NV>(mk_combo, 2, 1, &st_cn1);
      const auto cn2 = qc::mc::price_and_greeks<NV>(mk_combo, 2, 2, &st_cn2);
      CHECK(ca1.drate[0] == kDenorm && ca2.drate[0] == kDenorm &&
            cn1.drate[0] == kDenorm && cn2.drate[0] == kDenorm &&
            ca1.dspot == 1.0 && ca2.dspot == 1.0 && cn1.dspot == 1.0 && cn2.dspot == 1.0 &&
            st_ca1.shifted_workers == 1 && st_cn1.shifted_workers == 1 &&
            st_ca2.shifted_workers == 0 && st_cn2.shifted_workers == 0 &&
            std::fabs(ca1.dvol[0] - ref_vega2) <= 1e-13 * std::fabs(ref_vega2) &&
            std::fabs(ca2.dvol[0] - ref_vega2) <= 1e-13 * std::fabs(ref_vega2) &&
            std::fabs(cn1.dvol[0] - ref_vega2) <= 1e-13 * std::fabs(ref_vega2) &&
            std::fabs(cn2.dvol[0] - ref_vega2) <= 1e-13 * std::fabs(ref_vega2),
            "NC-03 combined DBL_MAX+denorm_min() failed: vega AD=(%.17g,%.17g) naive=(%.17g,%.17g) ref=%.17g shifted=(%u,%u,%u,%u)",
            ca1.dvol[0], ca2.dvol[0], cn1.dvol[0], cn2.dvol[0], ref_vega2,
            st_ca1.shifted_workers, st_ca2.shifted_workers, st_cn1.shifted_workers, st_cn2.shifted_workers);

      // 2-worker shifted replay (4 paths across 2 workers -> 2 paths/worker so BOTH workers
      // overflow unscaled adj(vdrift[0]) and replay with shifted_workers == 2).
      double sum_z4 = 0.0;
      for (uint64_t p = 0; p < 4; ++p) {
        double zp = 0.0;
        qc::mc::normals(p, 1, &zp);
        sum_z4 += zp;
      }
      const double ref_vega4 = mk_combo.spot * (sum_z4 / 4.0);
      qc::mc::TapeStats st_ca2s, st_cn2s;
      const auto ca2s = qc::mc::price_and_greeks<AD>(mk_combo, 4, 2, &st_ca2s);
      const auto cn2s = qc::mc::price_and_greeks<NV>(mk_combo, 4, 2, &st_cn2s);
      CHECK(std::isfinite(ref_vega4) && std::fabs(ref_vega4) > 0.0 &&
            st_ca2s.shifted_workers == 2 && st_cn2s.shifted_workers == 2 &&
            ca2s.drate[0] == kDenorm && cn2s.drate[0] == kDenorm &&
            std::fabs(ca2s.dvol[0] - ref_vega4) <= 1e-13 * std::fabs(ref_vega4) &&
            std::fabs(cn2s.dvol[0] - ref_vega4) <= 1e-13 * std::fabs(ref_vega4),
            "NC-03 2-worker shifted replay failed: vega AD=%.17g naive=%.17g ref=%.17g shifted=(%u,%u want 2)",
            ca2s.dvol[0], cn2s.dvol[0], ref_vega4, st_ca2s.shifted_workers, st_cn2s.shifted_workers);

      // End-to-end mixed-worker production wiring control (1 shifted worker + 1 unscaled finite worker):
      // spot = 0.52 * DBL_MAX across 3 paths / 2 workers partitions as [0,2) (2 * spot > DBL_MAX
      // overflows adj(vdrift[0]) -> shifted replay) + [2,3) (single path |spot * z2| < DBL_MAX ->
      // unscaled finite worker). Exercises production price_and_greeks with shifted_workers == 1!
      {
        qc::mc::AsianMarket mk_mix = mk_combo;
        mk_mix.spot = 0.52 * std::numeric_limits<double>::max();
        double z0m = 0.0, z1m = 0.0, z2m = 0.0;
        qc::mc::normals(0, 1, &z0m);
        qc::mc::normals(1, 1, &z1m);
        qc::mc::normals(2, 1, &z2m);
        REQUIRE(!std::isfinite(2.0 * mk_mix.spot) && std::isfinite(mk_mix.spot * z2m),
                "NC-03 mixed-worker production fixture requires worker-0 overflow and worker-1 finite (z2=%.17g)", z2m);
        const double ref_vega3 = mk_mix.spot * ((z0m + z1m + z2m) / 3.0);
        qc::mc::TapeStats st_mix_a, st_mix_n;
        const auto ca3 = qc::mc::price_and_greeks<AD>(mk_mix, 3, 2, &st_mix_a);
        const auto cn3 = qc::mc::price_and_greeks<NV>(mk_mix, 3, 2, &st_mix_n);
        CHECK(st_mix_a.shifted_workers == 1 && st_mix_n.shifted_workers == 1 &&
              ca3.dspot == 1.0 && cn3.dspot == 1.0 &&
              ca3.drate[0] == kDenorm && cn3.drate[0] == kDenorm &&
              std::fabs(ca3.dvol[0] - ref_vega3) <= 1e-13 * std::fabs(ref_vega3) &&
              std::fabs(cn3.dvol[0] - ref_vega3) <= 1e-13 * std::fabs(ref_vega3),
              "NC-03 mixed-worker production price_and_greeks(3,2) failed: shifted=(%u,%u want 1) dspot=(%.17g,%.17g) drate=(%.17g,%.17g) dvol=(%.17g,%.17g want %.17g)",
              st_mix_a.shifted_workers, st_mix_n.shifted_workers, ca3.dspot, cn3.dspot,
              ca3.drate[0], cn3.drate[0], ca3.dvol[0], cn3.dvol[0], ref_vega3);
      }

      // Multi-worker replay under ThreadSanitizer (8 paths across 4 workers -> 2 paths/worker so
      // all four workers take the shifted-replay path without data races).
      double sum_z8 = 0.0;
      for (uint64_t p = 0; p < 8; ++p) {
        double zp = 0.0;
        qc::mc::normals(p, 1, &zp);
        sum_z8 += zp;
      }
      const double ref_vega8 = mk_combo.spot * (sum_z8 / 8.0);
      qc::mc::TapeStats st_ca4, st_cn4;
      const auto ca4 = qc::mc::price_and_greeks<AD>(mk_combo, 8, 4, &st_ca4);
      const auto cn4 = qc::mc::price_and_greeks<NV>(mk_combo, 8, 4, &st_cn4);
      CHECK(std::isfinite(ref_vega8) && std::fabs(ref_vega8) > 0.0 &&
            st_ca4.shifted_workers == 4 && st_cn4.shifted_workers == 4 &&
            ca4.drate[0] == kDenorm && cn4.drate[0] == kDenorm &&
            std::fabs(ca4.dvol[0] - ref_vega8) <= 1e-13 * std::fabs(ref_vega8) &&
            std::fabs(cn4.dvol[0] - ref_vega8) <= 1e-13 * std::fabs(ref_vega8),
            "NC-03 4-worker shifted replay failed: vega AD=%.17g naive=%.17g ref=%.17g shifted=(%u,%u want 4)",
            ca4.dvol[0], cn4.dvol[0], ref_vega8, st_ca4.shifted_workers, st_cn4.shifted_workers);

      // Direct per-component replay reducer controls:
      //  (a) mixed shifted/unscaled (both workers replayed for different components -> exact 15.0);
      //  (b) subnormal unscaled 3*denorm_min() through exact +/-DBL_MAX shifted cancellation -> exact d;
      //  (c) all-finite single-rounding cancellation {1, 2^-53, -1} in BOTH orders -> exact 2^-53/3 (NOT 0).
      {
        const double inf = std::numeric_limits<double>::infinity();
        const double r_mix = qc::mc::detail::merge_worker_component(
            {10.0, inf}, {0.0, std::ldexp(20.0, -512)}, {1u, 1u}, {1ull, 1ull}, 512);
        const double dmax_s = std::ldexp(std::numeric_limits<double>::max(), -512);
        const double r_sub_cancel = qc::mc::detail::merge_worker_component(
            {3.0 * kDenorm, inf, -inf}, {0.0, dmax_s, -dmax_s}, {1u, 1u, 1u}, {1ull, 1ull, 1ull}, 512);
        const double eps53 = std::ldexp(1.0, -53);
        const double want_fin = eps53 / 3.0;
        const double r_fin_fwd = qc::mc::detail::merge_worker_component(
            {1.0, eps53, -1.0}, {0.0, 0.0, 0.0}, {0u, 0u, 0u}, {1ull, 1ull, 1ull}, 512);
        const double r_fin_rev = qc::mc::detail::merge_worker_component(
            {-1.0, eps53, 1.0}, {0.0, 0.0, 0.0}, {0u, 0u, 0u}, {1ull, 1ull, 1ull}, 512);
        // (d) single final division of raw worker sums without intermediate per-worker rounding:
        //     raw sums {2d, 3d} across counts {4, 4} -> exact 5d/8 == d (per-worker rounding would
        //     yield means {0, d} -> 0.5*d -> 0!).
        const double r_single_div = qc::mc::detail::merge_worker_component(
            {2.0 * kDenorm, 3.0 * kDenorm}, {0.0, 0.0}, {0u, 0u}, {4ull, 4ull}, 512);
        CHECK(r_mix == 15.0 && r_sub_cancel == kDenorm &&
              r_fin_fwd == want_fin && r_fin_rev == want_fin && want_fin > 0.0 &&
              r_single_div == kDenorm,
              "NC-03 per-component worker reduction failed (mix=%.17g sub=%.17g fin=%.17g/%.17g want=%.17g sdiv=%.17g)",
              r_mix, r_sub_cancel, r_fin_fwd, r_fin_rev, want_fin, r_single_div);
      }

    // Per-path TapeStats exact ITM/OTM extrema verification: classify each draw from the
    // independent one-step analytic predicate `-0.5*vol^2 + vol*z > 0` (spot == strike == 100,
    // rate == 0, T == 1), compare plain `double` and both taped (`AD`, `NV`) per-path payoffs
    // against exact analytic `max(spot * exp(-0.5*vol^2 + vol*z) - strike, 0)`, require both
    // ITM and OTM paths, and assert exact equality against `TapeStats` extrema for both tapes.
    {
      qc::mc::AsianMarket mk_mix;
      mk_mix.maturity = 1.0; mk_mix.spot = 100.0; mk_mix.strike = 100.0;
      mk_mix.vol = {0.5}; mk_mix.rate = {0.0};
      qc::mc::TapeStats st_ad, st_nv;
      (void)qc::mc::price_and_greeks<AD>(mk_mix, 16, 1, &st_ad);
      (void)qc::mc::price_and_greeks<NV>(mk_mix, 16, 1, &st_nv);

      auto measure_expected = [&](auto tag_val) {
        using TT = decltype(tag_val);
        size_t itm_cnt = 0, otm_cnt = 0;
        bool payoff_match = true;
        size_t min_n = SIZE_MAX, max_n = 0, min_e = SIZE_MAX, max_e = 0, min_b = SIZE_MAX, max_b = 0;
        const auto sd_ref = qc::mc::make_setup<double>(mk_mix.spot, mk_mix.vol, mk_mix.rate, mk_mix.maturity);
        qc::aad::Tape t;
        qc::aad::UseTape u(t);
        TT sp(mk_mix.spot), vl(mk_mix.vol[0]), rt(mk_mix.rate[0]);
        sp.make_input(); vl.make_input(); rt.make_input();
        const auto setup = qc::mc::make_setup<TT>(sp, {vl}, {rt}, mk_mix.maturity);
        const auto mark = t.mark();
        for (uint64_t p = 0; p < 16; ++p) {
          double zp = 0.0;
          qc::mc::normals(p, 1, &zp);
          const double log_inc = -0.5 * mk_mix.vol[0] * mk_mix.vol[0] + mk_mix.vol[0] * zp;
          const bool analytic_itm = (log_inc > 0.0);
          const double analytic_pay = analytic_itm ? (mk_mix.spot * std::expm1(log_inc)) : 0.0;
          if (analytic_itm) ++itm_cnt; else ++otm_cnt;
          const double pay_d = qc::mc::path_payoff(sd_ref, std::span<const double>(&zp, 1), mk_mix.strike);
          const TT pay = qc::mc::path_payoff(setup, std::span<const double>(&zp, 1), mk_mix.strike);
          const double pay_t = qc::mc::detail::num_value(pay);
          const double tol = 1e-12 * std::max(1.0, analytic_pay);
          if ((analytic_itm ? !(pay_d > 0.0 && pay_t > 0.0) : !(pay_d == 0.0 && pay_t == 0.0)) ||
              std::fabs(pay_d - analytic_pay) > tol || std::fabs(pay_t - analytic_pay) > tol) {
            payoff_match = false;
          }
          const size_t dn = t.nodes() - mark.nodes();
          const size_t de = t.entries() - mark.entries();
          if (qc::mc::detail::node_of(pay) != qc::aad::Tape::kPassive) {
            pay.adjoint() = 1.0;
            t.propagate_to(mark);
          }
          const size_t pb = t.bytes();
          min_n = std::min(min_n, dn); max_n = std::max(max_n, dn);
          min_e = std::min(min_e, de); max_e = std::max(max_e, de);
          min_b = std::min(min_b, pb); max_b = std::max(max_b, pb);
          t.rewind(mark);
        }
        return std::tuple{itm_cnt, otm_cnt, payoff_match, min_n, max_n, min_e, max_e, min_b, max_b};
      };
      const auto [itm_a, otm_a, ok_a, amin_n, amax_n, amin_e, amax_e, amin_b, amax_b] = measure_expected(AD(0.0));
      const auto [itm_n, otm_n, ok_n, nmin_n, nmax_n, nmin_e, nmax_e, nmin_b, nmax_b] = measure_expected(NV(0.0));
      REQUIRE(itm_a > 0 && otm_a > 0 && itm_n == itm_a && otm_n == otm_a && ok_a && ok_n,
              "NC-03 TapeStats fixture analytic ITM/OTM classification or per-path payoff check failed");
      CHECK(st_ad.active_workers == 1 &&
            st_ad.min_nodes_per_path == amin_n && st_ad.nodes_per_path == amax_n &&
            st_ad.min_entries_per_path == amin_e && st_ad.entries_per_path == amax_e &&
            st_ad.min_peak_bytes == amin_b && st_ad.peak_bytes == amax_b &&
            st_nv.active_workers == 1 &&
            st_nv.min_nodes_per_path == nmin_n && st_nv.nodes_per_path == nmax_n &&
            st_nv.min_entries_per_path == nmin_e && st_nv.entries_per_path == nmax_e &&
            st_nv.min_peak_bytes == nmin_b && st_nv.peak_bytes == nmax_b &&
            nmax_n > nmin_n && nmax_e > nmin_e && nmax_b > nmin_b,
            "NC-03 TapeStats mismatch: AD got=(%zu..%zu,%zu..%zu,%zu..%zu) want=(%zu..%zu,%zu..%zu,%zu..%zu); "
            "NV got=(%zu..%zu,%zu..%zu,%zu..%zu) want=(%zu..%zu,%zu..%zu,%zu..%zu)",
            st_ad.min_nodes_per_path, st_ad.nodes_per_path, st_ad.min_entries_per_path, st_ad.entries_per_path,
            st_ad.min_peak_bytes, st_ad.peak_bytes, amin_n, amax_n, amin_e, amax_e, amin_b, amax_b,
            st_nv.min_nodes_per_path, st_nv.nodes_per_path, st_nv.min_entries_per_path, st_nv.entries_per_path,
            st_nv.min_peak_bytes, st_nv.peak_bytes, nmin_n, nmax_n, nmin_e, nmax_e, nmin_b, nmax_b);

      // All-passive-payoff TapeStats::peak_bytes control: when every path returns passive 0.0
      // (zero adjoint allocation during the path loop), the unconditional setup sweep after the
      // final rewind allocates adjoints for all setup nodes; worker-wide peak_bytes MUST capture
      // that post-setup-sweep peak (strictly exceeding the per-path pre-rewind byte count on AD
      // and matching max(path_max_b, setup_sweep_b) across both AD and naive::Var).
      {
        constexpr size_t kPassM = 16;
        const double dmax = std::numeric_limits<double>::max();
        qc::mc::AsianMarket mk_pass;
        mk_pass.spot = 1.0;
        mk_pass.strike = 1.0;
        mk_pass.maturity = std::ldexp(double(kPassM), 1000);
        mk_pass.vol.assign(kPassM, 0.0);
        mk_pass.vol[0] = 50.0;
        mk_pass.rate.assign(kPassM, 0.0);
        mk_pass.rate[0] = dmax;
        mk_pass.rate[kPassM - 1] = 1.0;
        mk_pass.rate[kPassM - 2] = 7.0 * std::ldexp(1.0, -56);
        for (size_t k = 0; k + 3 < kPassM; ++k) {
          const size_t idx = kPassM - 3 - k;
          mk_pass.rate[idx] = (k % 2 == 0) ? (2.0 * std::ldexp(1.0, -56)) : (-2.0 * std::ldexp(1.0, -56));
        }
        qc::mc::TapeStats st_p_ad{}, st_p_nv{};
        (void)qc::mc::price_and_greeks<AD>(mk_pass, 4, 1, &st_p_ad);
        (void)qc::mc::price_and_greeks<NV>(mk_pass, 4, 1, &st_p_nv);
        auto measure_passive = [&](auto tag) {
          using TT = decltype(tag);
          qc::aad::Tape t; qc::aad::UseTape u(t);
          TT sp(mk_pass.spot); sp.make_input();
          std::vector<TT> vv(kPassM), rr(kPassM);
          for (size_t i = 0; i < kPassM; ++i) {
            vv[i] = mk_pass.vol[i]; vv[i].make_input();
            rr[i] = mk_pass.rate[i]; rr[i].make_input();
          }
          const auto setup = qc::mc::make_setup<TT>(sp, vv, rr, mk_pass.maturity);
          const auto mark = t.mark();
          size_t path_min_b = std::numeric_limits<size_t>::max();
          size_t path_max_b = 0;
          std::vector<double> zp(kPassM, 0.0);
          for (uint64_t p = 0; p < 4; ++p) {
            qc::mc::normals(p, kPassM, zp.data());
            const TT pay = qc::mc::path_payoff(setup, zp, mk_pass.strike);
            REQUIRE(qc::mc::detail::node_of(pay) == qc::aad::Tape::kPassive,
                    "NC-03 all-passive TapeStats fixture unexpectedly produced active payoff");
            const size_t pb = t.bytes();
            path_min_b = std::min(path_min_b, pb);
            path_max_b = std::max(path_max_b, pb);
            t.rewind(mark);
          }
          t.propagate(qc::aad::Tape::Node(mark.nodes()) - 1, 0);
          const size_t setup_sweep_b = t.bytes();
          return std::tuple{path_min_b, path_max_b, setup_sweep_b};
        };
        const auto [path_min_a, path_max_a, setup_b_a] = measure_passive(AD(0.0));
        const auto [path_min_n, path_max_n, setup_b_n] = measure_passive(NV(0.0));
        CHECK(setup_b_a > path_max_a &&
              st_p_ad.peak_bytes == setup_b_a && st_p_ad.min_peak_bytes == path_min_a &&
              st_p_nv.peak_bytes == std::max(path_max_n, setup_b_n) && st_p_nv.min_peak_bytes == path_min_n,
              "NC-03 all-passive TapeStats::peak_bytes missed post-setup-sweep peak "
              "(AD got=%zu/%zu want=%zu/%zu; NV got=%zu/%zu want=%zu/%zu)",
              st_p_ad.min_peak_bytes, st_p_ad.peak_bytes, path_min_a, setup_b_a,
              st_p_nv.min_peak_bytes, st_p_nv.peak_bytes, path_min_n, std::max(path_max_n, setup_b_n));
      }
    }

  // Identity-space exhaustion on a bounded LOCAL counter: the last valid identity
  // (UINT64_MAX) is issued exactly once; every later call throws std::overflow_error, leaves
  // the counter saturated, and can therefore never wrap to 0 or reissue an identity.
  {
    constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
    std::atomic<uint64_t> ctr{kU64Max - 1};
    uint64_t last = 0;
    try { last = qc::aad::Tape::next_uid_checked(ctr); } catch (const std::overflow_error&) { last = 0; }
    CHECK(last == kU64Max && ctr.load() == kU64Max, "NC-03 last valid uid %llu (want UINT64_MAX)",
          (unsigned long long)last);
    for (int rep_i = 0; rep_i < 2; ++rep_i) {
      uint64_t got = 12345;  // sentinel: must stay untouched because the call must throw
      CHECK(throws_ex<std::overflow_error>([&] { got = qc::aad::Tape::next_uid_checked(ctr); }) && got == 12345,
            "NC-03 uid exhaustion call %d did not throw overflow_error (returned %llu)", rep_i,
            (unsigned long long)got);
      CHECK(ctr.load() == kU64Max, "NC-03 uid counter left saturation after exhaustion call %d (%llu)", rep_i,
            (unsigned long long)ctr.load());
    }
    // Block identity reservation clamps cleanly at UINT64_MAX without wrapping and then throws.
    std::atomic<uint64_t> bctr{kU64Max - 3};
    const auto [blo, bhi] = qc::aad::Tape::next_uid_block_checked(bctr, 65536);
    CHECK(blo == kU64Max - 2 && bhi == kU64Max && bctr.load() == kU64Max,
          "NC-03 uid block clamp mismatch: [%llu, %llu] ctr=%llu",
          (unsigned long long)blo, (unsigned long long)bhi, (unsigned long long)bctr.load());
    CHECK(throws_ex<std::overflow_error>([&] { (void)qc::aad::Tape::next_uid_block_checked(bctr, 65536); }) &&
          bctr.load() == kU64Max,
          "NC-03 saturated uid block reservation did not throw overflow_error");

    // Production Tape 65,536-ID block rollover control across TWO live interleaved tapes:
    // Record on tape A (reserving A's first block), then tape B (reserving an intervening block),
    // then drive tape A past its 65,536th node (forcing a second block refill while checking the
    // exact last ID of block 1 is used and not skipped), then record again on tape B. Assert all
    // emitted IDs and tape uids are nonzero and globally unique, AND assert a handle recorded
    // before the rollover is rejected as stale after rewinding across the refill and reusing its slot.
    {
      qc::aad::Tape ta, tb;
      std::vector<uint64_t> all_ids;
      all_ids.reserve(65544);
      all_ids.push_back(ta.uid());
      all_ids.push_back(tb.uid());
      qc::aad::AD a_first, a_pre_end, a_post_refill, b_first, b_second;
      {
        qc::aad::UseTape ua(ta);
        a_first = 1.0; a_first.make_input();
        all_ids.push_back(a_first.id());
      }
      {
        qc::aad::UseTape ub(tb);
        b_first = 2.0; b_first.make_input();
        all_ids.push_back(b_first.id());
        // Cross-tape Tape::adjoint(Node, expected_id) relies solely on process-wide node-ID
        // uniqueness (no owner pointer or tape_uid): both mutable and const overloads must
        // reject a_first's (node=0, id) on tb without mutating tb.
        const auto snap_b = snap(tb);
        const qc::aad::Tape& ctb = tb;
        CHECK(a_first.node() == b_first.node() && a_first.id() != b_first.id() &&
              throws_ex<std::logic_error>([&] { (void)tb.adjoint(a_first.node(), a_first.id()); }) &&
              throws_ex<std::logic_error>([&] { (void)ctb.adjoint(a_first.node(), a_first.id()); }) &&
              snap(tb) == snap_b,
              "NC-03 Tape::adjoint(Node, id) did not reject foreign-tape node ID on same slot");
      }
      const uint64_t a_block1_start = a_first.id();
      const uint64_t a_block1_last = a_block1_start + 65535u;
      qc::aad::Tape::Mark a_mark;
      {
        qc::aad::UseTape ua(ta);
        a_mark = ta.mark();
        for (size_t k = 1; k < 65536; ++k) {
          qc::aad::AD x = static_cast<double>(k);
          x.make_input();
          all_ids.push_back(x.id());
          if (k == 65535) a_pre_end = x;
        }
        // 65,537th node on tape A MUST refill a new disjoint block AFTER tape B's intervening block.
        a_post_refill = 3.0; a_post_refill.make_input();
        all_ids.push_back(a_post_refill.id());
      }
      {
        qc::aad::UseTape ub(tb);
        b_second = 4.0; b_second.make_input();
        all_ids.push_back(b_second.id());
      }
      bool all_nonzero = true;
      for (uint64_t id : all_ids) if (id == 0) all_nonzero = false;
      std::sort(all_ids.begin(), all_ids.end());
      const bool all_unique = (std::adjacent_find(all_ids.begin(), all_ids.end()) == all_ids.end());
      CHECK(all_nonzero && all_unique &&
            a_pre_end.id() == a_block1_last &&
            a_post_refill.id() > b_first.id() &&
            b_second.id() == b_first.id() + 1u,
            "NC-03 production Tape 65536-ID rollover failed (nonzero=%d unique=%d last=%llu want=%llu refill=%llu b1=%llu b2=%llu)",
            int(all_nonzero), int(all_unique),
            (unsigned long long)a_pre_end.id(), (unsigned long long)a_block1_last,
            (unsigned long long)a_post_refill.id(), (unsigned long long)b_first.id(),
            (unsigned long long)b_second.id());
      // Rewind tape A across the refill and REPOPULATE through BOTH old slot indices (65535 and 65536),
      // verifying equal node indices with distinct new IDs, rejection of BOTH old handles, and live
      // adjoint access on BOTH replacement handles.
      {
        qc::aad::UseTape ua(ta);
        ta.rewind(a_mark);
        qc::aad::AD rep_pre(0.0), rep_post(0.0);
        for (size_t k = 1; k < 65536; ++k) {
          qc::aad::AD v = static_cast<double>(k);
          v.make_input();
          if (k == 65535) rep_pre = v;
        }
        rep_post = 5.0;
        rep_post.make_input();
        REQUIRE(rep_pre.node() == a_pre_end.node() && rep_post.node() == a_post_refill.node(),
                "NC-03 expected repopulated handles to occupy exact prior indices (%d/%d vs %d/%d)",
                rep_pre.node(), rep_post.node(), a_pre_end.node(), a_post_refill.node());
        CHECK(rep_pre.id() != 0 && rep_post.id() != 0 &&
              rep_pre.id() != a_pre_end.id() && rep_post.id() != a_post_refill.id() &&
              rep_post.id() > a_post_refill.id() &&
              throws_ex<std::logic_error>([&] { (void)a_pre_end.adjoint(); }) &&
              throws_ex<std::logic_error>([&] { (void)a_post_refill.adjoint(); }),
              "NC-03 stale handles after repopulating both 65536-ID rollover slots were not rejected");
        rep_pre.adjoint() = 1.25;
        rep_post.adjoint() = 2.5;
        CHECK(rep_pre.adjoint() == 1.25 && rep_post.adjoint() == 2.5,
              "NC-03 repopulated replacement handles adjoint access failed");
      }
      // 2-thread synchronized entry to 65,536-ID block refill (runs under TSan too): both
      // worker threads wait on a 2-party std::barrier immediately before requesting their
      // 65,537th node so they enter the refill boundary together; each worker must produce
      // all 65,539 IDs (1 tape uid + 65,538 node IDs) and the merged set must be nonzero and
      // globally disjoint (synchronizes entry to refill; not a proof of simultaneous atomic execution).
      {
        std::barrier sync_refill(2);
        std::vector<uint64_t> ids0, ids1;
        auto worker = [&sync_refill](std::vector<uint64_t>& out) {
          qc::aad::Tape tw;
          qc::aad::UseTape uw(tw);
          out.reserve(65539);
          out.push_back(tw.uid());
          for (size_t k = 0; k < 65538; ++k) {
            if (k == 65536) sync_refill.arrive_and_wait();
            qc::aad::AD v = static_cast<double>(k);
            v.make_input();
            out.push_back(v.id());
          }
        };
        std::thread t0(worker, std::ref(ids0)), t1(worker, std::ref(ids1));
        t0.join(); t1.join();
        CHECK(ids0.size() == 65539 && ids1.size() == 65539,
              "NC-03 synchronized ID-refill worker count mismatch (%zu, %zu; want 65539 each)",
              ids0.size(), ids1.size());
        std::vector<uint64_t> merged;
        merged.reserve(ids0.size() + ids1.size());
        merged.insert(merged.end(), ids0.begin(), ids0.end());
        merged.insert(merged.end(), ids1.begin(), ids1.end());
        bool nz = true;
        for (uint64_t id : merged) if (id == 0) nz = false;
        std::sort(merged.begin(), merged.end());
        CHECK(nz && merged.size() == 131078 && std::adjacent_find(merged.begin(), merged.end()) == merged.end(),
              "NC-03 2-thread synchronized 65536-ID refill emitted zero or duplicate ID");
      }
    }
    std::atomic<uint64_t> fresh{0};
    CHECK(qc::aad::Tape::next_uid_checked(fresh) == 1 && qc::aad::Tape::next_uid_checked(fresh) == 2,
          "NC-03 fresh uid counter must issue 1, 2 (never 0)");

    // Clear-epoch exhaustion on BOTH the UINT64_MAX helper boundary AND a real populated Tape
    // configured with a bounded clear-epoch limit: clear() throws std::overflow_error BEFORE
    // mutating tape state on repeated saturated calls and keeps existing marks and handles live.
    uint64_t ep = kU64Max - 1;
    uint64_t last_ep = 0;
    try { last_ep = qc::aad::Tape::next_epoch_checked(ep); } catch (const std::overflow_error&) { last_ep = 0; }
    CHECK(last_ep == kU64Max && ep == kU64Max, "NC-03 last valid epoch %llu (want UINT64_MAX)",
          (unsigned long long)last_ep);
    for (int rep_i = 0; rep_i < 2; ++rep_i) {
      uint64_t got_ep = 12345;
      CHECK(throws_ex<std::overflow_error>([&] { got_ep = qc::aad::Tape::next_epoch_checked(ep); }) && got_ep == 12345,
            "NC-03 epoch exhaustion call %d did not throw overflow_error", rep_i);
      CHECK(ep == kU64Max, "NC-03 epoch counter left saturation after exhaustion call %d", rep_i);
    }
    uint64_t fresh_ep = 0;
    CHECK(qc::aad::Tape::next_epoch_checked(fresh_ep) == 1 && qc::aad::Tape::next_epoch_checked(fresh_ep) == 2,
          "NC-03 fresh epoch counter must issue 1, 2");
    {
      qc::aad::Tape t_ep(qc::aad::Tape::kMaxNodes, qc::aad::Tape::kMaxEntries, 2);
      qc::aad::UseTape u_ep(t_ep);
      t_ep.clear();  // epoch 0 -> 1
      t_ep.clear();  // epoch 1 -> 2 (saturated)
      qc::aad::AD x_ep = 3.0;
      x_ep.make_input();
      qc::aad::AD y_ep = x_ep * x_ep;
      const auto m_live = t_ep.mark();
      const TapeSnap snap_before = snap(t_ep);
      for (int rep_i = 0; rep_i < 2; ++rep_i) {
        CHECK(throws_ex<std::overflow_error>([&] { t_ep.clear(); }),
              "NC-03 populated Tape::clear() at epoch saturation call %d did not throw overflow_error", rep_i);
        CHECK(snap(t_ep) == snap_before,
              "NC-03 saturated Tape::clear() call %d mutated tape state before throwing", rep_i);
        bool mark_ok = true;
        try { t_ep.validate_mark(m_live); } catch (...) { mark_ok = false; }
        CHECK(mark_ok && t_ep.is_live(x_ep.node(), x_ep.id()) && t_ep.is_live(y_ep.node(), y_ep.id()),
              "NC-03 saturated Tape::clear() call %d invalidated live mark or handles", rep_i);
      }
      y_ep.adjoint() = 1.0;
      t_ep.propagate_all();
      CHECK(x_ep.adjoint() == 6.0, "NC-03 saturated Tape::clear() broke subsequent propagate_all (got %g)",
            x_ep.adjoint());
    }
  }

  // Identity-checked adjoint access: Tape::adjoint(Node, id) and naive::Var::adjoint() reject
  // stale handles (rewound, reused slot, cleared) with std::logic_error, while the raw
  // Tape::adjoint(Node) is documented as bounds-checked only and accepts the reused index.
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    qc::aad::Tape t;
    qc::aad::UseTape u(t);
    AD a = 3.0;
    a.make_input();
    const auto m_a = t.mark();
    NV nb = 4.0;
    nb.make_input();
    AD c = a * a;
    const qc::aad::Tape& ct = t;
    t.adjoint(c.node(), c.id()) = 1.0;
    t.propagate_all();
    CHECK(ct.adjoint(a.node(), a.id()) == 6.0 && a.adjoint() == 6.0 && nb.adjoint() == 0.0 &&
          ct.adjoint(nb.n, nb.id) == 0.0,
          "NC-03 checked adjoint accessors disagree on a live tape");
    const auto stale_node = nb.n;
    const auto stale_id = nb.id;
    t.rewind(m_a);
    CHECK(throws_ex<std::logic_error>([&] { (void)nb.adjoint(); }), "NC-03 rewound naive nb.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(stale_node, stale_id); }),
          "NC-03 rewound Tape::adjoint(n, id) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)ct.adjoint(stale_node, stale_id); }),
          "NC-03 rewound const Tape::adjoint(n, id) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(c.node(), c.id()); }),
          "NC-03 rewound Tape::adjoint(c) accepted");
    AD d = 5.0;
    d.make_input();  // reuses the slot nb occupied, with a new identity
    REQUIRE(d.node() == stale_node && d.id() != stale_id, "NC-03 checked-adjoint fixture expected slot reuse");
    CHECK(throws_ex<std::logic_error>([&] { (void)nb.adjoint(); }), "NC-03 reused-slot naive nb.adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(stale_node, stale_id); }),
          "NC-03 reused-slot Tape::adjoint(n, stale id) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)ct.adjoint(stale_node, stale_id); }),
          "NC-03 reused-slot const Tape::adjoint(n, stale id) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(stale_node, 0); }), "NC-03 Tape::adjoint(n, 0) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(qc::aad::Tape::kPassive, stale_id); }),
          "NC-03 Tape::adjoint(passive, id) accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(qc::aad::Tape::Node(1000), stale_id); }),
          "NC-03 Tape::adjoint(out-of-range, id) accepted (must be logic_error, not out_of_range)");
    t.adjoint(stale_node) = 0.5;  // raw index access: bounds-checked only, lands on d's slot
    CHECK(t.adjoint(d.node(), d.id()) == 0.5 && d.adjoint() == 0.5, "NC-03 raw adjoint(Node) did not address the reused slot");
    CHECK(throws_ex<std::out_of_range>([&] { (void)t.adjoint(qc::aad::Tape::Node(1000)); }),
          "NC-03 raw adjoint(Node) out-of-range index accepted");
    NV passive_nv = 1.0;
    CHECK(throws_ex<std::logic_error>([&] { (void)passive_nv.adjoint(); }), "NC-03 passive naive adjoint() accepted");
    t.clear();
    CHECK(throws_ex<std::logic_error>([&] { (void)t.adjoint(a.node(), a.id()); }), "NC-03 cleared Tape::adjoint(n, id) accepted");
    {
      qc::aad::Tape other;
      qc::aad::UseTape uo(other);
      NV foreign = 2.0;
      foreign.make_input();
      (void)foreign.adjoint();
      NV on_t = 1.0;
      {
        qc::aad::UseTape back(t);
        on_t.make_input();
        CHECK(throws_ex<std::logic_error>([&] { (void)foreign.adjoint(); }), "NC-03 foreign-tape naive adjoint() accepted");
      }
    }
  }

  // make_setup is a public helper: it must validate its own shape/domain assumptions on
  // DIRECT calls (not only behind the pricing wrappers), for all three numeric types, using
  // LIVE tape-registered input handles (with invalid values placed AFTER valid curve entries)
  // so that any recording before validation finishes would visibly mutate the nonempty tape.
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    auto rejects = [&](const std::vector<double>& vol, const std::vector<double>& rate, double maturity,
                       double spot, const char* label) {
      CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::make_setup<double>(spot, vol, rate, maturity); }),
            "NC-03 make_setup<double> accepted %s", label);
      qc::aad::Tape t;
      qc::aad::UseTape u(t);
      AD a_spot(spot); a_spot.make_input();
      NV n_spot(spot); n_spot.make_input();
      std::vector<AD> av; av.reserve(vol.size());
      for (double v : vol) { av.emplace_back(v); av.back().make_input(); }
      std::vector<AD> ar; ar.reserve(rate.size());
      for (double r : rate) { ar.emplace_back(r); ar.back().make_input(); }
      std::vector<NV> nv; nv.reserve(vol.size());
      for (double v : vol) { nv.emplace_back(v); nv.back().make_input(); }
      std::vector<NV> nr; nr.reserve(rate.size());
      for (double r : rate) { nr.emplace_back(r); nr.back().make_input(); }
      const TapeSnap before = snap(t);
      REQUIRE(before.nodes == 2 + 2 * (vol.size() + rate.size()), "NC-03 make_setup live-handle fixture unexpected");
      CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::make_setup<AD>(a_spot, av, ar, maturity); }),
            "NC-03 make_setup<AD> accepted %s", label);
      CHECK(snap(t) == before, "NC-03 rejected make_setup<AD> (%s) mutated live tape", label);
      CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::make_setup<NV>(n_spot, nv, nr, maturity); }),
            "NC-03 make_setup<naive::Var> accepted %s", label);
      CHECK(snap(t) == before, "NC-03 rejected make_setup<naive::Var> (%s) mutated live tape", label);
    };
    rejects({}, {}, 1.0, 100.0, "empty vol and rate curves");
    rejects({}, {0.03}, 1.0, 100.0, "empty vol curve");
    rejects({0.2}, {}, 1.0, 100.0, "empty rate curve");
    rejects({0.2, 0.2}, {0.03}, 1.0, 100.0, "short rate curve");
    rejects({0.2}, {0.03, 0.03}, 1.0, 100.0, "long rate curve");
    rejects({0.2, 0.3}, {0.03, 0.04}, 0.0, 100.0, "zero maturity");
    rejects({0.2, 0.3}, {0.03, 0.04}, -1.0, 100.0, "negative maturity");
    rejects({0.2, 0.3}, {0.03, 0.04}, kInf, 100.0, "infinite maturity");
    rejects({0.2, 0.3}, {0.03, 0.04}, kNaN, 100.0, "NaN maturity");
    rejects({0.2, -0.2}, {0.03, 0.04}, 1.0, 100.0, "negative vol after valid entry");
    rejects({0.2, kNaN}, {0.03, 0.04}, 1.0, 100.0, "NaN vol after valid entry");
    rejects({0.2, kInf}, {0.03, 0.04}, 1.0, 100.0, "infinite vol after valid entry");
    rejects({0.2, 0.3}, {0.03, kNaN}, 1.0, 100.0, "NaN rate after valid entry");
    rejects({0.2, 0.3}, {0.03, -kInf}, 1.0, 100.0, "infinite rate after valid entry");
    rejects({0.2, 0.3}, {0.03, 0.04}, 1.0, 0.0, "zero spot");
    rejects({0.2, 0.3}, {0.03, 0.04}, 1.0, kInf, "infinite spot");
    const auto ok = qc::mc::make_setup<double>(100.0, {0.2, 0.3}, {0.01, 0.02}, 2.0);
    CHECK(ok.diff.size() == 2 && ok.vdrift.size() == 2 && ok.rem_rate.size() == 2 && ok.rem_rate[1] == 0.0 &&
          ok.diff[0] == 0.2 && ok.vdrift[1] == (-0.5 * 0.3) * 0.3 && ok.rem_rate[0] == 0.02 && ok.total_rate == 0.02 + 0.01,
          "NC-03 valid direct make_setup call produced unexpected setup");
    // Positive companion: a valid live-input call DOES append nodes onto the tape.
    {
      qc::aad::Tape tv;
      qc::aad::UseTape uv(tv);
      AD s(100.0); s.make_input();
      std::vector<AD> av{AD(0.2), AD(0.3)}, ar{AD(0.01), AD(0.02)};
      for (auto& x : av) x.make_input();
      for (auto& x : ar) x.make_input();
      const size_t n0 = tv.nodes();
      const auto aok = qc::mc::make_setup<AD>(s, av, ar, 2.0);
      CHECK(tv.nodes() > n0 && aok.diff.size() == 2, "NC-03 valid live make_setup<AD> did not record onto tape");
    }
    // Foreign-tape input identity preflight: make_setup must reject a foreign spot OR foreign
    // final rate BEFORE recording any diffusion/drift nodes onto the nonempty active tape.
    {
      qc::aad::Tape t_foreign, t_active;
      AD f_spot(100.0), f_rate(0.02);
      NV nf_spot(100.0), nf_rate(0.02);
      {
        qc::aad::UseTape uf(t_foreign);
        f_spot.make_input(); f_rate.make_input();
        nf_spot.make_input(); nf_rate.make_input();
      }
      qc::aad::UseTape ua(t_active);
      AD a_spot(100.0); a_spot.make_input();
      NV n_spot(100.0); n_spot.make_input();
      std::vector<AD> av{AD(0.2), AD(0.3)}, ar_ok{AD(0.01), AD(0.02)};
      for (auto& x : av) x.make_input();
      for (auto& x : ar_ok) x.make_input();
      std::vector<NV> nv{NV(0.2), NV(0.3)}, nr_ok{NV(0.01), NV(0.02)};
      for (auto& x : nv) x.make_input();
      for (auto& x : nr_ok) x.make_input();
      std::vector<AD> ar_bad = {ar_ok[0], f_rate};
      std::vector<NV> nr_bad = {nr_ok[0], nf_rate};
      const TapeSnap before = snap(t_active);
      REQUIRE(before.nodes > 0, "NC-03 foreign-input make_setup fixture must be nonempty");
      CHECK(throws_ex<std::logic_error>([&] { (void)qc::mc::make_setup<AD>(f_spot, av, ar_ok, 2.0); }),
            "NC-03 make_setup<AD> accepted foreign spot");
      CHECK(snap(t_active) == before, "NC-03 make_setup<AD> foreign spot mutated active tape");
      CHECK(throws_ex<std::logic_error>([&] { (void)qc::mc::make_setup<AD>(a_spot, av, ar_bad, 2.0); }),
            "NC-03 make_setup<AD> accepted foreign final rate");
      CHECK(snap(t_active) == before, "NC-03 make_setup<AD> foreign final rate mutated active tape");
      CHECK(throws_ex<std::logic_error>([&] { (void)qc::mc::make_setup<NV>(nf_spot, nv, nr_ok, 2.0); }),
            "NC-03 make_setup<naive::Var> accepted foreign spot");
      CHECK(snap(t_active) == before, "NC-03 make_setup<naive::Var> foreign spot mutated active tape");
      CHECK(throws_ex<std::logic_error>([&] { (void)qc::mc::make_setup<NV>(n_spot, nv, nr_bad, 2.0); }),
            "NC-03 make_setup<naive::Var> accepted foreign final rate");
      CHECK(snap(t_active) == before, "NC-03 make_setup<naive::Var> foreign final rate mutated active tape");
    }
    // Public path_payoff boundary validation: empty Setup, mismatched diff/rem_rate lengths,
    // null z, negative strike, and NaN strike on an otherwise valid setup must throw
    // std::invalid_argument identically across double, AD, and naive::Var.
    {
      double z2[2] = {0.0, 0.0};
      auto check_path_rejects = [&](const auto& valid_setup, const char* type_label, qc::aad::Tape* tape_ptr) {
        using SType = std::decay_t<decltype(valid_setup)>;
        auto check_tape_unchanged = [&](const TapeSnap& before_s, const char* label) {
          if (tape_ptr) {
            CHECK(snap(*tape_ptr) == before_s, "NC-03 path_payoff<%s> %s mutated tape", type_label, label);
          }
        };
        const TapeSnap snap0 = tape_ptr ? snap(*tape_ptr) : TapeSnap{};
        SType s_empty;
        s_empty.spot = valid_setup.spot;
        s_empty.total_rate = valid_setup.total_rate;
        CHECK(throws_ex_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(s_empty, z2, 100.0); }, "non-empty and equal length"),
              "NC-03 path_payoff<%s> accepted empty Setup or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "empty Setup");
        auto s_bad_diff = valid_setup;
        s_bad_diff.diff.pop_back();
        CHECK(throws_ex_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(s_bad_diff, z2, 100.0); }, "non-empty and equal length"),
              "NC-03 path_payoff<%s> accepted mismatched Setup::diff or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "mismatched Setup::diff");
        auto s_bad_rem = valid_setup;
        s_bad_rem.rem_rate.pop_back();
        CHECK(throws_ex_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(s_bad_rem, z2, 100.0); }, "non-empty and equal length"),
              "NC-03 path_payoff<%s> accepted mismatched Setup::rem_rate or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "mismatched Setup::rem_rate");
        CHECK(throws_ex_exact_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(valid_setup, std::span<const double>{}, 100.0); },
                  "mc_asian: normal draw span length must match Setup curve length"),
              "NC-03 path_payoff<%s> accepted empty z span or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "empty z span");
        const double z1_nan[1] = {kNaN};
        CHECK(throws_ex_exact_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(valid_setup, z1_nan, 100.0); },
                  "mc_asian: normal draw span length must match Setup curve length"),
              "NC-03 path_payoff<%s> accepted short 1-draw NaN z span or read draws before length check", type_label);
        check_tape_unchanged(snap0, "short 1-draw NaN z span");
        const double z3[3] = {0.0, 0.0, 0.0};
        CHECK(throws_ex_exact_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(valid_setup, std::span<const double>(z3, 3), 100.0); },
                  "mc_asian: normal draw span length must match Setup curve length"),
              "NC-03 path_payoff<%s> accepted oversized 3-draw z span against 2-step setup or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "oversized z span");
        CHECK(throws_ex_exact_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(valid_setup, z2, -1.0); },
                  "mc_asian: strike must be finite and non-negative"),
              "NC-03 path_payoff<%s> accepted negative strike or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "negative strike");
        CHECK(throws_ex_exact_msg<std::invalid_argument>(
                  [&] { (void)qc::mc::path_payoff(valid_setup, z2, kNaN); },
                  "mc_asian: strike must be finite and non-negative"),
              "NC-03 path_payoff<%s> accepted NaN strike or emitted wrong diagnostic", type_label);
        check_tape_unchanged(snap0, "NaN strike");
      };
      check_path_rejects(ok, "double", nullptr);
      qc::aad::Tape tp; qc::aad::UseTape up(tp);
      AD as(100.0); as.make_input();
      std::vector<AD> av{AD(0.2), AD(0.3)}, ar{AD(0.01), AD(0.02)};
      for (auto& x : av) x.make_input();
      for (auto& x : ar) x.make_input();
      const auto a_valid = qc::mc::make_setup<AD>(as, av, ar, 2.0);
      check_path_rejects(a_valid, "AD", &tp);
      NV ns(100.0); ns.make_input();
      std::vector<NV> nv{NV(0.2), NV(0.3)}, nr{NV(0.01), NV(0.02)};
      for (auto& x : nv) x.make_input();
      for (auto& x : nr) x.make_input();
      const auto n_valid = qc::mc::make_setup<NV>(ns, nv, nr, 2.0);
      check_path_rejects(n_valid, "naive::Var", &tp);

      // Conditional scaled/centered Setup curve validation: truncating rem_rate_scaled on the
      // below-subnormal ATM setup (or rem_rate_centered on an e_dt >= 0 setup, or setting
      // rate_shift > 0) must throw std::invalid_argument on all three numeric types rather than
      // silently falling back to the unscaled formula.
      {
        constexpr double kDen = std::numeric_limits<double>::denorm_min();
        const double kBigS = std::ldexp(1.0, 1023);
        auto check_aux_rejects = [&](const auto& scaled_setup, const auto& centered_setup, const char* tl) {
          REQUIRE(scaled_setup.rate_shift < -500 && scaled_setup.rem_rate_scaled.size() == 2,
                  "NC-03 %s scaled-setup fixture unexpected", tl);
          REQUIRE(centered_setup.has_rate_centered && centered_setup.rem_rate_centered.size() == 2,
                  "NC-03 %s centered-setup fixture unexpected", tl);
          auto bad_sc = scaled_setup;
          bad_sc.rem_rate_scaled.pop_back();
          CHECK(throws_ex_msg<std::invalid_argument>(
                    [&] { (void)qc::mc::path_payoff(bad_sc, z2, kBigS); },
                    "scaled rate curves inconsistent with rate_shift"),
                "NC-03 path_payoff<%s> accepted truncated rem_rate_scaled or wrong diagnostic", tl);
          // Independent zero-strike analytic oracle for centered-only, rate-only, vol-only,
          // active-zero centered, and zero-shift acceptance controls (`spot=100, vdrift={-0.02,-0.045},
          // rem_rate={0.02,0}, z={0,0}`): oracle = 50 * (exp(-0.04) + exp(-0.065)), distinct from
          // the no-suffix value 50 * (exp(-0.02) + exp(-0.065)) by > 0.5.
          const double want_ro_oracle = 50.0 * (std::exp(-0.04) + std::exp(-0.065));
          const double want_ro_no_suffix = 50.0 * (std::exp(-0.02) + std::exp(-0.065));
          REQUIRE(std::fabs(want_ro_oracle - want_ro_no_suffix) > 0.5,
                  "NC-03 endpoint oracle must distinguish nonzero suffix from ignored suffix");
          // Non-zero (and on taped types, active-zero) terminal rate suffix rejections on
          // rem_rate, rem_rate_scaled, and rem_rate_centered, preserving active TapeSnap:
          using TSetup = std::decay_t<decltype(scaled_setup)>;
          using TVal = typename std::decay_t<decltype(scaled_setup.spot)>;
          {
            const auto check_term_reject = [&](const TSetup& bad_s, std::span<const double> zv, double k_in,
                                               const char* want_sub, const char* what) {
              if constexpr (std::is_same_v<TVal, double>) {
                CHECK(throws_ex_msg<std::invalid_argument>(
                          [&] { (void)qc::mc::path_payoff(bad_s, zv, k_in); }, want_sub),
                      "NC-03 path_payoff<%s> accepted %s", tl, what);
              } else {
                auto* tp = qc::aad::Tape::active();
                REQUIRE(tp != nullptr, "NC-03 active tape missing in terminal-suffix control");
                const TapeSnap sb = snap(*tp);
                const bool ok_th = throws_ex_msg<std::invalid_argument>(
                    [&] { (void)qc::mc::path_payoff(bad_s, zv, k_in); }, want_sub);
                const TapeSnap sa = snap(*tp);
                CHECK(ok_th && sa == sb, "NC-03 path_payoff<%s> accepted %s or mutated TapeSnap", tl, what);
              }
            };
            // Manual 1-step Setup with nonzero terminal rem_rate[0] = 1.0:
            TSetup man1;
            man1.spot = TVal(1.0); man1.vdrift = {TVal(0.0)}; man1.diff = {TVal(0.0)};
            man1.rem_rate = {TVal(1.0)}; man1.total_rate = TVal(1.0);
            const double z1_zero[1] = {0.0};
            check_term_reject(man1, z1_zero, 0.0, "terminal rate suffix must be zero", "nonzero 1-step rem_rate[0]");
            auto bad_sc_term = scaled_setup;
            bad_sc_term.rem_rate_scaled.back() = TVal(1.0);
            check_term_reject(bad_sc_term, z2, kBigS, "terminal scaled rate suffix must be zero", "nonzero rem_rate_scaled[m-1]");
            auto bad_ct_term = centered_setup;
            bad_ct_term.rem_rate_centered.back() = TVal(1.0);
            check_term_reject(bad_ct_term, z2, 100.0, "centered rate suffix must have zero primal value", "nonzero terminal rem_rate_centered[m-1]");
            auto bad_ct_nonterm = centered_setup;
            bad_ct_nonterm.rem_rate_centered[0] = TVal(1.0);
            check_term_reject(bad_ct_nonterm, z2, 100.0, "centered rate suffix must have zero primal value", "nonzero nonterminal rem_rate_centered[0]");
            auto bad_ct_tot = centered_setup;
            bad_ct_tot.total_rate_centered = TVal(std::ldexp(1.0, 160));
            check_term_reject(bad_ct_tot, z2, 100.0, "centered total_rate must have zero primal value", "nonzero total_rate_centered");
            if constexpr (!std::is_same_v<TVal, double>) {
              TVal act_zero(0.0);
              act_zero.make_input();
              auto ok_act_centered = centered_setup;
              ok_act_centered.total_rate_centered = act_zero;
              ok_act_centered.rem_rate_centered[0] = act_zero;
              auto* tp_ac = qc::aad::Tape::active();
              REQUIRE(tp_ac != nullptr, "NC-03 active tape missing in active-centered companion");
              const auto mk_ac = tp_ac->mark();
              TVal pay_ac = qc::mc::path_payoff(ok_act_centered, z2, 0.0);
              using qc::aad::value;
              const double ac_v = value(pay_ac);
              tp_ac->zero_adjoints();
              pay_ac.adjoint() = 1.0;
              tp_ac->propagate_all();
              const double d_act_zero = act_zero.adjoint();
              tp_ac->rewind(mk_ac);
              const double want_d_act_zero = -50.0 * std::exp(-0.04) * std::ldexp(1.0, centered_setup.e_dt);
              CHECK(std::fabs(ac_v - want_ro_oracle) <= 1e-12 * want_ro_oracle &&
                    std::fabs(d_act_zero - want_d_act_zero) <= 1e-12 * std::fabs(want_d_act_zero),
                    "NC-03 path_payoff<%s> active-zero centered companion failed (val=%.17g want=%.17g d=%.17g want_d=%.17g)",
                    tl, ac_v, want_ro_oracle, d_act_zero, want_d_act_zero);
              // Strictly ITM positive-strike companion with DISTINCT active centered total and
              // suffix handles: asserts positive discounted-strike derivative on total_rate_centered
              // and negative observation derivative on rem_rate_centered[0] independently.
              {
                TVal act_tot(0.0), act_suf(0.0);
                act_tot.make_input();
                act_suf.make_input();
                auto ok_act_itm = centered_setup;
                ok_act_itm.total_rate_centered = act_tot;
                ok_act_itm.rem_rate_centered[0] = act_suf;
                const auto mk_itm = tp_ac->mark();
                TVal pay_itm = qc::mc::path_payoff(ok_act_itm, z2, 50.0);
                const double itm_v = value(pay_itm);
                tp_ac->zero_adjoints();
                pay_itm.adjoint() = 1.0;
                tp_ac->propagate_all();
                const double d_act_tot = act_tot.adjoint();
                const double d_act_suf = act_suf.adjoint();
                tp_ac->rewind(mk_itm);
                const double want_itm_v = want_ro_oracle - 50.0 * std::exp(-0.03);
                const double want_d_tot = 50.0 * std::exp(-0.03) * std::ldexp(1.0, centered_setup.e_dt);
                const double want_d_suf = -50.0 * std::exp(-0.04) * std::ldexp(1.0, centered_setup.e_dt);
                CHECK(std::fabs(itm_v - want_itm_v) <= 1e-12 * want_itm_v &&
                      d_act_tot > 0.0 && std::fabs(d_act_tot - want_d_tot) <= 1e-12 * std::fabs(want_d_tot) &&
                      d_act_suf < 0.0 && std::fabs(d_act_suf - want_d_suf) <= 1e-12 * std::fabs(want_d_suf),
                      "NC-03 path_payoff<%s> ITM distinct active-centered handles failed (val=%.17g want=%.17g dtot=%.17g want_dtot=%.17g dsuf=%.17g want_dsuf=%.17g)",
                      tl, itm_v, want_itm_v, d_act_tot, want_d_tot, d_act_suf, want_d_suf);
              }
              auto act_rem = centered_setup;
              act_rem.rem_rate.back() = act_zero;
              check_term_reject(act_rem, z2, 100.0, "terminal rate suffix must be passive", "active-zero rem_rate[m-1]");
              auto act_sc = scaled_setup;
              act_sc.rem_rate_scaled.back() = act_zero;
              check_term_reject(act_sc, z2, kBigS, "terminal scaled rate suffix must be passive", "active-zero rem_rate_scaled[m-1]");
              auto act_ct = centered_setup;
              act_ct.rem_rate_centered.back() = act_zero;
              check_term_reject(act_ct, z2, 100.0, "terminal centered rate suffix must be passive", "active-zero rem_rate_centered[m-1]");
            }
          }
          // Isolate rate_shift > 0 (empty rem_rate_scaled) AND rate_shift == 0 with non-empty
          // rem_rate_scaled, paired with an accepted rate_shift == 0, empty-vector setup.
          using qc::aad::value;
          auto ok_zero_shift = centered_setup;
          ok_zero_shift.rate_shift = 0;
          ok_zero_shift.rem_rate_scaled.clear();
          const double zs_v = value(qc::mc::path_payoff(ok_zero_shift, z2, 0.0));
          CHECK(std::fabs(zs_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                "NC-03 path_payoff<%s> rate_shift==0 empty rem_rate_scaled diverged from oracle (got=%.17g want=%.17g)",
                tl, zs_v, want_ro_oracle);
          auto bad_pos_shift = ok_zero_shift;
          bad_pos_shift.rate_shift = 1;
          CHECK(throws_ex_msg<std::invalid_argument>(
                    [&] { (void)qc::mc::path_payoff(bad_pos_shift, z2, 100.0); },
                    "scaled rate curves inconsistent with rate_shift"),
                "NC-03 path_payoff<%s> accepted isolated positive rate_shift or wrong diagnostic", tl);
          auto bad_zero_nonempty = scaled_setup;
          bad_zero_nonempty.rate_shift = 0;
          CHECK(throws_ex_msg<std::invalid_argument>(
                    [&] { (void)qc::mc::path_payoff(bad_zero_nonempty, z2, kBigS); },
                    "scaled rate curves inconsistent with rate_shift"),
                "NC-03 path_payoff<%s> accepted rate_shift==0 with nonempty rem_rate_scaled", tl);
          auto bad_min_shift = scaled_setup;
          bad_min_shift.rate_shift = std::numeric_limits<int>::min();
          CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(bad_min_shift, z2, std::ldexp(1.0, -100)); }),
                "NC-03 path_payoff<%s> accepted INT_MIN rate_shift (signed overflow guard)", tl);
          auto bad_ct = centered_setup;
          bad_ct.rem_rate_centered.pop_back();
          CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(bad_ct, z2, 100.0); }),
                "NC-03 path_payoff<%s> accepted truncated rem_rate_centered", tl);
          auto bad_vol = centered_setup;
          bad_vol.vol.pop_back();
          CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(bad_vol, z2, 100.0); }),
                "NC-03 path_payoff<%s> accepted truncated Setup::vol", tl);
          // Isolate centered-rate e_dt bounds ([-1200, 1200] accepted, -1201/+1201 rejected, verifying TapeSnap):
          auto check_invalid_tape = [&](const auto& bad_s, const char* what) {
            if constexpr (std::is_same_v<TVal, double>) {
              CHECK(throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(bad_s, z2, 100.0); }),
                    "NC-03 path_payoff<%s> accepted %s", tl, what);
            } else {
              auto* tp_cur = qc::aad::Tape::active();
              REQUIRE(tp_cur != nullptr, "NC-03 active tape missing in bound check");
              const TapeSnap sb = snap(*tp_cur);
              const bool ok_th = throws_ex<std::invalid_argument>([&] { (void)qc::mc::path_payoff(bad_s, z2, 100.0); });
              const TapeSnap sa = snap(*tp_cur);
              CHECK(ok_th && sa == sb, "NC-03 path_payoff<%s> accepted %s or mutated TapeSnap", tl, what);
            }
          };
          auto centered_only = centered_setup;
          centered_only.vol.clear();
          centered_only.rate.clear();
          for (int ok_e : {-1200, 1200}) {
            centered_only.e_dt = ok_e;
            const double cv = value(qc::mc::path_payoff(centered_only, z2, 0.0));
            CHECK(std::fabs(cv - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> centered-only e_dt=%d diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_e, cv, want_ro_oracle);
          }
          for (int bad_e : {-1201, 1201, std::numeric_limits<int>::min()}) {
            centered_only.e_dt = bad_e;
            check_invalid_tape(centered_only, "out-of-range centered-only e_dt");
          }
          // Isolate Setup::rate e_dt bounds independently of vol and has_rate_centered:
          auto rate_only = centered_setup;
          rate_only.vol.clear();
          rate_only.has_rate_centered = false;
          rate_only.rem_rate_centered.clear();
          for (auto& r_el : rate_only.rate) r_el = 0.0;
          for (int ok_e : {-1200, 1200}) {
            rate_only.e_dt = ok_e;
            const double ro_v = value(qc::mc::path_payoff(rate_only, z2, 0.0));
            CHECK(std::fabs(ro_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> rate-only e_dt=%d diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_e, ro_v, want_ro_oracle);
          }
          for (int bad_e : {-1201, 1201}) {
            rate_only.e_dt = bad_e;
            check_invalid_tape(rate_only, "out-of-range rate-only e_dt");
          }
          // Rate-only normalized q_dt in (0.5, 2.0) validation (accept open-interval endpoints, reject 0.5, 2.0, 2^900):
          rate_only.e_dt = 0;
          for (double ok_q : {std::nextafter(0.5, 1.0), 1.0, std::nextafter(2.0, 0.0)}) {
            rate_only.q_dt = ok_q;
            const double rq_v = value(qc::mc::path_payoff(rate_only, z2, 0.0));
            CHECK(std::fabs(rq_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> rate-only q_dt=%.17g diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_q, rq_v, want_ro_oracle);
          }
          for (double bad_q : {0.0, 0.5, 2.0, std::ldexp(1.0, 900)}) {
            rate_only.q_dt = bad_q;
            check_invalid_tape(rate_only, "noncanonical rate-only q_dt outside (0.5, 2.0)");
          }
          rate_only.q_dt = 1.0;
          auto bad_rate = rate_only;
          bad_rate.e_dt = 0;
          bad_rate.rate.pop_back();
          check_invalid_tape(bad_rate, "truncated Setup::rate");
          // Isolate Setup::vol e_dt ([-1200, 1200]), sdt_exp ([-700, 700]), and normalized sdt_man ([0.5, 1.0)):
          auto vol_only = centered_setup;
          vol_only.rate.clear();
          vol_only.has_rate_centered = false;
          vol_only.rem_rate_centered.clear();
          for (auto& v_el : vol_only.vol) v_el = 0.0;
          for (int ok_e : {-1200, 1200}) {
            vol_only.e_dt = ok_e;
            vol_only.sdt_exp = 0;
            const double ve_v = value(qc::mc::path_payoff(vol_only, z2, 0.0));
            CHECK(std::fabs(ve_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> vol-only e_dt=%d diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_e, ve_v, want_ro_oracle);
          }
          for (int bad_e : {-1201, 1201}) {
            vol_only.e_dt = bad_e;
            vol_only.sdt_exp = 0;
            check_invalid_tape(vol_only, "out-of-range vol-only e_dt");
          }
          vol_only.e_dt = 0;
          for (int ok_s : {-700, 700}) {
            vol_only.sdt_exp = ok_s;
            const double vs_v = value(qc::mc::path_payoff(vol_only, z2, 0.0));
            CHECK(std::fabs(vs_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> vol-only sdt_exp=%d diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_s, vs_v, want_ro_oracle);
          }
          for (int bad_s : {-701, 701}) {
            vol_only.sdt_exp = bad_s;
            check_invalid_tape(vol_only, "out-of-range vol-only sdt_exp");
          }
          // Noncanonical sdt_man outside [0.5, 1.0) (e.g. sdt_man=2^-600, sdt_exp=600 -> sdt=1) MUST be rejected:
          auto bad_sdt_lo = vol_only;
          bad_sdt_lo.sdt_man = std::ldexp(1.0, -600);
          bad_sdt_lo.sdt_exp = 600;
          check_invalid_tape(bad_sdt_lo, "noncanonical sub-0.5 sdt_man");
          auto bad_sdt_hi = vol_only;
          bad_sdt_hi.sdt_man = 1.0;
          bad_sdt_hi.sdt_exp = 0;
          check_invalid_tape(bad_sdt_hi, "noncanonical >=1.0 sdt_man");
          // Vol-only normalized q_dt in (0.5, 2.0) validation (independent of rate guard):
          vol_only.e_dt = 0;
          vol_only.sdt_exp = 0;
          for (double ok_q : {std::nextafter(0.5, 1.0), 1.0, std::nextafter(2.0, 0.0)}) {
            vol_only.q_dt = ok_q;
            const double vq_v = value(qc::mc::path_payoff(vol_only, z2, 0.0));
            CHECK(std::fabs(vq_v - want_ro_oracle) <= 1e-12 * want_ro_oracle,
                  "NC-03 path_payoff<%s> vol-only q_dt=%.17g diverged from oracle (got=%.17g want=%.17g)",
                  tl, ok_q, vq_v, want_ro_oracle);
          }
          for (double bad_q : {0.0, 0.5, 2.0, std::ldexp(1.0, 900)}) {
            vol_only.q_dt = bad_q;
            check_invalid_tape(vol_only, "noncanonical vol-only q_dt outside (0.5, 2.0)");
          }
          vol_only.q_dt = 1.0;
        };
        const auto sd_sc = qc::mc::make_setup<double>(kBigS, {0.0, 0.0}, {kDen, kDen}, 1.0);
        check_aux_rejects(sd_sc, ok, "double");
        AD as_big(kBigS); as_big.make_input();
        std::vector<AD> av0{AD(0.0), AD(0.0)}, ar_den{AD(kDen), AD(kDen)};
        for (auto& x : av0) x.make_input();
        for (auto& x : ar_den) x.make_input();
        const auto sa_sc = qc::mc::make_setup<AD>(as_big, av0, ar_den, 1.0);
        check_aux_rejects(sa_sc, a_valid, "AD");
        NV ns_big(kBigS); ns_big.make_input();
        std::vector<NV> nv0{NV(0.0), NV(0.0)}, nr_den{NV(kDen), NV(kDen)};
        for (auto& x : nv0) x.make_input();
        for (auto& x : nr_den) x.make_input();
        const auto sn_sc = qc::mc::make_setup<NV>(ns_big, nv0, nr_den, 1.0);
        check_aux_rejects(sn_sc, n_valid, "naive::Var");
      }
    }
  }

  // Two-step subnormal maturity (T = denorm_min(), m = 2): naive dt = T / 2 rounds to 0,
  // which would silently erase both diffusion (vol = 1e162 -> vol * sqrt(T/2) ~= 1.57) and
  // integrated rates (rate = DBL_MAX -> rate * T/2 ~= 4.44e-16). Verify exact analytic
  // scale and rate propagation across double, AD, and naive::Var.
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
    constexpr double kMax = std::numeric_limits<double>::max();
    REQUIRE(kDenorm / 2.0 == 0.0, "NC-03 expected binary64 denorm_min() / 2 == 0");

    // (a) Diffusion with vol = {1e162, 1e162}, rate = {0, 0}, T = denorm_min(), m = 2.
    qc::mc::AsianMarket mk_sub;
    mk_sub.spot = 100.0; mk_sub.strike = 0.0; mk_sub.maturity = kDenorm;
    mk_sub.vol = {1e162, 1e162}; mk_sub.rate = {0.0, 0.0};
    double z[2] = {};
    qc::mc::normals(0, 2, z);
    // Exact sqrt(denorm_min() / 2) = sqrt(2^-1075) = sqrt(2) * 2^-538.
    const double sdt = std::ldexp(std::sqrt(2.0), -538);
    const double sc = mk_sub.vol[0] * sdt;
    REQUIRE(sc > 1.5 && sc < 1.6, "NC-03 subnormal 2-step scale unexpected (%g)", sc);
    const double d0 = (-0.5 * sc) * sc + sc * z[0];
    const double d1 = d0 + (-0.5 * sc) * sc + sc * z[1];
    const double g0 = std::exp(d0), g1 = std::exp(d1);
    const double want = mk_sub.spot * (g0 + 0.5 * (g1 - g0));
    const double want_delta = 0.5 * (g0 + g1);
    const double want_v0 = mk_sub.spot * 0.5 * (g0 + g1) * (z[0] - sc) * sdt;
    const double want_v1 = mk_sub.spot * 0.5 * g1 * (z[1] - sc) * sdt;
    REQUIRE(std::isfinite(want) && std::fabs(want - mk_sub.spot) > 1.0,
            "NC-03 subnormal 2-step oracle too close to zero-diffusion spot (want=%g)", want);
    const double p_sub = qc::mc::price(mk_sub, 1, 1);
    const auto g_sub = qc::mc::price_and_greeks<AD>(mk_sub, 1, 1);
    const auto n_sub = qc::mc::price_and_greeks<NV>(mk_sub, 1, 1);
    const double ptol = 1e-12 * want;
    CHECK(std::fabs(p_sub - want) <= ptol, "NC-03 subnormal 2-step plain price %.17g (want %.17g)", p_sub, want);
    CHECK(std::fabs(g_sub.price - want) <= ptol && std::fabs(g_sub.dspot - want_delta) <= 1e-12 * want_delta,
          "NC-03 subnormal 2-step AD price %.17g delta %.17g (want %.17g / %.17g)",
          g_sub.price, g_sub.dspot, want, want_delta);
    CHECK(std::fabs(n_sub.price - want) <= ptol && std::fabs(n_sub.dspot - want_delta) <= 1e-12 * want_delta,
          "NC-03 subnormal 2-step naive price %.17g delta %.17g (want %.17g / %.17g)",
          n_sub.price, n_sub.dspot, want, want_delta);
    CHECK(std::fabs(g_sub.dvol[0] - want_v0) <= 1e-11 * std::fabs(want_v0) &&
          std::fabs(g_sub.dvol[1] - want_v1) <= 1e-11 * std::fabs(want_v1) &&
          std::fabs(n_sub.dvol[0] - want_v0) <= 1e-11 * std::fabs(want_v0) &&
          std::fabs(n_sub.dvol[1] - want_v1) <= 1e-11 * std::fabs(want_v1),
          "NC-03 subnormal 2-step vega mismatch AD=(%g,%g) naive=(%g,%g) want=(%g,%g)",
          g_sub.dvol[0], g_sub.dvol[1], n_sub.dvol[0], n_sub.dvol[1], want_v0, want_v1);

    // (b) Integrated rates with vol = {0, 0}, rate = {DBL_MAX, DBL_MAX}, T = denorm_min(), m = 2,
    //     spot = strike = 100: r_dt = DBL_MAX * 2^-1075 ~= 4.44e-16 > 0, so payoff ~= 100 * 1.5 * r_dt > 0
    //     (naive dt = 0 would return exact 0.0).
    qc::mc::AsianMarket mk_sr;
    mk_sr.spot = 100.0; mk_sr.strike = 100.0; mk_sr.maturity = kDenorm;
    mk_sr.vol = {0.0, 0.0}; mk_sr.rate = {kMax, kMax};
    const double r_dt = (kMax * std::ldexp(1.0, -537)) * std::ldexp(1.0, -538);
    // Cancellation-free analytic oracle: 0.5*100*(exp(-r_dt)*(1 - exp(-r_dt)) + (1 - exp(-2*r_dt)))
    const double want_sr = 0.5 * 100.0 * (-std::exp(-r_dt) * std::expm1(-r_dt) - std::expm1(-(r_dt + r_dt)));
    REQUIRE(want_sr > 1e-14 && r_dt > 1e-16, "NC-03 subnormal rate oracle unexpected (r_dt=%g want=%g)", r_dt, want_sr);
    const double p_sr = qc::mc::price(mk_sr, 1, 1);
    const auto g_sr = qc::mc::price_and_greeks<AD>(mk_sr, 1, 1);
    const auto n_sr = qc::mc::price_and_greeks<NV>(mk_sr, 1, 1);
    CHECK(std::fabs(p_sr - want_sr) <= 1e-12 * want_sr &&
          std::fabs(g_sr.price - want_sr) <= 1e-12 * want_sr &&
          std::fabs(n_sr.price - want_sr) <= 1e-12 * want_sr,
          "NC-03 subnormal 2-step rate payoff plain=%.17g AD=%.17g naive=%.17g (want %.17g)",
          p_sr, g_sr.price, n_sr.price, want_sr);
  }

  // Huge vol with a tiny maturity: vol = 1e160, T = 1e-320, one step. The diffusion scale
  // vol * sqrt(dt) is ~1 and the log drift ~-0.5, but vol * vol overflows; a drift formed
  // from vol^2 gives exp(-inf) = 0 and a silently wrong zero price. Oracle: one path, formed
  // directly from the scale (never from vol * vol), for all three numeric types.
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    qc::mc::AsianMarket mk_s;
    mk_s.spot = 100.0; mk_s.strike = 0.0; mk_s.maturity = 1e-320;
    mk_s.vol = {1e160}; mk_s.rate = {0.0};
    double z0 = 0.0;
    qc::mc::normals(0, 1, &z0);
    const double sdt = std::sqrt(mk_s.maturity / 1.0);
    const double scale = mk_s.vol[0] * sdt;
    REQUIRE(std::isfinite(z0) && std::isfinite(scale) && scale > 0.5 && scale < 2.0 &&
            !std::isfinite(mk_s.vol[0] * mk_s.vol[0]),
            "NC-03 scale fixture unexpected (z0=%g scale=%g)", z0, scale);
    const double growth = std::exp((-0.5 * scale) * scale + scale * z0);
    const double want = mk_s.spot * growth;
    const double want_vega = want * (z0 - scale) * sdt;  // d/dvol of spot * exp(-0.5 s^2 + s z), s = vol * sdt
    REQUIRE(std::isfinite(want) && want > 1e-3 && want < 1e6, "NC-03 scale oracle price %g unexpected", want);
    const double tol = 1e-13 * want;
    const double p_s = qc::mc::price(mk_s, 1, 1);
    const auto g_s = qc::mc::price_and_greeks<AD>(mk_s, 1, 1);
    const auto n_s = qc::mc::price_and_greeks<NV>(mk_s, 1, 1);
    CHECK(std::fabs(p_s - want) <= tol, "NC-03 huge-vol/tiny-T plain price %.17g (want %.17g)", p_s, want);
    CHECK(std::fabs(g_s.price - want) <= tol && std::fabs(g_s.dspot - growth) <= 1e-13 * growth,
          "NC-03 huge-vol/tiny-T AD price %.17g delta %.17g (want %.17g / %.17g)", g_s.price, g_s.dspot, want, growth);
    CHECK(std::fabs(n_s.price - want) <= tol && std::fabs(n_s.dspot - growth) <= 1e-13 * growth,
          "NC-03 huge-vol/tiny-T naive price %.17g delta %.17g (want %.17g / %.17g)", n_s.price, n_s.dspot, want, growth);
    CHECK(std::fabs(g_s.dvol[0] - want_vega) <= 1e-12 * std::fabs(want_vega) &&
          std::fabs(n_s.dvol[0] - want_vega) <= 1e-12 * std::fabs(want_vega) && g_s.drate[0] == 0.0 && n_s.drate[0] == 0.0,
          "NC-03 huge-vol/tiny-T vega AD=%.17g naive=%.17g (want %.17g)", g_s.dvol[0], n_s.dvol[0], want_vega);
  }

  // Overflow-safe means at spot = DBL_MAX (vol = 0, rate = 0, strike = 0: every observation
  // and every path is worth exactly spot, so the price is exactly DBL_MAX and delta exactly 1):
  //   (a) m = 2, paths = 1 isolates OBSERVATION averaging (spot * sum would overflow);
  //   (b) m = 1, paths = 2 isolates PATH reduction (an unnormalized path sum would overflow),
  //       checked with 1 worker (both paths in one partial) and 2 workers (one path each).
  {
    using AD = qc::aad::AD;
    using NV = qc::aad::naive::Var;
    constexpr double kMax = std::numeric_limits<double>::max();
    // Precondition tied to README Known Limits: at spot = DBL_MAX, the intermediate AAD adjoint
    // of diff[0] is spot * z (or 0.5 * spot * (z0 + z1)); require that the deterministic counter-based
    // normal draws for paths 0 and 1 keep those intermediate adjoints finite.
    {
      double z0[2] = {}, z1[1] = {};
      qc::mc::normals(0, 2, z0);
      qc::mc::normals(1, 1, z1);
      REQUIRE(std::fabs(z0[0]) < 1.0 && std::fabs(z0[1]) < 2.0 && std::fabs(z0[0] + z1[0]) < 2.0,
              "NC-03 DBL_MAX fixture normal draws exceed finite intermediate-adjoint range");
    }
    auto check_exact = [&](size_t m, uint64_t paths, unsigned threads, const char* label) {
      qc::mc::AsianMarket mk_m;
      mk_m.spot = kMax; mk_m.strike = 0.0; mk_m.maturity = 1.0;
      mk_m.vol.assign(m, 0.0); mk_m.rate.assign(m, 0.0);
      double p_m = 0.0;
      qc::mc::Greeks g_m, n_m;
      qc::mc::TapeStats st_m;
      bool threw = false;
      try {
        p_m = qc::mc::price(mk_m, paths, threads);
        g_m = qc::mc::price_and_greeks<AD>(mk_m, paths, threads, &st_m);
        n_m = qc::mc::price_and_greeks<NV>(mk_m, paths, threads);
      } catch (const std::overflow_error&) {
        threw = true;
      }
      CHECK(!threw, "NC-03 %s: representable DBL_MAX mean rejected with overflow_error", label);
      if (threw) return;
      CHECK(p_m == kMax, "NC-03 %s: plain price %.17g (want exactly DBL_MAX)", label, p_m);
      CHECK(g_m.price == kMax && g_m.dspot == 1.0, "NC-03 %s: AD price %.17g delta %.17g (want DBL_MAX / 1)",
            label, g_m.price, g_m.dspot);
      CHECK(n_m.price == kMax && n_m.dspot == 1.0, "NC-03 %s: naive price %.17g delta %.17g (want DBL_MAX / 1)",
            label, n_m.price, n_m.dspot);
      CHECK(st_m.active_workers == threads, "NC-03 %s: expected %u active workers, got %u", label, threads,
            st_m.active_workers);
      REQUIRE(g_m.dvol.size() == m && n_m.dvol.size() == m && g_m.drate.size() == m && n_m.drate.size() == m,
              "NC-03 %s: gradient shape mismatch", label);
      // Analytic sensitivities for vol = 0, rate = 0, strike = 0:
      //   d price / d rate[i] = -spot * (i / m) * dt
      //   d price / d vol[i]  = spot * ((m - i) / m) * sqrt(dt) * mean_p(z_p[i])
      // Form the bounded multiplier BEFORE multiplying by spot = DBL_MAX, and verify both
      // tapes independently against the analytic reference (never only tape-to-tape equality).
      const double dt = mk_m.maturity / double(m);
      const double sdt = std::sqrt(dt);
      std::vector<double> mean_z(m, 0.0);
      std::vector<double> zp(m, 0.0);
      for (uint64_t p = 0; p < paths; ++p) {
        qc::mc::normals(p, m, zp.data());
        for (size_t i = 0; i < m; ++i) mean_z[i] += zp[i];
      }
      for (size_t i = 0; i < m; ++i) mean_z[i] /= double(paths);
      for (size_t i = 0; i < m; ++i) {
        const double want_rho = -((kMax / double(m)) * double(i)) * dt;
        const double rho_tol = 1e-14 * std::fabs(want_rho);
        const double vega_factor = (double(m - i) / double(m)) * sdt * mean_z[i];
        const double want_vega = kMax * vega_factor;
        REQUIRE(std::isfinite(want_vega) && std::fabs(want_vega) > 0.0,
                "NC-03 %s: analytic vega reference[%zu] invalid (factor=%.17g ref=%.17g)",
                label, i, vega_factor, want_vega);
        const double vega_tol = 1e-13 * std::fabs(want_vega);
        CHECK(std::isfinite(g_m.dvol[i]) && std::isfinite(n_m.dvol[i]) &&
              std::fabs(g_m.dvol[i] - want_vega) <= vega_tol &&
              std::fabs(n_m.dvol[i] - want_vega) <= vega_tol &&
              std::fabs(g_m.drate[i] - want_rho) <= rho_tol && std::fabs(n_m.drate[i] - want_rho) <= rho_tol,
              "NC-03 %s: sensitivities[%zu] vega %.17g/%.17g (want %.17g) rho %.17g/%.17g (want %.17g)", label, i,
              g_m.dvol[i], n_m.dvol[i], want_vega, g_m.drate[i], n_m.drate[i], want_rho);
      }
    };
    check_exact(2, 1, 1, "DBL_MAX spot, m=2 paths=1 (observation mean)");
    check_exact(1, 2, 1, "DBL_MAX spot, m=1 paths=2, 1 worker (path mean)");
    check_exact(1, 2, 2, "DBL_MAX spot, m=1 paths=2, 2 workers (cross-worker mean)");

    // 1-worker vs 2-worker agreement on the path-reduction fixture, compared directly.
    qc::mc::AsianMarket mk_w;
    mk_w.spot = kMax; mk_w.strike = 0.0; mk_w.maturity = 1.0;
    mk_w.vol = {0.0}; mk_w.rate = {0.0};
    const double p1 = qc::mc::price(mk_w, 2, 1), p2 = qc::mc::price(mk_w, 2, 2);
    const auto a1 = qc::mc::price_and_greeks<AD>(mk_w, 2, 1), a2 = qc::mc::price_and_greeks<AD>(mk_w, 2, 2);
    const auto v1 = qc::mc::price_and_greeks<NV>(mk_w, 2, 1), v2 = qc::mc::price_and_greeks<NV>(mk_w, 2, 2);
    CHECK(p1 == p2 && a1.price == a2.price && v1.price == v2.price && p1 == a1.price && p1 == v1.price &&
          a1.dspot == a2.dspot && v1.dspot == v2.dspot,
          "NC-03 DBL_MAX spot 1-worker vs 2-worker disagreement (plain %.17g/%.17g AD %.17g/%.17g naive %.17g/%.17g)",
          p1, p2, a1.price, a2.price, v1.price, v2.price);
    // Vega sums the two pathwise terms in a different grouping per worker count: equal to rounding.
    const double vega_tol = 1e-14 * std::max(std::fabs(a1.dvol[0]), std::fabs(a2.dvol[0]));
    CHECK(std::isfinite(a1.dvol[0]) && std::isfinite(a2.dvol[0]) && std::fabs(a1.dvol[0] - a2.dvol[0]) <= vega_tol &&
          std::fabs(v1.dvol[0] - v2.dvol[0]) <= vega_tol && std::fabs(a1.dvol[0] - v1.dvol[0]) <= vega_tol,
          "NC-03 DBL_MAX spot 1-worker vs 2-worker vega disagreement (AD %.17g/%.17g naive %.17g/%.17g)",
          a1.dvol[0], a2.dvol[0], v1.dvol[0], v2.dvol[0]);

    // Extreme-exponent non-power-of-two & subnormal deterministic mean preservation (tested
    // separately from reverse-sweep intermediate overflow):
    //   (1) spot = DBL_MAX, m = 9 (where repeated addition sum_{k=1..9} (1.0/9.0) > 1 in binary64),
    //       paths = 1 and paths = 9 (1 and 3 workers): plain price() must return exact DBL_MAX.
    //   (2) spot = denorm_min(), m = 1 paths = 2 (1 and 2 workers) and m = 9 paths = 9 (1 and 3
    //       workers): pre-dividing by paths would underflow to 0; in-path Welford mean and
    //       ExactMeanAcc cross-path reductions preserve exact denorm_min() across plain, AD, and
    //       naive::Var, with delta == 1.
    {
      qc::mc::AsianMarket mk_9;
      mk_9.spot = kMax; mk_9.strike = 0.0; mk_9.maturity = 1.0;
      mk_9.vol.assign(9, 0.0); mk_9.rate.assign(9, 0.0);
      CHECK(qc::mc::price(mk_9, 1, 1) == kMax, "NC-03 DBL_MAX m=9 paths=1 price did not equal exact DBL_MAX");
      CHECK(qc::mc::price(mk_9, 9, 1) == kMax, "NC-03 DBL_MAX m=9 paths=9 (1w) price did not equal exact DBL_MAX");
      CHECK(qc::mc::price(mk_9, 9, 3) == kMax, "NC-03 DBL_MAX m=9 paths=9 (3w) price did not equal exact DBL_MAX");

      constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
      auto check_denorm = [&](size_t m, uint64_t paths, unsigned threads, const char* lbl) {
        qc::mc::AsianMarket mk_d;
        mk_d.spot = kDenorm; mk_d.strike = 0.0; mk_d.maturity = 1.0;
        mk_d.vol.assign(m, 0.0); mk_d.rate.assign(m, 0.0);
        const double pd = qc::mc::price(mk_d, paths, threads);
        const auto ad = qc::mc::price_and_greeks<AD>(mk_d, paths, threads);
        const auto nd = qc::mc::price_and_greeks<NV>(mk_d, paths, threads);
        CHECK(pd == kDenorm && ad.price == kDenorm && nd.price == kDenorm,
              "NC-03 %s: denorm_min() mean lost (plain=%.17g AD=%.17g naive=%.17g)", lbl, pd, ad.price, nd.price);
        CHECK(std::fabs(ad.dspot - 1.0) <= 1e-14 && std::fabs(nd.dspot - 1.0) <= 1e-14,
              "NC-03 %s: denorm_min() delta mismatch (AD=%.17g naive=%.17g)", lbl, ad.dspot, nd.dspot);
      };
      check_denorm(1, 2, 1, "denorm_min m=1 paths=2 (1w)");
      check_denorm(1, 2, 2, "denorm_min m=1 paths=2 (2w)");
      check_denorm(9, 9, 1, "denorm_min m=9 paths=9 (1w)");
      check_denorm(9, 9, 3, "denorm_min m=9 paths=9 (3w)");
    }
  }

  // Overflow-free path_partition check at exact UINT64_MAX and UINT64_MAX - 5 + invalid inputs.
  // (Typed array: a braced list mixing uint64_t with unsigned long long has no common
  // initializer_list element type on LP64 Linux, where uint64_t is unsigned long.)
  const std::array<uint64_t, 2> partition_totals{std::numeric_limits<uint64_t>::max(),
                                                 std::numeric_limits<uint64_t>::max() - uint64_t{5}};
  for (const uint64_t total : partition_totals) {
    const unsigned W = 7;
    uint64_t prev_end = 0, total_len = 0;
    for (unsigned t = 0; t < W; ++t) {
      auto [p0, p1] = qc::mc::path_partition(total, W, t);
      const uint64_t exp_len = (total / uint64_t(W)) + uint64_t(t < (total % uint64_t(W)));
      CHECK(p0 == prev_end && p1 > p0 && (p1 - p0) == exp_len,
            "NC-03 path_partition imbalance/wrap at total=%llu worker %u (got %llu want %llu)",
            (unsigned long long)total, t, (unsigned long long)(p1 - p0), (unsigned long long)exp_len);
      total_len += (p1 - p0);
      prev_end = p1;
    }
    CHECK(prev_end == total && total_len == total, "NC-03 path_partition failed at %llu", (unsigned long long)total);
  }
  CHECK(throws_ex<std::invalid_argument>([] { (void)qc::mc::path_partition(100, 0, 0); }),
        "NC-03 path_partition(workers=0) not rejected");
  CHECK(throws_ex<std::out_of_range>([] { (void)qc::mc::path_partition(100, 4, 4); }),
        "NC-03 path_partition(t==workers) not rejected");

  qc::mc::AsianMarket mk;
  mk.vol = {0.18, 0.20, 0.22, 0.24};
  mk.rate = {0.03, 0.03, 0.035, 0.035};
  CHECK(throws_ex<std::invalid_argument>([&] { qc::mc::price(mk, 100, 0); }), "NC-03 threads=0 not rejected");
  CHECK(throws_ex<std::invalid_argument>([&] { qc::mc::price_and_greeks<qc::aad::AD>(mk, 0, 1); }), "NC-03 paths=0 not rejected");
  qc::mc::AsianMarket bad_mk = mk;
  bad_mk.rate.pop_back();
  CHECK(throws_ex<std::invalid_argument>([&] { qc::mc::price(bad_mk, 100, 1); }), "NC-03 mismatched curves not rejected");
}

static void nc03_aad_refutation_and_validation() {
  nc03_part1_tape_and_basic_mc();
  nc03_part2_subnormal_and_payoff_cert();
  nc03_part3a_scaled_atm_and_provenance();
  nc03_part3b_bridged_greeks_and_subnormal_rho();
  nc03_part4_boundary_rho_tapestats_and_validation();
}

// NC-03b: fail-closed behaviour with NO active tape (run with Tape::active() == nullptr).
// Tape-attached AD / naive::Var handles must throw std::logic_error instead of silently
// becoming passive (dropping their gradient) once their UseTape scope has ended or their
// Tape has been destroyed; destroying the ACTIVE tape must clear the thread-local pointer.
static void nc03b_no_active_tape_and_active_tape_destruction() {
  using qc::aad::AD;
  using qc::aad::Tape;
  using qc::aad::UseTape;
  using NV = qc::aad::naive::Var;
  REQUIRE(Tape::active() == nullptr, "NC-03b must start with no active tape");

  // Passive arithmetic needs no tape and stays passive; make_input() without a tape throws.
  {
    AD p = AD(2.0) * 3.0 + 1.0;
    NV np = NV(2.0) * NV(3.0);
    CHECK(!p.active() && p.value() == 7.0 && !np.active() && np.v == 6.0, "NC-03b passive no-tape arithmetic failed");
    AD in = 1.0;
    NV nin = 1.0;
    CHECK(throws_ex<std::logic_error>([&] { in.make_input(); }) && !in.active(), "NC-03b AD make_input() without tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { nin.make_input(); }) && !nin.active(), "NC-03b naive make_input() without tape accepted");
  }

  // (1) Live tape, but its UseTape scope has ended.
  {
    Tape t;
    AD x = 2.0;
    NV nx = 3.0;
    {
      UseTape u(t);
      x.make_input();
      nx.make_input();
    }
    REQUIRE(Tape::active() == nullptr && x.active() && nx.active(), "NC-03b fixture (ended UseTape) unexpected");
    const TapeSnap before = snap(t);
    const auto x_node = x.node();
    const auto x_id = x.id();
    CHECK(throws_ex<std::logic_error>([&] { AD y = x * x; (void)y; }), "NC-03b AD x*x with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { AD y = x + 1.0; (void)y; }), "NC-03b AD x+1 with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { AD y = exp(x); (void)y; }), "NC-03b AD exp(x) with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { AD y = max(x, 100.0); (void)y; }), "NC-03b AD max(x,100) with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { AD y; y = 2.0 * x; (void)y; }), "NC-03b AD assignment with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { x += 1.0; }), "NC-03b AD x+=1 with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)x.adjoint(); }), "NC-03b AD adjoint() with no active tape accepted");
    CHECK(x.value() == 2.0 && x.active() && x.node() == x_node && x.id() == x_id,
          "NC-03b rejected compound assignment modified the handle");
    CHECK(throws_ex<std::logic_error>([&] { auto y = nx * nx; (void)y; }), "NC-03b naive nx*nx with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = nx + NV(1.0); (void)y; }), "NC-03b naive nx+1 with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = exp(nx); (void)y; }), "NC-03b naive exp(nx) with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = qc::aad::naive::max(nx, 0.0); (void)y; }),
          "NC-03b naive max(nx,0) (active branch) with no active tape accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = qc::aad::naive::max(nx, 100.0); (void)y; }),
          "NC-03b naive max(nx,100) (inactive branch) with no active tape accepted");
    CHECK(snap(t) == before, "NC-03b no-active-tape rejections mutated the tape");
    // Copying a handle records nothing and stays legal; re-activating the tape restores recording.
    AD x_copy = x;
    CHECK(x_copy.active() && x_copy.id() == x_id, "NC-03b handle copy without tape failed");
    {
      UseTape u(t);
      AD y = x * x;
      t.adjoint(y.node()) = 1.0;
      t.propagate_all();
      CHECK(std::fabs(x.adjoint() - 4.0) < 1e-15, "NC-03b re-activated tape derivative %g (want 4)", x.adjoint());
    }
  }

  // (2) Tape destroyed after its UseTape scope ended: dangling handles, no active tape.
  {
    AD x = 2.0;
    NV nx = 3.0;
    {
      Tape t;
      UseTape u(t);
      x.make_input();
      nx.make_input();
    }
    REQUIRE(Tape::active() == nullptr && x.active() && nx.active(), "NC-03b fixture (destroyed tape) unexpected");
    CHECK(throws_ex<std::logic_error>([&] { AD y = x * x; (void)y; }), "NC-03b destroyed-tape AD x*x accepted");
    CHECK(throws_ex<std::logic_error>([&] { x *= 2.0; }), "NC-03b destroyed-tape AD x*=2 accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)x.adjoint(); }), "NC-03b destroyed-tape AD adjoint() accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = nx * nx; (void)y; }), "NC-03b destroyed-tape naive nx*nx accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = -nx; (void)y; }), "NC-03b destroyed-tape naive -nx accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = qc::aad::naive::max(nx, 100.0); (void)y; }),
          "NC-03b destroyed-tape naive max(nx,100) accepted");
  }

  // (3) Destroying the ACTIVE heap tape clears Tape::active() (no dangling pointer), after which
  //     its handles fail closed; the enclosing UseTape still restores the previous tape.
  {
    AD x = 2.0;
    NV nx = 3.0;
    auto* t = new Tape();
    {
      UseTape u(*t);
      x.make_input();
      nx.make_input();
      REQUIRE(Tape::active() == t, "NC-03b heap tape not active");
      delete t;
      CHECK(Tape::active() == nullptr, "NC-03b destroying the active Tape left Tape::active() dangling");
      CHECK(throws_ex<std::logic_error>([&] { AD y = x * 2.0; (void)y; }), "NC-03b AD use after active-tape destruction accepted");
      CHECK(throws_ex<std::logic_error>([&] { auto y = nx * NV(2.0); (void)y; }),
            "NC-03b naive use after active-tape destruction accepted");
      CHECK(throws_ex<std::logic_error>([&] { AD in = 1.0; in.make_input(); }),
            "NC-03b make_input() after active-tape destruction accepted");
    }
    CHECK(Tape::active() == nullptr, "NC-03b UseTape did not restore the previous (null) tape");

    Tape outer;
    {
      UseTape uo(outer);
      {
        Tape other;  // destroying a NON-active tape must not disturb the active pointer
      }
      CHECK(Tape::active() == &outer, "NC-03b destroying a non-active Tape changed Tape::active()");
      auto* inner = new Tape();
      {
        UseTape ui(*inner);
        delete inner;
        CHECK(Tape::active() == nullptr, "NC-03b nested active-tape destruction left a dangling pointer");
      }
      CHECK(Tape::active() == &outer, "NC-03b nested UseTape did not restore the outer tape");
      AD z = 3.0;
      z.make_input();
      AD w = z * z;
      outer.adjoint(w.node()) = 1.0;
      outer.propagate_all();
      CHECK(std::fabs(z.adjoint() - 6.0) < 1e-15, "NC-03b outer tape unusable after nested destruction");
    }
    CHECK(Tape::active() == nullptr, "NC-03b active tape leaked out of scope");
  }

  // (4) REVERSE destruction: the OUTER heap tape is destroyed while an inner UseTape (whose
  //     saved `prev` is that outer tape) is active. The inner tape stays active and usable;
  //     when the inner guard exits it must restore nullptr, never the destroyed tape, after
  //     which the outer tape's handles and make_input() fail closed with std::logic_error.
  {
    AD x = 2.0;
    NV nx = 3.0;
    auto* a = new Tape();
    UseTape ua(*a);
    x.make_input();
    nx.make_input();
    {
      Tape b;
      UseTape ub(b);
      REQUIRE(ub.prev == a && Tape::active() == &b, "NC-03b reverse-destruction fixture unexpected");
      delete a;  // not the active tape: only the saved prev pointers refer to it
      CHECK(ub.prev == nullptr, "NC-03b ~Tape() left the inner guard's saved prev dangling");
      CHECK(Tape::active() == &b, "NC-03b destroying the shadowed outer tape disturbed the active inner tape");
      AD y = 4.0;
      y.make_input();
      AD w = y * y;
      b.adjoint(w.node(), w.id()) = 1.0;
      b.propagate_all();
      CHECK(y.adjoint() == 8.0, "NC-03b inner tape unusable after outer-tape destruction (%g)", y.adjoint());
    }
    CHECK(Tape::active() == nullptr, "NC-03b inner UseTape restored a destroyed outer tape");
    CHECK(throws_ex<std::logic_error>([&] { AD in = 1.0; in.make_input(); }),
          "NC-03b AD make_input() after reverse destruction accepted");
    CHECK(throws_ex<std::logic_error>([&] { NV in = 1.0; in.make_input(); }),
          "NC-03b naive make_input() after reverse destruction accepted");
    CHECK(throws_ex<std::logic_error>([&] { AD y = x * x; (void)y; }), "NC-03b AD x*x after reverse destruction accepted");
    CHECK(throws_ex<std::logic_error>([&] { auto y = nx * nx; (void)y; }),
          "NC-03b naive nx*nx after reverse destruction accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)x.adjoint(); }), "NC-03b AD adjoint() after reverse destruction accepted");
    CHECK(throws_ex<std::logic_error>([&] { (void)nx.adjoint(); }),
          "NC-03b naive adjoint() after reverse destruction accepted");
  }
  CHECK(Tape::active() == nullptr, "NC-03b outer UseTape of a destroyed tape left a non-null active pointer");

  // (5) Three-deep nesting with the SAME tape activated twice (A, B, A): destroying A while
  //     its second activation is innermost clears the active pointer and the middle guard's
  //     saved prev, but leaves the innermost guard's saved prev (B, still alive) intact.
  {
    auto* a = new Tape();
    Tape b;
    {
      UseTape u1(*a);
      {
        UseTape u2(b);
        {
          UseTape u3(*a);
          REQUIRE(u1.prev == nullptr && u2.prev == a && u3.prev == &b && Tape::active() == a,
                  "NC-03b three-deep fixture unexpected");
          delete a;
          CHECK(Tape::active() == nullptr && u2.prev == nullptr && u3.prev == &b,
                "NC-03b three-deep destruction left a dangling pointer");
        }
        CHECK(Tape::active() == &b, "NC-03b three-deep: live middle tape not restored");
      }
      CHECK(Tape::active() == nullptr, "NC-03b three-deep: destroyed outer tape restored");
    }
    CHECK(Tape::active() == nullptr, "NC-03b three-deep: active pointer leaked");
  }

  // (6) Non-LIFO guard destruction (heap-allocated guards): only the innermost guard restores
  //     Tape::active(); destroying an outer/middle guard leaves the active tape intact and
  //     hands its `prev` to the inner survivor so subsequent destructions unwind cleanly.
  {
    auto* b = new Tape();
    Tape a, c;
    auto* g1 = new UseTape(*b);   // prev = nullptr, active = b
    auto* g2 = new UseTape(a);    // prev = b,       active = a
    auto* g3 = new UseTape(c);    // prev = a,       active = c
    delete g2;                    // out of order: active stays c, g3 inherits prev = b
    CHECK(Tape::active() == &c, "NC-03b non-LIFO: deleting middle guard corrupted active tape");
    CHECK(g3->prev == b, "NC-03b non-LIFO: inner survivor did not inherit dying guard's prev");
    delete b;                     // destroying b nulls g3->prev (and g1's tape)
    CHECK(Tape::active() == &c && g3->prev == nullptr,
          "NC-03b non-LIFO: destroying inherited prev tape left dangling pointer");
    delete g3;                    // innermost exits: restores nullptr (b was destroyed)
    CHECK(Tape::active() == nullptr, "NC-03b non-LIFO: destroyed tape restored on inner exit");
    delete g1;
    CHECK(Tape::active() == nullptr, "NC-03b non-LIFO: active pointer leaked");
  }
  {
    // Stack-allocated tapes with non-LIFO guard destruction must never leave a tape stranded active.
    Tape a, b, c;
    auto* g1 = new UseTape(a);    // prev = nullptr, active = a
    auto* g2 = new UseTape(b);    // prev = a,       active = b
    delete g1;                    // out of order: active stays b, g2 inherits prev = nullptr
    CHECK(Tape::active() == &b && g2->prev == nullptr, "NC-03b non-LIFO stack: outer delete corrupted active/prev");
    delete g2;                    // restores nullptr (never &a)
    CHECK(Tape::active() == nullptr, "NC-03b non-LIFO stack: left tape a active with no guard");

    auto* h1 = new UseTape(a);    // prev = nullptr, active = a
    auto* h2 = new UseTape(b);    // prev = a,       active = b
    auto* h3 = new UseTape(c);    // prev = b,       active = c
    delete h2;                    // active stays c, h3 inherits prev = a
    CHECK(Tape::active() == &c && h3->prev == &a, "NC-03b non-LIFO 3-stack: middle delete corrupted active/prev");
    delete h3;                    // restores &a
    CHECK(Tape::active() == &a, "NC-03b non-LIFO 3-stack: inner delete did not restore surviving outer tape");
    delete h1;                    // restores nullptr
    CHECK(Tape::active() == nullptr, "NC-03b non-LIFO 3-stack: final delete leaked active tape");
  }
}

// NC-04: size_t->idx wrap predicate plus size-check wiring, malformed CSC/option/non-finite/refactor
// state preservation on an already-factored Ldl, pivot
// inertia, singular solve, direct swap-matrix refinement oracle, 3-way PSD checks,
// platform-independent finite-input objective overflow, and exact direct infeasible QP residual.
static void nc04_sparse_and_qp_refutations() {
  using namespace qc::sp;

  // (a0) 64-bit size_t -> 32-bit idx wrap boundary. Checks BOTH the low-level predicate
  //      size_matches_idx AND Ldl's actual boundary validators (Ldl::validate_signs_size /
  //      Ldl::validate_rhs_size, called directly by Ldl::factor and Ldl::solve) at n + 2^32,
  //      plus ordinary mismatched vector lengths through Ldl::solve, Ldl::factor, and solve_qp
  //      (solve_qp's size_matches_idx wiring is verified by ordinary mismatches + source inspection).
  CHECK(size_matches_idx(5u, 5) && !size_matches_idx(5u, -1) && !size_matches_idx(4u, 5),
        "NC-04a0 size_matches_idx basic failure");
  if constexpr (sizeof(size_t) > sizeof(idx)) {
    const size_t wrapped = size_t(5) + (size_t(1) << 32);
    CHECK(!size_matches_idx(wrapped, 5), "NC-04a0 size_matches_idx accepted n + 2^32 wrap");
    CHECK(throws_ex<std::invalid_argument>([&] { Ldl::validate_rhs_size(wrapped, 5); }),
          "NC-04a0 Ldl::validate_rhs_size accepted n + 2^32 wrap");
    CHECK(throws_ex<std::invalid_argument>([&] { Ldl::validate_signs_size(wrapped, 5); }),
          "NC-04a0 Ldl::validate_signs_size accepted n + 2^32 wrap");
  }
  Ldl::validate_rhs_size(5u, 5);
  Ldl::validate_signs_size(0u, 5);
  Ldl::validate_signs_size(5u, 5);
  {
    Csc K2 = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 5.0}});
    Ldl fw;
    fw.analyze(K2);
    fw.factor(K2);
    auto check_fw_intact = [&](const char* after_label) {
      std::vector<double> ok_rhs{5.0, 16.0};
      const double ok_res = fw.solve(ok_rhs);
      CHECK(std::isfinite(ok_res) && ok_res < 1e-12 &&
            std::fabs(ok_rhs[0] - 1.0) < 1e-12 && std::fabs(ok_rhs[1] - 3.0) < 1e-12,
            "NC-04a0 factor corrupted after %s", after_label);
    };
    for (size_t bad_len : {size_t(0), size_t(1), size_t(3)}) {
      std::vector<double> rhs(bad_len, 1.0);
      CHECK(throws_ex<std::invalid_argument>([&] { (void)fw.solve(rhs); }),
            "NC-04a0 Ldl::solve accepted rhs of length %zu for n=2", bad_len);
      check_fw_intact("rejected Ldl::solve size mismatch");
      if (bad_len != 0) {  // an empty signs vector legitimately means "all positive"
        const std::vector<double> sg(bad_len, 1.0);
        CHECK(throws_ex<std::invalid_argument>([&] { fw.factor(K2, sg); }),
              "NC-04a0 Ldl::factor accepted signs of length %zu for n=2", bad_len);
        check_fw_intact("rejected Ldl::factor signs size mismatch");
      }
    }
    Csc P1 = from_triplets(1, 1, {{0, 0, 1.0}});
    Csc A21 = from_triplets(2, 1, {{0, 0, 1.0}, {1, 0, 1.0}});
    CHECK(throws_ex<std::invalid_argument>([&] { (void)solve_qp(P1, {0.0, 0.0}, A21, {-1.0, -1.0}, {1.0, 1.0}); }),
          "NC-04a0 solve_qp accepted q size mismatch");
    CHECK(throws_ex<std::invalid_argument>([&] { (void)solve_qp(P1, {0.0}, A21, {-1.0}, {1.0, 1.0}); }),
          "NC-04a0 solve_qp accepted l size mismatch");
    CHECK(throws_ex<std::invalid_argument>([&] { (void)solve_qp(P1, {0.0}, A21, {-1.0, -1.0}, {1.0, 1.0, 1.0}); }),
          "NC-04a0 solve_qp accepted u size mismatch");
  }

  // (a) Malformed CSC / triplet / LdlOptions validation on an ALREADY-FACTORED Ldl:
  //     every rejected call must preserve the prior factor, verified on a nonuniform RHS.
  CHECK(throws_ex<std::invalid_argument>([&] { from_triplets(2, 2, {{2, 0, 1.0}}); }), "NC-04a OOB triplet row");
  CHECK(throws_ex<std::invalid_argument>([&] { from_triplets(2, 2, {{0, -1, 1.0}}); }), "NC-04a negative triplet col");
  {
    // K_ok = [[2, 1], [1, 5]]; for b = [5, 16], exact x = [1, 3] (2*1 + 1*3 = 5, 1*1 + 5*3 = 16).
    Csc K_ok = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 5.0}});
    Ldl fl;
    fl.analyze(K_ok);
    fl.factor(K_ok);
    const double base_min_pivot = fl.min_raw_pivot();
    REQUIRE(fl.regularized() == 0 && fl.positive_pivots() == 2 && fl.negative_pivots() == 0 &&
            fl.negative_raw_pivots().empty() && std::isfinite(base_min_pivot) && base_min_pivot > 0.0,
            "NC-04a baseline factor unexpected");
    auto verify_preserved = [&](const char* label) {
      std::vector<double> x{5.0, 16.0};
      const double res = fl.solve(x);
      CHECK(std::isfinite(res) && res < 1e-12 &&
            std::fabs(x[0] - 1.0) < 1e-12 && std::fabs(x[1] - 3.0) < 1e-12,
            "NC-04a prior Ldl state corrupted after %s (x=[%g,%g] res=%.3e)", label, x[0], x[1], res);
      CHECK(fl.regularized() == 0 && fl.positive_pivots() == 2 && fl.negative_pivots() == 0 &&
            fl.negative_raw_pivots().empty() && fl.min_raw_pivot() == base_min_pivot,
            "NC-04a prior Ldl pivot statistics changed after %s", label);
    };

    Csc bad_p0;
    // Direct Csc::nnz() bounds-check controls: default 0x0 empty Csc returns 0, while
    // negative n, nonzero n with empty p, truncated nonempty p, and oversized p throw out_of_range.
    {
      Csc empty_csc;
      CHECK(empty_csc.nnz() == 0, "NC-04a default empty Csc::nnz() must be 0");
      Csc neg_n_empty; neg_n_empty.n = -1;
      CHECK(throws_ex<std::out_of_range>([&] { (void)neg_n_empty.nnz(); }),
            "NC-04a Csc::nnz() accepted negative n with empty p");
      Csc neg_n_nonempty; neg_n_nonempty.n = -1; neg_n_nonempty.p = {0};
      CHECK(throws_ex<std::out_of_range>([&] { (void)neg_n_nonempty.nnz(); }),
            "NC-04a Csc::nnz() accepted negative n with nonempty p");
      Csc nz_empty_p; nz_empty_p.m = 2; nz_empty_p.n = 2;
      CHECK(throws_ex<std::out_of_range>([&] { (void)nz_empty_p.nnz(); }),
            "NC-04a Csc::nnz() accepted n=2 with empty p");
      Csc trunc_p; trunc_p.m = 3; trunc_p.n = 3; trunc_p.p = {0, 1};
      CHECK(throws_ex<std::out_of_range>([&] { (void)trunc_p.nnz(); }),
            "NC-04a Csc::nnz() accepted truncated nonempty p");
      Csc over_p; over_p.m = 1; over_p.n = 1; over_p.p = {0, 1, 2};
      CHECK(throws_ex<std::out_of_range>([&] { (void)over_p.nnz(); }),
            "NC-04a Csc::nnz() accepted oversized p");
    }
    // Isolate p[0] != 0: p.size() == n + 1, monotone p, p[n] == i.size() == x.size() == 1, valid upper entry.
    bad_p0.m = 2; bad_p0.n = 2; bad_p0.p = {1, 1, 1}; bad_p0.i = {0}; bad_p0.x = {1.0};
    CHECK(throws_ex_msg<std::invalid_argument>([&] { fl.analyze(bad_p0); }, "p[0] != 0"),
          "NC-04a bad p[0] not rejected with structural diagnostic by analyze");
    verify_preserved("analyze(bad_p0)");
    CHECK(throws_ex_msg<std::invalid_argument>([&] { fl.factor(bad_p0); }, "p[0] != 0"),
          "NC-04a bad p[0] not rejected with structural diagnostic by factor");
    verify_preserved("factor(bad_p0)");

    Csc lower_entry = from_triplets(2, 2, {{1, 0, 1.0}});
    CHECK(throws_ex_msg<std::invalid_argument>([&] { fl.analyze(lower_entry); }, "lower-triangle"),
          "NC-04a lower-triangle not rejected with structural diagnostic by analyze");
    verify_preserved("analyze(lower_entry)");
    CHECK(throws_ex_msg<std::invalid_argument>([&] { fl.factor(lower_entry); }, "lower-triangle"),
          "NC-04a lower-triangle not rejected with structural diagnostic by factor");
    verify_preserved("factor(lower_entry)");

    LdlOptions bad_ord; bad_ord.ordering = static_cast<Ordering>(99);
    LdlOptions bad_eps; bad_eps.pivot_eps = 0.0;
    LdlOptions bad_del; bad_del.pivot_delta = 0.0;
    LdlOptions bad_ref; bad_ref.refine_steps = -1;
    CHECK(throws_ex<std::invalid_argument>([&] { fl.analyze(K_ok, bad_ord); }), "NC-04a bad Ordering accepted");
    verify_preserved("analyze(bad_ord)");
    CHECK(throws_ex<std::invalid_argument>([&] { fl.analyze(K_ok, bad_eps); }), "NC-04a pivot_eps=0 accepted");
    verify_preserved("analyze(bad_eps)");
    CHECK(throws_ex<std::invalid_argument>([&] { fl.analyze(K_ok, bad_del); }), "NC-04a pivot_delta=0 accepted");
    verify_preserved("analyze(bad_del)");
    CHECK(throws_ex<std::invalid_argument>([&] { fl.analyze(K_ok, bad_ref); }), "NC-04a refine_steps=-1 accepted");
    verify_preserved("analyze(bad_ref)");

    // Non-finite matrix values / NaN signs are rejected up front (std::invalid_argument),
    // never "regularized" into a usable-looking factor, and leave the prior factor intact.
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
      for (size_t pos = 0; pos < K_ok.x.size(); ++pos) {
        Csc K_bad = K_ok;
        K_bad.x[pos] = bad;
        CHECK(throws_ex<std::invalid_argument>([&] { fl.factor(K_bad); }),
              "NC-04a non-finite K.x[%zu]=%g accepted by factor", pos, bad);
        verify_preserved("factor(non-finite K)");
      }
    }
    CHECK(throws_ex<std::invalid_argument>([&] { fl.factor(K_ok, {std::numeric_limits<double>::quiet_NaN(), 1.0}); }),
          "NC-04a NaN sign accepted by factor");
    verify_preserved("factor(NaN sign)");
    {
      Ldl fresh;
      fresh.analyze(K_ok);
      Csc K_bad = K_ok;
      K_bad.x[0] = std::numeric_limits<double>::quiet_NaN();
      CHECK(throws_ex<std::invalid_argument>([&] { fresh.factor(K_bad); }), "NC-04a NaN accepted by first factor");
      std::vector<double> rhs{1.0, 1.0};
      CHECK(throws_ex<std::runtime_error>([&] { (void)fresh.solve(rhs); }),
            "NC-04a rejected first factor left the Ldl marked as factored");
    }

    // Strong exception safety of Ldl::factor() under injected std::bad_alloc is verified in
    // tests/test_alloc_controls.cpp (CTest `alloc_controls`, kept free of ASan/TSan link conflicts).
  }

  // (a2) Numeric breakdown on FINITE input: K = [[0.5, DBL_MAX], [DBL_MAX, 1]]. In natural
  //      order the first pivot is 0.5 and l_10 = DBL_MAX / 0.5 overflows; in the reversed order
  //      l = DBL_MAX is finite but the pivot 0.5 - DBL_MAX^2 overflows. Either way factor() must
  //      throw the distinct std::overflow_error (not invalid_argument, not the pattern-change
  //      runtime_error), must not commit a non-finite factor, and must leave the PREVIOUS
  //      factor intact; the PSD checker must report Inconclusive (never Psd, never a throw).
  {
    constexpr double kMax = std::numeric_limits<double>::max();
    Csc K_ok = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 5.0}});
    Csc K_ovf = from_triplets(2, 2, {{0, 0, 0.5}, {0, 1, kMax}, {1, 1, 1.0}});
    REQUIRE(K_ovf.p == K_ok.p && K_ovf.i == K_ok.i, "NC-04a2 K_ovf must share K_ok's pattern");
    for (double v : K_ovf.x) REQUIRE(std::isfinite(v), "NC-04a2 fixture must be finite");
    for (Ordering o : {Ordering::Natural, Ordering::Rcm, Ordering::MinDegree, Ordering::Amd}) {
      LdlOptions lo;
      lo.ordering = o;
      Ldl f;
      f.analyze(K_ok, lo);
      {
        std::vector<double> rhs{1.0, 1.0};
        CHECK(throws_ex<std::overflow_error>([&] { f.factor(K_ovf); }),
              "NC-04a2 ord=%d first factor of overflowing K did not throw overflow_error", int(o));
        CHECK(throws_ex<std::runtime_error>([&] { (void)f.solve(rhs); }),
              "NC-04a2 ord=%d failed first factor left the Ldl marked as factored", int(o));
      }
      f.factor(K_ok);
      const double base_min = f.min_raw_pivot();
      auto verify_prev = [&](const char* label) {
        std::vector<double> x{5.0, 16.0};  // K_ok * [1, 3] = [5, 16]
        const double res = f.solve(x);
        CHECK(std::isfinite(res) && res < 1e-12 && std::fabs(x[0] - 1.0) < 1e-12 && std::fabs(x[1] - 3.0) < 1e-12,
              "NC-04a2 ord=%d previous factor corrupted after %s (x=[%g,%g] res=%.3e)", int(o), label, x[0], x[1], res);
        CHECK(f.regularized() == 0 && f.positive_pivots() == 2 && f.negative_pivots() == 0 &&
              f.negative_raw_pivots().empty() && f.min_raw_pivot() == base_min,
              "NC-04a2 ord=%d previous pivot statistics changed after %s", int(o), label);
      };
      verify_prev("baseline");
      CHECK(throws_ex<std::overflow_error>([&] { f.factor(K_ovf); }),
            "NC-04a2 ord=%d refactor of overflowing K did not throw overflow_error", int(o));
      verify_prev("factor(K_ovf)");
      CHECK(throws_ex<std::overflow_error>([&] { f.factor(K_ovf, {1.0, -1.0}); }),
            "NC-04a2 ord=%d signed refactor of overflowing K did not throw overflow_error", int(o));
      verify_prev("factor(K_ovf, signs)");
      PsdStatus st = PsdStatus::Psd;
      bool psd_threw = false;
      try { st = check_hessian_psd(K_ovf, o); } catch (const std::exception&) { psd_threw = true; }
      CHECK(!psd_threw && st == PsdStatus::Inconclusive,
            "NC-04a2 ord=%d check_hessian_psd on overflowing K: threw=%d status=%d (want Inconclusive)",
            int(o), psd_threw, int(st));
    }
    Csc A2 = from_triplets(2, 2, {{0, 0, 1.0}, {1, 1, 1.0}});
    const auto r = solve_qp(K_ovf, {0.0, 0.0}, A2, {-1.0, -1.0}, {1.0, 1.0});
    CHECK(!r.converged && !r.nonconvex && r.psd_inconclusive && r.iters == 0,
          "NC-04a2 solve_qp on overflowing Hessian must report psd_inconclusive (conv=%d nonconvex=%d inc=%d)",
          r.converged, r.nonconvex, r.psd_inconclusive);
    // Diagonal-PSD Hessian (exact Psd, no factorization) whose KKT factor overflows: the
    // solver must report numerical_failure at iters == 0 (objective_failure == false) instead
    // of leaking the exception, converging, or failing later during solve. Directly verify
    // that the assembled finite KKT matrix throws std::overflow_error from Ldl::factor().
    Csc P_diag = from_triplets(2, 2, {{0, 0, 1e-300}, {1, 1, 1.0}});
    Csc A_big = from_triplets(1, 2, {{0, 0, kMax}, {0, 1, 1.0}});
    {
      QpSettings s_def;
      std::vector<Triplet> tk;
      tk.push_back({0, 0, 1e-300 + s_def.sigma});
      tk.push_back({1, 1, 1.0 + s_def.sigma});
      tk.push_back({0, 2, kMax});
      tk.push_back({1, 2, 1.0});
      tk.push_back({2, 2, -1.0 / s_def.rho});
      Csc K_direct = from_triplets(3, 3, std::move(tk));
      for (double v : K_direct.x) REQUIRE(std::isfinite(v), "NC-04a2 direct KKT fixture must be finite");
      Ldl ldl_dir;
      LdlOptions lopt; lopt.ordering = s_def.ordering;
      ldl_dir.analyze(K_direct, lopt);
      CHECK(throws_ex<std::overflow_error>([&] { ldl_dir.factor(K_direct, {1.0, 1.0, -1.0}); }),
            "NC-04a2 direct assembled finite KKT matrix did not throw overflow_error in Ldl::factor()");
    }
    QpResult r_kkt;
    bool kkt_threw = false;
    try { r_kkt = solve_qp(P_diag, {0.0, 0.0}, A_big, {-1.0}, {1.0}); } catch (const std::exception&) { kkt_threw = true; }
    CHECK(!kkt_threw && !r_kkt.converged && r_kkt.numerical_failure && !r_kkt.objective_failure &&
          !r_kkt.nonconvex && !r_kkt.psd_inconclusive && r_kkt.iters == 0,
          "NC-04a2 overflowing KKT factor: threw=%d conv=%d numfail=%d objfail=%d iters=%d",
          kkt_threw, r_kkt.converged, r_kkt.numerical_failure, r_kkt.objective_failure, r_kkt.iters);
    // Ldl is move-only (compile-time non-copyable / non-copy-assignable so cross-dimension
    // copy assignment can never leave a factored object partially overwritten on OOM), and
    // moving a factored Ldl transfers the factor intact while resetting the moved-from source.
    {
      static_assert(!std::is_copy_constructible_v<Ldl>, "Ldl must not be copy-constructible");
      static_assert(!std::is_copy_assignable_v<Ldl>, "Ldl must not be copy-assignable");
      static_assert(std::is_nothrow_move_constructible_v<Ldl>, "Ldl must be nothrow move-constructible");
      static_assert(std::is_nothrow_move_assignable_v<Ldl>, "Ldl must be nothrow move-assignable");
      Csc K_mv = from_triplets(2, 2, {{0, 0, 4.0}, {0, 1, 1.0}, {1, 1, 3.0}});
      Ldl src;
      src.analyze(K_mv);
      src.factor(K_mv);
      Ldl dst(std::move(src));
      CHECK(!src.factored() && src.n() == 0 && src.nnz_L() == 0,
            "NC-04a2 move-constructed source Ldl was not reset to empty unfactored state");
      std::vector<double> rhs_bad{5.0, 4.0};
      CHECK(throws_ex<std::runtime_error>([&] { (void)src.solve(rhs_bad); }),
            "NC-04a2 move-constructed source Ldl accepted solve()");
      std::vector<double> x_dst{5.0, 4.0};
      const double res_dst = dst.solve(x_dst);
      CHECK(std::isfinite(res_dst) && res_dst < 1e-12 &&
            std::fabs(x_dst[0] - 1.0) < 1e-12 && std::fabs(x_dst[1] - 1.0) < 1e-12,
            "NC-04a2 move-constructed destination Ldl solve failed (res=%g x=%g,%g)", res_dst, x_dst[0], x_dst[1]);
      // Move assignment + re-analyze/re-factor of moved-from source.
      Ldl dst2;
      dst2 = std::move(dst);
      CHECK(!dst.factored() && dst.n() == 0, "NC-04a2 move-assigned source Ldl not reset");
      std::vector<double> rhs_bad2{5.0, 4.0};
      CHECK(throws_ex<std::runtime_error>([&] { (void)dst.solve(rhs_bad2); }),
            "NC-04a2 move-assigned source Ldl accepted solve()");
      std::vector<double> x_dst2{5.0, 4.0};
      const double res_dst2 = dst2.solve(x_dst2);
      CHECK(std::isfinite(res_dst2) && res_dst2 < 1e-12 &&
            std::fabs(x_dst2[0] - 1.0) < 1e-12 && std::fabs(x_dst2[1] - 1.0) < 1e-12,
            "NC-04a2 move-assigned destination Ldl solve failed (res=%g)", res_dst2);
      src.analyze(K_mv);
      src.factor(K_mv);
      std::vector<double> x_re{5.0, 4.0};
      const double res_re = src.solve(x_re);
      CHECK(std::isfinite(res_re) && res_re < 1e-12 &&
            std::fabs(x_re[0] - 1.0) < 1e-12 && std::fabs(x_re[1] - 1.0) < 1e-12,
            "NC-04a2 reanalyzed/refactored moved-from Ldl solve failed (res=%g)", res_re);
    }
    // KKT diagonal assembly overflow (separate from factorization overflow): P=[DBL_MAX] +
    // sigma=DBL_MAX sums to +inf in duplicate-triplet assembly; solve_qp must report
    // numerical_failure at iteration 0 instead of letting factor() throw invalid_argument.
    {
      Csc P_max = from_triplets(1, 1, {{0, 0, kMax}});
      Csc A_one = from_triplets(1, 1, {{0, 0, 1.0}});
      QpSettings s_big;
      s_big.sigma = kMax;
      QpResult r_asm;
      bool asm_threw = false;
      try { r_asm = solve_qp(P_max, {0.0}, A_one, {-1.0}, {1.0}, s_big); } catch (const std::exception&) { asm_threw = true; }
      CHECK(!asm_threw && !r_asm.converged && r_asm.numerical_failure && !r_asm.objective_failure &&
            !r_asm.nonconvex && !r_asm.psd_inconclusive && r_asm.iters == 0 &&
            std::isnan(r_asm.prim_res) && std::isnan(r_asm.dual_res) && std::isnan(r_asm.obj) &&
            r_asm.x.size() == 1 && r_asm.y.size() == 1 && r_asm.z.size() == 1,
            "NC-04a2 KKT diagonal assembly overflow: threw=%d conv=%d numfail=%d it=%d",
            asm_threw, r_asm.converged, r_asm.numerical_failure, r_asm.iters);

      // Earlier Hessian nonconvexity check takes precedence over KKT diagonal assembly overflow:
      Csc P_nc_max = from_triplets(2, 2, {{0, 0, kMax}, {1, 1, -1.0}});
      Csc A_id2 = from_triplets(2, 2, {{0, 0, 1.0}, {1, 1, 1.0}});
      const QpResult r_nc_max = solve_qp(P_nc_max, {0.0, 0.0}, A_id2, {-1.0, -1.0}, {1.0, 1.0}, s_big);
      CHECK(!r_nc_max.converged && r_nc_max.nonconvex && !r_nc_max.numerical_failure &&
            !r_nc_max.psd_inconclusive && r_nc_max.iters == 0,
            "NC-04a2 Hessian nonconvexity precedence failed (nc=%d nf=%d it=%d)",
            r_nc_max.nonconvex, r_nc_max.numerical_failure, r_nc_max.iters);
    }
  }

  // (b) Refactoring an already-factored Ldl must independently reject same-p/diff-i AND same-i/diff-p,
  //     and preserve the prior factorization after EACH rejection (verified on nonuniform RHS).
  {
    // K_base: 4x4 upper CSC, nnz=6: p={0,1,3,4,6}, i={0,0,1,2,2,3}
    // For x_true = [1, 2, 3, 4], K_base * x_true = [4*1+0.5*2, 0.5*1+4*2, 4*3+0.5*4, 0.5*3+4*4] = [5, 8.5, 14, 17.5].
    Csc K_base = from_triplets(4, 4, {
        {0, 0, 4.0}, {0, 1, 0.5}, {1, 1, 4.0}, {2, 2, 4.0}, {2, 3, 0.5}, {3, 3, 4.0},
    });
    Csc K_same_p = from_triplets(4, 4, {
        {0, 0, 4.0}, {0, 1, 0.5}, {1, 1, 4.0}, {2, 2, 4.0}, {1, 3, 0.5}, {3, 3, 4.0},
    });
    Csc K_same_i = from_triplets(4, 4, {
        {0, 0, 4.0}, {0, 1, 0.5}, {1, 2, 0.5}, {2, 2, 4.0}, {2, 3, 0.5}, {3, 3, 4.0},
    });
    REQUIRE(K_base.nnz() == 6 && K_same_p.nnz() == 6 && K_same_i.nnz() == 6, "NC-04b fixture nnz mismatch");
    REQUIRE(K_same_p.p == K_base.p && K_same_p.i != K_base.i, "NC-04b K_same_p must have identical p and diff i");
    REQUIRE(K_same_i.i == K_base.i && K_same_i.p != K_base.p, "NC-04b K_same_i must have identical i and diff p");
    Ldl f;
    f.analyze(K_base);
    f.factor(K_base);
    auto verify_base = [&](const char* label) {
      std::vector<double> x{5.0, 8.5, 14.0, 17.5};
      const double res = f.solve(x);
      CHECK(std::isfinite(res) && res < 1e-12 &&
            std::fabs(x[0] - 1.0) < 1e-12 && std::fabs(x[1] - 2.0) < 1e-12 &&
            std::fabs(x[2] - 3.0) < 1e-12 && std::fabs(x[3] - 4.0) < 1e-12,
            "NC-04b prior factor corrupted after %s", label);
    };
    CHECK(throws_ex<std::runtime_error>([&] { f.factor(K_same_p); }), "NC-04b same-p diff-i refactor not rejected");
    verify_base("factor(K_same_p)");
    CHECK(throws_ex<std::runtime_error>([&] { f.factor(K_same_i); }), "NC-04b same-i diff-p refactor not rejected");
    verify_base("factor(K_same_i)");
  }

  // (c) Wrong-sign negative-definite diagonal & mixed-sign indefinite diagonal.
  LdlOptions opt;
  opt.ordering = Ordering::Natural;
  {
    Csc K_neg = from_triplets(2, 2, {{0, 0, -1.0}, {1, 1, -1.0}});
    Ldl f;
    f.analyze(K_neg, opt);
    f.factor(K_neg, {1.0, 1.0});
    CHECK(f.regularized() == 2 && f.positive_pivots() == 2 && f.negative_pivots() == 0,
          "NC-04c wrong-sign neg-def reg=%d pos=%d", f.regularized(), f.positive_pivots());
  }
  {
    Csc K_indef = from_triplets(3, 3, {{0, 0, 2.0}, {1, 1, -3.0}, {2, 2, 4.0}});
    Ldl f_match, f_mismatch;
    f_match.analyze(K_indef, opt);
    f_match.factor(K_indef, {1.0, -1.0, 1.0});
    CHECK(f_match.regularized() == 0 && f_match.positive_pivots() == 2 && f_match.negative_pivots() == 1,
          "NC-04c mixed-sign inertia mismatch");
    f_mismatch.analyze(K_indef, opt);
    f_mismatch.factor(K_indef, {1.0, 1.0, 1.0});
    CHECK(f_mismatch.regularized() == 1 && f_mismatch.positive_pivots() == 3,
          "NC-04c expected 1 regularized negative pivot, got %d", f_mismatch.regularized());
  }

  // (d) Singular zero matrix: all pivots regularized, residual is exactly 1.0 on RHS {1, 1, 1}.
  {
    Csc K_zero = from_triplets(3, 3, {{0, 0, 0.0}, {1, 1, 0.0}, {2, 2, 0.0}});
    Ldl fz;
    fz.analyze(K_zero, opt);
    fz.factor(K_zero, {1.0, 1.0, 1.0});
    CHECK(fz.regularized() == 3, "NC-04d expected 3 regularized zero pivots, got %d", fz.regularized());
    std::vector<double> rhs{1.0, 1.0, 1.0};
    double res = fz.solve(rhs);
    CHECK(std::isfinite(res) && std::fabs(res - 1.0) == 0.0, "NC-04d zero matrix solve residual=%g (want 1.0)", res);
  }

  // (e) Lifetime safety & strict residual reduction after caller matrix expires, verified with
  //     a direct oracle independent of symv_upper: for K = [[0,1],[1,0]], K*x = [x[1], x[0]].
  {
    Ldl f_noref, f_ref;
    LdlOptions o0 = opt; o0.refine_steps = 0;
    LdlOptions o10 = opt; o10.refine_steps = 10;
    {
      Csc K_tmp = from_triplets(2, 2, {{0, 0, 0.0}, {0, 1, 1.0}, {1, 1, 0.0}});
      f_noref.analyze(K_tmp, o0); f_noref.factor(K_tmp, {1.0, -1.0});
      f_ref.analyze(K_tmp, o10); f_ref.factor(K_tmp, {1.0, -1.0});
    }  // K_tmp destroyed here
    const std::vector<double> b{3.0, 2.0};
    std::vector<double> x0 = b, x10 = b;
    const double r0_ret = f_noref.solve(x0);
    const double r10_ret = f_ref.solve(x10);
    // Direct swap-matrix oracle (no symv_upper reuse): ||K*x - b||_inf = max(|x[1]-3|, |x[0]-2|).
    const double r0_ind = std::max(std::fabs(x0[1] - 3.0), std::fabs(x0[0] - 2.0));
    const double r10_ind = std::max(std::fabs(x10[1] - 3.0), std::fabs(x10[0] - 2.0));
    CHECK(std::fabs(r0_ret - r0_ind) < 1e-15 && std::fabs(r10_ret - r10_ind) < 1e-15,
          "NC-04e returned residual mismatch (%g/%g vs %g/%g)", r0_ret, r0_ind, r10_ret, r10_ind);
    CHECK(r0_ind > 1e-8 && r10_ind < r0_ind * 1e-4 && r10_ind < 1e-12,
          "NC-04e refinement did not strictly reduce residual (r0=%.3e r10=%.3e)", r0_ind, r10_ind);
    CHECK(std::fabs(x10[0] - 2.0) < 1e-12 && std::fabs(x10[1] - 3.0) < 1e-12,
          "NC-04e post-scope refined solution inaccurate (%g, %g)", x10[0], x10[1]);
  }

  // (f) 3-way PSD guard: exact & constructive Indefinite, Inconclusive singular rank-1 PSD,
  //     strictly PD / exact diagonal PSD, and public check_hessian_psd boundary validation.
  {
    Csc A1 = from_triplets(1, 1, {{0, 0, 1.0}});
    Csc A2 = from_triplets(2, 2, {{0, 0, 1.0}, {1, 1, 1.0}});

    for (double pval : {-1.0, -5e-10}) {
      Csc P_nc = from_triplets(1, 1, {{0, 0, pval}});
      CHECK(check_hessian_psd(P_nc) == PsdStatus::Indefinite, "NC-04f P=%g not Indefinite", pval);
      auto r = solve_qp(P_nc, {0.0}, A1, {-1.0}, {1.0});
      CHECK(!r.converged && r.nonconvex && !r.psd_inconclusive && !r.numerical_failure,
            "NC-04f P=%g bad QP status", pval);
    }

    {
      Csc P_saddle = from_triplets(2, 2, {{0, 0, 1.0}, {0, 1, 1.0 + 1e-10}, {1, 1, 1.0}});
      CHECK(check_hessian_psd(P_saddle) == PsdStatus::Indefinite, "NC-04f saddle matrix not Indefinite");
      auto r = solve_qp(P_saddle, {0.0, 0.0}, A2, {-1.0, -1.0}, {1.0, 1.0});
      CHECK(!r.converged && r.nonconvex && !r.psd_inconclusive, "NC-04f saddle QP bad status");
    }

    {
      Csc P_zoff = from_triplets(2, 2, {{0, 0, 0.0}, {0, 1, 1.0}, {1, 1, 1.0}});
      CHECK(check_hessian_psd(P_zoff) == PsdStatus::Indefinite, "NC-04f zero-diag nonzero-offdiag not Indefinite");
    }

    {
      const double c = static_cast<double>(1ull << 30);
      Csc P_rank1 = from_triplets(2, 2, {{0, 0, c}, {0, 1, c}, {1, 1, c}});
      CHECK(check_hessian_psd(P_rank1) == PsdStatus::Inconclusive,
            "NC-04f rank-one PSD 2^30 not classified Inconclusive");
      auto r = solve_qp(P_rank1, {0.0, 0.0}, A2, {-1.0, -1.0}, {1.0, 1.0});
      CHECK(!r.converged && !r.nonconvex && !r.numerical_failure && r.psd_inconclusive,
            "NC-04f rank-one PSD 2^30 QP must report psd_inconclusive without converged or nonconvex");
    }

    {
      Csc P_spd = from_triplets(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 2.0}});
      CHECK(check_hessian_psd(P_spd) == PsdStatus::Psd, "NC-04f SPD matrix not Psd");
      auto r = solve_qp(P_spd, {-3.0, -3.0}, A2, {-5.0, -5.0}, {5.0, 5.0});
      CHECK(r.converged && !r.nonconvex && !r.psd_inconclusive &&
            std::fabs(r.x[0] - 1.0) < 1e-4 && std::fabs(r.x[1] - 1.0) < 1e-4,
            "NC-04f SPD QP failed to converge accurately");
      Csc P_diag0 = from_triplets(2, 2, {{0, 0, 1.0}, {1, 1, 0.0}});
      CHECK(check_hessian_psd(P_diag0) == PsdStatus::Psd, "NC-04f diag(1,0) not Psd");
      Csc P_zero = from_triplets(2, 2, {});
      CHECK(check_hessian_psd(P_zero) == PsdStatus::Psd, "NC-04f zero matrix not Psd");
    }

    {
      Csc bad_empty;
      bad_empty.m = 1; bad_empty.n = 0; bad_empty.p = {0};
      CHECK(throws_ex<std::invalid_argument>([&] { (void)check_hessian_psd(bad_empty); }),
            "NC-04f check_hessian_psd accepted non-square n==0 CSC");
      Csc valid_empty;
      valid_empty.m = 0; valid_empty.n = 0; valid_empty.p = {0};
      CHECK(check_hessian_psd(valid_empty) == PsdStatus::Psd, "NC-04f valid 0x0 CSC rejected");
      CHECK(throws_ex<std::invalid_argument>([&] { (void)check_hessian_psd(valid_empty, static_cast<Ordering>(77)); }),
            "NC-04f check_hessian_psd accepted invalid Ordering on n==0");
      CHECK(throws_ex<std::invalid_argument>([&] { (void)check_hessian_psd(valid_empty, Ordering::Amd, -1e-9); }),
            "NC-04f check_hessian_psd accepted negative rel_tol");
      CHECK(throws_ex<std::invalid_argument>([&] {
              (void)check_hessian_psd(valid_empty, Ordering::Amd, std::numeric_limits<double>::quiet_NaN());
            }),
            "NC-04f check_hessian_psd accepted NaN rel_tol");
      Csc lower_csc = from_triplets(2, 2, {{1, 0, 1.0}});
      CHECK(throws_ex<std::invalid_argument>([&] { (void)check_hessian_psd(lower_csc); }),
            "NC-04f check_hessian_psd accepted lower-triangle entry");
      Csc nan_csc = from_triplets(1, 1, {{0, 0, std::numeric_limits<double>::quiet_NaN()}});
      CHECK(throws_ex<std::invalid_argument>([&] { (void)check_hessian_psd(nan_csc); }),
            "NC-04f check_hessian_psd accepted NaN value");
    }
  }

  // (g) Non-finite input q, invalid settings, and distinguishable finite-input objective overflow
  //     independently verifying output validity, stopping predicates and overflow magnitude on
  //     BOTH convergence and budget exhaustion, plus platform-independent objective status.
  {
    Csc P = from_triplets(1, 1, {{0, 0, 1.0}});
    Csc A = from_triplets(1, 1, {{0, 0, 1.0}});
    auto r_nan = solve_qp(P, {std::numeric_limits<double>::quiet_NaN()}, A, {-1.0}, {1.0});
    CHECK(!r_nan.converged && r_nan.numerical_failure && !r_nan.objective_failure,
          "NC-04g NaN q must trigger numerical_failure without objective_failure");

    // 1D fixture: P=1, q=q0, A=1 (so Px = x and A'y = y).
    // Malformed output is a hard failure, never evidence about the stopping criteria:
    auto require_valid = [&](const QpResult& r, const char* label) {
      REQUIRE(r.x.size() == 1 && r.y.size() == 1 && r.z.size() == 1,
              "NC-04g %s: output vector shape mismatch (%zu/%zu/%zu)", label, r.x.size(), r.y.size(), r.z.size());
      REQUIRE(std::isfinite(r.x[0]) && std::isfinite(r.y[0]) && std::isfinite(r.z[0]),
              "NC-04g %s: non-finite iterate (x=%g y=%g z=%g)", label, r.x[0], r.y[0], r.z[0]);
    };
    // Direct stopping-criteria check independent of solver flags (call require_valid first).
    auto meets_stopping = [&](const QpResult& r, const QpSettings& s, double q0) -> bool {
      const double x0 = r.x[0], y0 = r.y[0], z0 = r.z[0];
      const double rp = std::fabs(x0 - z0);
      const double rd = std::fabs(x0 + q0 + y0);
      const double tp = s.eps_abs + s.eps_rel * std::max(std::fabs(x0), std::fabs(z0));
      const double td = s.eps_abs + s.eps_rel * std::max({std::fabs(x0), std::fabs(y0), std::fabs(q0)});
      return rp <= tp && rd <= td;
    };
    // Independent overflow oracles on the returned x (overflow-safe comparisons, no inf/NaN formed):
    //  - true objective x * (x/2 + q0) exceeds the double range;
    //  - a per-coordinate term (1/2 x * Px with Px = x, or q0 * x) exceeds the double range,
    //    which is the solver's documented platform-independent objective_failure criterion.
    auto true_obj_overflows = [&](const QpResult& r, double q0) {
      const double inner = 0.5 * r.x[0] + q0;  // finite: both addends are far below DBL_MAX
      return std::isfinite(inner) && mul_overflows(r.x[0], inner);
    };
    auto term_overflows = [&](const QpResult& r, double q0) {
      return mul_overflows(0.5 * r.x[0], r.x[0]) || mul_overflows(q0, r.x[0]);
    };

    // Self-check exact mul_overflows predicate at the rounded DBL_MAX/3 boundary, both neighbors,
    // AND a product strictly in (DBL_MAX, DBL_MAX + 0.5*ULP) whose rounded double is finite DBL_MAX:
    // (1.25 * 2^512) * (7205759403792793 * 2^459) = DBL_MAX + 0.25*ULP > DBL_MAX, yet rounds to
    // finite DBL_MAX; both operands stay ~1e154 so KKT/ADMM iterates are well-scaled, and solve_qp
    // must STILL reject it as objective_failure=true because its exact magnitude > DBL_MAX.
    {
      const double q3 = std::numeric_limits<double>::max() / 3.0;
      const double q3_lo = std::nextafter(q3, 0.0);
      const double q3_hi = std::nextafter(q3, std::numeric_limits<double>::infinity());
      const double a_gap = std::ldexp(1.25, 512);
      const double b_gap = std::ldexp(double(7205759403792793ull), 459);
      REQUIRE(std::isfinite(a_gap * b_gap) && (a_gap * b_gap) == std::numeric_limits<double>::max(),
              "NC-04g gap product expected to round to finite DBL_MAX");
      CHECK(mul_overflows(3.0, q3) && !mul_overflows(3.0, q3_lo) && mul_overflows(3.0, q3_hi) &&
            mul_overflows(a_gap, b_gap) &&
            !mul_overflows(a_gap, std::nextafter(b_gap, 0.0)) &&
            !mul_overflows(1.0, std::numeric_limits<double>::max()) &&
            mul_overflows(2.0, std::ldexp(1.0, 1023)),
            "NC-04g exact mul_overflows boundary self-check failed");
      const Csc P_zero = from_triplets(1, 1, {{0, 0, 0.0}});
      QpSettings s_gap;
      s_gap.rho = 1.0; s_gap.sigma = 1e-6; s_gap.alpha = 1.0; s_gap.adaptive_rho = false;
      s_gap.eps_abs = 0.0; s_gap.eps_rel = 1e-12; s_gap.max_iter = 200;
      auto r_gap = solve_qp(P_zero, {-b_gap}, A, {a_gap}, {a_gap}, s_gap);
      CHECK(!r_gap.converged && r_gap.numerical_failure && r_gap.objective_failure &&
            std::isnan(r_gap.obj) && r_gap.x.size() == 1 && r_gap.x[0] == a_gap,
            "NC-04g solver accepted exact product in (DBL_MAX, overflow_midpoint) (conv=%d num=%d objfail=%d x=%.17g)",
            r_gap.converged, r_gap.numerical_failure, r_gap.objective_failure, r_gap.x.empty() ? 0.0 : r_gap.x[0]);
      // Companion just below DBL_MAX (`nextafter(b_gap, 0)`): exact product < DBL_MAX -> must converge!
      const double b_ok = std::nextafter(b_gap, 0.0);
      auto r_ok = solve_qp(P_zero, {-b_ok}, A, {a_gap}, {a_gap}, s_gap);
      CHECK(r_ok.converged && !r_ok.numerical_failure && !r_ok.objective_failure &&
            std::isfinite(r_ok.obj) && r_ok.x.size() == 1 && r_ok.x[0] == a_gap,
            "NC-04g solver rejected finite companion just below DBL_MAX (conv=%d num=%d objfail=%d x=%.17g)",
            r_ok.converged, r_ok.numerical_failure, r_ok.objective_failure, r_ok.x.empty() ? 0.0 : r_ok.x[0]);
    }
    const double q0 = -1e155;
    // 1) Convergence path (max_iter=200): must satisfy stopping predicates and set objective_failure=true.
    QpSettings s_conv;
    s_conv.rho = 1.0; s_conv.alpha = 1.0; s_conv.adaptive_rho = false; s_conv.max_iter = 200;
    auto r_ovf_conv = solve_qp(P, {q0}, A, {-1e160}, {1e160}, s_conv);
    require_valid(r_ovf_conv, "convergence path");
    CHECK(!r_ovf_conv.converged && r_ovf_conv.numerical_failure && r_ovf_conv.objective_failure &&
          r_ovf_conv.iters > 1 && r_ovf_conv.iters < s_conv.max_iter &&
          std::isfinite(r_ovf_conv.prim_res) && std::isfinite(r_ovf_conv.dual_res) &&
          std::isnan(r_ovf_conv.obj) && meets_stopping(r_ovf_conv, s_conv, q0),
          "NC-04g convergence objective overflow mismatch (conv=%d num=%d objfail=%d it=%d)",
          r_ovf_conv.converged, r_ovf_conv.numerical_failure, r_ovf_conv.objective_failure, r_ovf_conv.iters);
    CHECK(true_obj_overflows(r_ovf_conv, q0) && term_overflows(r_ovf_conv, q0),
          "NC-04g convergence path: returned x=%g does not overflow the objective", r_ovf_conv.x[0]);

    // 2) Budget-exhaustion path (max_iter=1): must NOT satisfy stopping predicates and set objective_failure=true.
    QpSettings s_exh = s_conv;
    s_exh.max_iter = 1;
    auto r_ovf_exh = solve_qp(P, {q0}, A, {-1e160}, {1e160}, s_exh);
    require_valid(r_ovf_exh, "budget-exhaustion path");
    CHECK(!r_ovf_exh.converged && r_ovf_exh.numerical_failure && r_ovf_exh.objective_failure &&
          r_ovf_exh.iters == 1 &&
          std::isfinite(r_ovf_exh.prim_res) && std::isfinite(r_ovf_exh.dual_res) &&
          std::isnan(r_ovf_exh.obj) && !meets_stopping(r_ovf_exh, s_exh, q0),
          "NC-04g exhaustion objective overflow mismatch (conv=%d num=%d objfail=%d it=%d)",
          r_ovf_exh.converged, r_ovf_exh.numerical_failure, r_ovf_exh.objective_failure, r_ovf_exh.iters);
    CHECK(true_obj_overflows(r_ovf_exh, q0) && term_overflows(r_ovf_exh, q0),
          "NC-04g exhaustion path: returned x=%g does not overflow the objective", r_ovf_exh.x[0]);

    // 3) Platform-independent objective status (80-bit long double on Linux x86_64 vs 64-bit on
    //    macOS arm64 must not matter): P=[1], q=[-5e154], A=[1], l=-1e160, u=1e155. The 1/2 x'Px
    //    term exceeds the double range at the solution, so the status is objective_failure on
    //    every platform (never converged with an objective recombined in a wider type).
    {
      const double qh = -5e154;
      auto r_x = solve_qp(P, {qh}, A, {-1e160}, {1e155}, s_conv);
      require_valid(r_x, "cross-platform fixture");
      CHECK(!r_x.converged && r_x.numerical_failure && r_x.objective_failure && std::isnan(r_x.obj) &&
            std::isfinite(r_x.prim_res) && std::isfinite(r_x.dual_res) &&
            r_x.x[0] <= 1e155 * (1.0 + 1e-9) && term_overflows(r_x, qh),
            "NC-04g cross-platform fixture status mismatch (conv=%d num=%d objfail=%d it=%d x=%.17g)",
            r_x.converged, r_x.numerical_failure, r_x.objective_failure, r_x.iters, r_x.x[0]);
      // The status above must come from the CONVERGENCE path, not from an unconverged iterate
      // that merely happens to have an overflowing term: the returned iterate must satisfy
      // the independent stopping predicate, stop strictly inside the iteration budget, and
      // sit at the known interior optimum x* = -q = 5e154 (the bound 1e155 is inactive).
      CHECK(meets_stopping(r_x, s_conv, qh),
            "NC-04g cross-platform fixture does not satisfy the independent stopping predicate (x=%.17g y=%.17g z=%.17g)",
            r_x.x[0], r_x.y[0], r_x.z[0]);
      CHECK(r_x.iters > 0 && r_x.iters < s_conv.max_iter,
            "NC-04g cross-platform fixture did not stop early (iters=%d, budget=%d)", r_x.iters, s_conv.max_iter);
      CHECK(std::fabs(r_x.x[0] - 5e154) <= 1e-4 * 5e154 && std::fabs(r_x.z[0] - 5e154) <= 1e-4 * 5e154 &&
            std::fabs(r_x.y[0]) <= 1e-4 * 5e154,
            "NC-04g cross-platform fixture not at interior optimum 5e154 (x=%.17g z=%.17g y=%.17g)",
            r_x.x[0], r_x.z[0], r_x.y[0]);

      // Same data with the bound x >= 1e155 active: at x = 1e155 the two terms +5e309 and
      // -5e309 each exceed the double range while their exact sum (0) does not. A wider
      // intermediate would cancel them and report converged/obj=0 on one platform only;
      // the per-term double criterion reports objective_failure everywhere.
      auto r_c = solve_qp(P, {qh}, A, {1e155}, {1e160}, s_conv);
      require_valid(r_c, "cancelling-terms fixture");
      CHECK(std::fabs(r_c.x[0] - 1e155) <= 1e-3 * 1e155 && meets_stopping(r_c, s_conv, qh),
            "NC-04g cancelling-terms fixture did not reach the active bound (x=%.17g it=%d)", r_c.x[0], r_c.iters);
      CHECK(term_overflows(r_c, qh) && !true_obj_overflows(r_c, qh),
            "NC-04g cancelling-terms fixture is not a per-term-only overflow (x=%.17g)", r_c.x[0]);
      CHECK(!r_c.converged && r_c.numerical_failure && r_c.objective_failure && std::isnan(r_c.obj) &&
            std::isfinite(r_c.prim_res) && std::isfinite(r_c.dual_res),
            "NC-04g cancelling-terms fixture status mismatch (conv=%d num=%d objfail=%d it=%d)",
            r_c.converged, r_c.numerical_failure, r_c.objective_failure, r_c.iters);
    }

    CHECK(throws_ex<std::invalid_argument>([&] { solve_qp(P, {0.0}, A, {2.0}, {1.0}); }), "NC-04g l>u not rejected");
    QpSettings s_sig0; s_sig0.sigma = 0.0;
    CHECK(throws_ex<std::invalid_argument>([&] { solve_qp(P, {0.0}, A, {-1.0}, {1.0}, s_sig0); }), "NC-04g sigma=0 not rejected");
    QpSettings s_ad0; s_ad0.adaptive_rho = true; s_ad0.adapt_every = 0;
    CHECK(throws_ex<std::invalid_argument>([&] { solve_qp(P, {0.0}, A, {-1.0}, {1.0}, s_ad0); }), "NC-04g adapt_every=0 not rejected");
    QpSettings s_tol; s_tol.psd_rel_tol = -1.0;
    CHECK(throws_ex<std::invalid_argument>([&] { solve_qp(P, {0.0}, A, {-1.0}, {1.0}, s_tol); }), "NC-04g negative psd_rel_tol not rejected");
  }

  // (h) Well-formed jointly infeasible QP (x >= 2 AND x <= -2): full finite iterates (x, y, z),
  //     projected z within [l, u], full iteration budget consumed, and exact direct agreement
  //     with prim_res without reusing gaxpy.
  {
    Csc P = from_triplets(1, 1, {{0, 0, 1.0}});
    std::vector<double> q = {0.0};
    Csc A = from_triplets(2, 1, {{0, 0, 1.0}, {1, 0, 1.0}});
    std::vector<double> l = {2.0, -1e9};
    std::vector<double> u = {1e9, -2.0};
    QpSettings s;
    s.max_iter = 400;
    s.eps_abs = s.eps_rel = 1e-6;
    auto res = solve_qp(P, q, A, l, u, s);
    CHECK(!res.converged && !res.numerical_failure && !res.objective_failure && !res.nonconvex && !res.psd_inconclusive,
          "NC-04h infeasible QP bad status");
    CHECK(res.iters == s.max_iter, "NC-04h expected full budget %d iters, got %d", s.max_iter, res.iters);
    REQUIRE(res.x.size() == 1 && res.y.size() == 2 && res.z.size() == 2, "NC-04h output vector shape mismatch");
    for (double v : res.x) CHECK(std::isfinite(v), "NC-04h non-finite x");
    for (double v : res.y) CHECK(std::isfinite(v), "NC-04h non-finite y");
    for (size_t i = 0; i < 2; ++i) {
      CHECK(std::isfinite(res.z[i]) && res.z[i] >= l[i] && res.z[i] <= u[i], "NC-04h z[%zu] out of bounds", i);
    }
    CHECK(std::isfinite(res.prim_res) && std::isfinite(res.dual_res) && std::isfinite(res.obj),
          "NC-04h non-finite scalar outputs");
    const double direct_rp = std::max(std::fabs(res.x[0] - res.z[0]), std::fabs(res.x[0] - res.z[1]));
    CHECK(direct_rp == res.prim_res,
          "NC-04h prim_res %.17g != exact direct residual %.17g", res.prim_res, direct_rp);
    CHECK(direct_rp > 1.0, "NC-04h infeasible primal residual too small: %.3e", direct_rp);
  }
}

int main() {
  nc01_bitpack_exact_lane_corruption();
  nc02_inverted_and_out_of_range_bounds();
  nc03_aad_refutation_and_validation();
  nc03b_no_active_tape_and_active_tape_destruction();
  nc04_sparse_and_qp_refutations();
  if (g_fail) {
    std::printf("riscon-cpp-kernels negative controls: %d failures\n", g_fail);
    return 1;
  }
  std::printf("riscon-cpp-kernels negative controls: ALL 5/5 negative-control suites (NC-01, NC-02, NC-03, NC-03b, NC-04) PASS\n");
  return 0;
}
