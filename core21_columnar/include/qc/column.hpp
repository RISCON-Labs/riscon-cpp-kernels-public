// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/column.hpp - packed integer column with frame-of-reference (FOR) blocks,
// per-block zone maps (min/max), and fused SIMD scan kernels.
//
// Each 128-value block stores: min, max, bit width b = bits(max - min), and the
// values (v - min) packed with qc::bp. For bitmap filtering, the zone map skips
// out-of-range blocks and accepts wholly contained blocks without decoding. For
// count+sum aggregation, the zone map skips out-of-range blocks, decodes all
// non-skipped full 128-row blocks in a single fused register pass, and unpacks
// any partial tail block (< 128 rows) into a stack buffer for a scalar tail
// scan. The running uint64_t sum is accumulated with checked_add_u64
// (std::overflow_error instead of silent wrap).
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "qc/bitpack.hpp"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace qc {

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

using bp::u32x4;
using bp::kBlock;

inline uint32_t hsum4(u32x4 v) { return v[0] + v[1] + v[2] + v[3]; }

using bp::reg_barrier;

namespace detail {
template <class Elem>
inline void check_input_count(size_t n) {
  constexpr size_t kMaxCount = std::numeric_limits<size_t>::max() / sizeof(Elem);
  if (n > kMaxCount)
    throw std::length_error("column: row count exceeds addressable object size");
}
}  // namespace detail

// Immutable, validated frame-of-reference packed column. Every instance is either empty or
// constructed via `build()` / `from_raw()`, guaranteeing contiguous payload layout, bit width
// `<= 32`, `mins[b] <= maxs[b]`, `bits[b] == bits_needed(maxs[b] - mins[b])`, and exact agreement
// between zone-map extrema and the decoded valid rows of every block.
class PackedColumn {
  size_t n_ = 0;
  std::vector<uint32_t> words_;   // packed payload, 16-byte multiples
  std::vector<size_t> offset_;    // word offset of each block (64-bit safe)
  std::vector<uint32_t> mins_, maxs_;
  std::vector<uint8_t> bits_;

 public:
  PackedColumn() = default;
  PackedColumn(const PackedColumn&) = default;
  PackedColumn(PackedColumn&& other) noexcept
      : n_(std::exchange(other.n_, 0)),
        words_(std::move(other.words_)),
        offset_(std::move(other.offset_)),
        mins_(std::move(other.mins_)),
        maxs_(std::move(other.maxs_)),
        bits_(std::move(other.bits_)) {
    other.words_.clear();
    other.offset_.clear();
    other.mins_.clear();
    other.maxs_.clear();
    other.bits_.clear();
  }
  void swap(PackedColumn& other) noexcept {
    std::swap(n_, other.n_);
    words_.swap(other.words_);
    offset_.swap(other.offset_);
    mins_.swap(other.mins_);
    maxs_.swap(other.maxs_);
    bits_.swap(other.bits_);
  }
  PackedColumn& operator=(const PackedColumn& other) {
    if (this != &other) {
      PackedColumn tmp(other);
      swap(tmp);
    }
    return *this;
  }
  PackedColumn& operator=(PackedColumn&& other) noexcept {
    if (this != &other) {
      PackedColumn tmp(std::move(other));
      swap(tmp);
    }
    return *this;
  }

  size_t size() const { return n_; }
  size_t blocks() const { return mins_.size(); }
  const std::vector<uint32_t>& words() const { return words_; }
  const std::vector<size_t>& offset() const { return offset_; }
  const std::vector<uint32_t>& mins() const { return mins_; }
  const std::vector<uint32_t>& maxs() const { return maxs_; }
  const std::vector<uint8_t>& bits() const { return bits_; }
  size_t bytes() const {
    return words_.size() * sizeof(uint32_t) + offset_.size() * sizeof(size_t) +
           mins_.size() * sizeof(uint32_t) * 2 + bits_.size() * sizeof(uint8_t);
  }

  static PackedColumn build(const uint32_t* v, size_t n) {
    detail::check_input_count<uint32_t>(n);
    PackedColumn c;
    c.n_ = n;
    const size_t nb = n / kBlock + (n % kBlock != 0 ? 1u : 0u);
    c.offset_.resize(nb); c.mins_.resize(nb); c.maxs_.resize(nb); c.bits_.resize(nb);
    alignas(16) uint32_t tmp[kBlock];
    for (size_t b = 0; b < nb; ++b) {
      const size_t s = b * kBlock, cnt = std::min(kBlock, n - s), e = s + cnt;
      uint32_t mn = v[s], mx = v[s];
      for (size_t i = s; i < e; ++i) { mn = std::min(mn, v[i]); mx = std::max(mx, v[i]); }
      for (size_t j = 0; j < kBlock; ++j) tmp[j] = (j < cnt ? v[s + j] : mn) - mn;  // pad tail
      const unsigned w = bp::bits_needed(mx - mn);
      c.mins_[b] = mn; c.maxs_[b] = mx; c.bits_[b] = uint8_t(w);
      c.offset_[b] = c.words_.size();
      c.words_.resize(c.words_.size() + size_t(w) * 4);
      bp::pack_rt(w, tmp, c.words_.data() + c.offset_[b]);
    }
    return c;
  }

  // Construct a validated PackedColumn from serialized raw arrays, copying into fresh private
  // storage so caller-owned buffers or retained pointers can never alias or mutate validated data.
  // Fails closed before returning: checks addressable row count, metadata sizes, contiguous
  // payload layout, bit widths <= 32, zone-map invariants, and exact agreement between stored
  // min/max and decoded valid rows.
  static PackedColumn from_raw(size_t n, const std::vector<uint32_t>& words,
                               const std::vector<size_t>& offset,
                               const std::vector<uint32_t>& mins,
                               const std::vector<uint32_t>& maxs,
                               const std::vector<uint8_t>& bits) {
    detail::check_input_count<uint32_t>(n);
    const size_t nb = n / kBlock + (n % kBlock != 0 ? 1u : 0u);
    if (mins.size() != nb || maxs.size() != nb || bits.size() != nb || offset.size() != nb)
      throw std::out_of_range("column: inconsistent row count or per-block metadata lengths");
    if (nb == 0 && !words.empty())
      throw std::out_of_range("column: packed words length disagrees with contiguous block layout");
    alignas(16) uint32_t tmp[kBlock];
    for (size_t b = 0; b < nb; ++b) {
      const size_t w = bits[b];
      if (w > 32) throw std::out_of_range("column: block bit width exceeds 32");
      if (mins[b] > maxs[b])
        throw std::out_of_range("column: block zone map has min > max");
      if (w != size_t(bp::bits_needed(maxs[b] - mins[b])))
        throw std::out_of_range("column: block bit width disagrees with zone map range");
      if (offset[b] > words.size() || 4 * w > words.size() - offset[b])
        throw std::out_of_range("column: block payload extends past packed words");
      if (b == 0) {
        if (offset[0] != 0)
          throw std::out_of_range("column: block payload offset disagrees with contiguous layout");
      } else {
        const size_t prev_w = bits[b - 1];
        if (offset[b] != offset[b - 1] + 4 * prev_w)
          throw std::out_of_range("column: block payload offset disagrees with contiguous layout");
      }
      if (b + 1 == nb && offset[b] + 4 * w != words.size())
        throw std::out_of_range("column: packed words length disagrees with contiguous block layout");
      bp::unpack_rt(unsigned(w), words.data() + offset[b], tmp, 0u);
      const size_t cnt = std::min(kBlock, n - b * kBlock);
      const uint32_t span = maxs[b] - mins[b];
      uint32_t dmin = tmp[0], dmax = tmp[0];
      for (size_t j = 0; j < cnt; ++j) {
        if (tmp[j] > span)
          throw std::out_of_range("column: block zone map disagrees with decoded row extrema");
        dmin = std::min(dmin, tmp[j]);
        dmax = std::max(dmax, tmp[j]);
      }
      if (dmin != 0u || dmax != span)
        throw std::out_of_range("column: block zone map disagrees with decoded row extrema");
    }
    PackedColumn c;
    c.n_ = n;
    c.words_ = words;
    c.offset_ = offset;
    c.mins_ = mins;
    c.maxs_ = maxs;
    c.bits_ = bits;
    return c;
  }

  void decode(uint32_t* out) const;
};

// Bitmap: 2 x uint64 per block, bit i = row (block*128 + i) passes.
using Bitmap = std::vector<uint64_t>;

namespace detail {

// One block: rows whose decoded value d satisfies lo <= d <= lo+span.
template <unsigned B>
void filter_block(const uint32_t* in, uint32_t lo, uint32_t span, uint64_t* out2) {
  const u32x4 vlo = bp::splat(lo), vspan = bp::splat(span);
  u32x4 acc = bp::splat(0);
  uint64_t r[2] = {0, 0};
  bp::unpack_apply<B>(in, [&](auto K, u32x4 v) {
    constexpr unsigned k = K, sh = 4 * (k % 8);
    constexpr u32x4 lanebit = {1u << sh, 2u << sh, 4u << sh, 8u << sh};
    acc |= (u32x4)((v - vlo) <= vspan) & lanebit;
    if constexpr (k % 8 == 7) {
      r[k / 16] |= uint64_t(hsum4(acc)) << (32 * ((k / 8) % 2));
      acc = bp::splat(0);
    }
  });
  out2[0] = r[0]; out2[1] = r[1];
}

// One block: (count, sum of decoded d) over rows with lo <= d <= lo+span.
template <unsigned B>
void sumcount_block(const uint32_t* in, uint32_t lo, uint32_t span, uint64_t& cnt, uint64_t& sum) {
  const u32x4 vlo = bp::splat(lo), vspan = bp::splat(span);
  u32x4 c = bp::splat(0);
  if constexpr (B <= 27) {
    u32x4 s = bp::splat(0);
    bp::unpack_apply<B>(in, [&](auto, u32x4 v) {
      const u32x4 m = (u32x4)((v - vlo) <= vspan);
      c -= m;
      s += v & m;
      reg_barrier(s);
    });
    sum = uint64_t(s[0]) + s[1] + s[2] + s[3];
  } else {
#if defined(__ARM_NEON)
    uint64x2_t acc = vdupq_n_u64(0);
#else
    uint64_t acc = 0;
#endif
    bp::unpack_apply<B>(in, [&](auto, u32x4 v) {
      const u32x4 m = (u32x4)((v - vlo) <= vspan);
      c -= m;
      const u32x4 keep = v & m;
#if defined(__ARM_NEON)
      acc = vpadalq_u32(acc, (uint32x4_t)keep);
#else
      acc += uint64_t(keep[0]) + keep[1] + keep[2] + keep[3];
#endif
    });
#if defined(__ARM_NEON)
    sum = vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1);
#else
    sum = acc;
#endif
  }
  cnt = hsum4(c);
}

using FilterFn = void (*)(const uint32_t*, uint32_t, uint32_t, uint64_t*);
using SumCountFn = void (*)(const uint32_t*, uint32_t, uint32_t, uint64_t&, uint64_t&);
template <size_t... B>
constexpr std::array<FilterFn, 33> make_filter(std::index_sequence<B...>) { return {&filter_block<B>...}; }
template <size_t... B>
constexpr std::array<SumCountFn, 33> make_sumcount(std::index_sequence<B...>) { return {&sumcount_block<B>...}; }
inline constexpr auto kFilter = make_filter(std::make_index_sequence<33>{});
inline constexpr auto kSumCount = make_sumcount(std::make_index_sequence<33>{});

inline void tail_mask(size_t valid, uint64_t* out2) {
  if (valid >= 128) return;
  if (valid <= 64) { out2[0] &= valid == 64 ? ~0ull : ((1ull << valid) - 1); out2[1] = 0; }
  else out2[1] &= (1ull << (valid - 64)) - 1;
}

}  // namespace detail

struct ScanStats { size_t skipped = 0, full = 0, decoded = 0; };

namespace detail {
// Fail-closed block-range guard (PackedColumn metadata and decoded extrema are validated at
// construction via build() / from_raw() and immutable through the public API).
inline void check_block_range(const PackedColumn& c, size_t b0, size_t b1) {
  if (b0 > b1 || b1 > c.blocks())
    throw std::out_of_range("column: block range [b0, b1) outside [0, blocks()]");
  if (c.maxs().size() != c.blocks() || c.bits().size() != c.blocks() || c.offset().size() != c.blocks() ||
      c.blocks() != c.size() / kBlock + (c.size() % kBlock != 0 ? 1u : 0u))
    throw std::out_of_range("column: inconsistent row count or per-block metadata lengths");
  if (c.blocks() == 0 && !c.words().empty())
    throw std::out_of_range("column: packed words length disagrees with contiguous block layout");
}
}  // namespace detail

inline void PackedColumn::decode(uint32_t* out) const {
  detail::check_block_range(*this, 0, blocks());
  alignas(16) uint32_t tmp[kBlock];
  for (size_t b = 0; b < blocks(); ++b) {
    const size_t s = b * kBlock, cnt = std::min(kBlock, n_ - s);
    if (cnt == kBlock) {
      bp::unpack_rt(bits_[b], words_.data() + offset_[b], out + s, mins_[b]);
    } else {
      bp::unpack_rt(bits_[b], words_.data() + offset_[b], tmp, mins_[b]);
      std::copy(tmp, tmp + cnt, out + s);
    }
  }
}

namespace detail {
inline ScanStats filter_blocks_validated(const PackedColumn& c, uint32_t lo, uint32_t hi, uint64_t* out,
                                         size_t b0, size_t b1) {
  ScanStats st;
  if (lo > hi) {
    for (size_t b = b0; b < b1; ++b) {
      out[2 * b] = 0;
      out[2 * b + 1] = 0;
    }
    st.skipped = b1 > b0 ? (b1 - b0) : 0;
    return st;
  }
  const auto& mins = c.mins();
  const auto& maxs = c.maxs();
  const auto& bits = c.bits();
  const auto& offset = c.offset();
  const auto& words = c.words();
  for (size_t b = b0; b < b1; ++b) {
    uint64_t* o = out + 2 * b;
    o[0] = o[1] = 0;
    const uint32_t mn = mins[b], mx = maxs[b];
    if (mx < lo || mn > hi) { ++st.skipped; continue; }
    if (mn >= lo && mx <= hi) { o[0] = o[1] = ~0ull; ++st.full; }
    else {
      const uint32_t l = std::max(lo, mn) - mn, h = std::min(hi, mx) - mn;
      detail::kFilter[bits[b]](words.data() + offset[b], l, h - l, o);
      ++st.decoded;
    }
    detail::tail_mask(c.size() - b * kBlock, o);
  }
  return st;
}
}  // namespace detail

// Rows with lo <= value <= hi -> bitmap. Uses zone maps to skip/accept blocks.
// Blocks [b0, b1) only; `out` must already hold 2*blocks() words. Preflights the block
// range and column metadata consistency in O(1) BEFORE writing any output word or taking
// any early return (`PackedColumn` payload layout, bit widths <= 32, and zone-map extrema
// are validated at construction via build() / from_raw() and immutable through the public API).
inline ScanStats filter_blocks(const PackedColumn& c, uint32_t lo, uint32_t hi, uint64_t* out,
                               size_t b0, size_t b1) {
  detail::check_block_range(c, b0, b1);
  return detail::filter_blocks_validated(c, lo, hi, out, b0, b1);
}

inline ScanStats filter_range(const PackedColumn& c, uint32_t lo, uint32_t hi, Bitmap& out) {
  detail::check_block_range(c, 0, c.blocks());
  out.resize(c.blocks() * 2);
  return detail::filter_blocks_validated(c, lo, hi, out.data(), 0, c.blocks());
}

struct SumCount { uint64_t count = 0, sum = 0; };

// Checked accumulation: acc += add, throwing std::overflow_error instead of silently
// wrapping when the exact result is not representable in uint64_t.
inline void checked_add_u64(uint64_t& acc, uint64_t add) {
  if (add > std::numeric_limits<uint64_t>::max() - acc)
    throw std::overflow_error("column: uint64_t sum overflow");
  acc += add;
}

namespace detail {
inline SumCount sum_where_blocks_validated(const PackedColumn& c, uint32_t lo, uint32_t hi,
                                           size_t b0, size_t b1, SumCount init = {}) {
  SumCount r = init;
  if (lo > hi) return r;
  alignas(16) uint32_t tmp[kBlock];
  const auto& mins = c.mins();
  const auto& maxs = c.maxs();
  const auto& bits = c.bits();
  const auto& offset = c.offset();
  const auto& words = c.words();
  for (size_t b = b0; b < b1; ++b) {
    const uint32_t mn = mins[b], mx = maxs[b];
    if (mx < lo || mn > hi) continue;
    const size_t valid = std::min(kBlock, c.size() - b * kBlock);
    const uint32_t l = std::max(lo, mn) - mn, h = std::min(hi, mx) - mn;
    if (valid < kBlock) {  // rare tail: decode and loop
      bp::unpack_rt(bits[b], words.data() + offset[b], tmp, 0);
      uint64_t tail_cnt = 0, tail_sum = 0;  // < 128 rows: bounded below 2^40
      for (size_t i = 0; i < valid; ++i)
        if (tmp[i] - l <= h - l) { ++tail_cnt; tail_sum += tmp[i] + uint64_t(mn); }
      checked_add_u64(r.count, tail_cnt);
      checked_add_u64(r.sum, tail_sum);
      continue;
    }
    uint64_t cnt, s;
    kSumCount[bits[b]](words.data() + offset[b], l, h - l, cnt, s);
    checked_add_u64(r.count, cnt);
    checked_add_u64(r.sum, s + cnt * uint64_t(mn));  // block-local: < 2^40, cannot wrap
  }
  return r;
}
}  // namespace detail

// SELECT count(*), sum(x) WHERE lo <= x <= hi over blocks [b0, b1), without materialising
// rows. Accumulates onto `init` (default zero), so partial block ranges can be chained.
// Each block contributes at most 128 * (2^32 - 1) < 2^40, which cannot overflow on its own;
// adding it to the running sum is checked and throws std::overflow_error on uint64_t wrap.
// Preflights the block range and column metadata consistency in O(1) before any early
// return or zone-map skip (`PackedColumn` payload layout, bit widths <= 32, and zone-map
// extrema are validated at construction via build() / from_raw() and immutable).
inline SumCount sum_where_blocks(const PackedColumn& c, uint32_t lo, uint32_t hi, size_t b0, size_t b1,
                                 SumCount init = {}) {
  detail::check_block_range(c, b0, b1);
  return detail::sum_where_blocks_validated(c, lo, hi, b0, b1, init);
}

inline SumCount sum_where_range(const PackedColumn& c, uint32_t lo, uint32_t hi) {
  return sum_where_blocks(c, lo, hi, 0, c.blocks());
}

inline size_t popcount(const Bitmap& bm) {
  size_t s = 0;
  for (uint64_t w : bm) s += size_t(__builtin_popcountll(w));
  return s;
}

// ---- scans over plain (uncompressed) columns ------------------------------

// Plain scalar reference scan (kept free of GCC's debug-only `optimize` function attribute;
// benchmarks wanting a strictly non-vectorized GCC baseline keep that attribute local to bench/).
inline void filter_u32_scalar(const uint32_t* v, size_t n, uint32_t lo, uint32_t hi, Bitmap& out) {
  detail::check_input_count<uint32_t>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (lo > hi) return;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
  for (size_t i = 0; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) out[i >> 6] |= 1ull << (i & 63);
}

// Explicit 4-lane SIMD scan over a plain u32 column.
inline void filter_u32_simd(const uint32_t* v, size_t n, uint32_t lo, uint32_t hi, Bitmap& out) {
  detail::check_input_count<uint32_t>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (lo > hi) return;
  const u32x4 vlo = bp::splat(lo), vspan = bp::splat(hi - lo);
  size_t i = 0;
  for (; n - i >= 64; i += 64) {
    u32x4 a0 = bp::splat(0), a1 = bp::splat(0);
    bp::static_for<16>([&](auto K) {
      constexpr unsigned k = K, sh = 4 * (k % 8);
      constexpr u32x4 lanebit = {1u << sh, 2u << sh, 4u << sh, 8u << sh};
      const u32x4 x = bp::load4(v + i + 4 * k);
      const u32x4 m = (u32x4)((x - vlo) <= vspan) & lanebit;
      if constexpr (k < 8) a0 |= m; else a1 |= m;
    });
    out[i >> 6] = uint64_t(hsum4(a0)) | (uint64_t(hsum4(a1)) << 32);
  }
  for (; i < n; ++i)
    if (v[i] - lo <= hi - lo) out[i >> 6] |= 1ull << (i & 63);
}

using f64x2 = double __attribute__((vector_size(16)));

inline void filter_f64_scalar(const double* v, size_t n, double lo, double hi, Bitmap& out) {
  detail::check_input_count<double>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (!(lo <= hi)) return;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
  for (size_t i = 0; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) out[i >> 6] |= 1ull << (i & 63);
}

inline void filter_f64_simd(const double* v, size_t n, double lo, double hi, Bitmap& out) {
  detail::check_input_count<double>(n);
  out.assign(n / 64 + (n % 64 != 0 ? 1u : 0u), 0);
  if (!(lo <= hi)) return;
  const f64x2 vlo = {lo, lo}, vhi = {hi, hi};
  using cmp64x2 = decltype(vlo >= vhi);
  using cmp64_elem = std::remove_reference_t<decltype(cmp64x2{}[0])>;
  size_t i = 0;
  for (; n - i >= 64; i += 64) {
    cmp64x2 acc = {0, 0};
    bp::static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      constexpr cmp64x2 lanebit = {
          static_cast<cmp64_elem>(1ull << (2 * k)),
          static_cast<cmp64_elem>(1ull << (2 * k + 1)),
      };
      f64x2 x; std::memcpy(&x, v + i + 2 * k, 16);
      acc |= (x >= vlo) & (x <= vhi) & lanebit;
    });
    out[i >> 6] = uint64_t(acc[0]) | uint64_t(acc[1]);
  }
  for (; i < n; ++i)
    if (v[i] >= lo && v[i] <= hi) out[i >> 6] |= 1ull << (i & 63);
}

}  // namespace qc
