// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/bitpack.hpp - SIMD bit-packing for 32-bit integers, 128 values per block.
//
// Layout ("4-lane vertical"): value i of a block lives in lane i%4, slot i/4.
// Each lane holds 32 values of B bits = B words, so a packed block is B
// 4-wide vectors (B*16 bytes). Loading 4 consecutive inputs gives one slot,
// so packing and unpacking are pure shift/or/and on 4-lane vectors with no
// shuffles. The idea follows the published SIMD-BP128 scheme (Lemire & Boytsov,
// "Decoding billions of integers per second through vectorization", 2015);
// this code is an independent implementation.
//
// Vectors use the GCC/Clang `vector_size` extension, which lowers to NEON on
// arm64 and SSE2 on baseline x86-64 (actual x86-64 encodings depend on the
// consumer's target compiler flags; -DQC_NATIVE=ON opts into host-CPU tuning),
// so one source serves both.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace qc::bp {

using std::size_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

using u32x4 = uint32_t __attribute__((vector_size(16)));
inline constexpr size_t kBlock = 128;

inline u32x4 load4(const uint32_t* p) { u32x4 v; std::memcpy(&v, p, 16); return v; }
inline void store4(uint32_t* p, u32x4 v) { std::memcpy(p, &v, 16); }
inline u32x4 splat(uint32_t x) { return u32x4{x, x, x, x}; }

// Empty asm that pins a vector in a register at this point. Without it Clang
// hoists all 32 unpacks of a block ahead of their consumers and spills them.
inline __attribute__((always_inline)) void reg_barrier(u32x4& v) {
#if defined(__aarch64__)
  __asm__ volatile("" : "+w"(v));
#elif defined(__x86_64__)
  __asm__ volatile("" : "+x"(v));
#else
  (void)v;
#endif
}

template <size_t... I, class F>
inline __attribute__((always_inline)) void static_for_impl(std::index_sequence<I...>, F&& f) {
  (f(std::integral_constant<size_t, I>{}), ...);
}
template <size_t N, class F>
inline __attribute__((always_inline)) void static_for(F&& f) {
  static_for_impl(std::make_index_sequence<N>{}, std::forward<F>(f));
}

// Smallest bit width that holds every value in [0, max].
inline unsigned bits_needed(uint32_t max) { return max == 0 ? 0u : 32u - __builtin_clz(max); }

// Pack 128 values (each < 2^B) into B*4 words.
template <unsigned B>
  requires (B <= 32)
inline void pack(const uint32_t* __restrict in, uint32_t* __restrict out) {
  if constexpr (B == 0) {
    (void)in;
    (void)out;
    return;
  } else if constexpr (B == 32) {
    std::memcpy(out, in, kBlock * 4);
  } else {
    const u32x4 mask = splat((1u << B) - 1u);
    u32x4 acc = splat(0);
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
      const u32x4 v = load4(in + 4 * k) & mask;
      acc |= v << off;
      if constexpr (off + B >= 32) {
        store4(out + 4 * w, acc);
        if constexpr (off + B > 32) acc = v >> (32 - off);
        else acc = splat(0);
      }
    });
  }
}

// Unpack one block and hand each slot (4 values: 4k..4k+3) to op(k, vec).
// Fusing the consumer here keeps decoded values in registers.
template <unsigned B, class Op>
  requires (B <= 32)
inline __attribute__((always_inline)) void unpack_apply(const uint32_t* __restrict in, Op&& op) {
  if constexpr (B == 0) {
    (void)in;
    const u32x4 z = splat(0);
    static_for<32>([&](auto K) { op(K, z); });
  } else if constexpr (B == 32) {
    static_for<32>([&](auto K) { op(K, load4(in + 4 * K)); });
  } else {
    const u32x4 mask = splat((1u << B) - 1u);
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
      u32x4 v = load4(in + 4 * w) >> off;
      if constexpr (off + B > 32) v |= load4(in + 4 * (w + 1)) << (32 - off);
      v &= mask;
      reg_barrier(v);
      op(K, v);
    });
  }
}

template <unsigned B>
  requires (B <= 32)
inline void unpack(const uint32_t* __restrict in, uint32_t* __restrict out, uint32_t base = 0) {
  const u32x4 b = splat(base);
  unpack_apply<B>(in, [&](auto K, u32x4 v) { store4(out + 4 * K, v + b); });
}

// ---- runtime dispatch over B = 0..32 --------------------------------------
using PackFn = void (*)(const uint32_t*, uint32_t*);
using UnpackFn = void (*)(const uint32_t*, uint32_t*, uint32_t);

template <size_t... B>
constexpr std::array<PackFn, 33> make_pack_table(std::index_sequence<B...>) {
  return {&pack<B>...};
}
template <size_t... B>
constexpr std::array<UnpackFn, 33> make_unpack_table(std::index_sequence<B...>) {
  return {&unpack<B>...};
}
inline constexpr auto kPack = make_pack_table(std::make_index_sequence<33>{});
inline constexpr auto kUnpack = make_unpack_table(std::make_index_sequence<33>{});

inline void pack_rt(unsigned b, const uint32_t* in, uint32_t* out) {
  if (b > 32u) throw std::out_of_range("bitpack: bit width exceeds 32");
  kPack[b](in, out);
}
inline void unpack_rt(unsigned b, const uint32_t* in, uint32_t* out, uint32_t base = 0) {
  if (b > 32u) throw std::out_of_range("bitpack: bit width exceeds 32");
  kUnpack[b](in, out, base);
}

}  // namespace qc::bp
