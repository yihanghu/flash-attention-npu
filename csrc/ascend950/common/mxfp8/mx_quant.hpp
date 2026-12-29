// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_QUANT_HPP
#define FA950_COMMON_MXFP8_MX_QUANT_HPP

// Device-side helpers shared by the repo-internal MXFP8 blocks
// (design doc 10.3): the dynamic per-32 E8M0 group quantizer, the FP32 -> E4M3FN
// RNE store, and the sentinels the online softmax uses.
//
// This header is device-only (it needs kernel_operator.h). The layout contract
// stays in mx_layout.hpp; nothing here redefines a name declared there. The
// M1 spike (mx_spike.hpp) keeps its own copies so that the frozen prototype
// stays byte-identical to what M1 measured.

#include <cstdint>

#include "kernel_operator.h"

#include "mxfp8/mx_layout.hpp"

namespace FaMx {

// ─── sentinels ──────────────────────────────────────────────────────────────

// Mask value written for a KV column or a Q row that does not exist. exp() of
// it is exactly 0 in fp32, so a masked entry contributes nothing to P.
constexpr float kMaskValue = -3.0e38f;

// Row stride of the rowmax / rowsum and LSE scratch buffers, in fp32 elements.
// 8 floats = 32 bytes, which keeps every per-row write 32B aligned.
constexpr uint32_t kStatsFloats = 8;

// Scratch for the adv_api reductions. With isReuseSource=false the AR path
// stages about two source tiles in it; the gate kernel reduces 8x256 fp32
// (8192 B), so 16384 B covers it.
constexpr uint32_t kReduceTmpBytes = 16384;

// Initial running row max.
//
// It has to be far below any live score so that a row which never saw a live KV
// column keeps p = 0, and far above kMaskValue so that s - m still underflows to
// exactly 0 there:
//   * a masked column has s ~ -3e38, and -3e38 - (-1e30) rounds back to -3e38,
//     whose exp() is 0;
//   * a row that becomes live later sees m move from -1e30 to its real tile
//     rowmax, which makes alpha = exp(-1e30 - m_new) = 0, and 0 is exactly the
//     right rescale for an accumulator and a denominator that are still zero.
// So no separate "empty row" subtrahend is needed: m itself is the subtrahend
// and the initial value is what makes the never-live case come out right.
constexpr float kRowMaxInit = -1.0e30f;

// ─── scalar helpers ─────────────────────────────────────────────────────────

__aicore__ inline uint32_t Gcd(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__aicore__ inline uint32_t FloatToBits(float value)
{
    union {
        float f;
        uint32_t u;
    } cast;
    cast.f = value;
    return cast.u;
}

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        float f;
        uint32_t u;
    } cast;
    cast.u = bits;
    return cast.f;
}

// e = ceil(log2(amax / 448)) clamped to [-127, 127], 0 for an all-zero group.
//
// 448 = 1.75 * 2^8, so with amax = 2^(E-127) * (1.m):
//   amax / 448 = 2^(E-135) * (1.m / 1.75)
// and (1.m / 1.75) is >= 1 exactly when the mantissa exceeds 0x600000
// (0.75 * 2^23). The comparison is strict because a group whose amax is exactly
// 448 * 2^k must keep e = k: 448 is representable in E4M3FN.
__aicore__ inline int32_t GroupExponent(float amax)
{
    if (!(amax > 0.0f)) {
        return 0;
    }
    const uint32_t bits = FloatToBits(amax);
    const int32_t expField = static_cast<int32_t>((bits >> 23) & 0xFFU);
    const uint32_t mantissa = bits & 0x7FFFFFU;
    int32_t exponent = expField - 135 + ((mantissa > 0x600000U) ? 1 : 0);
    if (exponent < -127) {
        exponent = -127;
    }
    if (exponent > 127) {
        exponent = 127;
    }
    return exponent;
}

__aicore__ inline uint8_t ScaleByte(int32_t exponent)
{
    return static_cast<uint8_t>(exponent + 127);
}

// 2^-e as an exact fp32 power of two. e = 127 would need 2^-127 with an
// implicit leading one, which the exponent field cannot express; it is
// unreachable because amax <= FLT_MAX implies e <= 254 - 135 + 1 = 120.
__aicore__ inline float ScaleReciprocal(int32_t exponent)
{
    return BitsToFloat(static_cast<uint32_t>(127 - exponent) << 23);
}

// ─── FP32 -> E4M3FN with RNE, 64 elements at a time ─────────────────────────

// The classic vconv path has no float8_e4m3_t support on 3510, so the cast goes
// through the register API: one 64-lane FP32 register becomes 64 packed bytes
// (RegLayout::ZERO + DIST_PACK4_B32, the pattern CATLASS uses for its own
// per-block quantizer). SAT keeps the value inside [-448, 448], which is what
// the golden's clamp does before its RNE narrowing.
__simd_vf__ inline void StoreFp8Rne(__ubuf__ float* srcUb, __ubuf__ uint8_t* dstUb)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitFp32ToFp8 = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    RegTensor<float> srcReg;
    RegTensor<float8_e4m3_t> dstReg;
    MaskReg pregFullB32 = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg pregFullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    LoadAlign(srcReg, srcUb);
    Cast<float8_e4m3_t, float, castTraitFp32ToFp8>(dstReg, srcReg, pregFullB32);
    StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(dstUb, (RegTensor<uint8_t>&)dstReg, pregFullB8);
}

} // namespace FaMx

#endif // FA950_COMMON_MXFP8_MX_QUANT_HPP
