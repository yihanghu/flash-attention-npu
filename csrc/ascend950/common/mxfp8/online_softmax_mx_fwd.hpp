// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_ONLINE_SOFTMAX_MX_FWD_HPP
#define FA950_COMMON_MXFP8_ONLINE_SOFTMAX_MX_FWD_HPP

// Production AIV-side online softmax of the native MXFP8 forward path
// (design doc 10.3 / 10.5).
//
// This is the production sibling of online_softmax_mx.hpp, which stays
// byte-unchanged so the M2-0 gate evidence keeps its meaning. The differences
// are exactly the ones the gate had to deviate on:
//
//   1. Staged S / O-tmp / L1P buffers. Every hand-over offset is a parameter,
//      so one kernel template covers every tile shape and the cross-core flag
//      ids rotate with the stage (mx_l1_plan.hpp SFlagId / PFlagId / OFlagId).
//   2. The mask is built on the device. Production never materialises a
//      [kvTiles][sqPad][kvTile] fp32 mask in GM: the AIV derives the keep range
//      from the per-batch lengths and the attention window and masks the
//      register tiles directly.
//   3. The final store casts through a BF16 RNE staging buffer and uses
//      byte-granular DataCopyPad, because dv is not required to be 32 B
//      aligned. A row with no visible key anywhere writes out = 0 and LSE = +inf
//      (design doc 10.7: native MX aligns with BF16 FA4 950 / tensorwise FP8).
//      FlashDecode writes FP32 partials instead, where the sentinel depends on
//      whether the row is empty only in this split (-FLT_MAX, so the standalone
//      fwd_combine's max ignores it and weights it to exactly 0) or in the whole
//      KV (+inf, so the combine reports +inf).
//   4. There is no P-scale readback here at all. The debug readback lives in a
//      separate compile-time instance (mx_fwd_kernel.hpp, kDumpPScale) that the
//      production launcher never instantiates.
//
// The P scale never transits GM and is never seeded with an all-ones constant:
// the AIV writes P data and P scale bytes straight into the L1P slot of
// fa950_mx_plan::L1Plan, the AIC's BlockPvMatmulMx reads that same slot into
// L0A, and the two agree because they both derive every offset from the plan
// and both use FaMx::MakeL1ScaleLayoutA / FaMx::L1ScaleOffsetA.
//
// MX LSE and rowsum deliberately keep the FP32 unquantized denominator: there is
// no P_SCALE_RECIPROCAL = 1/256 and no LN_P_SCALE anywhere in this block.
//
// The hot path is written with the register-based MicroAPI (__simd_vf__) and
// targeted MTE3 <-> V event pairs. The arithmetic stays identical to the M2-0
// gate: scale -> softcap -> mask -> rowmax -> alpha -> p -> rowsum; the dynamic
// per-32 E8M0 quantizer uses the same strict mantissa test and reciprocal
// bit pattern as FaMx::GroupExponent / FaMx::ScaleReciprocal.
//
// Row ownership: the production QK fixpipe uses SPLIT_N on the transposed
// [kvTile][qRows] S tile, so sub-core 0 owns query rows [0, qRows/2) and
// sub-core 1 owns [qRows/2, qRows), each packed as kv-major [kvTile][subRows]
// in its own UB instance at the same logical addresses. Nothing here adds a
// sub-core offset to a UB address.

#include <cstdint>
#include <limits>

#include "mxfp8/mx_block_common.hpp"
#include "mxfp8/mx_quant.hpp"

namespace FaMxBlock {

// Per-task geometry the mask builder needs. All rows / columns are absolute
// positions inside the batch's own sequence, never tile-local.
struct MxSoftmaxTask {
    uint32_t qRowStart{0};  // absolute Q row of row 0 of this tile
    uint32_t kvColStart{0}; // absolute KV column of column 0 of this tile
    uint32_t qLen{0};       // this batch's Q length
    uint32_t kvLen{0};      // this batch's KV length
};

// Where the final store writes. Row 0 of the sub-core's own row block is at
// element offset outRowBase / lseRowBase; consecutive rows are outSeqStride
// elements apart in the out tensor. LSE rows are always contiguous in both
// supported layouts (BSND [B, H, S] and TND [H, total_q]), so it needs no
// stride.
//
// writeLse is 0 only for a non-FlashDecode call that did not ask for the LSE;
// a FlashDecode partial always writes it, because the standalone fwd_combine
// reads every split's row.
struct MxStoreTarget {
    uint64_t outRowBase{0};
    uint32_t outSeqStride{0};
    uint64_t lseRowBase{0};
    uint32_t nrows{0};
    uint32_t writeLse{1};
    // Fused-head store geometry. headFusion == 1 keeps the original single
    // head-fastest store; headFusion > 1 packs headFusion heads of qLen rows
    // (physical row hl * rowsPerHead + token) into one Q tile, and rowBase is
    // the physical row of the sub-core's local row 0. outHeadStride and
    // lseHeadStride are the GM element strides between consecutive query
    // heads; LSE tokens are always contiguous (element stride 1).
    uint32_t headFusion{1};
    uint32_t rowsPerHead{0};
    // Number of valid token rows per fused head (qLen). Padding rows past it
    // are still processed / normalized in UB but never stored to GM.
    uint32_t validRowsPerHead{0};
    uint32_t rowBase{0};
    uint32_t outHeadStride{0};
    uint32_t lseHeadStride{0};
};

// ─── register-based (__simd_vf__) kernels ───────────────────────────────────
//
// The production transposed path supports kvTile in {128, 256}, i.e.
// kvGroups = kvTile / 32 in {4, 8}, and subRows in {16, 32, 48, 64}. The
// constructor asserts these; the VF bodies below are parameterized by
// kvTile / kvGroups (and the fused VF by a compile-time group count).

// Scratch layout inside the production reduction scratch slice (redTmp). All
// offsets are 32 B aligned. The layout is shared by kvGroups = 4 and 8:
// per-group tempP is a single 2048 B slot reused group by group, and the
// kvGroups = 8 P-scale gather uses four per-fractal 256 B patterns.
constexpr uint32_t kMxScratchPGather = 0U;         // 256 B uint8 P gather pattern
constexpr uint32_t kMxScratchScaleGather = 256U;   // 256 B uint8 g4 P-scale gather pattern
constexpr uint32_t kMxScratchGroupAmax = 512U;     // 8 x 64 fp32 group amax (2048 B)
constexpr uint32_t kMxScratchTempScale = 2560U;    // 8 x 64 uint8 E8M0 bytes (512 B)
constexpr uint32_t kMxScratchTempP = 3072U;        // single per-group packed P slot (2048 B, g8)
constexpr uint32_t kMxScratchTempP4 = 2816U;       // four packed P slots for fused g4 (8192 B)
constexpr uint32_t kMxScratchScaleGather8 = 8192U; // 4 x 256 B uint8 g8 per-fractal patterns
constexpr uint32_t kMxScratchBytes = 11008U;
static_assert(kMxScratchGroupAmax + 8U * 64U * sizeof(float) <= kMxScratchTempScale,
              "mx scratch: 8-group amax area must not overlap tempScale");
static_assert(kMxScratchTempScale + 4U * 64U <= kMxScratchTempP4,
              "mx scratch: g4 tempScale area must not overlap g4 tempP");
static_assert(kMxScratchTempP + 2048U <= kMxScratchScaleGather8,
              "mx scratch: reusable g8 tempP slot must not overlap g8 gather patterns");
static_assert(kMxScratchScaleGather8 + 4U * 256U <= kMxScratchBytes,
              "mx scratch: four g8 P-scale gather patterns must fit redTmp");
// The fused g4 fast path keeps all four packed groups alive at once so it only
// needs one store->load barrier before the gathers (same shape as the pre-P1-2
// path). Its 4 x 2048 B span overlays the g8-only gather-pattern region; a g4
// kernel never reads those patterns.
static_assert(kMxScratchTempP4 == kMxScratchTempScale + 4U * 64U, "mx scratch: g4 tempP starts after g4 tempScale");
static_assert(kMxScratchTempP4 + 4U * 2048U == kMxScratchBytes,
              "mx scratch: four g4 packed P slots must end exactly at redTmp end");

// Round 6 legacy scratch layout (kvTile = 128, kvGroups = 4). Kept byte for
// byte so the staged UB plan / old fixed-group VF path reproduces the Round 6
// D128 prefill timings, while the transposed plan keeps the g4/g8 layout above.
constexpr uint32_t kMxScratchLegacyGroupAmax = 512U;    // 4 x 64 fp32 group amax
constexpr uint32_t kMxScratchLegacyTempScale = 1536U;   // 4 x 64 uint8 E8M0 bytes
constexpr uint32_t kMxScratchLegacyRecip = 1792U;       // row-major reciprocal slot (unused by fused)
constexpr uint32_t kMxScratchLegacyTempP = 2816U;       // per-group packed P blocks
constexpr uint32_t kMxScratchLegacyTempPStride = 2048U; // per-group tempP stride
constexpr uint32_t kMxScratchLegacyBytes = 2816U + 4U * 2048U;
static_assert(kMxScratchLegacyGroupAmax + 4U * 64U * sizeof(float) <= kMxScratchLegacyTempScale,
              "mx legacy scratch: 4-group amax area must not overlap tempScale");
static_assert(kMxScratchLegacyTempScale + 4U * 64U <= kMxScratchLegacyTempP,
              "mx legacy scratch: tempScale area must end before tempP");
static_assert(kMxScratchLegacyTempP + 4U * kMxScratchLegacyTempPStride == kMxScratchLegacyBytes,
              "mx legacy scratch: four packed P slots must end at scratch end");
static_assert(kMxScratchLegacyBytes == kMxScratchBytes,
              "mx legacy scratch must have the same total as the production scratch");

// Build the byte-gather patterns once per launch:
//   pGather:       output byte q = 4*p+t reads tempP[(p&7)*32 + (p>>3)*4 + t],
//                  turning the vsstb-packed [rowBlock][j][rowIn8][kin] layout
//                  into contiguous [row][32 kv] rows.
//   scaleGather:   output byte q = 4*p+t maps the per-group [g][row] scale
//                  bytes into the A-side zZ fractal byte order (g4, 256 B).
//   scaleGather8:  four per-fractal patterns for g8; each produces the first
//                  64 bytes (one half of a 128 B zZ fractal) per gather call.
__simd_vf__ inline void MxInitPatternsVf(__ubuf__ uint8_t* scratch)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();

    RegTensor<int32_t> pI;
    Arange<int32_t>(pI, static_cast<int32_t>(0));
    RegTensor<uint32_t>& p = (RegTensor<uint32_t>&)pI;
    RegTensor<uint32_t> mask7;
    RegTensor<uint32_t> mask1;
    Duplicate(mask7, static_cast<uint32_t>(7U), full);
    Duplicate(mask1, static_cast<uint32_t>(1U), full);

    // pGather: base = (p & 7) * 32 + (p >> 3) * 4; bytes base + 0..3.
    RegTensor<uint32_t> pLo;
    RegTensor<uint32_t> pHi;
    And(pLo, p, mask7, full);
    ShiftLefts(pLo, pLo, static_cast<int16_t>(5), full);
    ShiftRights(pHi, p, static_cast<int16_t>(3), full);
    ShiftLefts(pHi, pHi, static_cast<int16_t>(2), full);
    RegTensor<uint32_t> pBase;
    Add(pBase, pLo, pHi, full);
    RegTensor<uint32_t> b1;
    RegTensor<uint32_t> b2;
    RegTensor<uint32_t> b3;
    RegTensor<uint32_t> pPacked;
    Adds(b1, pBase, static_cast<uint32_t>(1U), full);
    Adds(b2, pBase, static_cast<uint32_t>(2U), full);
    Adds(b3, pBase, static_cast<uint32_t>(3U), full);
    ShiftLefts(b1, b1, static_cast<int16_t>(8), full);
    ShiftLefts(b2, b2, static_cast<int16_t>(16), full);
    ShiftLefts(b3, b3, static_cast<int16_t>(24), full);
    Or(pPacked, pBase, b1, full);
    Or(pPacked, pPacked, b2, full);
    Or(pPacked, pPacked, b3, full);
    StoreAlign<uint8_t>(scratch + kMxScratchPGather, (RegTensor<uint8_t>&)pPacked, fullB8);

    // scaleGather: C = ((p>>3)&1)*128 + (p>>4)*16 + (p&7)*2;
    // bytes [C, C+64, C+1, C+65].
    RegTensor<uint32_t> sBit0;
    RegTensor<uint32_t> sBit1;
    RegTensor<uint32_t> sLow;
    RegTensor<uint32_t> cBase;
    ShiftRights(sBit0, p, static_cast<int16_t>(3), full);
    And(sBit0, sBit0, mask1, full);
    ShiftLefts(sBit0, sBit0, static_cast<int16_t>(7), full);
    ShiftRights(sBit1, p, static_cast<int16_t>(4), full);
    ShiftLefts(sBit1, sBit1, static_cast<int16_t>(4), full);
    And(sLow, p, mask7, full);
    ShiftLefts(sLow, sLow, static_cast<int16_t>(1), full);
    Add(cBase, sBit0, sBit1, full);
    Add(cBase, cBase, sLow, full);
    RegTensor<uint32_t> c64;
    RegTensor<uint32_t> c1;
    RegTensor<uint32_t> c65;
    RegTensor<uint32_t> sPacked;
    Adds(c64, cBase, static_cast<uint32_t>(64U), full);
    Adds(c1, cBase, static_cast<uint32_t>(1U), full);
    Adds(c65, cBase, static_cast<uint32_t>(65U), full);
    ShiftLefts(c64, c64, static_cast<int16_t>(8), full);
    ShiftLefts(c1, c1, static_cast<int16_t>(16), full);
    ShiftLefts(c65, c65, static_cast<int16_t>(24), full);
    Or(sPacked, cBase, c64, full);
    Or(sPacked, sPacked, c1, full);
    Or(sPacked, sPacked, c65, full);
    StoreAlign<uint8_t>(scratch + kMxScratchScaleGather, (RegTensor<uint8_t>&)sPacked, fullB8);

    // kvGroups = 8 patterns: C = ((p>>3)&1)*128 + (p&7)*2 + f*16; bytes
    // [C, C+64, C+1, C+65]. Only the first 64 output bytes (p < 16) are used
    // by the per-fractal, per-half gather below.
    RegTensor<uint32_t> g8Base;
    RegTensor<uint32_t> g8Bit0;
    RegTensor<uint32_t> g8Lo;
    ShiftRights(g8Bit0, p, static_cast<int16_t>(3), full);
    And(g8Bit0, g8Bit0, mask1, full);
    ShiftLefts(g8Bit0, g8Bit0, static_cast<int16_t>(7), full);
    And(g8Lo, p, mask7, full);
    ShiftLefts(g8Lo, g8Lo, static_cast<int16_t>(1), full);
    Add(g8Base, g8Bit0, g8Lo, full);
    for (uint32_t f = 0U; f < 4U; ++f) {
        RegTensor<uint32_t> cF, fc64, fc1, fc65, fPacked;
        Adds(cF, g8Base, static_cast<uint32_t>(f * 16U), full);
        Adds(fc64, cF, static_cast<uint32_t>(64U), full);
        Adds(fc1, cF, static_cast<uint32_t>(1U), full);
        Adds(fc65, cF, static_cast<uint32_t>(65U), full);
        ShiftLefts(fc64, fc64, static_cast<int16_t>(8), full);
        ShiftLefts(fc1, fc1, static_cast<int16_t>(16), full);
        ShiftLefts(fc65, fc65, static_cast<int16_t>(24), full);
        Or(fPacked, cF, fc64, full);
        Or(fPacked, fPacked, fc1, full);
        Or(fPacked, fPacked, fc65, full);
        StoreAlign<uint8_t>(scratch + kMxScratchScaleGather8 + f * 256U, (RegTensor<uint8_t>&)fPacked, fullB8);
    }
}

// Transposed online softmax: one vector lane owns one query row, and S is
// kv-major [kvTile][subRows] with kvTile in {128, 256}. Pass 1 applies
// scale -> softcap -> mask and keeps the running max per lane; Pass 2 computes
// p = exp(s - m_new) per group of 32 kv positions and its per-row sum and
// group amax. The arithmetic order matches the row-major gate path; only the
// reduction tree changed from per-row Reduce to a sequential lane-wise loop
// over kvTile kv positions.
//
// kMaskMode: 0 = whole tile visible for every active row, 1 = causal
// (window-left unlimited, window-right 0), 2 = general length/window mask.
enum class MxMaskMode : uint32_t {
    Full = 0U,
    Causal = 1U,
    General = 2U
};

template <bool kSoftcap, uint32_t kMaskMode>
__simd_vf__ inline void MxSoftmaxVf(__ubuf__ float* sStage, __ubuf__ float* rowMax, __ubuf__ float* rowSum,
                                    __ubuf__ float* alphaUb, __ubuf__ uint8_t* scratch, uint32_t absRowBase,
                                    uint32_t kvColStart, int32_t qLen, int32_t kvLen, int32_t windowLeft,
                                    int32_t windowRight, float scale, float softcap, uint32_t subRows,
                                    uint32_t activeRows, uint32_t kvTile, uint32_t kvGroups, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t subCnt = subRows;
    MaskReg mSub = UpdateMask<float>(subCnt);
    uint32_t active = activeRows;
    MaskReg mActive = UpdateMask<float>(active);
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchGroupAmax);

    // Per-lane token index inside the batch (physical fused rows wrap modulo
    // rowsPerHead, matching the old scalar fusedTok counter).
    RegTensor<int32_t> token;
    Arange<int32_t>(token, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        if (rowsPerHead == 1U) {
            Duplicate(token, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> divisor;
            RegTensor<int32_t> quotient;
            RegTensor<int32_t> product;
            Duplicate(divisor, static_cast<int32_t>(rowsPerHead), full);
            Div(quotient, token, divisor, full);
            Mul(product, quotient, divisor, full);
            Sub(token, token, product, full);
        }
        // Padding rows past qLen inside the fused tile are inactive for every
        // column, exactly like rows past activeRows in the unfused path.
        MaskReg mTokValid;
        Compares<int32_t, AscendC::CMPMODE::LT>(mTokValid, token, qLen, full);
        And(mActive, mActive, mTokValid, full);
    }

    RegTensor<float> maskValueReg;
    Duplicate(maskValueReg, FaMx::kMaskValue, full);

    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    // ── Pass 1: scale (+ softcap) + mask + lane-wise running max ───────────
    // Eight independent max chains hide the vector ALU latency; a single
    // 128-deep dependent chain left the pipe stalled on every tile.
    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
    Duplicate(t0, kNegInf, full);
    Duplicate(t1, kNegInf, full);
    Duplicate(t2, kNegInf, full);
    Duplicate(t3, kNegInf, full);
    Duplicate(t4, kNegInf, full);
    Duplicate(t5, kNegInf, full);
    Duplicate(t6, kNegInf, full);
    Duplicate(t7, kNegInf, full);
#define MX_P1_STEP(KOFF, ACC)                                                                                          \
    do {                                                                                                               \
        const uint32_t k_ = kb + (KOFF);                                                                               \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        Muls(sv_, sv_, scale, full);                                                                                   \
        if constexpr (kSoftcap) {                                                                                      \
            RegTensor<float> e_;                                                                                       \
            RegTensor<float> den_;                                                                                     \
            Mins(sv_, sv_, 17.6f, full);                                                                               \
            Exp(e_, sv_, full);                                                                                        \
            Adds(den_, e_, 1.0f, full);                                                                                \
            Adds(e_, e_, -1.0f, full);                                                                                 \
            Muls(e_, e_, softcap, full);                                                                               \
            Div(sv_, e_, den_, full);                                                                                  \
        }                                                                                                              \
        if constexpr (kMaskMode != 0U) {                                                                               \
            const int32_t colAbs_ = colStartI + static_cast<int32_t>(k_);                                              \
            MaskReg vis_;                                                                                              \
            if constexpr (kMaskMode == 1U) {                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(vis_, token, colAbs_ - centerBase, full);                      \
            } else {                                                                                                   \
                const int32_t thrLoRaw_ = colAbs_ - centerBase - hiLimit;                                              \
                const int32_t thrHiRaw_ = colAbs_ - centerBase + loLimit;                                              \
                const int32_t thrLo_ = (colAbs_ > kvLast) ? 1 : thrLoRaw_;                                             \
                const int32_t thrHi_ = (colAbs_ > kvLast) ? 0 : thrHiRaw_;                                             \
                MaskReg ge_;                                                                                           \
                MaskReg le_;                                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(ge_, token, thrLo_, full);                                     \
                Compares<int32_t, AscendC::CMPMODE::LE>(le_, token, thrHi_, full);                                     \
                And(vis_, ge_, le_, full);                                                                             \
            }                                                                                                          \
            And(vis_, vis_, mActive, full);                                                                            \
            Select(sv_, sv_, maskValueReg, vis_);                                                                      \
        } else {                                                                                                       \
            Select(sv_, sv_, maskValueReg, mActive);                                                                   \
        }                                                                                                              \
        StoreAlign(sRow_, sv_, mSub);                                                                                  \
        Max(ACC, ACC, sv_, full);                                                                                      \
    } while (0)
    for (uint32_t kb = 0U; kb < kvTile; kb += 8U) {
        MX_P1_STEP(0U, t0);
        MX_P1_STEP(1U, t1);
        MX_P1_STEP(2U, t2);
        MX_P1_STEP(3U, t3);
        MX_P1_STEP(4U, t4);
        MX_P1_STEP(5U, t5);
        MX_P1_STEP(6U, t6);
        MX_P1_STEP(7U, t7);
    }
#undef MX_P1_STEP
    Max(t0, t0, t1, full);
    Max(t2, t2, t3, full);
    Max(t4, t4, t5, full);
    Max(t6, t6, t7, full);
    Max(t0, t0, t2, full);
    Max(t4, t4, t6, full);
    RegTensor<float> tileMax;
    Max(tileMax, t0, t4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ── Pass 2: p = exp(s - m_new), lane-wise row sum and group amax ───────
    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);
#define MX_P2_STEP(KOFF, SUMACC, GACC)                                                                                 \
    do {                                                                                                               \
        const uint32_t k_ = g * 32U + kb + (KOFF);                                                                     \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        RegTensor<float> pv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        ExpSub(pv_, sv_, newMaxReg, full);                                                                             \
        StoreAlign(sRow_, pv_, mSub);                                                                                  \
        Add(SUMACC, SUMACC, pv_, full);                                                                                \
        Max(GACC, GACC, pv_, full);                                                                                    \
    } while (0)
    for (uint32_t g = 0U; g < kvGroups; ++g) {
        RegTensor<float> gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7;
        Duplicate(gm0, 0.0f, full);
        Duplicate(gm1, 0.0f, full);
        Duplicate(gm2, 0.0f, full);
        Duplicate(gm3, 0.0f, full);
        Duplicate(gm4, 0.0f, full);
        Duplicate(gm5, 0.0f, full);
        Duplicate(gm6, 0.0f, full);
        Duplicate(gm7, 0.0f, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            MX_P2_STEP(0U, sum0, gm0);
            MX_P2_STEP(1U, sum1, gm1);
            MX_P2_STEP(2U, sum2, gm2);
            MX_P2_STEP(3U, sum3, gm3);
            MX_P2_STEP(4U, sum4, gm4);
            MX_P2_STEP(5U, sum5, gm5);
            MX_P2_STEP(6U, sum6, gm6);
            MX_P2_STEP(7U, sum7, gm7);
        }
        Max(gm0, gm0, gm1, full);
        Max(gm2, gm2, gm3, full);
        Max(gm4, gm4, gm5, full);
        Max(gm6, gm6, gm7, full);
        Max(gm0, gm0, gm2, full);
        Max(gm4, gm4, gm6, full);
        Max(gm0, gm0, gm4, full);
        StoreAlign(groupAmax + g * 64U, gm0, full);
    }
#undef MX_P2_STEP
    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);
}

// Two-pass Pass 1: scale -> softcap -> mask -> lane-wise running max. S is
// read but never rewritten (Pass 2 recomputes raw S), and rowSum / alpha are
// not touched. The reduction order matches the first pass of MxSoftmaxVf.
template <bool kSoftcap, uint32_t kMaskMode>
__simd_vf__ inline void MxRowMaxVf(__ubuf__ float* sStage, __ubuf__ float* rowMax, uint32_t absRowBase,
                                   uint32_t kvColStart, int32_t qLen, int32_t kvLen, int32_t windowLeft,
                                   int32_t windowRight, float scale, float softcap, uint32_t subRows,
                                   uint32_t activeRows, uint32_t kvTile, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t active = activeRows;
    MaskReg mActive = UpdateMask<float>(active);

    RegTensor<int32_t> token;
    Arange<int32_t>(token, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        if (rowsPerHead == 1U) {
            Duplicate(token, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> divisor;
            RegTensor<int32_t> quotient;
            RegTensor<int32_t> product;
            Duplicate(divisor, static_cast<int32_t>(rowsPerHead), full);
            Div(quotient, token, divisor, full);
            Mul(product, quotient, divisor, full);
            Sub(token, token, product, full);
        }
        MaskReg mTokValid;
        Compares<int32_t, AscendC::CMPMODE::LT>(mTokValid, token, qLen, full);
        And(mActive, mActive, mTokValid, full);
    }

    RegTensor<float> maskValueReg;
    Duplicate(maskValueReg, FaMx::kMaskValue, full);

    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
    Duplicate(t0, kNegInf, full);
    Duplicate(t1, kNegInf, full);
    Duplicate(t2, kNegInf, full);
    Duplicate(t3, kNegInf, full);
    Duplicate(t4, kNegInf, full);
    Duplicate(t5, kNegInf, full);
    Duplicate(t6, kNegInf, full);
    Duplicate(t7, kNegInf, full);
#define MX_RM_STEP(KOFF, ACC)                                                                                          \
    do {                                                                                                               \
        const uint32_t k_ = kb + (KOFF);                                                                               \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        Muls(sv_, sv_, scale, full);                                                                                   \
        if constexpr (kSoftcap) {                                                                                      \
            RegTensor<float> e_;                                                                                       \
            RegTensor<float> den_;                                                                                     \
            Mins(sv_, sv_, 17.6f, full);                                                                               \
            Exp(e_, sv_, full);                                                                                        \
            Adds(den_, e_, 1.0f, full);                                                                                \
            Adds(e_, e_, -1.0f, full);                                                                                 \
            Muls(e_, e_, softcap, full);                                                                               \
            Div(sv_, e_, den_, full);                                                                                  \
        }                                                                                                              \
        if constexpr (kMaskMode != 0U) {                                                                               \
            const int32_t colAbs_ = colStartI + static_cast<int32_t>(k_);                                              \
            MaskReg vis_;                                                                                              \
            if constexpr (kMaskMode == 1U) {                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(vis_, token, colAbs_ - centerBase, full);                      \
            } else {                                                                                                   \
                const int32_t thrLoRaw_ = colAbs_ - centerBase - hiLimit;                                              \
                const int32_t thrHiRaw_ = colAbs_ - centerBase + loLimit;                                              \
                const int32_t thrLo_ = (colAbs_ > kvLast) ? 1 : thrLoRaw_;                                             \
                const int32_t thrHi_ = (colAbs_ > kvLast) ? 0 : thrHiRaw_;                                             \
                MaskReg ge_;                                                                                           \
                MaskReg le_;                                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(ge_, token, thrLo_, full);                                     \
                Compares<int32_t, AscendC::CMPMODE::LE>(le_, token, thrHi_, full);                                     \
                And(vis_, ge_, le_, full);                                                                             \
            }                                                                                                          \
            And(vis_, vis_, mActive, full);                                                                            \
            Select(sv_, sv_, maskValueReg, vis_);                                                                      \
        } else {                                                                                                       \
            Select(sv_, sv_, maskValueReg, mActive);                                                                   \
        }                                                                                                              \
        Max(ACC, ACC, sv_, full);                                                                                      \
    } while (0)
    for (uint32_t kb = 0U; kb < kvTile; kb += 8U) {
        MX_RM_STEP(0U, t0);
        MX_RM_STEP(1U, t1);
        MX_RM_STEP(2U, t2);
        MX_RM_STEP(3U, t3);
        MX_RM_STEP(4U, t4);
        MX_RM_STEP(5U, t5);
        MX_RM_STEP(6U, t6);
        MX_RM_STEP(7U, t7);
    }
#undef MX_RM_STEP
    Max(t0, t0, t1, full);
    Max(t2, t2, t3, full);
    Max(t4, t4, t5, full);
    Max(t6, t6, t7, full);
    Max(t0, t0, t2, full);
    Max(t4, t4, t6, full);
    RegTensor<float> tileMax;
    Max(tileMax, t0, t4, full);

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
}

// Two-pass Pass 2: with the task-wide fixed row max already in rowMax, turn
// raw S into p = exp(scale*S (+softcap) masked - fixedMax), write p back into
// sStage for the dynamic quantizer, accumulate rowSum without any rescale, and
// store the per-group p amax for the quantizer.
template <bool kSoftcap, uint32_t kMaskMode>
__simd_vf__ inline void MxFixedMaxSoftmaxVf(__ubuf__ float* sStage, __ubuf__ float* rowMax, __ubuf__ float* rowSum,
                                            __ubuf__ uint8_t* scratch, uint32_t absRowBase, uint32_t kvColStart,
                                            int32_t qLen, int32_t kvLen, int32_t windowLeft, int32_t windowRight,
                                            float scale, float softcap, uint32_t subRows, uint32_t activeRows,
                                            uint32_t kvTile, uint32_t kvGroups, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t subCnt = subRows;
    MaskReg mSub = UpdateMask<float>(subCnt);
    uint32_t active = activeRows;
    MaskReg mActive = UpdateMask<float>(active);
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchGroupAmax);

    RegTensor<int32_t> token;
    Arange<int32_t>(token, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        if (rowsPerHead == 1U) {
            Duplicate(token, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> divisor;
            RegTensor<int32_t> quotient;
            RegTensor<int32_t> product;
            Duplicate(divisor, static_cast<int32_t>(rowsPerHead), full);
            Div(quotient, token, divisor, full);
            Mul(product, quotient, divisor, full);
            Sub(token, token, product, full);
        }
        MaskReg mTokValid;
        Compares<int32_t, AscendC::CMPMODE::LT>(mTokValid, token, qLen, full);
        And(mActive, mActive, mTokValid, full);
    }

    RegTensor<float> maskValueReg;
    Duplicate(maskValueReg, FaMx::kMaskValue, full);

    RegTensor<float> fixedMax;
    RegTensor<float> initMax;
    Duplicate(initMax, FaMx::kRowMaxInit, full);
    LoadAlign(fixedMax, rowMax);
    Select(fixedMax, fixedMax, initMax, mActive);

    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);
#define MX_FM_STEP(KOFF, SUMACC, GACC)                                                                                 \
    do {                                                                                                               \
        const uint32_t k_ = g * 32U + kb + (KOFF);                                                                     \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        RegTensor<float> pv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        Muls(sv_, sv_, scale, full);                                                                                   \
        if constexpr (kSoftcap) {                                                                                      \
            RegTensor<float> e_;                                                                                       \
            RegTensor<float> den_;                                                                                     \
            Mins(sv_, sv_, 17.6f, full);                                                                               \
            Exp(e_, sv_, full);                                                                                        \
            Adds(den_, e_, 1.0f, full);                                                                                \
            Adds(e_, e_, -1.0f, full);                                                                                 \
            Muls(e_, e_, softcap, full);                                                                               \
            Div(sv_, e_, den_, full);                                                                                  \
        }                                                                                                              \
        if constexpr (kMaskMode != 0U) {                                                                               \
            const int32_t colAbs_ = colStartI + static_cast<int32_t>(k_);                                              \
            MaskReg vis_;                                                                                              \
            if constexpr (kMaskMode == 1U) {                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(vis_, token, colAbs_ - centerBase, full);                      \
            } else {                                                                                                   \
                const int32_t thrLoRaw_ = colAbs_ - centerBase - hiLimit;                                              \
                const int32_t thrHiRaw_ = colAbs_ - centerBase + loLimit;                                              \
                const int32_t thrLo_ = (colAbs_ > kvLast) ? 1 : thrLoRaw_;                                             \
                const int32_t thrHi_ = (colAbs_ > kvLast) ? 0 : thrHiRaw_;                                             \
                MaskReg ge_;                                                                                           \
                MaskReg le_;                                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(ge_, token, thrLo_, full);                                     \
                Compares<int32_t, AscendC::CMPMODE::LE>(le_, token, thrHi_, full);                                     \
                And(vis_, ge_, le_, full);                                                                             \
            }                                                                                                          \
            And(vis_, vis_, mActive, full);                                                                            \
            Select(sv_, sv_, maskValueReg, vis_);                                                                      \
        } else {                                                                                                       \
            Select(sv_, sv_, maskValueReg, mActive);                                                                   \
        }                                                                                                              \
        ExpSub(pv_, sv_, fixedMax, full);                                                                              \
        StoreAlign(sRow_, pv_, mSub);                                                                                  \
        Add(SUMACC, SUMACC, pv_, full);                                                                                \
        Max(GACC, GACC, pv_, full);                                                                                    \
    } while (0)
    for (uint32_t g = 0U; g < kvGroups; ++g) {
        RegTensor<float> gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7;
        Duplicate(gm0, 0.0f, full);
        Duplicate(gm1, 0.0f, full);
        Duplicate(gm2, 0.0f, full);
        Duplicate(gm3, 0.0f, full);
        Duplicate(gm4, 0.0f, full);
        Duplicate(gm5, 0.0f, full);
        Duplicate(gm6, 0.0f, full);
        Duplicate(gm7, 0.0f, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            MX_FM_STEP(0U, sum0, gm0);
            MX_FM_STEP(1U, sum1, gm1);
            MX_FM_STEP(2U, sum2, gm2);
            MX_FM_STEP(3U, sum3, gm3);
            MX_FM_STEP(4U, sum4, gm4);
            MX_FM_STEP(5U, sum5, gm5);
            MX_FM_STEP(6U, sum6, gm6);
            MX_FM_STEP(7U, sum7, gm7);
        }
        Max(gm0, gm0, gm1, full);
        Max(gm2, gm2, gm3, full);
        Max(gm4, gm4, gm5, full);
        Max(gm6, gm6, gm7, full);
        Max(gm0, gm0, gm2, full);
        Max(gm4, gm4, gm6, full);
        Max(gm0, gm0, gm4, full);
        StoreAlign(groupAmax + g * 64U, gm0, full);
    }
#undef MX_FM_STEP
    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldSum;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    Add(newSumReg, oldSum, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);
}

// Transposed dynamic per-32 E8M0 quantization of p = exp(s - m_new).
//
// Each group g owns 32 kv positions for all subRows rows (kvGroups in {4, 8}).
// The group amax is already in scratch from MxSoftmaxVf; Phase B computes the
// scale byte and reciprocal per lane (row) exactly like the gate row-major
// quantizer, writing the raw scale bytes to tempScale[g][row] (packed 4 bytes
// per 32-bit lane). Phase C multiplies the four kv rows of each 4-column
// slice, RNE-casts to E4M3FN into byte lanes ZERO..THREE, ORs them into one
// 256 B register and scatters via vsstb into the single per-group tempP slot.
// A byte Gather then turns tempP into the L1P zN block layout p_[g][row][32],
// reusing tempP for the next group after the VEC_LOAD -> VEC_STORE barrier.
// The scale bytes are gathered into zZ: one gather for kvGroups = 4, or four
// per-fractal gathers (two 64 B halves each) for kvGroups = 8.
__simd_vf__ inline void MxQuantizeVf(__ubuf__ float* sStage, __ubuf__ uint8_t* p, __ubuf__ uint8_t* pScale,
                                     __ubuf__ uint8_t* scratch, uint32_t subRows, uint32_t kvGroups)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitTwo = {
        RegLayout::TWO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitThree = {
        RegLayout::THREE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchGroupAmax);
    __ubuf__ uint8_t* tempScale = scratch + kMxScratchTempScale;
    __ubuf__ uint8_t* tempP = scratch + kMxScratchTempP;

    RegTensor<uint32_t> maskFF;
    RegTensor<uint32_t> maskMant;
    Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
    Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
    RegTensor<int32_t> oneI;
    RegTensor<int32_t> zeroI;
    RegTensor<int32_t> c127;
    Duplicate(oneI, static_cast<int32_t>(1), full);
    Duplicate(zeroI, static_cast<int32_t>(0), full);
    Duplicate(c127, static_cast<int32_t>(127), full);

    for (uint32_t g = 0U; g < kvGroups; ++g) {
        // Phase B: group exponent / scale byte / reciprocal per lane.
        RegTensor<float> amaxReg;
        LoadAlign(amaxReg, groupAmax + g * 64U);
        MaskReg posMask;
        Compares<float, AscendC::CMPMODE::GT>(posMask, amaxReg, 0.0f, full);
        RegTensor<uint32_t> expU;
        RegTensor<uint32_t> mantU;
        ShiftRights(expU, (RegTensor<uint32_t>&)amaxReg, static_cast<int16_t>(23), full);
        And(expU, expU, maskFF, full);
        And(mantU, (RegTensor<uint32_t>&)amaxReg, maskMant, full);
        MaskReg incMask;
        Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);
        RegTensor<int32_t> expI;
        Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
        RegTensor<int32_t> incI;
        Select(incI, oneI, zeroI, incMask);
        Add(expI, expI, incI, full);
        Maxs(expI, expI, -127, full);
        Mins(expI, expI, 127, full);
        Select(expI, expI, zeroI, posMask);

        RegTensor<int32_t> byteI;
        Adds(byteI, expI, 127, full);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(tempScale + g * 64U, (RegTensor<uint8_t>&)byteI, fullB8);

        RegTensor<int32_t> recipI;
        RegTensor<uint32_t> recipU;
        Sub(recipI, c127, expI, full);
        ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
        RegTensor<float>& recipVec = (RegTensor<float>&)recipU;

        // Phase C: scale each 4-column slice, cast into the four byte lanes,
        // and vsstb the 8-row blocks into tempP with a 256 B block stride.
        // Four independent loads/muls/casts expose the full pipeline depth.
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t base = (g * 32U + j * 4U) * subRows;
            RegTensor<float> x0, x1, x2, x3;
            RegTensor<float> sc0, sc1, sc2, sc3;
            RegTensor<float8_e4m3_t> q0, q1, q2, q3, qPack;
            LoadAlign(x0, sStage + base);
            LoadAlign(x1, sStage + base + subRows);
            LoadAlign(x2, sStage + base + 2U * subRows);
            LoadAlign(x3, sStage + base + 3U * subRows);
            Mul(sc0, x0, recipVec, full);
            Mul(sc1, x1, recipVec, full);
            Mul(sc2, x2, recipVec, full);
            Mul(sc3, x3, recipVec, full);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack, sc0, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, sc1, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, sc2, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, sc3, full);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + j * 32U, (RegTensor<uint8_t>&)qPack, 8U, fullB8);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        const uint32_t blocks = subRows / 8U;
        RegTensor<uint8_t> pIndex;
        LoadAlign(pIndex, scratch + kMxScratchPGather);
        for (uint32_t b = 0U; b < blocks; ++b) {
            RegTensor<uint8_t> src;
            RegTensor<uint8_t> out;
            LoadAlign(src, tempP + b * 256U);
            Gather(out, src, pIndex);
            StoreAlign<uint8_t>(p + g * subRows * 32U + b * 256U, out, fullB8);
        }
        if (g + 1U < kvGroups) {
            LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
        }
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if (kvGroups == 4U) {
        RegTensor<uint8_t> scaleIndex;
        RegTensor<uint8_t> scaleSrc;
        RegTensor<uint8_t> scaleOut;
        LoadAlign(scaleSrc, tempScale);
        LoadAlign(scaleIndex, scratch + kMxScratchScaleGather);
        Gather(scaleOut, scaleSrc, scaleIndex);
        uint32_t scaleBytes = subRows * 4U;
        MaskReg mScale = UpdateMask<uint8_t>(scaleBytes);
        StoreAlign<uint8_t>(pScale, scaleOut, mScale);
    } else {
        const uint32_t fractals = (subRows + 15U) / 16U;
        uint32_t halfBytes = 64U;
        MaskReg mHalf = UpdateMask<uint8_t>(halfBytes);
        for (uint32_t f = 0U; f < fractals; ++f) {
            for (uint32_t h = 0U; h < 2U; ++h) {
                RegTensor<uint8_t> scaleIndex;
                RegTensor<uint8_t> scaleSrc;
                RegTensor<uint8_t> scaleOut;
                LoadAlign(scaleSrc, tempScale + h * 256U);
                LoadAlign(scaleIndex, scratch + kMxScratchScaleGather8 + f * 256U);
                Gather(scaleOut, scaleSrc, scaleIndex);
                StoreAlign<uint8_t>(pScale + f * 128U + h * 64U, scaleOut, mHalf);
            }
        }
    }
}

// Fused full-tile softmax + dynamic per-32 E8M0 quantization.
//
// Preconditions: no softcap, every column of the tile is visible, and all
// subRows lanes are active. Under those conditions softmax does not need to
// rewrite S: Pass 1 reduces each group's raw max (scale is applied once to the
// group maxima), the per-group p maxima / scales / reciprocals follow from
// exp(groupMax*scale - newMax), and Pass 2 computes p = exp(s*scale - newMax)
// directly into the FP8 E4M3FN zN staging while accumulating the row sum.
// This removes the S store/reload round trip and the separate quantize pass.
//
// kKvGroups is the number of 32-wide KV groups (4 for kvTile=128, 8 for 256).
// The packing tempP is a single 2048 B slot reused group by group; the
// VEC_STORE -> VEC_LOAD / VEC_LOAD -> VEC_STORE barriers order its reuse.
template <uint32_t kSubRows, uint32_t kKvGroups>
__simd_vf__ inline void MxSoftmaxQuantFusedFullVf(__ubuf__ float* sStage, __ubuf__ float* rowMax,
                                                  __ubuf__ float* rowSum, __ubuf__ float* alphaUb, __ubuf__ uint8_t* p,
                                                  __ubuf__ uint8_t* pScale, __ubuf__ uint8_t* scratch, float scale,
                                                  uint32_t activeRows)
{
    static_assert(kSubRows % 16U == 0U, "fused VF subRows must be a multiple of 16");
    static_assert(kKvGroups == 4U || kKvGroups == 8U, "fused VF supports kvGroups 4 or 8");
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitTwo = {
        RegLayout::TWO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitThree = {
        RegLayout::THREE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t rowCnt = kSubRows;
    MaskReg mSub = UpdateMask<float>(rowCnt);
    uint32_t activeCnt = activeRows;
    MaskReg mActive = UpdateMask<float>(activeCnt);
    (void)mSub;
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchGroupAmax);
    __ubuf__ uint8_t* tempScale = scratch + kMxScratchTempScale;
    constexpr uint32_t kTempPStride = kKvGroups == 4U ? 2048U : 0U;
    __ubuf__ uint8_t* tempPBase = scratch + (kKvGroups == 4U ? kMxScratchTempP4 : kMxScratchTempP);

    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> tileMax;
    Duplicate(tileMax, kNegInf, full);
    for (uint32_t g = 0U; g < kKvGroups; ++g) {
        RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
        Duplicate(t0, kNegInf, full);
        Duplicate(t1, kNegInf, full);
        Duplicate(t2, kNegInf, full);
        Duplicate(t3, kNegInf, full);
        Duplicate(t4, kNegInf, full);
        Duplicate(t5, kNegInf, full);
        Duplicate(t6, kNegInf, full);
        Duplicate(t7, kNegInf, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            const uint32_t k0 = (g * 32U + kb) * kSubRows;
            RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
            LoadAlign(v0, sStage + k0);
            LoadAlign(v1, sStage + k0 + kSubRows);
            LoadAlign(v2, sStage + k0 + 2U * kSubRows);
            LoadAlign(v3, sStage + k0 + 3U * kSubRows);
            LoadAlign(v4, sStage + k0 + 4U * kSubRows);
            LoadAlign(v5, sStage + k0 + 5U * kSubRows);
            LoadAlign(v6, sStage + k0 + 6U * kSubRows);
            LoadAlign(v7, sStage + k0 + 7U * kSubRows);
            Max(t0, t0, v0, full);
            Max(t1, t1, v1, full);
            Max(t2, t2, v2, full);
            Max(t3, t3, v3, full);
            Max(t4, t4, v4, full);
            Max(t5, t5, v5, full);
            Max(t6, t6, v6, full);
            Max(t7, t7, v7, full);
        }
        Max(t0, t0, t1, full);
        Max(t2, t2, t3, full);
        Max(t4, t4, t5, full);
        Max(t6, t6, t7, full);
        Max(t0, t0, t2, full);
        Max(t4, t4, t6, full);
        Max(t0, t0, t4, full);
        Muls(t0, t0, scale, full);
        StoreAlign(groupAmax + g * 64U, t0, full);
        Max(tileMax, tileMax, t0, full);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    RegTensor<float> zeroF;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    // Padded lanes in a partial sub-core (activeRows < kSubRows) are not
    // masked in the fused full-tile path; keep their running max finite so
    // the per-group exp below cannot produce NaN.
    Duplicate(zeroF, 0.0f, full);
    Select(newMaxReg, newMaxReg, zeroF, mActive);
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);

    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);

    RegTensor<uint8_t> pIndex;
    LoadAlign(pIndex, scratch + kMxScratchPGather);
    constexpr uint32_t kBlocks = kSubRows / 8U;
    for (uint32_t g = 0U; g < kKvGroups; ++g) {
        RegTensor<float> recipVec;
        {
            RegTensor<float> amaxReg;
            LoadAlign(amaxReg, groupAmax + g * 64U);
            RegTensor<float> amaxP;
            ExpSub(amaxP, amaxReg, newMaxReg, full);
            RegTensor<uint32_t> maskFF;
            RegTensor<uint32_t> maskMant;
            Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
            Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
            RegTensor<int32_t> oneI;
            RegTensor<int32_t> zeroI;
            RegTensor<int32_t> c127;
            Duplicate(oneI, static_cast<int32_t>(1), full);
            Duplicate(zeroI, static_cast<int32_t>(0), full);
            Duplicate(c127, static_cast<int32_t>(127), full);
            MaskReg posMask;
            Compares<float, AscendC::CMPMODE::GT>(posMask, amaxP, 0.0f, full);
            RegTensor<uint32_t> expU;
            RegTensor<uint32_t> mantU;
            ShiftRights(expU, (RegTensor<uint32_t>&)amaxP, static_cast<int16_t>(23), full);
            And(expU, expU, maskFF, full);
            And(mantU, (RegTensor<uint32_t>&)amaxP, maskMant, full);
            MaskReg incMask;
            Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);
            RegTensor<int32_t> expI;
            Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
            RegTensor<int32_t> incI;
            Select(incI, oneI, zeroI, incMask);
            Add(expI, expI, incI, full);
            Maxs(expI, expI, -127, full);
            Mins(expI, expI, 127, full);
            Select(expI, expI, zeroI, posMask);
            // Padded / inactive lanes carry no live probability; pin their
            // E8M0 scale byte to 127 (E8M0_ONE) like the masked general path.
            Select(expI, expI, zeroI, mActive);
            RegTensor<int32_t> byteI;
            Adds(byteI, expI, 127, full);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(tempScale + g * 64U, (RegTensor<uint8_t>&)byteI, fullB8);
            RegTensor<int32_t> recipI;
            RegTensor<uint32_t> recipU;
            Sub(recipI, c127, expI, full);
            ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
            recipVec = (RegTensor<float>&)recipU;
        }
        __ubuf__ uint8_t* tempP = tempPBase + g * kTempPStride;
        for (uint32_t j = 0U; j < 8U; j += 2U) {
            const uint32_t base0 = (g * 32U + j * 4U) * kSubRows;
            const uint32_t base1 = base0 + 4U * kSubRows;
            RegTensor<float> x0, x1, x2, x3, x4, x5, x6, x7;
            RegTensor<float8_e4m3_t> q0, q1, q2, q3, qPack0, qPack1;
            LoadAlign(x0, sStage + base0);
            LoadAlign(x1, sStage + base0 + kSubRows);
            LoadAlign(x2, sStage + base0 + 2U * kSubRows);
            LoadAlign(x3, sStage + base0 + 3U * kSubRows);
            LoadAlign(x4, sStage + base1);
            LoadAlign(x5, sStage + base1 + kSubRows);
            LoadAlign(x6, sStage + base1 + 2U * kSubRows);
            LoadAlign(x7, sStage + base1 + 3U * kSubRows);
            Muls(x0, x0, scale, full);
            Muls(x1, x1, scale, full);
            Muls(x2, x2, scale, full);
            Muls(x3, x3, scale, full);
            Muls(x4, x4, scale, full);
            Muls(x5, x5, scale, full);
            Muls(x6, x6, scale, full);
            Muls(x7, x7, scale, full);
            ExpSub(x0, x0, newMaxReg, full);
            ExpSub(x1, x1, newMaxReg, full);
            ExpSub(x2, x2, newMaxReg, full);
            ExpSub(x3, x3, newMaxReg, full);
            ExpSub(x4, x4, newMaxReg, full);
            ExpSub(x5, x5, newMaxReg, full);
            ExpSub(x6, x6, newMaxReg, full);
            ExpSub(x7, x7, newMaxReg, full);
            Add(sum0, sum0, x0, full);
            Add(sum1, sum1, x1, full);
            Add(sum2, sum2, x2, full);
            Add(sum3, sum3, x3, full);
            Add(sum4, sum4, x4, full);
            Add(sum5, sum5, x5, full);
            Add(sum6, sum6, x6, full);
            Add(sum7, sum7, x7, full);
            Mul(x0, x0, recipVec, full);
            Mul(x1, x1, recipVec, full);
            Mul(x2, x2, recipVec, full);
            Mul(x3, x3, recipVec, full);
            Mul(x4, x4, recipVec, full);
            Mul(x5, x5, recipVec, full);
            Mul(x6, x6, recipVec, full);
            Mul(x7, x7, recipVec, full);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack0, x0, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x1, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x2, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x3, full);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + j * 32U, (RegTensor<uint8_t>&)qPack0, 8U,
                                                               fullB8);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack1, x4, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x5, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x6, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x7, full);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + (j + 1U) * 32U, (RegTensor<uint8_t>&)qPack1, 8U,
                                                               fullB8);
        }
        if constexpr (kKvGroups != 4U) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint32_t b = 0U; b < kBlocks; ++b) {
                RegTensor<uint8_t> src;
                RegTensor<uint8_t> out;
                LoadAlign(src, tempP + b * 256U);
                Gather(out, src, pIndex);
                StoreAlign<uint8_t>(p + g * kSubRows * 32U + b * 256U, out, fullB8);
            }
            if (g + 1U < kKvGroups) {
                LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
            }
        }
    }
    if constexpr (kKvGroups == 4U) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint32_t g = 0U; g < kKvGroups; ++g) {
            __ubuf__ uint8_t* tempP = tempPBase + g * kTempPStride;
            for (uint32_t b = 0U; b < kBlocks; ++b) {
                RegTensor<uint8_t> src;
                RegTensor<uint8_t> out;
                LoadAlign(src, tempP + b * 256U);
                Gather(out, src, pIndex);
                StoreAlign<uint8_t>(p + g * kSubRows * 32U + b * 256U, out, fullB8);
            }
        }
    }

    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> oldSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);

    if constexpr (kKvGroups == 4U) {
        RegTensor<uint8_t> scaleIndex;
        RegTensor<uint8_t> scaleSrc;
        RegTensor<uint8_t> scaleOut;
        LoadAlign(scaleSrc, tempScale);
        LoadAlign(scaleIndex, scratch + kMxScratchScaleGather);
        Gather(scaleOut, scaleSrc, scaleIndex);
        uint32_t scaleBytes = kSubRows * 4U;
        MaskReg mScale = UpdateMask<uint8_t>(scaleBytes);
        StoreAlign<uint8_t>(pScale, scaleOut, mScale);
    } else {
        constexpr uint32_t kFractals = (kSubRows + 15U) / 16U;
        uint32_t halfBytes = 64U;
        MaskReg mHalf = UpdateMask<uint8_t>(halfBytes);
        for (uint32_t f = 0U; f < kFractals; ++f) {
            for (uint32_t h = 0U; h < 2U; ++h) {
                RegTensor<uint8_t> scaleIndex;
                RegTensor<uint8_t> scaleSrc;
                RegTensor<uint8_t> scaleOut;
                LoadAlign(scaleSrc, tempScale + h * 256U);
                LoadAlign(scaleIndex, scratch + kMxScratchScaleGather8 + f * 256U);
                Gather(scaleOut, scaleSrc, scaleIndex);
                StoreAlign<uint8_t>(pScale + f * 128U + h * 64U, scaleOut, mHalf);
            }
        }
    }
}

// A sub-core with no live query rows in this task still has to hand the AIC
// a well-formed P tile: P data zero, P-scale bytes E8M0_ONE (127). Its Softmax
// / Quantize work is skipped, so seed the two staging buffers once per task
// and keep the fill across every KV tile.
__simd_vf__ inline void MxFillEmptySubcoreVf(__ubuf__ uint8_t* p, __ubuf__ uint8_t* pScale, uint32_t subRows,
                                             uint32_t kvTile, uint32_t kvGroups)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<int32_t> zeroI;
    RegTensor<int32_t> oneI;
    Duplicate(zeroI, static_cast<int32_t>(0), full);
    Duplicate(oneI, static_cast<int32_t>(0x7F7F7F7F), full);
    const uint32_t pBytes = subRows * kvTile;
    for (uint32_t off = 0U; off < pBytes; off += 256U) {
        StoreAlign<uint8_t>(p + off, (RegTensor<uint8_t>&)zeroI, fullB8);
    }
    const uint32_t scaleBytes = subRows * kvGroups;
    for (uint32_t off = 0U; off < scaleBytes; off += 256U) {
        uint32_t rem = (scaleBytes - off) < 256U ? (scaleBytes - off) : 256U;
        MaskReg m = UpdateMask<uint8_t>(rem);
        StoreAlign<uint8_t>(pScale + off, (RegTensor<uint8_t>&)oneI, m);
    }
}

// ─── Round 6 legacy VF bodies (kvTile = 128, kvGroups = 4) ──────────────────
// These are the pre-P1-2 fixed-group bodies used whenever the device selects
// the staged UB plan (D128 prefill / original geometries). The fused body
// keeps the inactive-lane selects for partial sub-cores; the general body is
// identical to Round 6.

template <bool kSoftcap, uint32_t kMaskMode>
__simd_vf__ inline void MxSoftmaxVfLegacy(__ubuf__ float* sStage, __ubuf__ float* rowMax, __ubuf__ float* rowSum,
                                    __ubuf__ float* alphaUb, __ubuf__ uint8_t* scratch, uint32_t absRowBase,
                                    uint32_t kvColStart, int32_t qLen, int32_t kvLen, int32_t windowLeft,
                                    int32_t windowRight, float scale, float softcap, uint32_t subRows,
                                    uint32_t activeRows, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t subCnt = subRows;
    MaskReg mSub = UpdateMask<float>(subCnt);
    uint32_t active = activeRows;
    MaskReg mActive = UpdateMask<float>(active);
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchLegacyGroupAmax);

    // Per-lane token index inside the batch (physical fused rows wrap modulo
    // rowsPerHead, matching the old scalar fusedTok counter).
    RegTensor<int32_t> token;
    Arange<int32_t>(token, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        if (rowsPerHead == 1U) {
            Duplicate(token, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> divisor;
            RegTensor<int32_t> quotient;
            RegTensor<int32_t> product;
            Duplicate(divisor, static_cast<int32_t>(rowsPerHead), full);
            Div(quotient, token, divisor, full);
            Mul(product, quotient, divisor, full);
            Sub(token, token, product, full);
        }
        // Padding rows past qLen inside the fused tile are inactive for every
        // column, exactly like rows past activeRows in the unfused path.
        MaskReg mTokValid;
        Compares<int32_t, AscendC::CMPMODE::LT>(mTokValid, token, qLen, full);
        And(mActive, mActive, mTokValid, full);
    }

    RegTensor<float> maskValueReg;
    Duplicate(maskValueReg, FaMx::kMaskValue, full);

    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    // ── Pass 1: scale (+ softcap) + mask + lane-wise running max ───────────
    // Eight independent max chains hide the vector ALU latency; a single
    // 128-deep dependent chain left the pipe stalled on every tile.
    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
    Duplicate(t0, kNegInf, full);
    Duplicate(t1, kNegInf, full);
    Duplicate(t2, kNegInf, full);
    Duplicate(t3, kNegInf, full);
    Duplicate(t4, kNegInf, full);
    Duplicate(t5, kNegInf, full);
    Duplicate(t6, kNegInf, full);
    Duplicate(t7, kNegInf, full);
#define MX_P1_STEP(KOFF, ACC)                                                                                          \
    do {                                                                                                               \
        const uint32_t k_ = kb + (KOFF);                                                                               \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        Muls(sv_, sv_, scale, full);                                                                                   \
        if constexpr (kSoftcap) {                                                                                      \
            RegTensor<float> e_;                                                                                       \
            RegTensor<float> den_;                                                                                     \
            Mins(sv_, sv_, 17.6f, full);                                                                               \
            Exp(e_, sv_, full);                                                                                        \
            Adds(den_, e_, 1.0f, full);                                                                                \
            Adds(e_, e_, -1.0f, full);                                                                                 \
            Muls(e_, e_, softcap, full);                                                                               \
            Div(sv_, e_, den_, full);                                                                                  \
        }                                                                                                              \
        if constexpr (kMaskMode != 0U) {                                                                               \
            const int32_t colAbs_ = colStartI + static_cast<int32_t>(k_);                                              \
            MaskReg vis_;                                                                                              \
            if constexpr (kMaskMode == 1U) {                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(vis_, token, colAbs_ - centerBase, full);                      \
            } else {                                                                                                   \
                const int32_t thrLoRaw_ = colAbs_ - centerBase - hiLimit;                                              \
                const int32_t thrHiRaw_ = colAbs_ - centerBase + loLimit;                                              \
                const int32_t thrLo_ = (colAbs_ > kvLast) ? 1 : thrLoRaw_;                                             \
                const int32_t thrHi_ = (colAbs_ > kvLast) ? 0 : thrHiRaw_;                                             \
                MaskReg ge_;                                                                                           \
                MaskReg le_;                                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(ge_, token, thrLo_, full);                                     \
                Compares<int32_t, AscendC::CMPMODE::LE>(le_, token, thrHi_, full);                                     \
                And(vis_, ge_, le_, full);                                                                             \
            }                                                                                                          \
            And(vis_, vis_, mActive, full);                                                                            \
            Select(sv_, sv_, maskValueReg, vis_);                                                                      \
        } else {                                                                                                       \
            Select(sv_, sv_, maskValueReg, mActive);                                                                   \
        }                                                                                                              \
        StoreAlign(sRow_, sv_, mSub);                                                                                  \
        Max(ACC, ACC, sv_, full);                                                                                      \
    } while (0)
    for (uint32_t kb = 0U; kb < 128U; kb += 8U) {
        MX_P1_STEP(0U, t0);
        MX_P1_STEP(1U, t1);
        MX_P1_STEP(2U, t2);
        MX_P1_STEP(3U, t3);
        MX_P1_STEP(4U, t4);
        MX_P1_STEP(5U, t5);
        MX_P1_STEP(6U, t6);
        MX_P1_STEP(7U, t7);
    }
#undef MX_P1_STEP
    Max(t0, t0, t1, full);
    Max(t2, t2, t3, full);
    Max(t4, t4, t5, full);
    Max(t6, t6, t7, full);
    Max(t0, t0, t2, full);
    Max(t4, t4, t6, full);
    RegTensor<float> tileMax;
    Max(tileMax, t0, t4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ── Pass 2: p = exp(s - m_new), lane-wise row sum and group amax ───────
    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);
#define MX_P2_STEP(KOFF, SUMACC, GACC)                                                                                 \
    do {                                                                                                               \
        const uint32_t k_ = g * 32U + kb + (KOFF);                                                                     \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        RegTensor<float> pv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        ExpSub(pv_, sv_, newMaxReg, full);                                                                             \
        StoreAlign(sRow_, pv_, mSub);                                                                                  \
        Add(SUMACC, SUMACC, pv_, full);                                                                                \
        Max(GACC, GACC, pv_, full);                                                                                    \
    } while (0)
    for (uint32_t g = 0U; g < 4U; ++g) {
        RegTensor<float> gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7;
        Duplicate(gm0, 0.0f, full);
        Duplicate(gm1, 0.0f, full);
        Duplicate(gm2, 0.0f, full);
        Duplicate(gm3, 0.0f, full);
        Duplicate(gm4, 0.0f, full);
        Duplicate(gm5, 0.0f, full);
        Duplicate(gm6, 0.0f, full);
        Duplicate(gm7, 0.0f, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            MX_P2_STEP(0U, sum0, gm0);
            MX_P2_STEP(1U, sum1, gm1);
            MX_P2_STEP(2U, sum2, gm2);
            MX_P2_STEP(3U, sum3, gm3);
            MX_P2_STEP(4U, sum4, gm4);
            MX_P2_STEP(5U, sum5, gm5);
            MX_P2_STEP(6U, sum6, gm6);
            MX_P2_STEP(7U, sum7, gm7);
        }
        Max(gm0, gm0, gm1, full);
        Max(gm2, gm2, gm3, full);
        Max(gm4, gm4, gm5, full);
        Max(gm6, gm6, gm7, full);
        Max(gm0, gm0, gm2, full);
        Max(gm4, gm4, gm6, full);
        Max(gm0, gm0, gm4, full);
        StoreAlign(groupAmax + g * 64U, gm0, full);
    }
#undef MX_P2_STEP
    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);
}

// Transposed dynamic per-32 E8M0 quantization of p = exp(s - m_new).
//
// Each group g owns 32 kv positions for all subRows rows. The group amax is
// already in scratch from MxSoftmaxVfLegacy; Phase B computes the scale byte and
// reciprocal per lane (row) exactly like the gate row-major quantizer, writing the
// raw scale bytes to tempScale[g][row] (packed 4 bytes per 32-bit lane). Phase
// C multiplies the four kv rows of each 4-column slice, RNE-casts to E4M3FN
// into byte lanes ZERO..THREE, ORs them into one 256 B register and scatters
// via vsstb into tempP. A byte Gather then turns tempP into the L1P zN block
// layout p_[g][row][32] while a second Gather places the scale bytes in zZ.
__simd_vf__ inline void MxQuantizeVfLegacy(__ubuf__ float* sStage, __ubuf__ uint8_t* p, __ubuf__ uint8_t* pScale,
                                     __ubuf__ uint8_t* scratch, uint32_t subRows)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitTwo = {
        RegLayout::TWO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitThree = {
        RegLayout::THREE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchLegacyGroupAmax);
    __ubuf__ uint8_t* tempScale = scratch + kMxScratchLegacyTempScale;
    __ubuf__ uint8_t* tempP = scratch + kMxScratchLegacyTempP;

    RegTensor<uint32_t> maskFF;
    RegTensor<uint32_t> maskMant;
    Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
    Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
    RegTensor<int32_t> oneI;
    RegTensor<int32_t> zeroI;
    RegTensor<int32_t> c127;
    Duplicate(oneI, static_cast<int32_t>(1), full);
    Duplicate(zeroI, static_cast<int32_t>(0), full);
    Duplicate(c127, static_cast<int32_t>(127), full);

    for (uint32_t g = 0U; g < 4U; ++g) {
        // Phase B: group exponent / scale byte / reciprocal per lane.
        RegTensor<float> amaxReg;
        LoadAlign(amaxReg, groupAmax + g * 64U);
        MaskReg posMask;
        Compares<float, AscendC::CMPMODE::GT>(posMask, amaxReg, 0.0f, full);
        RegTensor<uint32_t> expU;
        RegTensor<uint32_t> mantU;
        ShiftRights(expU, (RegTensor<uint32_t>&)amaxReg, static_cast<int16_t>(23), full);
        And(expU, expU, maskFF, full);
        And(mantU, (RegTensor<uint32_t>&)amaxReg, maskMant, full);
        MaskReg incMask;
        Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);
        RegTensor<int32_t> expI;
        Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
        RegTensor<int32_t> incI;
        Select(incI, oneI, zeroI, incMask);
        Add(expI, expI, incI, full);
        Maxs(expI, expI, -127, full);
        Mins(expI, expI, 127, full);
        Select(expI, expI, zeroI, posMask);

        RegTensor<int32_t> byteI;
        Adds(byteI, expI, 127, full);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(tempScale + g * 64U, (RegTensor<uint8_t>&)byteI, fullB8);

        RegTensor<int32_t> recipI;
        RegTensor<uint32_t> recipU;
        Sub(recipI, c127, expI, full);
        ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
        RegTensor<float>& recipVec = (RegTensor<float>&)recipU;

        // Phase C: scale each 4-column slice, cast into the four byte lanes,
        // and vsstb the 8-row blocks into tempP with a 256 B block stride.
        // Four independent loads/muls/casts expose the full pipeline depth.
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t base = (g * 32U + j * 4U) * subRows;
            RegTensor<float> x0, x1, x2, x3;
            RegTensor<float> sc0, sc1, sc2, sc3;
            RegTensor<float8_e4m3_t> q0, q1, q2, q3, qPack;
            LoadAlign(x0, sStage + base);
            LoadAlign(x1, sStage + base + subRows);
            LoadAlign(x2, sStage + base + 2U * subRows);
            LoadAlign(x3, sStage + base + 3U * subRows);
            Mul(sc0, x0, recipVec, full);
            Mul(sc1, x1, recipVec, full);
            Mul(sc2, x2, recipVec, full);
            Mul(sc3, x3, recipVec, full);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack, sc0, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, sc1, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, sc2, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, sc3, full);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)qPack, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + j * 32U, (RegTensor<uint8_t>&)qPack, 8U, fullB8);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        const uint32_t blocks = subRows / 8U;
        RegTensor<uint8_t> pIndex;
        LoadAlign(pIndex, scratch + kMxScratchPGather);
        for (uint32_t b = 0U; b < blocks; ++b) {
            RegTensor<uint8_t> src;
            RegTensor<uint8_t> out;
            LoadAlign(src, tempP + b * 256U);
            Gather(out, src, pIndex);
            StoreAlign<uint8_t>(p + g * subRows * 32U + b * 256U, out, fullB8);
        }
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<uint8_t> scaleIndex;
    RegTensor<uint8_t> scaleSrc;
    RegTensor<uint8_t> scaleOut;
    LoadAlign(scaleSrc, tempScale);
    LoadAlign(scaleIndex, scratch + kMxScratchScaleGather);
    Gather(scaleOut, scaleSrc, scaleIndex);
    uint32_t scaleBytes = subRows * 4U;
    MaskReg mScale = UpdateMask<uint8_t>(scaleBytes);
    StoreAlign<uint8_t>(pScale, scaleOut, mScale);
}

// Fused full-tile softmax + dynamic per-32 E8M0 quantization.
//
// Preconditions: no softcap, every column of the tile is visible, and all
// subRows lanes are active. Under those conditions softmax does not need to
// rewrite S: Pass 1 reduces each group's raw max (scale is applied once to the
// group maxima), the per-group p maxima / scales / reciprocals follow from
// exp(groupMax*scale - newMax), and Pass 2 computes p = exp(s*scale - newMax)
// directly into the FP8 E4M3FN zN staging while accumulating the row sum.
// This removes the S store/reload round trip and the separate quantize pass.
template <uint32_t kSubRows, bool kPartial>
__simd_vf__ inline void MxSoftmaxQuantFusedFullVfLegacy(__ubuf__ float* sStage, __ubuf__ float* rowMax,
                                                  __ubuf__ float* rowSum, __ubuf__ float* alphaUb, __ubuf__ uint8_t* p,
                                                  __ubuf__ uint8_t* pScale, __ubuf__ uint8_t* scratch, float scale,
                                                  uint32_t activeRows)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitTwo = {
        RegLayout::TWO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitThree = {
        RegLayout::THREE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t rowCnt = kSubRows;
    MaskReg mSub = UpdateMask<float>(rowCnt);
    uint32_t activeCnt = activeRows;
    MaskReg mActive = UpdateMask<float>(activeCnt);
    (void)mSub;
    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchLegacyGroupAmax);
    __ubuf__ uint8_t* tempScale = scratch + kMxScratchLegacyTempScale;
    __ubuf__ uint8_t* tempPBase = scratch + kMxScratchLegacyTempP;

    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> tileMax;
    Duplicate(tileMax, kNegInf, full);
#define MX_FUSED_GM_STEP(KOFF, ACC)                                                                                    \
    do {                                                                                                               \
        const uint32_t k_ = g * 32U + kb + (KOFF);                                                                     \
        RegTensor<float> sv_;                                                                                          \
        LoadAlign(sv_, sStage + k_ * kSubRows);                                                                        \
        Max(ACC, ACC, sv_, full);                                                                                      \
    } while (0)
    for (uint32_t g = 0U; g < 4U; ++g) {
        RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
        Duplicate(t0, kNegInf, full);
        Duplicate(t1, kNegInf, full);
        Duplicate(t2, kNegInf, full);
        Duplicate(t3, kNegInf, full);
        Duplicate(t4, kNegInf, full);
        Duplicate(t5, kNegInf, full);
        Duplicate(t6, kNegInf, full);
        Duplicate(t7, kNegInf, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            const uint32_t k0 = (g * 32U + kb) * kSubRows;
            RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
            LoadAlign(v0, sStage + k0);
            LoadAlign(v1, sStage + k0 + kSubRows);
            LoadAlign(v2, sStage + k0 + 2U * kSubRows);
            LoadAlign(v3, sStage + k0 + 3U * kSubRows);
            LoadAlign(v4, sStage + k0 + 4U * kSubRows);
            LoadAlign(v5, sStage + k0 + 5U * kSubRows);
            LoadAlign(v6, sStage + k0 + 6U * kSubRows);
            LoadAlign(v7, sStage + k0 + 7U * kSubRows);
            Max(t0, t0, v0, full);
            Max(t1, t1, v1, full);
            Max(t2, t2, v2, full);
            Max(t3, t3, v3, full);
            Max(t4, t4, v4, full);
            Max(t5, t5, v5, full);
            Max(t6, t6, v6, full);
            Max(t7, t7, v7, full);
        }
        Max(t0, t0, t1, full);
        Max(t2, t2, t3, full);
        Max(t4, t4, t5, full);
        Max(t6, t6, t7, full);
        Max(t0, t0, t2, full);
        Max(t4, t4, t6, full);
        Max(t0, t0, t4, full);
        Muls(t0, t0, scale, full);
        StoreAlign(groupAmax + g * 64U, t0, full);
        Max(tileMax, tileMax, t0, full);
    }
#undef MX_FUSED_GM_STEP
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    RegTensor<float> zeroF;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    // Padded lanes in a partial sub-core (activeRows < kSubRows) are not
    // masked in the fused full-tile path; keep their running max finite so
    // the per-group exp below cannot produce NaN.
    if constexpr (kPartial) {
        Duplicate(zeroF, 0.0f, full);
        Select(newMaxReg, newMaxReg, zeroF, mActive);
    }
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);

    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);
    for (uint32_t g = 0U; g < 4U; ++g) {
        RegTensor<float> recipVec;
        {
            RegTensor<float> amaxReg;
            LoadAlign(amaxReg, groupAmax + g * 64U);
            RegTensor<float> amaxP;
            ExpSub(amaxP, amaxReg, newMaxReg, full);
            RegTensor<uint32_t> maskFF;
            RegTensor<uint32_t> maskMant;
            Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
            Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
            RegTensor<int32_t> oneI;
            RegTensor<int32_t> zeroI;
            RegTensor<int32_t> c127;
            Duplicate(oneI, static_cast<int32_t>(1), full);
            Duplicate(zeroI, static_cast<int32_t>(0), full);
            Duplicate(c127, static_cast<int32_t>(127), full);
            MaskReg posMask;
            Compares<float, AscendC::CMPMODE::GT>(posMask, amaxP, 0.0f, full);
            RegTensor<uint32_t> expU;
            RegTensor<uint32_t> mantU;
            ShiftRights(expU, (RegTensor<uint32_t>&)amaxP, static_cast<int16_t>(23), full);
            And(expU, expU, maskFF, full);
            And(mantU, (RegTensor<uint32_t>&)amaxP, maskMant, full);
            MaskReg incMask;
            Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);
            RegTensor<int32_t> expI;
            Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
            RegTensor<int32_t> incI;
            Select(incI, oneI, zeroI, incMask);
            Add(expI, expI, incI, full);
            Maxs(expI, expI, -127, full);
            Mins(expI, expI, 127, full);
            Select(expI, expI, zeroI, posMask);
            // Padded / inactive lanes carry no live probability; pin their
            // E8M0 scale byte to 127 (E8M0_ONE) like the masked general path.
            if constexpr (kPartial) {
                Select(expI, expI, zeroI, mActive);
            }
            RegTensor<int32_t> byteI;
            Adds(byteI, expI, 127, full);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(tempScale + g * 64U, (RegTensor<uint8_t>&)byteI, fullB8);
            RegTensor<int32_t> recipI;
            RegTensor<uint32_t> recipU;
            Sub(recipI, c127, expI, full);
            ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
            recipVec = (RegTensor<float>&)recipU;
        }
        __ubuf__ uint8_t* tempP = tempPBase + g * kMxScratchLegacyTempPStride;
        for (uint32_t j = 0U; j < 8U; j += 2U) {
            const uint32_t base0 = (g * 32U + j * 4U) * kSubRows;
            const uint32_t base1 = base0 + 4U * kSubRows;
            RegTensor<float> x0, x1, x2, x3, x4, x5, x6, x7;
            RegTensor<float8_e4m3_t> q0, q1, q2, q3, qPack0, qPack1;
            LoadAlign(x0, sStage + base0);
            LoadAlign(x1, sStage + base0 + kSubRows);
            LoadAlign(x2, sStage + base0 + 2U * kSubRows);
            LoadAlign(x3, sStage + base0 + 3U * kSubRows);
            LoadAlign(x4, sStage + base1);
            LoadAlign(x5, sStage + base1 + kSubRows);
            LoadAlign(x6, sStage + base1 + 2U * kSubRows);
            LoadAlign(x7, sStage + base1 + 3U * kSubRows);
            Muls(x0, x0, scale, full);
            Muls(x1, x1, scale, full);
            Muls(x2, x2, scale, full);
            Muls(x3, x3, scale, full);
            Muls(x4, x4, scale, full);
            Muls(x5, x5, scale, full);
            Muls(x6, x6, scale, full);
            Muls(x7, x7, scale, full);
            ExpSub(x0, x0, newMaxReg, full);
            ExpSub(x1, x1, newMaxReg, full);
            ExpSub(x2, x2, newMaxReg, full);
            ExpSub(x3, x3, newMaxReg, full);
            ExpSub(x4, x4, newMaxReg, full);
            ExpSub(x5, x5, newMaxReg, full);
            ExpSub(x6, x6, newMaxReg, full);
            ExpSub(x7, x7, newMaxReg, full);
            Add(sum0, sum0, x0, full);
            Add(sum1, sum1, x1, full);
            Add(sum2, sum2, x2, full);
            Add(sum3, sum3, x3, full);
            Add(sum4, sum4, x4, full);
            Add(sum5, sum5, x5, full);
            Add(sum6, sum6, x6, full);
            Add(sum7, sum7, x7, full);
            Mul(x0, x0, recipVec, full);
            Mul(x1, x1, recipVec, full);
            Mul(x2, x2, recipVec, full);
            Mul(x3, x3, recipVec, full);
            Mul(x4, x4, recipVec, full);
            Mul(x5, x5, recipVec, full);
            Mul(x6, x6, recipVec, full);
            Mul(x7, x7, recipVec, full);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack0, x0, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x1, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x2, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x3, full);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + j * 32U, (RegTensor<uint8_t>&)qPack0, 8U,
                                                               fullB8);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack1, x4, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x5, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x6, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x7, full);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + (j + 1U) * 32U, (RegTensor<uint8_t>&)qPack1, 8U,
                                                               fullB8);
        }
    }

    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> oldSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);

    RegTensor<uint8_t> pIndex;
    LoadAlign(pIndex, scratch + kMxScratchPGather);
    const uint32_t blocks = kSubRows / 8U;
    for (uint32_t g = 0U; g < 4U; ++g) {
        __ubuf__ uint8_t* tempP = tempPBase + g * kMxScratchLegacyTempPStride;
        for (uint32_t b = 0U; b < blocks; ++b) {
            RegTensor<uint8_t> src;
            RegTensor<uint8_t> out;
            LoadAlign(src, tempP + b * 256U);
            Gather(out, src, pIndex);
            StoreAlign<uint8_t>(p + g * kSubRows * 32U + b * 256U, out, fullB8);
        }
    }

    RegTensor<uint8_t> scaleIndex;
    RegTensor<uint8_t> scaleSrc;
    RegTensor<uint8_t> scaleOut;
    LoadAlign(scaleSrc, tempScale);
    LoadAlign(scaleIndex, scratch + kMxScratchScaleGather);
    Gather(scaleOut, scaleSrc, scaleIndex);
    uint32_t scaleBytes = kSubRows * 4U;
    MaskReg mScale = UpdateMask<uint8_t>(scaleBytes);
    StoreAlign<uint8_t>(pScale, scaleOut, mScale);
}


// Round 8 Task C enable switch (A/B benchmarked against the three-pass path).
// Enabled where the fused path measured faster: softcap (legacy/transposed),
// general/SWA masks (legacy/transposed) and causal mask tiles on transposed
// plans (D192/D256/D512). Legacy D128 plain causal (maskMode 1, no softcap)
// and headFusion padding use the three-pass fallback because A/B showed no
// gain; see round8 NOTES for the benchmark tables.

constexpr bool kMxFusedGeneralEnable = true;

// Generalized fused softmax + dynamic per-32 E8M0 quantize VF (Round 8
// Task C). Extends the full-tile fast path to causal / general (SWA) masks,
// softcap, and headFusion padding rows. Pass 1 applies scale -> softcap ->
// mask, stores the transformed S back to sStage so the expensive transform is
// computed once, and reduces per-group + per-lane max. Pass 2 computes
// p = exp(s - m_new), accumulates rowSum, and quantizes each 32-column group
// directly into the FP8 staging without writing P back to sStage or running a
// separate Quantize pass.
//
// scratchVariant: 0 = production transposed scratch layout, 1 = legacy
// kvTile=128 (kvGroups=4) scratch layout (different tempScale/tempP offsets).
template <bool kSoftcap, uint32_t kMaskMode>
__simd_vf__ inline void MxSoftmaxQuantFusedGeneralVf(
    __ubuf__ float* sStage, __ubuf__ float* rowMax, __ubuf__ float* rowSum, __ubuf__ float* alphaUb,
    __ubuf__ uint8_t* p, __ubuf__ uint8_t* pScale, __ubuf__ uint8_t* scratch, uint32_t scratchVariant,
    uint32_t absRowBase, uint32_t kvColStart, int32_t qLen, int32_t kvLen, int32_t windowLeft, int32_t windowRight,
    float scale, float softcap, uint32_t subRows, uint32_t activeRows, uint32_t kvTile, uint32_t kvGroups,
    uint32_t rowsPerHead)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitTwo = {
        RegLayout::TWO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    constexpr static CastTrait castTraitThree = {
        RegLayout::THREE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t subCnt = subRows;
    MaskReg mSub = UpdateMask<float>(subCnt);
    uint32_t activeCnt = activeRows;
    MaskReg mActive = UpdateMask<float>(activeCnt);

    __ubuf__ float* groupAmax = reinterpret_cast<__ubuf__ float*>(scratch + kMxScratchGroupAmax);
    __ubuf__ uint8_t* tempScale = scratch + (scratchVariant != 0U ? kMxScratchLegacyTempScale : kMxScratchTempScale);
    const uint32_t tempPBaseOff = (kvGroups == 4U) ? kMxScratchTempP4 : kMxScratchTempP;
    __ubuf__ uint8_t* tempPBase = scratch + tempPBaseOff;
    const uint32_t tempPStride = (kvGroups == 4U) ? 2048U : 0U;

    // Per-lane token index inside the batch; fused rows wrap modulo rowsPerHead.
    RegTensor<int32_t> token;
    Arange<int32_t>(token, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        if (rowsPerHead == 1U) {
            Duplicate(token, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> divisor;
            RegTensor<int32_t> quotient;
            RegTensor<int32_t> product;
            Duplicate(divisor, static_cast<int32_t>(rowsPerHead), full);
            Div(quotient, token, divisor, full);
            Mul(product, quotient, divisor, full);
            Sub(token, token, product, full);
        }
        MaskReg mTokValid;
        Compares<int32_t, AscendC::CMPMODE::LT>(mTokValid, token, qLen, full);
        And(mActive, mActive, mTokValid, full);
    }
    RegTensor<float> maskValueReg;
    Duplicate(maskValueReg, FaMx::kMaskValue, full);
    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    // ── Pass 1: scale (+ softcap) + mask, store transformed S, group max ───
    constexpr float kNegInf = -std::numeric_limits<float>::max();
    RegTensor<float> tileMax;
    Duplicate(tileMax, kNegInf, full);
#define MX_GF_P1_STEP(KOFF, ACC)                                                                                       \
    do {                                                                                                               \
        const uint32_t k_ = g * 32U + kb + (KOFF);                                                                     \
        __ubuf__ float* sRow_ = sStage + k_ * subRows;                                                                 \
        RegTensor<float> sv_;                                                                                          \
        LoadAlign(sv_, sRow_);                                                                                         \
        Muls(sv_, sv_, scale, full);                                                                                   \
        if constexpr (kSoftcap) {                                                                                      \
            RegTensor<float> e_;                                                                                       \
            RegTensor<float> den_;                                                                                     \
            Mins(sv_, sv_, 17.6f, full);                                                                               \
            Exp(e_, sv_, full);                                                                                        \
            Adds(den_, e_, 1.0f, full);                                                                                \
            Adds(e_, e_, -1.0f, full);                                                                                 \
            Muls(e_, e_, softcap, full);                                                                               \
            Div(sv_, e_, den_, full);                                                                                  \
        }                                                                                                              \
        if constexpr (kMaskMode != 0U) {                                                                               \
            const int32_t colAbs_ = colStartI + static_cast<int32_t>(k_);                                              \
            MaskReg vis_;                                                                                              \
            if constexpr (kMaskMode == 1U) {                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(vis_, token, colAbs_ - centerBase, full);                      \
            } else {                                                                                                   \
                const int32_t thrLoRaw_ = colAbs_ - centerBase - hiLimit;                                              \
                const int32_t thrHiRaw_ = colAbs_ - centerBase + loLimit;                                              \
                const int32_t thrLo_ = (colAbs_ > kvLast) ? 1 : thrLoRaw_;                                             \
                const int32_t thrHi_ = (colAbs_ > kvLast) ? 0 : thrHiRaw_;                                             \
                MaskReg ge_;                                                                                           \
                MaskReg le_;                                                                                           \
                Compares<int32_t, AscendC::CMPMODE::GE>(ge_, token, thrLo_, full);                                     \
                Compares<int32_t, AscendC::CMPMODE::LE>(le_, token, thrHi_, full);                                     \
                And(vis_, ge_, le_, full);                                                                             \
            }                                                                                                          \
            And(vis_, vis_, mActive, full);                                                                            \
            Select(sv_, sv_, maskValueReg, vis_);                                                                      \
        } else {                                                                                                       \
            Select(sv_, sv_, maskValueReg, mActive);                                                                   \
        }                                                                                                              \
        StoreAlign(sRow_, sv_, mSub);                                                                                  \
        Max(ACC, ACC, sv_, full);                                                                                      \
    } while (0)
    for (uint32_t g = 0U; g < kvGroups; ++g) {
        RegTensor<float> t0, t1, t2, t3, t4, t5, t6, t7;
        Duplicate(t0, kNegInf, full);
        Duplicate(t1, kNegInf, full);
        Duplicate(t2, kNegInf, full);
        Duplicate(t3, kNegInf, full);
        Duplicate(t4, kNegInf, full);
        Duplicate(t5, kNegInf, full);
        Duplicate(t6, kNegInf, full);
        Duplicate(t7, kNegInf, full);
        for (uint32_t kb = 0U; kb < 32U; kb += 8U) {
            MX_GF_P1_STEP(0U, t0);
            MX_GF_P1_STEP(1U, t1);
            MX_GF_P1_STEP(2U, t2);
            MX_GF_P1_STEP(3U, t3);
            MX_GF_P1_STEP(4U, t4);
            MX_GF_P1_STEP(5U, t5);
            MX_GF_P1_STEP(6U, t6);
            MX_GF_P1_STEP(7U, t7);
        }
        Max(t0, t0, t1, full);
        Max(t2, t2, t3, full);
        Max(t4, t4, t5, full);
        Max(t6, t6, t7, full);
        Max(t0, t0, t2, full);
        Max(t4, t4, t6, full);
        Max(t0, t0, t4, full);
        StoreAlign(groupAmax + g * 64U, t0, full);
        Max(tileMax, tileMax, t0, full);
    }
#undef MX_GF_P1_STEP
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> oldMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    RegTensor<float> zeroF;
    LoadAlign(oldMax, rowMax);
    Max(newMaxReg, oldMax, tileMax, mActive);
    Duplicate(zeroF, 0.0f, full);
    Select(newMaxReg, newMaxReg, zeroF, mActive);
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);

    RegTensor<float> sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7;
    Duplicate(sum0, 0.0f, full);
    Duplicate(sum1, 0.0f, full);
    Duplicate(sum2, 0.0f, full);
    Duplicate(sum3, 0.0f, full);
    Duplicate(sum4, 0.0f, full);
    Duplicate(sum5, 0.0f, full);
    Duplicate(sum6, 0.0f, full);
    Duplicate(sum7, 0.0f, full);

    RegTensor<uint8_t> pIndex;
    LoadAlign(pIndex, scratch + kMxScratchPGather);
    const uint32_t blocks = subRows / 8U;
    const uint32_t fractals = (subRows + 15U) / 16U;
    for (uint32_t g = 0U; g < kvGroups; ++g) {
        RegTensor<float> recipVec;
        {
            RegTensor<float> amaxReg;
            LoadAlign(amaxReg, groupAmax + g * 64U);
            RegTensor<float> amaxP;
            ExpSub(amaxP, amaxReg, newMaxReg, full);
            RegTensor<uint32_t> maskFF;
            RegTensor<uint32_t> maskMant;
            Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
            Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
            RegTensor<int32_t> oneI;
            RegTensor<int32_t> zeroI;
            RegTensor<int32_t> c127;
            Duplicate(oneI, static_cast<int32_t>(1), full);
            Duplicate(zeroI, static_cast<int32_t>(0), full);
            Duplicate(c127, static_cast<int32_t>(127), full);
            MaskReg posMask;
            Compares<float, AscendC::CMPMODE::GT>(posMask, amaxP, 0.0f, full);
            RegTensor<uint32_t> expU;
            RegTensor<uint32_t> mantU;
            ShiftRights(expU, (RegTensor<uint32_t>&)amaxP, static_cast<int16_t>(23), full);
            And(expU, expU, maskFF, full);
            And(mantU, (RegTensor<uint32_t>&)amaxP, maskMant, full);
            MaskReg incMask;
            Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);
            RegTensor<int32_t> expI;
            Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
            RegTensor<int32_t> incI;
            Select(incI, oneI, zeroI, incMask);
            Add(expI, expI, incI, full);
            Maxs(expI, expI, -127, full);
            Mins(expI, expI, 127, full);
            Select(expI, expI, zeroI, posMask);
            Select(expI, expI, zeroI, mActive);
            RegTensor<int32_t> byteI;
            Adds(byteI, expI, 127, full);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(tempScale + g * 64U, (RegTensor<uint8_t>&)byteI, fullB8);
            RegTensor<int32_t> recipI;
            RegTensor<uint32_t> recipU;
            Sub(recipI, c127, expI, full);
            ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
            recipVec = (RegTensor<float>&)recipU;
        }
        __ubuf__ uint8_t* tempP = tempPBase + g * tempPStride;
        for (uint32_t j = 0U; j < 8U; j += 2U) {
            const uint32_t base0 = (g * 32U + j * 4U) * subRows;
            const uint32_t base1 = base0 + 4U * subRows;
            RegTensor<float> x0, x1, x2, x3, x4, x5, x6, x7;
            RegTensor<float8_e4m3_t> q0, q1, q2, q3, qPack0, qPack1;
            LoadAlign(x0, sStage + base0);
            LoadAlign(x1, sStage + base0 + subRows);
            LoadAlign(x2, sStage + base0 + 2U * subRows);
            LoadAlign(x3, sStage + base0 + 3U * subRows);
            LoadAlign(x4, sStage + base1);
            LoadAlign(x5, sStage + base1 + subRows);
            LoadAlign(x6, sStage + base1 + 2U * subRows);
            LoadAlign(x7, sStage + base1 + 3U * subRows);
            ExpSub(x0, x0, newMaxReg, full);
            ExpSub(x1, x1, newMaxReg, full);
            ExpSub(x2, x2, newMaxReg, full);
            ExpSub(x3, x3, newMaxReg, full);
            ExpSub(x4, x4, newMaxReg, full);
            ExpSub(x5, x5, newMaxReg, full);
            ExpSub(x6, x6, newMaxReg, full);
            ExpSub(x7, x7, newMaxReg, full);
            Add(sum0, sum0, x0, full);
            Add(sum1, sum1, x1, full);
            Add(sum2, sum2, x2, full);
            Add(sum3, sum3, x3, full);
            Add(sum4, sum4, x4, full);
            Add(sum5, sum5, x5, full);
            Add(sum6, sum6, x6, full);
            Add(sum7, sum7, x7, full);
            Mul(x0, x0, recipVec, full);
            Mul(x1, x1, recipVec, full);
            Mul(x2, x2, recipVec, full);
            Mul(x3, x3, recipVec, full);
            Mul(x4, x4, recipVec, full);
            Mul(x5, x5, recipVec, full);
            Mul(x6, x6, recipVec, full);
            Mul(x7, x7, recipVec, full);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack0, x0, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x1, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x2, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x3, full);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)qPack0, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + j * 32U, (RegTensor<uint8_t>&)qPack0, 8U,
                                                               fullB8);
            Cast<float8_e4m3_t, float, castTraitZero>(qPack1, x4, full);
            Cast<float8_e4m3_t, float, castTraitOne>(q1, x5, full);
            Cast<float8_e4m3_t, float, castTraitTwo>(q2, x6, full);
            Cast<float8_e4m3_t, float, castTraitThree>(q3, x7, full);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q1, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q2, fullB8);
            Or((RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)qPack1, (RegTensor<uint8_t>&)q3, fullB8);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(tempP + (j + 1U) * 32U, (RegTensor<uint8_t>&)qPack1, 8U,
                                                               fullB8);
        }
        if (kvGroups != 4U) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint32_t b = 0U; b < blocks; ++b) {
                RegTensor<uint8_t> src;
                RegTensor<uint8_t> out;
                LoadAlign(src, tempP + b * 256U);
                Gather(out, src, pIndex);
                StoreAlign<uint8_t>(p + g * subRows * 32U + b * 256U, out, fullB8);
            }
            if (g + 1U < kvGroups) {
                LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
            }
        }
    }
    if (kvGroups == 4U) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint32_t g = 0U; g < kvGroups; ++g) {
            __ubuf__ uint8_t* tempP = tempPBase + g * tempPStride;
            for (uint32_t b = 0U; b < blocks; ++b) {
                RegTensor<uint8_t> src;
                RegTensor<uint8_t> out;
                LoadAlign(src, tempP + b * 256U);
                Gather(out, src, pIndex);
                StoreAlign<uint8_t>(p + g * subRows * 32U + b * 256U, out, fullB8);
            }
        }
    }

    Add(sum0, sum0, sum1, full);
    Add(sum2, sum2, sum3, full);
    Add(sum4, sum4, sum5, full);
    Add(sum6, sum6, sum7, full);
    Add(sum0, sum0, sum2, full);
    Add(sum4, sum4, sum6, full);
    RegTensor<float> sumVec;
    Add(sumVec, sum0, sum4, full);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> oldSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, sumVec, mActive);
    StoreAlign(rowSum, newSumReg, mActive);

    if (kvGroups == 4U) {
        RegTensor<uint8_t> scaleIndex;
        RegTensor<uint8_t> scaleSrc;
        RegTensor<uint8_t> scaleOut;
        LoadAlign(scaleSrc, tempScale);
        LoadAlign(scaleIndex, scratch + kMxScratchScaleGather);
        Gather(scaleOut, scaleSrc, scaleIndex);
        uint32_t scaleBytes = subRows * 4U;
        MaskReg mScale = UpdateMask<uint8_t>(scaleBytes);
        StoreAlign<uint8_t>(pScale, scaleOut, mScale);
    } else {
        uint32_t halfBytes = 64U;
        MaskReg mHalf = UpdateMask<uint8_t>(halfBytes);
        for (uint32_t f = 0U; f < fractals; ++f) {
            for (uint32_t h = 0U; h < 2U; ++h) {
                RegTensor<uint8_t> scaleIndex;
                RegTensor<uint8_t> scaleSrc;
                RegTensor<uint8_t> scaleOut;
                LoadAlign(scaleSrc, tempScale + h * 256U);
                LoadAlign(scaleIndex, scratch + kMxScratchScaleGather8 + f * 256U);
                Gather(scaleOut, scaleSrc, scaleIndex);
                StoreAlign<uint8_t>(pScale + f * 128U + h * 64U, scaleOut, mHalf);
            }
        }
    }
}

// Per-task online state reset. oAcc is no longer zeroed here: the first
// visible tile copies oTmp straight into it (MxCopyOVf), and a task with no
// visible tile zeros it lazily at the store (all-masked / empty KV).
__simd_vf__ inline void MxResetStateVf(__ubuf__ float* rowMax, __ubuf__ float* rowSum, uint32_t subRows)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t cnt = subRows;
    MaskReg mRows = UpdateMask<float>(cnt);
    RegTensor<float> initMax;
    RegTensor<float> zero;
    Duplicate(initMax, FaMx::kRowMaxInit, full);
    Duplicate(zero, 0.0f, full);
    StoreAlign(rowMax, initMax, mRows);
    StoreAlign(rowSum, zero, mRows);
}

// First visible tile of a task: oAcc = oTmp (no zero-init, no alpha=0 rescale).
__simd_vf__ inline void MxCopyOVf(__ubuf__ float* oAcc, __ubuf__ float* oTmp, uint32_t activeRows, uint32_t dvPad)
{
    using namespace AscendC::MicroAPI;
    if (activeRows == 0U) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    if ((dvPad & 63U) == 0U) {
        const uint32_t totalFloats = activeRows * dvPad;
        for (uint32_t off = 0U; off < totalFloats; off += 64U) {
            RegTensor<float> v;
            LoadAlign(v, oTmp + off);
            StoreAlign(oAcc + off, v, full);
        }
        return;
    }
    for (uint32_t r = 0U; r < activeRows; ++r) {
        __ubuf__ float* accRow = oAcc + r * dvPad;
        __ubuf__ float* tmpRow = oTmp + r * dvPad;
        for (uint32_t off = 0U; off < dvPad; off += 64U) {
            uint32_t cnt = dvPad - off;
            if (cnt > 64U) {
                cnt = 64U;
            }
            uint32_t lanes = cnt;
            MaskReg m = UpdateMask<float>(lanes);
            RegTensor<float> v;
            LoadAlign(v, tmpRow + off);
            StoreAlign(accRow + off, v, m);
        }
    }
}

// Zero rows [rowBegin, rowEnd) of oAcc (no-visible-tile store or FD tail rows).
__simd_vf__ inline void MxZeroORowsVf(__ubuf__ float* oAcc, uint32_t rowBegin, uint32_t rowEnd, uint32_t dvPad)
{
    using namespace AscendC::MicroAPI;
    if (rowEnd <= rowBegin) {
        return;
    }
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, full);
    __ubuf__ float* base = oAcc + rowBegin * dvPad;
    if ((dvPad & 63U) == 0U) {
        const uint32_t totalFloats = (rowEnd - rowBegin) * dvPad;
        for (uint32_t off = 0U; off < totalFloats; off += 64U) {
            StoreAlign(base + off, zero, full);
        }
        return;
    }
    for (uint32_t r = 0U; r < rowEnd - rowBegin; ++r) {
        __ubuf__ float* row = base + r * dvPad;
        for (uint32_t off = 0U; off < dvPad; off += 64U) {
            uint32_t cnt = dvPad - off;
            if (cnt > 64U) {
                cnt = 64U;
            }
            uint32_t lanes = cnt;
            MaskReg m = UpdateMask<float>(lanes);
            StoreAlign(row + off, zero, m);
        }
    }
}

// O_acc = O_acc * alpha + O_tmp, row by row.
__simd_vf__ inline void MxAccumulateOVf(__ubuf__ float* oAcc, __ubuf__ float* oTmp, __ubuf__ float* alphaUb,
                                        uint32_t activeRows, uint32_t dvPad)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    if ((dvPad & 63U) == 0U) {
        for (uint32_t r = 0U; r < activeRows; ++r) {
            RegTensor<float> alphaBrc;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(alphaBrc, alphaUb + r);
            __ubuf__ float* accRow = oAcc + r * dvPad;
            __ubuf__ float* tmpRow = oTmp + r * dvPad;
            for (uint32_t off = 0U; off < dvPad; off += 64U) {
                RegTensor<float> acc;
                RegTensor<float> tmp;
                LoadAlign(acc, accRow + off);
                LoadAlign(tmp, tmpRow + off);
                // tmp = tmp + acc * alpha, i.e. O_acc = O_acc * alpha + O_tmp
                MulAddDst(tmp, acc, alphaBrc, full);
                StoreAlign(accRow + off, tmp, full);
            }
        }
        return;
    }
    for (uint32_t r = 0U; r < activeRows; ++r) {
        RegTensor<float> alphaBrc;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(alphaBrc, alphaUb + r);
        for (uint32_t off = 0U; off < dvPad; off += 64U) {
            uint32_t cnt = dvPad - off;
            if (cnt > 64U) {
                cnt = 64U;
            }
            uint32_t lanes = cnt;
            MaskReg m = UpdateMask<float>(lanes);
            __ubuf__ float* accPtr = oAcc + r * dvPad + off;
            __ubuf__ float* tmpPtr = oTmp + r * dvPad + off;
            RegTensor<float> acc;
            RegTensor<float> tmp;
            LoadAlign(acc, accPtr);
            LoadAlign(tmp, tmpPtr);
            Mul(acc, acc, alphaBrc, m);
            Add(acc, acc, tmp, m);
            StoreAlign(accPtr, acc, m);
        }
    }
}

// O_acc /= max(l, 1), then BF16 RNE cast into the staging buffer.
__simd_vf__ inline void MxNormalizeCastBf16Vf(__ubuf__ float* oAcc, __ubuf__ bfloat16_t* oOut, __ubuf__ float* rowSum,
                                              uint32_t activeRows, uint32_t dvPad)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO,
        SatMode::NO_SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t r = 0U; r < activeRows; ++r) {
        RegTensor<float> sumBrc;
        RegTensor<float> safe;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(sumBrc, rowSum + r);
        Maxs(safe, sumBrc, 1.0f, full);
        for (uint32_t off = 0U; off < dvPad; off += 64U) {
            uint32_t cnt = dvPad - off;
            if (cnt > 64U) {
                cnt = 64U;
            }
            uint32_t lanes = cnt;
            MaskReg m = UpdateMask<float>(lanes);
            __ubuf__ float* accPtr = oAcc + r * dvPad + off;
            RegTensor<float> acc;
            RegTensor<bfloat16_t> bf;
            LoadAlign(acc, accPtr);
            Div(acc, acc, safe, m);
            Cast<bfloat16_t, float, castTraitB32ToB16>(bf, acc, m);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(oOut + r * dvPad + off, bf, m);
        }
    }
}

// FlashDecode FP32 normalize in place: O_acc /= max(l, 1).
__simd_vf__ inline void MxNormalizeFp32Vf(__ubuf__ float* oAcc, __ubuf__ float* rowSum, uint32_t activeRows,
                                          uint32_t dvPad)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t r = 0U; r < activeRows; ++r) {
        RegTensor<float> sumBrc;
        RegTensor<float> safe;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(sumBrc, rowSum + r);
        Maxs(safe, sumBrc, 1.0f, full);
        for (uint32_t off = 0U; off < dvPad; off += 64U) {
            uint32_t cnt = dvPad - off;
            if (cnt > 64U) {
                cnt = 64U;
            }
            uint32_t lanes = cnt;
            MaskReg m = UpdateMask<float>(lanes);
            __ubuf__ float* accPtr = oAcc + r * dvPad + off;
            RegTensor<float> acc;
            LoadAlign(acc, accPtr);
            Div(acc, acc, safe, m);
            StoreAlign(accPtr, acc, m);
        }
    }
}

// LSE = m + ln(max(l, 1)), with the empty-row sentinel forced afterwards.
__simd_vf__ inline void MxFinalizeLseVf(__ubuf__ float* rowSum, __ubuf__ float* rowMax, __ubuf__ float* chunk,
                                        uint32_t subRows)
{
    using namespace AscendC::MicroAPI;
    uint32_t cnt = subRows;
    MaskReg mRows = UpdateMask<float>(cnt);
    RegTensor<float> sumReg;
    RegTensor<float> maxReg;
    RegTensor<float> safe;
    RegTensor<float> lnReg;
    RegTensor<float> lse;
    RegTensor<float> infReg;
    MaskReg mPos;
    LoadAlign(sumReg, rowSum);
    LoadAlign(maxReg, rowMax);
    Maxs(safe, sumReg, 1.0f, mRows);
    Ln(lnReg, safe, mRows);
    Add(lse, maxReg, lnReg, mRows);
    Compares<float, AscendC::CMPMODE::GT>(mPos, sumReg, 0.0f, mRows);
    Duplicate(infReg, std::numeric_limits<float>::infinity(), mRows);
    Select(lse, lse, infReg, mPos);
    StoreAlign(chunk, lse, mRows);
}

// FlashDecode partial LSE: an empty row in this split writes -FLT_MAX, except a
// row that has no visible key anywhere in the batch's KV, which writes +inf.
__simd_vf__ inline void MxFinalizePartialLseVf(__ubuf__ float* rowSum, __ubuf__ float* rowMax, __ubuf__ float* chunk,
                                               uint32_t subRows, uint32_t absRowBase, int32_t qLen, int32_t kvLen,
                                               int32_t windowLeft, int32_t windowRight, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t cnt = subRows;
    MaskReg mRows = UpdateMask<float>(cnt);
    RegTensor<int32_t> rows;
    Arange<int32_t>(rows, static_cast<int32_t>(absRowBase));
    if (rowsPerHead > 0U) {
        // Fused GQA heads pack rows as hl * rowsPerHead + token; map each
        // physical row back to its token index before evaluating visibility.
        if (rowsPerHead == 1U) {
            Duplicate(rows, static_cast<int32_t>(0), full);
        } else {
            RegTensor<int32_t> rph;
            Duplicate(rph, static_cast<int32_t>(rowsPerHead), full);
            const uint32_t iters = (absRowBase + subRows - 1U) / rowsPerHead;
            for (uint32_t it = 0U; it < iters; ++it) {
                MaskReg mGe;
                RegTensor<int32_t> sub;
                Compares<int32_t, AscendC::CMPMODE::GE>(mGe, rows, static_cast<int32_t>(rowsPerHead), full);
                Sub(sub, rows, rph, full);
                Select(rows, sub, rows, mGe);
            }
        }
    }
    RegTensor<int32_t> kvLenI;
    RegTensor<int32_t> qLenI;
    RegTensor<int32_t> center;
    RegTensor<int32_t> lo;
    RegTensor<int32_t> hi;
    Duplicate(kvLenI, kvLen, full);
    Duplicate(qLenI, qLen, full);
    Add(center, rows, kvLenI, full);
    Sub(center, center, qLenI, full);
    Duplicate(lo, static_cast<int32_t>(0), full);
    Duplicate(hi, kvLen - 1, full);
    if (windowLeft >= 0) {
        RegTensor<int32_t> wlI;
        Duplicate(wlI, windowLeft, full);
        Sub(lo, center, wlI, full);
    }
    if (windowRight >= 0) {
        RegTensor<int32_t> wrI;
        Duplicate(wrI, windowRight, full);
        Add(hi, center, wrI, full);
    }
    Maxs(lo, lo, 0, full);
    Mins(hi, hi, kvLen - 1, full);

    MaskReg mRowInvalid;
    MaskReg mOutRange;
    MaskReg mNoVis;
    Compares<int32_t, AscendC::CMPMODE::GE>(mRowInvalid, rows, qLen, full);
    Compare<int32_t, AscendC::CMPMODE::GT>(mOutRange, lo, hi, full);
    Or(mNoVis, mRowInvalid, mOutRange, full);

    RegTensor<float> sumReg;
    RegTensor<float> maxReg;
    RegTensor<float> safe;
    RegTensor<float> lnReg;
    RegTensor<float> lse;
    RegTensor<float> infReg;
    RegTensor<float> lowReg;
    RegTensor<float> sentinel;
    MaskReg mPos;
    LoadAlign(sumReg, rowSum);
    LoadAlign(maxReg, rowMax);
    Maxs(safe, sumReg, 1.0f, mRows);
    Ln(lnReg, safe, mRows);
    Add(lse, maxReg, lnReg, mRows);
    Compares<float, AscendC::CMPMODE::GT>(mPos, sumReg, 0.0f, mRows);
    Duplicate(infReg, std::numeric_limits<float>::infinity(), mRows);
    Duplicate(lowReg, std::numeric_limits<float>::lowest(), mRows);
    Select(sentinel, infReg, lowReg, mNoVis);
    Select(lse, lse, sentinel, mPos);
    StoreAlign(chunk, lse, mRows);
}

// Common offset view consumed by BlockOnlineSoftmaxMxFwd for both UB plans.
struct MxSoftmaxUbView {
    uint32_t s;
    uint32_t sBytes;
    uint32_t oTmp;
    uint32_t oTmpBytes;
    uint32_t oAcc;
    uint32_t oOut;
    uint32_t p;
    uint32_t pScale;
    uint32_t bcast;
    uint32_t chunk;
    uint32_t rowMax;
    uint32_t rowSum;
    uint32_t alpha;
    uint32_t redTmp;
    uint32_t redTmpBytes;
    uint32_t readback;
    bool legacy;
};

__aicore__ inline MxSoftmaxUbView MakeMxSoftmaxUbView(const fa950_mx_plan::UbPlanStaged& p)
{
    MxSoftmaxUbView view{};
    view.s = p.s;
    view.sBytes = p.sBytes;
    view.oTmp = p.oTmp;
    view.oTmpBytes = p.oTmpBytes;
    view.oAcc = p.oAcc;
    view.oOut = p.oOut;
    view.p = p.p;
    view.pScale = p.pScale;
    view.bcast = p.bcast;
    view.chunk = p.chunk;
    view.rowMax = p.rowMax;
    view.rowSum = p.rowSum;
    view.alpha = p.alpha;
    view.redTmp = p.redTmp;
    view.redTmpBytes = p.readback - p.redTmp;
    view.readback = p.readback;
    view.legacy = true;
    return view;
}

__aicore__ inline MxSoftmaxUbView MakeMxSoftmaxUbView(const fa950_mx_plan::UbPlanTransposed& p)
{
    MxSoftmaxUbView view{};
    view.s = p.s;
    view.sBytes = p.sBytes;
    view.oTmp = p.oTmp;
    view.oTmpBytes = p.oTmpBytes;
    view.oAcc = p.oAcc;
    view.oOut = p.oTmp;
    view.p = p.p;
    view.pScale = p.pScale;
    view.bcast = p.bcast;
    view.chunk = p.chunk;
    view.rowMax = p.rowMax;
    view.rowSum = p.rowSum;
    view.alpha = p.alpha;
    view.redTmp = p.redTmp;
    view.redTmpBytes = p.redTmpBytes;
    view.readback = p.readback;
    view.legacy = false;
    return view;
}

class BlockOnlineSoftmaxMxFwd {
  public:
    // Kept for the kernel's static_asserts and the host-budgeted chunk rows.
    static constexpr uint32_t kChunkRows = 8U;

    __aicore__ inline BlockOnlineSoftmaxMxFwd(Catlass::Arch::Resource<ArchTag>& resource,
                                              const fa950_mx_plan::L1Plan& l1Plan,
                                              const MxSoftmaxUbView& ubPlan, uint32_t qRows,
                                              uint32_t kvTile, uint32_t dvPad, uint32_t dv, float scaleValue,
                                              float softcapValue, int32_t windowLeft, int32_t windowRight)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dvPad_(dvPad), dv_(dv),
          subRows_(qRows / 2U), kvGroups_(kvTile / FaMx::GROUP_SIZE), scaleValue_(scaleValue),
          softcapValue_(softcapValue), windowLeft_(windowLeft), windowRight_(windowRight),
          sStageFloats_(ubPlan.sBytes / sizeof(float)), oTmpStageFloats_(ubPlan.oTmpBytes / sizeof(float))
    {
        ASCENDC_ASSERT((qRows_ % (2U * kChunkRows) == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "qRows must be a multiple of 16"); });
        ASCENDC_ASSERT((kvTile_ == 128U || kvTile_ == 256U),
                       { KERNEL_LOG(KERNEL_ERROR, "native MX forward hot path requires kvTile in {128, 256}"); });
        ASCENDC_ASSERT((kvGroups_ == kvTile_ / FaMx::GROUP_SIZE && (kvGroups_ == 4U || kvGroups_ == 8U)),
                       { KERNEL_LOG(KERNEL_ERROR, "kvGroups must follow kvTile / 32"); });
        ASCENDC_ASSERT((!ubPlan_.legacy || (kvTile_ == 128U && kvGroups_ == 4U && subRows_ <= 64U)),
                       { KERNEL_LOG(KERNEL_ERROR, "legacy MX path requires kvTile=128 and kvGroups=4"); });
        ASCENDC_ASSERT((subRows_ % 16U == 0U), { KERNEL_LOG(KERNEL_ERROR, "subRows must be a multiple of 16"); });
        ASCENDC_ASSERT((dv_ >= 1U && dv_ <= dvPad_ && dvPad_ % 16U == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "dv must fit inside a 16-aligned dvPad"); });
        // The debug readback slice is appended after redTmp; production reserves
        // none, and the scratch working set must always fit in redTmp.
        ASCENDC_ASSERT((ubPlan_.redTmpBytes >= kMxScratchBytes),
                       { KERNEL_LOG(KERNEL_ERROR, "redTmp must cover the MX scratch layout"); });

        sBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.s);
        oTmpBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oTmp);
        oAcc_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oAcc);
        // Legacy staged plan keeps a dedicated oOut staging slice; the slim
        // transposed plan aliases oOut onto oTmp[0] (see AlphaStagePtr).
        oOut_ = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(ubPlan_.oOut);
        p_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.p);
        pScale_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.pScale);
        bcast_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.bcast);
        chunk_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.chunk);
        rowMax_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowMax);
        rowSum_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowSum);
        alpha_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.alpha);
        redTmp_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.redTmp);
        MxInitPatternsVf(reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline BlockOnlineSoftmaxMxFwd(Catlass::Arch::Resource<ArchTag>& resource,
                                              const fa950_mx_plan::L1Plan& l1Plan,
                                              const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows,
                                              uint32_t kvTile, uint32_t dvPad, uint32_t dv, float scaleValue,
                                              float softcapValue, int32_t windowLeft, int32_t windowRight)
        : BlockOnlineSoftmaxMxFwd(resource, l1Plan, MakeMxSoftmaxUbView(ubPlan), qRows, kvTile, dvPad, dv, scaleValue,
                                  softcapValue, windowLeft, windowRight)
    {}

    __aicore__ inline BlockOnlineSoftmaxMxFwd(Catlass::Arch::Resource<ArchTag>& resource,
                                              const fa950_mx_plan::L1Plan& l1Plan,
                                              const fa950_mx_plan::UbPlanTransposed& ubPlan, uint32_t qRows,
                                              uint32_t kvTile, uint32_t dvPad, uint32_t dv, float scaleValue,
                                              float softcapValue, int32_t windowLeft, int32_t windowRight)
        : BlockOnlineSoftmaxMxFwd(resource, l1Plan, MakeMxSoftmaxUbView(ubPlan), qRows, kvTile, dvPad, dv, scaleValue,
                                  softcapValue, windowLeft, windowRight)
    {}

    // Once per launch, BEFORE the task loop: hand every S UB stage and every O
    // tmp UB stage to the AIC, and seed the two intra-core MTE3 -> V events.
    // The cross-core counters are never re-seeded afterwards: the per-tile
    // handshake below is balanced, so every counter is back at 1 after each
    // tile and the next task inherits a clean state.
    __aicore__ inline void InitFlags()
    {
        for (uint32_t s = 0U; s < fa950_mx_plan::UB_S_BUF_STAGES; ++s) {
            AivSetCrossCore<PIPE_V>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(s)));
        }
        for (uint32_t o = 0U; o < fa950_mx_plan::UB_OTMP_BUF_STAGES; ++o) {
            AivSetCrossCore<PIPE_V>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(o)));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kPEventId);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
    }

    // Once per launch, AFTER the task loop: drain the seeded MTE3 -> V events so
    // the kernel exits with every intra-core event balanced.
    __aicore__ inline void FinalizeFlags()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kPEventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
    }

    // Per task: only the online state is reset. The cross-core flags are NOT
    // touched; the store event ensures the previous task's final MTE3 store has
    // finished reading oOut (which aliases oTmp[0]) / oAcc / chunk before they
    // are overwritten. This wait is unconditional, so empty-tile and all-masked
    // tasks (StoreBf16 / StorePartialFp32 still issue the matching set) and
    // FlashDecode partial stores all leave the event balanced.
    //
    // activeRows_ is the number of real query rows this sub-core owns in the
    // current task. It bounds every per-tile vector loop: decode / FlashDecode
    // tiles mostly have one to sixteen live rows, so processing the padded
    // 16/32-row block would waste most of the AIV time.
    __aicore__ inline void ResetState(uint32_t qRowStart, uint32_t qLen, uint32_t headFusion, uint32_t maxQSeqlen)
    {
        pendingO_ = false;
        accumulated_ = false;
        emptyFilled_ = false;
        headFusion_ = headFusion;
        rowsPerHead_ = (headFusion > 1U) ? maxQSeqlen : 0U;
        const uint32_t absRowBase = qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const uint32_t physRows = (headFusion > 1U) ? (headFusion * maxQSeqlen) : qLen;
        if (physRows > absRowBase) {
            const uint32_t remain = physRows - absRowBase;
            activeRows_ = remain > subRows_ ? subRows_ : remain;
        } else {
            activeRows_ = 0U;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
        MxResetStateVf(reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()), subRows_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // One KV tile.
    // Stage t's O accumulation is deferred to the next tile iteration so the
    // AIC PV fixpipe for tile t overlaps the vector work of tile t+1 instead
    // of stalling the AIV. alpha(t) lives in its own double-buffered slice
    // (ubPlan.alpha + oStage * alphaBytes) because oOut now aliases oTmp[0].
    __aicore__ inline __ubuf__ float* AlphaStagePtr(uint32_t oStage)
    {
        if (ubPlan_.legacy) {
            return reinterpret_cast<__ubuf__ float*>(oOut_.GetPhyAddr()) + oStage * subRows_;
        }
        return reinterpret_cast<__ubuf__ float*>(alpha_.GetPhyAddr()) + oStage * subRows_;
    }

    __aicore__ inline void DrainPendingO()
    {
        if (!pendingO_) {
            return;
        }
        const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(pendingOStage_));
        AivWaitCrossCore<PIPE_V>(oFlag);
        AccumulateO(pendingOStage_, AlphaStagePtr(pendingOStage_));
        AscendC::PipeBarrier<PIPE_V>();
        AivSetCrossCore<PIPE_V>(oFlag);
        pendingO_ = false;
    }

    __aicore__ inline void operator()(const MxSoftmaxTask& task, uint32_t sStage, uint32_t pStage, uint32_t oStage)
    {
        const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
        const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));

        AivWaitCrossCore<PIPE_V>(sFlag);
        // The previous tile's P UB -> L1 copy must finish reading p_ before
        // this tile's vector work (fused softmax writes p_ directly) starts.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kPEventId);

        Softmax(task, sStage, AlphaStagePtr(oStage));
        AscendC::PipeBarrier<PIPE_V>();
        Quantize(sStage);
        AscendC::PipeBarrier<PIPE_V>();

        // S is fully consumed now, so the AIC may fixpipe the next tile over it.
        AivSetCrossCore<PIPE_V>(sFlag);

        // p_ and pScale_ are vector-written, then read by the UB -> L1 MTE3 copy.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kPEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kPEventId);
        AivWaitCrossCore<PIPE_MTE3>(pFlag);
        WriteL1P(pStage);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kPEventId);
        AivSetCrossCore<PIPE_MTE3>(pFlag);

        DrainPendingO();
        pendingO_ = true;
        pendingOStage_ = oStage;
    }

    // Two-pass Pass 1 (AIV side): consume the S tile, update the task-wide
    // running row max, and release S. S is not rewritten.
    __aicore__ inline void RowMaxPass(const MxSoftmaxTask& task, uint32_t sStage)
    {
        const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
        AivWaitCrossCore<PIPE_V>(sFlag);
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        __ubuf__ float* rowMaxPtr = reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr());
        const uint32_t absRowBase = task.qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const int32_t qLen = static_cast<int32_t>(task.qLen);
        const int32_t kvLen = static_cast<int32_t>(task.kvLen);
        const uint32_t maskMode = MaskModeFor(task, qLen, kvLen, absRowBase);
        switch (maskMode) {
        case 0U:
            MxRowMaxVf<false, 0U>(sStagePtr, rowMaxPtr, absRowBase, task.kvColStart, qLen, kvLen, windowLeft_,
                                  windowRight_, scaleValue_, softcapValue_, subRows_, activeRows_, kvTile_,
                                  rowsPerHead_);
            break;
        case 1U:
            MxRowMaxVf<false, 1U>(sStagePtr, rowMaxPtr, absRowBase, task.kvColStart, qLen, kvLen, windowLeft_,
                                  windowRight_, scaleValue_, softcapValue_, subRows_, activeRows_, kvTile_,
                                  rowsPerHead_);
            break;
        default:
            MxRowMaxVf<false, 2U>(sStagePtr, rowMaxPtr, absRowBase, task.kvColStart, qLen, kvLen, windowLeft_,
                                  windowRight_, scaleValue_, softcapValue_, subRows_, activeRows_, kvTile_,
                                  rowsPerHead_);
            break;
        }
        AscendC::PipeBarrier<PIPE_V>();
        AivSetCrossCore<PIPE_V>(sFlag);
    }

    // Two-pass Pass 2 (AIV side): fixed-max softmax, quantize, and UB -> L1P.
    __aicore__ inline void FixedMaxPass(const MxSoftmaxTask& task, uint32_t sStage, uint32_t pStage)
    {
        const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
        const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));

        AivWaitCrossCore<PIPE_V>(sFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kPEventId);

        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        __ubuf__ float* rowMaxPtr = reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr());
        __ubuf__ float* rowSumPtr = reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr());
        __ubuf__ uint8_t* scratchPtr = reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr());
        const uint32_t absRowBase = task.qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const int32_t qLen = static_cast<int32_t>(task.qLen);
        const int32_t kvLen = static_cast<int32_t>(task.kvLen);
        const uint32_t maskMode = MaskModeFor(task, qLen, kvLen, absRowBase);
        switch (maskMode) {
        case 0U:
            MxFixedMaxSoftmaxVf<false, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, scratchPtr, absRowBase, task.kvColStart,
                                           qLen, kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_, subRows_,
                                           activeRows_, kvTile_, kvGroups_, rowsPerHead_);
            break;
        case 1U:
            MxFixedMaxSoftmaxVf<false, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, scratchPtr, absRowBase, task.kvColStart,
                                           qLen, kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_, subRows_,
                                           activeRows_, kvTile_, kvGroups_, rowsPerHead_);
            break;
        default:
            MxFixedMaxSoftmaxVf<false, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, scratchPtr, absRowBase, task.kvColStart,
                                           qLen, kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_, subRows_,
                                           activeRows_, kvTile_, kvGroups_, rowsPerHead_);
            break;
        }
        AscendC::PipeBarrier<PIPE_V>();
        fusedDone_ = false;
        Quantize(sStage);
        AscendC::PipeBarrier<PIPE_V>();

        AivSetCrossCore<PIPE_V>(sFlag);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kPEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kPEventId);
        AivWaitCrossCore<PIPE_MTE3>(pFlag);
        WriteL1P(pStage);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kPEventId);
        AivSetCrossCore<PIPE_MTE3>(pFlag);
    }

    // Two-pass Pass 2 (AIV side): the AIC fixpipes the cross-tile L0C
    // accumulator directly into oAcc once per task. Hand the O buffer back to
    // the AIC immediately; the next task's fixpipe cannot reach oAcc until this
    // sub-core has finished the current task (sequential task loop and P
    // production).
    __aicore__ inline void AcquireTwoPassO()
    {
        const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(0U));
        AivWaitCrossCore<PIPE_V>(oFlag);
        accumulated_ = true;
        pendingO_ = false;
        AivSetCrossCore<PIPE_V>(oFlag);
    }

    // Final normalize, BF16 RNE cast and store into the caller's out / LSE
    // tensors. Rows past nrows are normalized in UB but never written, so the
    // store can never run past the caller's buffers. The caller must have
    // drained every pending O accumulation first; the BF16 staging buffer
    // aliases oTmp[0], and the trailing MTE3_V(kStoreEventId) set orders the
    // MTE3 reads of oOut before the next task's ResetState can touch oTmp.
    //
    // A row that never saw a live KV column has l == 0 exactly (kRowMaxInit sits
    // far above kMaskValue, so exp(s - m) underflows to 0), keeps out = 0 and
    // reports LSE = +inf, matching BF16 FA4 950 (design doc 10.7).
    __aicore__ inline void StoreBf16(const MxStoreTarget& t, AscendC::GlobalTensor<bfloat16_t> gOut,
                                     AscendC::GlobalTensor<float> gLse)
    {
        if (!accumulated_ && activeRows_ != 0U) {
            MxZeroORowsVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), 0U, activeRows_, dvPad_);
        }
        MxNormalizeCastBf16Vf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ bfloat16_t*>(oOut_.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()), activeRows_, dvPad_);
        AscendC::PipeBarrier<PIPE_V>();
        MxFinalizeLseVf(reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float*>(chunk_.GetPhyAddr()), subRows_);
        AscendC::PipeBarrier<PIPE_V>();
        if (t.headFusion > 1U && t.writeLse != 0U && activeRows_ != 0U) {
            // Expand each row's LSE scalar into one 32 B block so strided DMA
            // can scatter a per-head token run (row i lands at bcast_[i * 8]).
            AscendC::Brcb(bcast_.template ReinterpretCast<uint32_t>(), chunk_.template ReinterpretCast<uint32_t>(),
                          static_cast<uint8_t>((activeRows_ + 7U) / 8U), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kStoreEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kStoreEventId);

        if (t.nrows != 0U) {
            if (t.headFusion > 1U) {
                uint32_t done = 0U;
                while (done < t.nrows) {
                    const uint32_t physRow = t.rowBase + done;
                    const uint32_t hl = physRow / t.rowsPerHead;
                    const uint32_t tok0 = physRow - hl * t.rowsPerHead;
                    uint32_t seg = 0U;
                    if (tok0 < t.validRowsPerHead) {
                        seg = t.validRowsPerHead - tok0;
                        if (seg > t.nrows - done) {
                            seg = t.nrows - done;
                        }
                    } else {
                        // Skip this head's remaining padding rows.
                        seg = t.rowsPerHead - tok0;
                        if (seg > t.nrows - done) {
                            seg = t.nrows - done;
                        }
                    }
                    if (tok0 < t.validRowsPerHead) {
                        const uint64_t outBase = t.outRowBase + static_cast<uint64_t>(hl) * t.outHeadStride +
                                                 static_cast<uint64_t>(tok0) * t.outSeqStride;
                        // The UB staging row pitch is dvPad bf16, which is exactly
                        // AlignUp(dv * 2, 32) because dvPad = RoundUp(dv, 16): the
                        // source stride is always 0 and only the GM side needs one.
                        AscendC::DataCopyPad(
                            gOut[outBase], oOut_[done * dvPad_],
                            AscendC::DataCopyExtParams(
                                static_cast<uint16_t>(seg), static_cast<uint32_t>(dv_ * sizeof(bfloat16_t)), 0U,
                                static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(bfloat16_t)), 0U));
                        if (t.writeLse != 0U) {
                            const uint64_t lseBase = t.lseRowBase + static_cast<uint64_t>(hl) * t.lseHeadStride + tok0;
                            AscendC::DataCopyPad(
                                gLse[lseBase], bcast_[done * 8U],
                                AscendC::DataCopyExtParams(static_cast<uint16_t>(seg), sizeof(float), 0U, 0U, 0U));
                        }
                    }
                    done += seg;
                }
            } else {
                AscendC::DataCopyPad(
                    gOut[t.outRowBase], oOut_,
                    AscendC::DataCopyExtParams(static_cast<uint16_t>(t.nrows),
                                               static_cast<uint32_t>(dv_ * sizeof(bfloat16_t)), 0U,
                                               static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(bfloat16_t)), 0U));
                if (t.writeLse != 0U) {
                    AscendC::DataCopyPad(
                        gLse[t.lseRowBase], chunk_,
                        AscendC::DataCopyExtParams(1U, static_cast<uint32_t>(t.nrows * sizeof(float)), 0U, 0U, 0U));
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
    }

    // FlashDecode: FP32 partials, never normalized by the global LSE. An empty
    // row writes -FLT_MAX when the row is live in another split, which the
    // standalone fwd_combine classifies as a plain finite row and weights to
    // exactly 0, and +inf when no split can ever see a live column, which the
    // combine reports as +inf (design doc 10.7).
    __aicore__ inline void StorePartialFp32(const MxStoreTarget& t, const MxSoftmaxTask& task,
                                            AscendC::GlobalTensor<float> gPartialO,
                                            AscendC::GlobalTensor<float> gPartialLse)
    {
        // FlashDecode writes rows past qLen (activeRows_) as zeros, and a task
        // with no visible tile never touched oAcc, so zero every row it will
        // copy out.
        const uint32_t tailEnd = t.nrows < subRows_ ? t.nrows : subRows_;
        if (!accumulated_) {
            const uint32_t zeroEnd = activeRows_ > tailEnd ? activeRows_ : tailEnd;
            MxZeroORowsVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), 0U, zeroEnd, dvPad_);
        } else if (t.nrows > activeRows_) {
            MxZeroORowsVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), activeRows_, tailEnd, dvPad_);
        }
        MxNormalizeFp32Vf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()), activeRows_, dvPad_);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t rowBase = AscendC::GetSubBlockIdx() * subRows_;
        MxFinalizePartialLseVf(reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float*>(chunk_.GetPhyAddr()), subRows_,
                               task.qRowStart + rowBase, static_cast<int32_t>(task.qLen),
                               static_cast<int32_t>(task.kvLen), windowLeft_, windowRight_, rowsPerHead_);
        AscendC::PipeBarrier<PIPE_V>();
        if (t.headFusion > 1U && t.writeLse != 0U && activeRows_ != 0U) {
            AscendC::Brcb(bcast_.template ReinterpretCast<uint32_t>(), chunk_.template ReinterpretCast<uint32_t>(),
                          static_cast<uint8_t>((activeRows_ + 7U) / 8U), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(kStoreEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(kStoreEventId);

        // DataCopyPad UB source pitch is AlignUp(srcStride * 32 + burstLen, 32).
        // For FP32 rows dvPad * 4 can exceed AlignUp(dv * 4, 32) by one 32 B
        // block when dv % 16 is in 1..8, so compensate with srcStride 0 or 1.
        const uint32_t f32SrcStride = (dvPad_ * 4U - (((dv_ * 4U + 31U) / 32U) * 32U)) / 32U;
        if (t.nrows != 0U) {
            if (t.headFusion > 1U) {
                uint32_t done = 0U;
                while (done < t.nrows) {
                    const uint32_t physRow = t.rowBase + done;
                    const uint32_t hl = physRow / t.rowsPerHead;
                    const uint32_t tok0 = physRow - hl * t.rowsPerHead;
                    uint32_t seg = 0U;
                    if (tok0 < t.validRowsPerHead) {
                        seg = t.validRowsPerHead - tok0;
                        if (seg > t.nrows - done) {
                            seg = t.nrows - done;
                        }
                    } else {
                        seg = t.rowsPerHead - tok0;
                        if (seg > t.nrows - done) {
                            seg = t.nrows - done;
                        }
                    }
                    if (tok0 < t.validRowsPerHead) {
                        const uint64_t outBase = t.outRowBase + static_cast<uint64_t>(hl) * t.outHeadStride +
                                                 static_cast<uint64_t>(tok0) * t.outSeqStride;
                        AscendC::DataCopyPad(gPartialO[outBase], oAcc_[done * dvPad_],
                                             AscendC::DataCopyExtParams(
                                                 static_cast<uint16_t>(seg), static_cast<uint32_t>(dv_ * sizeof(float)),
                                                 f32SrcStride,
                                                 static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(float)), 0U));
                        if (t.writeLse != 0U) {
                            const uint64_t lseBase = t.lseRowBase + static_cast<uint64_t>(hl) * t.lseHeadStride + tok0;
                            AscendC::DataCopyPad(
                                gPartialLse[lseBase], bcast_[done * 8U],
                                AscendC::DataCopyExtParams(static_cast<uint16_t>(seg), sizeof(float), 0U, 0U, 0U));
                        }
                    }
                    done += seg;
                }
            } else {
                AscendC::DataCopyPad(gPartialO[t.outRowBase], oAcc_,
                                     AscendC::DataCopyExtParams(static_cast<uint16_t>(t.nrows),
                                                                static_cast<uint32_t>(dv_ * sizeof(float)),
                                                                f32SrcStride, 0U, 0U));
                AscendC::DataCopyPad(
                    gPartialLse[t.lseRowBase], chunk_,
                    AscendC::DataCopyExtParams(1U, static_cast<uint32_t>(t.nrows * sizeof(float)), 0U, 0U, 0U));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
    }

  private:
    static constexpr int32_t kPEventId = 0;
    static constexpr int32_t kStoreEventId = 1;

    // Classify the mask for one KV tile. Full means every active row sees every
    // column of the tile and the tile is inside kvLen; Causal is the
    // bottom-right diagonal with unlimited left; General handles arbitrary
    // lengths and sliding windows.
    __aicore__ inline uint32_t MaskModeFor(const MxSoftmaxTask& task, int32_t qLen, int32_t kvLen,
                                           uint32_t absRowBase) const
    {
        const int32_t colStart = static_cast<int32_t>(task.kvColStart);
        uint32_t maskMode = 2U;
        if (activeRows_ == 0U) {
            maskMode = 0U;
        } else {
            const int32_t kvLast = kvLen - 1;
            int32_t firstRow = static_cast<int32_t>(absRowBase);
            int32_t lastRow = firstRow + static_cast<int32_t>(activeRows_) - 1;
            if (rowsPerHead_ > 0U) {
                // Fused rows map to token = physicalRow % rowsPerHead. When a
                // head has padding rows (qLen < rowsPerHead) or the sub-core's
                // contiguous physical rows wrap a head boundary, conservatively
                // intersect over all qLen tokens.
                const uint32_t tokStart = absRowBase % rowsPerHead_;
                if (rowsPerHead_ != static_cast<uint32_t>(qLen) || tokStart + activeRows_ > rowsPerHead_) {
                    firstRow = 0;
                    lastRow = qLen - 1;
                } else {
                    firstRow = static_cast<int32_t>(tokStart);
                    lastRow = firstRow + static_cast<int32_t>(activeRows_) - 1;
                }
            }
            const int32_t centerFirst = firstRow + kvLen - qLen;
            const int32_t centerLast = lastRow + kvLen - qLen;
            int32_t lo = 0;
            int32_t hi = kvLast;
            // Visible sets shift right with the row index, so the
            // intersection over the tile's rows has its lower bound on the
            // last row and its upper bound on the first row.
            if (windowLeft_ >= 0) {
                lo = centerLast - windowLeft_;
                if (lo < 0) {
                    lo = 0;
                }
            }
            if (windowRight_ >= 0) {
                hi = centerFirst + windowRight_;
                if (hi > kvLast) {
                    hi = kvLast;
                }
            }
            const int32_t colLast = colStart + static_cast<int32_t>(kvTile_) - 1;
            if (lo <= colStart && hi >= colLast && colLast <= kvLast) {
                maskMode = 0U;
            } else if (windowLeft_ < 0 && windowRight_ == 0) {
                maskMode = 1U;
            }
        }
        return maskMode;
    }

    // Round 8 Task C: A/B gating for the generalized fused VF. Softcap removes
    // the expensive duplicated transform, SWA/general masks remove the writeback
    // + separate quantize, and transposed causal tiles overlap better. Plain
    // legacy D128 causal and headFusion packing row/padding modulo did not gain.
    __aicore__ inline bool FusedGeneralEligible(uint32_t maskMode, bool legacy) const
    {
        if (!kMxFusedGeneralEnable || activeRows_ == 0U || scaleValue_ <= 0.0f || rowsPerHead_ != 0U) {
            return false;
        }
        if (softcapValue_ > 0.0f) {
            return true;
        }
        if (maskMode == 2U) {
            return true;
        }
        return !legacy && maskMode == 1U;
    }

    // Round 8 Task C: generalized fused softmax+quantize dispatch (mask /
    // softcap / padding rows), sharing one VF for legacy and transposed plans.
    __aicore__ inline void SoftmaxFusedGeneral(const MxSoftmaxTask& task, uint32_t sStage, __ubuf__ float* alphaPtr,
                                               uint32_t maskMode, uint32_t absRowBase, bool legacy)
    {
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        __ubuf__ float* rowMaxPtr = reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr());
        __ubuf__ float* rowSumPtr = reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr());
        __ubuf__ uint8_t* pPtr = reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr());
        __ubuf__ uint8_t* pScalePtr = reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr());
        __ubuf__ uint8_t* scratchPtr = reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr());
        const uint32_t scratchVariant = legacy ? 1U : 0U;
        const int32_t qLen = static_cast<int32_t>(task.qLen);
        const int32_t kvLen = static_cast<int32_t>(task.kvLen);
#define MX_GF_DISPATCH(SOFTCAP)                                                                                        \
    switch (maskMode) {                                                                                                \
    case 0U:                                                                                                           \
        MxSoftmaxQuantFusedGeneralVf<SOFTCAP, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,          \
                                                   scratchPtr, scratchVariant, absRowBase, task.kvColStart, qLen,      \
                                                   kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_,       \
                                                   subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);           \
        break;                                                                                                         \
    case 1U:                                                                                                           \
        MxSoftmaxQuantFusedGeneralVf<SOFTCAP, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,          \
                                                   scratchPtr, scratchVariant, absRowBase, task.kvColStart, qLen,      \
                                                   kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_,       \
                                                   subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);           \
        break;                                                                                                         \
    default:                                                                                                           \
        MxSoftmaxQuantFusedGeneralVf<SOFTCAP, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,          \
                                                   scratchPtr, scratchVariant, absRowBase, task.kvColStart, qLen,      \
                                                   kvLen, windowLeft_, windowRight_, scaleValue_, softcapValue_,       \
                                                   subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);           \
        break;                                                                                                         \
    }
        if (softcapValue_ > 0.0f) {
            MX_GF_DISPATCH(true)
        } else {
            MX_GF_DISPATCH(false)
        }
#undef MX_GF_DISPATCH
    }

    // scale -> softcap -> mask -> rowmax / alpha / running max -> p -> rowsum.
    __aicore__ inline void Softmax(const MxSoftmaxTask& task, uint32_t sStage, __ubuf__ float* alphaPtr)
    {
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        __ubuf__ float* rowMaxPtr = reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr());
        __ubuf__ float* rowSumPtr = reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr());
        __ubuf__ uint8_t* scratchPtr = reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr());
        const uint32_t absRowBase = task.qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const int32_t qLen = static_cast<int32_t>(task.qLen);
        const int32_t kvLen = static_cast<int32_t>(task.kvLen);
        const uint32_t maskMode = MaskModeFor(task, qLen, kvLen, absRowBase);

        fusedDone_ = false;
        if (ubPlan_.legacy) {
            if (maskMode == 0U && activeRows_ > 0U && softcapValue_ <= 0.0f && scaleValue_ > 0.0f &&
                (rowsPerHead_ == 0U || rowsPerHead_ == static_cast<uint32_t>(qLen))) {
                __ubuf__ uint8_t* pPtr = reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr());
                __ubuf__ uint8_t* pScalePtr = reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr());
                const bool partial = activeRows_ < subRows_;
                if (partial) {
                    if (subRows_ == 64U) {
                        MxSoftmaxQuantFusedFullVfLegacy<64U, true>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                   pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else if (subRows_ == 48U) {
                        MxSoftmaxQuantFusedFullVfLegacy<48U, true>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                   pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else if (subRows_ == 32U) {
                        MxSoftmaxQuantFusedFullVfLegacy<32U, true>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                   pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else {
                        MxSoftmaxQuantFusedFullVfLegacy<16U, true>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                   pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    }
                } else {
                    if (subRows_ == 64U) {
                        MxSoftmaxQuantFusedFullVfLegacy<64U, false>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                    pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else if (subRows_ == 48U) {
                        MxSoftmaxQuantFusedFullVfLegacy<48U, false>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                    pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else if (subRows_ == 32U) {
                        MxSoftmaxQuantFusedFullVfLegacy<32U, false>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                    pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    } else {
                        MxSoftmaxQuantFusedFullVfLegacy<16U, false>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr,
                                                                    pScalePtr, scratchPtr, scaleValue_, activeRows_);
                    }
                }
                fusedDone_ = true;
                return;
            }
            if (FusedGeneralEligible(maskMode, true)) {
                SoftmaxFusedGeneral(task, sStage, alphaPtr, maskMode, absRowBase, true);
                fusedDone_ = true;
                return;
            }
            if (softcapValue_ > 0.0f) {
                switch (maskMode) {
                case 0U:
                    MxSoftmaxVfLegacy<true, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                case 1U:
                    MxSoftmaxVfLegacy<true, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                default:
                    MxSoftmaxVfLegacy<true, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                }
            } else {
                switch (maskMode) {
                case 0U:
                    MxSoftmaxVfLegacy<false, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                 task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                 softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                case 1U:
                    MxSoftmaxVfLegacy<false, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                 task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                 softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                default:
                    MxSoftmaxVfLegacy<false, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                                 task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                                 softcapValue_, subRows_, activeRows_, rowsPerHead_);
                    break;
                }
            }
            return;
        }
        if (maskMode == 0U && activeRows_ > 0U && softcapValue_ <= 0.0f && scaleValue_ > 0.0f &&
            (rowsPerHead_ == 0U || rowsPerHead_ == static_cast<uint32_t>(qLen))) {
            __ubuf__ uint8_t* pPtr = reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr());
            __ubuf__ uint8_t* pScalePtr = reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr());
            if (kvGroups_ == 4U) {
                if (subRows_ == 64U) {
                    MxSoftmaxQuantFusedFullVf<64U, 4U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else if (subRows_ == 48U) {
                    MxSoftmaxQuantFusedFullVf<48U, 4U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else if (subRows_ == 32U) {
                    MxSoftmaxQuantFusedFullVf<32U, 4U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else {
                    MxSoftmaxQuantFusedFullVf<16U, 4U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                }
            } else {
                if (subRows_ == 64U) {
                    MxSoftmaxQuantFusedFullVf<64U, 8U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else if (subRows_ == 48U) {
                    MxSoftmaxQuantFusedFullVf<48U, 8U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else if (subRows_ == 32U) {
                    MxSoftmaxQuantFusedFullVf<32U, 8U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                } else {
                    MxSoftmaxQuantFusedFullVf<16U, 8U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, pPtr, pScalePtr,
                                                       scratchPtr, scaleValue_, activeRows_);
                }
            }
            fusedDone_ = true;
            return;
        }
        if (FusedGeneralEligible(maskMode, false)) {
            SoftmaxFusedGeneral(task, sStage, alphaPtr, maskMode, absRowBase, false);
            fusedDone_ = true;
            return;
        }
        if (softcapValue_ > 0.0f) {
            switch (maskMode) {
            case 0U:
                MxSoftmaxVf<true, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            case 1U:
                MxSoftmaxVf<true, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            default:
                MxSoftmaxVf<true, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            }
        } else {
            switch (maskMode) {
            case 0U:
                MxSoftmaxVf<false, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            case 1U:
                MxSoftmaxVf<false, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            default:
                MxSoftmaxVf<false, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, kvTile_, kvGroups_, rowsPerHead_);
                break;
            }
        }
    }

    // Dynamic per-32 E8M0 quantization of the sub-core's rows.
    __aicore__ inline void Quantize(uint32_t sStage)
    {
        if (activeRows_ == 0U) {
            // Seed P data / P-scale once per task (inside the tile loop after
            // the kPEventId wait so the previous task's MTE3 copy is drained).
            if (!emptyFilled_) {
                MxFillEmptySubcoreVf(reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr()), subRows_, kvTile_,
                                     kvGroups_);
                emptyFilled_ = true;
            }
            return;
        }
        if (fusedDone_) {
            return;
        }
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        if (ubPlan_.legacy) {
            MxQuantizeVfLegacy(sStagePtr, reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr()), subRows_);
        } else {
            MxQuantizeVf(sStagePtr, reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint8_t*>(redTmp_.GetPhyAddr()), subRows_, kvGroups_);
        }
    }

    // UB -> L1P, no GM transit.
    //
    // P data: the staging is row-major, the L1 slot is zN, so one burst per
    // (row fractal, 32-column block) of 16 x 32 B blocks with a source stride of
    // kvTile - 32 B. In L1 zN a fixed column block g and row fractal f live at
    //   g * (RoundUp(qRows, 16) * 32) + f * 512
    // and the 16 rows of the fractal are 16 consecutive 32 B blocks.
    //
    // P scale: the staging is already zZ, so it is a single burst into this
    // sub-core's half of the slot.
    __aicore__ inline void WriteL1P(uint32_t pStage)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t colBlocks = kvTile_ / 32U;
        const uint32_t znColBlockStride = fa950_mx_plan::RoundUpTo(qRows_, 16U) * 32U;

        // p_ is already staged as [g][subRows][32] zN column blocks: one
        // DataCopy covers all kvGroups with a per-block destination stride.
        auto pDataBytes = L1PDataBytes(resource_, l1Plan_, pStage);
        AscendC::DataCopyParams dataParams;
        dataParams.blockCount = static_cast<uint16_t>(colBlocks);
        dataParams.blockLen = static_cast<uint16_t>(subRows_);
        dataParams.srcStride = 0U;
        dataParams.dstStride = static_cast<uint16_t>(znColBlockStride / 32U - subRows_);
        AscendC::DataCopy(pDataBytes[subBlockIdx * subRows_ * 32U], p_, dataParams);

        auto pScaleBytes = L1PScaleBytes(resource_, l1Plan_, pStage);
        AscendC::DataCopyParams scaleParams;
        scaleParams.blockCount = 1U;
        scaleParams.blockLen = fa950_mx_plan::ScaleTileBytesA(subRows_, kvGroups_) / 32U;
        scaleParams.srcStride = 0U;
        scaleParams.dstStride = 0U;
        AscendC::DataCopy(pScaleBytes[subBlockIdx * fa950_mx_plan::PScaleHalfBytes(qRows_, kvTile_)], pScale_,
                          scaleParams);
    }

    // O_acc = O_acc * alpha + O_tmp, row by row.
    __aicore__ inline void AccumulateO(uint32_t oStage, __ubuf__ float* alphaPtr)
    {
        __ubuf__ float* oTmpPtr = reinterpret_cast<__ubuf__ float*>(oTmpBase_.GetPhyAddr()) + oStage * oTmpStageFloats_;
        if (!accumulated_) {
            MxCopyOVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), oTmpPtr, activeRows_, dvPad_);
            accumulated_ = true;
            return;
        }
        MxAccumulateOVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), oTmpPtr, alphaPtr, activeRows_, dvPad_);
    }

    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    MxSoftmaxUbView ubPlan_;
    uint32_t qRows_;
    uint32_t kvTile_;
    uint32_t dvPad_;
    uint32_t dv_;
    uint32_t subRows_;
    uint32_t activeRows_{0U};
    uint32_t headFusion_{1U};
    uint32_t rowsPerHead_{0U};
    uint32_t kvGroups_;
    float scaleValue_;
    float softcapValue_;
    int32_t windowLeft_;
    int32_t windowRight_;
    uint32_t sStageFloats_;
    uint32_t oTmpStageFloats_;

    AscendC::LocalTensor<float> sBase_;
    AscendC::LocalTensor<float> oTmpBase_;
    AscendC::LocalTensor<float> oAcc_;
    AscendC::LocalTensor<bfloat16_t> oOut_;
    AscendC::LocalTensor<uint8_t> p_;
    AscendC::LocalTensor<uint8_t> pScale_;
    AscendC::LocalTensor<float> bcast_;
    AscendC::LocalTensor<float> chunk_;
    AscendC::LocalTensor<float> rowMax_;
    AscendC::LocalTensor<float> rowSum_;
    AscendC::LocalTensor<float> alpha_;
    AscendC::LocalTensor<uint8_t> redTmp_;
    bool fusedDone_ = false;
    bool emptyFilled_{false};
    bool accumulated_{false};
    bool pendingO_{false};
    uint32_t pendingOStage_{0U};
};

} // namespace FaMxBlock

#endif // FA950_COMMON_MXFP8_ONLINE_SOFTMAX_MX_FWD_HPP
