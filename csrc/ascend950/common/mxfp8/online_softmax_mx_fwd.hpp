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
// Row ownership: with a SPLIT_M fixpipe, sub-core 0 owns rows [0, qRows/2) and
// sub-core 1 rows [qRows/2, qRows), each in its own UB instance at the same
// logical addresses. Nothing here adds a sub-core offset to a UB address.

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
    uint32_t rowBase{0};
    uint32_t outHeadStride{0};
    uint32_t lseHeadStride{0};
};

// ─── register-based (__simd_vf__) kernels ───────────────────────────────────
//
// The native MX forward path always uses kvTile = 128 (2 x 64 fp32 lanes),
// subRows in {16, 32, 64} and kvGroups = 4. The constructor asserts these, so
// the VF bodies below can keep the geometry fixed.

// scale -> softcap -> mask -> rowmax / alpha / running max -> p -> rowsum.
//
// The order matches production exactly: the mask is added AFTER the scale and
// the softcap, so a masked column ends at ~-3e38 and exp() of it is exactly 0.
// The loop is branch-free on purpose: the mask range is derived with scalar
// arithmetic and applied with vector predicates, so the vector thread keeps a
// hardware VLOOP and the per-row max / sum reductions are packed with
// StoreUnAlign. The online update (m_new, alpha, rowSum) is done once per tile
// across all rows as two vector operations instead of once per row.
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
                                    __ubuf__ float* alphaUb, __ubuf__ float* scratch, uint32_t absRowBase,
                                    uint32_t kvColStart, int32_t qLen, int32_t kvLen, int32_t windowLeft,
                                    int32_t windowRight, float scale, float softcap, uint32_t subRows,
                                    uint32_t activeRows, uint32_t rowsPerHead = 0U)
{
    using namespace AscendC::MicroAPI;
    constexpr int32_t kKvTile = 128;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> colIdx0;
    RegTensor<int32_t> colIdx1;
    Arange<int32_t>(colIdx0, static_cast<int32_t>(0));
    Arange<int32_t>(colIdx1, static_cast<int32_t>(64));
    MaskReg low32;
    MaskReg high32;
    Compares<int32_t, AscendC::CMPMODE::LT>(low32, colIdx0, static_cast<int32_t>(32), full);
    Compares<int32_t, AscendC::CMPMODE::GE>(high32, colIdx0, static_cast<int32_t>(32), full);

    // Scratch layout inside the unused wide chunk slice:
    //   [newMax: subRows] [newSum: subRows] [quantAbs: 4 * subRows]
    // The quantAbs block holds four 32-element group amaxes per row for every
    // 16-row fractal in the L1 scale layout order (64 floats per fractal).
    __ubuf__ float* newMax = scratch;
    __ubuf__ float* newSum = scratch + subRows;
    __ubuf__ float* quantAbsAll = scratch + 2U * subRows;

    RegTensor<float> zeroReg;
    Duplicate(zeroReg, 0.0f, full);
    RegTensor<float> maskValueReg;
    if constexpr (kMaskMode != 0U) {
        Duplicate(maskValueReg, FaMx::kMaskValue, full);
    }
    const uint32_t quantFloats = subRows * 4U;
    for (uint32_t off = 0U; off < quantFloats; off += 64U) {
        StoreAlign(quantAbsAll + off, zeroReg, full);
    }

    if (activeRows == 0U) {
        return;
    }
    uint32_t active = activeRows;
    MaskReg mActive = UpdateMask<float>(active);

    int32_t loLimit = 0;
    int32_t hiLimit = 0;
    if constexpr (kMaskMode == 2U) {
        loLimit = (windowLeft >= 0) ? windowLeft : 1000000000;
        hiLimit = (windowRight >= 0) ? windowRight : 1000000000;
    }
    const int32_t kvLast = kvLen - 1;
    const int32_t centerBase = kvLen - qLen;
    const int32_t colStartI = static_cast<int32_t>(kvColStart);

    // ── Pass 1: scale (+ softcap) + mask + per-row max ─────────────────────
    __ubuf__ float* newMaxStart = newMax;
    __ubuf__ float* newMaxPtr = newMax;
    UnalignRegForStore maxUreg;
    // Fused GQA heads pack headFusion * qLen rows into one tile as
    // hl * rowsPerHead + token; the mask uses the token index, not the physical
    // row. Keep a running token counter so the hot loop avoids per-row modulo.
    const bool fusedRows = rowsPerHead > 0U;
    int32_t fusedTok = 0;
    if (fusedRows) {
        fusedTok = static_cast<int32_t>(absRowBase % rowsPerHead);
    }
    for (uint32_t r = 0U; r < activeRows; ++r) {
        __ubuf__ float* sRow = sStage + r * kKvTile;
        RegTensor<float> s0;
        RegTensor<float> s1;
        LoadAlign(s0, sRow);
        LoadAlign(s1, sRow + 64U);
        Muls(s0, s0, scale, full);
        Muls(s1, s1, scale, full);
        if constexpr (kSoftcap) {
            RegTensor<float> e;
            RegTensor<float> den;
            Mins(s0, s0, 17.6f, full);
            Mins(s1, s1, 17.6f, full);
            Exp(e, s0, full);
            Adds(den, e, 1.0f, full);
            Adds(e, e, -1.0f, full);
            Muls(e, e, softcap, full);
            Div(s0, e, den, full);
            Exp(e, s1, full);
            Adds(den, e, 1.0f, full);
            Adds(e, e, -1.0f, full);
            Muls(e, e, softcap, full);
            Div(s1, e, den, full);
        }
        if constexpr (kMaskMode != 0U) {
            // Only active rows (token < qLen) reach this loop, so the row is
            // always valid and no invalid-row term is needed.
            const int32_t absRow = fusedRows ? fusedTok : (static_cast<int32_t>(absRowBase) + static_cast<int32_t>(r));
            MaskReg vis0;
            MaskReg vis1;
            if constexpr (kMaskMode == 1U) {
                const int32_t p = absRow + centerBase - colStartI;
                Compares<int32_t, AscendC::CMPMODE::LE>(vis0, colIdx0, p, full);
                Compares<int32_t, AscendC::CMPMODE::LE>(vis1, colIdx1, p, full);
            } else {
                const int32_t center = absRow + centerBase;
                const int32_t rawLo = center - loLimit;
                const int32_t rawHi = center + hiLimit;
                const int32_t absLo = rawLo > 0 ? rawLo : 0;
                const int32_t absHi = rawHi < kvLast ? rawHi : kvLast;
                const int32_t tLo = absLo - colStartI;
                const int32_t tHi = absHi - colStartI;
                MaskReg ge;
                MaskReg le;
                Compares<int32_t, AscendC::CMPMODE::GE>(ge, colIdx0, tLo, full);
                Compares<int32_t, AscendC::CMPMODE::LE>(le, colIdx0, tHi, full);
                And(vis0, ge, le, full);
                Compares<int32_t, AscendC::CMPMODE::GE>(ge, colIdx1, tLo, full);
                Compares<int32_t, AscendC::CMPMODE::LE>(le, colIdx1, tHi, full);
                And(vis1, ge, le, full);
            }
            Select(s0, s0, maskValueReg, vis0);
            Select(s1, s1, maskValueReg, vis1);
            if (fusedRows) {
                ++fusedTok;
                if (fusedTok >= static_cast<int32_t>(rowsPerHead)) {
                    fusedTok = 0;
                }
            }
        }
        StoreAlign(sRow, s0, full);
        StoreAlign(sRow + 64U, s1, full);

        RegTensor<float> maxTmp;
        RegTensor<float> maxRed;
        Max(maxTmp, s0, s1, full);
        Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(maxRed, maxTmp, full);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxPtr, maxRed, maxUreg, 1U);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(newMaxPtr, maxUreg, 0U);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // One vector update of the running max and alpha for all active rows.
    RegTensor<float> oldMax;
    RegTensor<float> tileMax;
    RegTensor<float> newMaxReg;
    RegTensor<float> alphaReg;
    LoadAlign(oldMax, rowMax);
    LoadAlign(tileMax, newMaxStart);
    Max(newMaxReg, oldMax, tileMax, mActive);
    ExpSub(alphaReg, oldMax, newMaxReg, mActive);
    StoreAlign(rowMax, newMaxReg, mActive);
    StoreAlign(alphaUb, alphaReg, mActive);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ── Pass 2: p = exp(s - m_new), row sum, and fused group amax ──────────
    __ubuf__ float* newSumStart = newSum;
    __ubuf__ float* newSumPtr = newSum;
    UnalignRegForStore sumUreg;
    const uint32_t fractals = subRows / 16U;
    const uint32_t activeFractals = (activeRows + 15U) / 16U;
    for (uint32_t f = 0U; f < activeFractals && f < fractals; ++f) {
        const uint32_t rowStart = f * 16U;
        const uint32_t remain = activeRows - rowStart;
        const uint32_t rowsHere = remain > 16U ? 16U : remain;
        __ubuf__ float* amax0Ptr = quantAbsAll + f * 64U;
        __ubuf__ float* amax1Ptr = amax0Ptr + 32U;
        UnalignRegForStore uregA;
        UnalignRegForStore uregB;
        for (uint32_t rr = 0U; rr < rowsHere; ++rr) {
            const uint32_t r = rowStart + rr;
            __ubuf__ float* sRow = sStage + r * kKvTile;
            RegTensor<float> maxBrc;
            RegTensor<float> p0;
            RegTensor<float> p1;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(maxBrc, rowMax + r);
            LoadAlign(p0, sRow);
            LoadAlign(p1, sRow + 64U);
            ExpSub(p0, p0, maxBrc, full);
            ExpSub(p1, p1, maxBrc, full);
            StoreAlign(sRow, p0, full);
            StoreAlign(sRow + 64U, p1, full);

            RegTensor<float> sumVec;
            RegTensor<float> sumRed;
            Add(sumVec, p0, p1, full);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sumRed, sumVec, full);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newSumPtr, sumRed, sumUreg, 1U);

            // p is non-negative, so max(p) is max(|p|).
            RegTensor<float> a0;
            RegTensor<float> a1;
            RegTensor<float> a2;
            RegTensor<float> a3;
            Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(a0, p0, low32);
            Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(a1, p0, high32);
            Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(a2, p1, low32);
            Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(a3, p1, high32);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(amax0Ptr, a0, uregA, 1U);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(amax0Ptr, a1, uregA, 1U);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(amax1Ptr, a2, uregB, 1U);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(amax1Ptr, a3, uregB, 1U);
        }
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(amax0Ptr, uregA, 0U);
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(amax1Ptr, uregB, 0U);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(newSumPtr, sumUreg, 0U);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // l = l * alpha + tileSum for all active rows in one vector update.
    RegTensor<float> oldSum;
    RegTensor<float> tileSum;
    RegTensor<float> alphaLoad;
    RegTensor<float> newSumReg;
    LoadAlign(oldSum, rowSum);
    LoadAlign(tileSum, newSumStart);
    LoadAlign(alphaLoad, alphaUb);
    Mul(newSumReg, oldSum, alphaLoad, mActive);
    Add(newSumReg, newSumReg, tileSum, mActive);
    StoreAlign(rowSum, newSumReg, mActive);
}

// Dynamic per-32 E8M0 quantization of the sub-core's rows.
//
// p is the FP32 softmax output in sStage ([subRows][128]); its per-group amax
// has already been collected by MxSoftmaxVf into quantAbsAll. The quantizer
// walks one 16-row fractal at a time:
//   B. vector-compute the E8M0 exponent with GroupExponent's strict
//      mantissa > 0x600000 rule, clamp [-127, 127], force 0 for amax <= 0, and
//      emit the scale bytes plus the exact 2^-e reciprocals;
//   C. multiply, RNE-cast to E4M3FN and pack 64 columns per 64-byte store.
// A padded group has p == 0, so its exponent is 0 (scale byte E8M0_ONE), which
// is exactly what the CPU golden emits for an all-zero group.
__simd_vf__ inline void MxQuantizeVf(__ubuf__ float* sStage, __ubuf__ uint8_t* p, __ubuf__ uint8_t* pScale,
                                     __ubuf__ float* scratch, __ubuf__ float* quantMul, uint32_t subRows,
                                     uint32_t activeRows)
{
    using namespace AscendC::MicroAPI;
    constexpr int32_t kKvTile = 128;
    constexpr static CastTrait castTraitFp32ToFp8 = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg fullB8 = CreateMask<uint8_t, MaskPattern::ALL>();
    __ubuf__ float* quantAbsAll = scratch + 2U * subRows;

    const uint32_t fractals = subRows / 16U;
    for (uint32_t f = 0U; f < fractals; ++f) {
        __ubuf__ float* quantAbs = quantAbsAll + f * 64U;
        // Phase B: 64-lane exponent / scale byte / reciprocal computation.
        RegTensor<float> amaxReg;
        LoadAlign(amaxReg, quantAbs);
        MaskReg posMask;
        Compares<float, AscendC::CMPMODE::GT>(posMask, amaxReg, 0.0f, full);
        RegTensor<uint32_t> expU;
        RegTensor<uint32_t> mantU;
        RegTensor<uint32_t> maskFF;
        RegTensor<uint32_t> maskMant;
        Duplicate(maskFF, static_cast<uint32_t>(0xFFU), full);
        Duplicate(maskMant, static_cast<uint32_t>(0x7FFFFFU), full);
        ShiftRights(expU, (RegTensor<uint32_t>&)amaxReg, static_cast<int16_t>(23), full);
        And(expU, expU, maskFF, full);
        And(mantU, (RegTensor<uint32_t>&)amaxReg, maskMant, full);
        MaskReg incMask;
        Compares<uint32_t, AscendC::CMPMODE::GT>(incMask, mantU, static_cast<uint32_t>(0x600000U), full);

        RegTensor<int32_t> expI;
        Adds(expI, (RegTensor<int32_t>&)expU, -135, full);
        RegTensor<int32_t> oneI;
        RegTensor<int32_t> zeroI;
        RegTensor<int32_t> incI;
        Duplicate(oneI, static_cast<int32_t>(1), full);
        Duplicate(zeroI, static_cast<int32_t>(0), full);
        Select(incI, oneI, zeroI, incMask);
        Add(expI, expI, incI, full);
        Maxs(expI, expI, -127, full);
        Mins(expI, expI, 127, full);
        Select(expI, expI, zeroI, posMask);

        RegTensor<int32_t> byteI;
        Adds(byteI, expI, 127, full);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(pScale + f * 64U, (RegTensor<uint8_t>&)byteI, fullB8);

        RegTensor<int32_t> c127;
        RegTensor<int32_t> recipI;
        RegTensor<uint32_t> recipU;
        Duplicate(c127, static_cast<int32_t>(127), full);
        Sub(recipI, c127, expI, full);
        ShiftLefts(recipU, (RegTensor<uint32_t>&)recipI, static_cast<int16_t>(23), full);
        // Expand the 64 zZ-ordered reciprocals (2 per row for the two halves)
        // by x4 so E2B_B32 can broadcast each group reciprocal to 32 lanes.
        // Two Interleave levels turn r[i] -> r[i]x4 and split the 256 floats
        // into half0 rows 0..7 / 8..15 and half1 rows 0..7 / 8..15.
        RegTensor<float> recLo;
        RegTensor<float> recHi;
        RegTensor<float> expA;
        RegTensor<float> expB;
        RegTensor<float> expC;
        RegTensor<float> expD;
        Interleave(recLo, recHi, (RegTensor<float>&)recipU, (RegTensor<float>&)recipU);
        Interleave(expA, expB, recLo, recLo);
        Interleave(expC, expD, recHi, recHi);
        StoreAlign(quantMul, expA, full);
        StoreAlign(quantMul + 64U, expB, full);
        StoreAlign(quantMul + 128U, expC, full);
        StoreAlign(quantMul + 192U, expD, full);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        // Phase C: multiply by the group reciprocals and pack to E4M3FN bytes.
        const uint32_t rowStart = f * 16U;
        uint32_t rowsHere = 0U;
        if (activeRows > rowStart) {
            const uint32_t remain = activeRows - rowStart;
            rowsHere = remain > 16U ? 16U : remain;
        }
        for (uint32_t rr = 0U; rr < rowsHere; ++rr) {
            const uint32_t row = rowStart + rr;
            for (uint32_t h = 0U; h < 2U; ++h) {
                __ubuf__ float* rowS = sStage + row * kKvTile + h * 64U;
                RegTensor<float> pReg;
                RegTensor<float> recipVec;
                RegTensor<float> scaled;
                RegTensor<float8_e4m3_t> qReg;
                LoadAlign(pReg, rowS);
                LoadAlign<float, LoadDist::DIST_E2B_B32>(recipVec, quantMul + h * 128U + rr * 8U);
                Mul(scaled, pReg, recipVec, full);
                Cast<float8_e4m3_t, float, castTraitFp32ToFp8>(qReg, scaled, full);
                StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(p + row * kKvTile + h * 64U, (RegTensor<uint8_t>&)qReg,
                                                               fullB8);
            }
        }
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
    }
}

// Per-task online state reset.
__simd_vf__ inline void MxResetStateVf(__ubuf__ float* rowMax, __ubuf__ float* rowSum, __ubuf__ float* oAcc,
                                       uint32_t subRows, uint32_t dvPad)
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

    const uint32_t totalFloats = subRows * dvPad;
    for (uint32_t off = 0U; off < totalFloats; off += 64U) {
        StoreAlign(oAcc + off, zero, full);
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

class BlockOnlineSoftmaxMxFwd {
  public:
    // Kept for the kernel's static_asserts and the host-budgeted chunk rows.
    static constexpr uint32_t kChunkRows = 8U;

    __aicore__ inline BlockOnlineSoftmaxMxFwd(Catlass::Arch::Resource<ArchTag>& resource,
                                              const fa950_mx_plan::L1Plan& l1Plan,
                                              const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows,
                                              uint32_t kvTile, uint32_t dvPad, uint32_t dv, float scaleValue,
                                              float softcapValue, int32_t windowLeft, int32_t windowRight)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dvPad_(dvPad), dv_(dv),
          subRows_(qRows / 2U), kvGroups_(kvTile / FaMx::GROUP_SIZE), scaleValue_(scaleValue),
          softcapValue_(softcapValue), windowLeft_(windowLeft), windowRight_(windowRight),
          sStageFloats_(ubPlan.sBytes / sizeof(float)), oTmpStageFloats_(ubPlan.oTmpBytes / sizeof(float))
    {
        ASCENDC_ASSERT((qRows_ % (2U * kChunkRows) == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "qRows must be a multiple of 16"); });
        ASCENDC_ASSERT((kvTile_ == 128U && kvGroups_ == 4U),
                       { KERNEL_LOG(KERNEL_ERROR, "native MX forward hot path requires kvTile = 128"); });
        ASCENDC_ASSERT((subRows_ % 16U == 0U), { KERNEL_LOG(KERNEL_ERROR, "subRows must be a multiple of 16"); });
        ASCENDC_ASSERT((dv_ >= 1U && dv_ <= dvPad_ && dvPad_ % 16U == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "dv must fit inside a 16-aligned dvPad"); });

        sBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.s);
        oTmpBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oTmp);
        oAcc_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oAcc);
        oOut_ = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(ubPlan_.oOut);
        p_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.p);
        pScale_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.pScale);
        bcast_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.bcast);
        chunk_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.chunk);
        quantAbs_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.quantAbs);
        quantMul_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.quantMul);
        rowMax_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowMax);
        rowSum_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowSum);
        alpha_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.alpha);
    }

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
    // finished reading oAcc / chunk before they are overwritten.
    //
    // activeRows_ is the number of real query rows this sub-core owns in the
    // current task. It bounds every per-tile vector loop: decode / FlashDecode
    // tiles mostly have one to sixteen live rows, so processing the padded
    // 16/32-row block would waste most of the AIV time.
    __aicore__ inline void ResetState(uint32_t qRowStart, uint32_t qLen, uint32_t headFusion, uint32_t maxQSeqlen)
    {
        headFusion_ = headFusion;
        rowsPerHead_ = (headFusion > 1U) ? maxQSeqlen : 0U;
        const uint32_t absRowBase = qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const uint32_t physRows = (headFusion > 1U) ? (headFusion * qLen) : qLen;
        if (physRows > absRowBase) {
            const uint32_t remain = physRows - absRowBase;
            activeRows_ = remain > subRows_ ? subRows_ : remain;
        } else {
            activeRows_ = 0U;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kStoreEventId);
        MxResetStateVf(reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), subRows_, dvPad_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // One KV tile.
    __aicore__ inline void operator()(const MxSoftmaxTask& task, uint32_t sStage, uint32_t pStage, uint32_t oStage)
    {
        const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
        const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));
        const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(oStage));

        AivWaitCrossCore<PIPE_V>(sFlag);

        Softmax(task, sStage);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(kPEventId);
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

        AivWaitCrossCore<PIPE_V>(oFlag);
        AccumulateO(oStage);
        AscendC::PipeBarrier<PIPE_V>();
        AivSetCrossCore<PIPE_V>(oFlag);
    }

    // Final normalize, BF16 RNE cast and store into the caller's out / LSE
    // tensors. Rows past nrows are normalized in UB but never written, so the
    // store can never run past the caller's buffers.
    //
    // A row that never saw a live KV column has l == 0 exactly (kRowMaxInit sits
    // far above kMaskValue, so exp(s - m) underflows to 0), keeps out = 0 and
    // reports LSE = +inf, matching BF16 FA4 950 (design doc 10.7).
    __aicore__ inline void StoreBf16(const MxStoreTarget& t, AscendC::GlobalTensor<bfloat16_t> gOut,
                                     AscendC::GlobalTensor<float> gLse)
    {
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
                    uint32_t seg = t.rowsPerHead - tok0;
                    if (seg > t.nrows - done) {
                        seg = t.nrows - done;
                    }
                    const uint64_t outBase = t.outRowBase + static_cast<uint64_t>(hl) * t.outHeadStride +
                                             static_cast<uint64_t>(tok0) * t.outSeqStride;
                    // The UB staging row pitch is dvPad bf16, which is exactly
                    // AlignUp(dv * 2, 32) because dvPad = RoundUp(dv, 16): the
                    // source stride is always 0 and only the GM side needs one.
                    AscendC::DataCopyPad(gOut[outBase], oOut_[done * dvPad_],
                                         AscendC::DataCopyExtParams(
                                             static_cast<uint16_t>(seg),
                                             static_cast<uint32_t>(dv_ * sizeof(bfloat16_t)), 0U,
                                             static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(bfloat16_t)), 0U));
                    if (t.writeLse != 0U) {
                        const uint64_t lseBase = t.lseRowBase + static_cast<uint64_t>(hl) * t.lseHeadStride + tok0;
                        AscendC::DataCopyPad(
                            gLse[lseBase], bcast_[done * 8U],
                            AscendC::DataCopyExtParams(static_cast<uint16_t>(seg), sizeof(float), 0U, 0U, 0U));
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
                    uint32_t seg = t.rowsPerHead - tok0;
                    if (seg > t.nrows - done) {
                        seg = t.nrows - done;
                    }
                    const uint64_t outBase = t.outRowBase + static_cast<uint64_t>(hl) * t.outHeadStride +
                                             static_cast<uint64_t>(tok0) * t.outSeqStride;
                    AscendC::DataCopyPad(
                        gPartialO[outBase], oAcc_[done * dvPad_],
                        AscendC::DataCopyExtParams(static_cast<uint16_t>(seg),
                                                   static_cast<uint32_t>(dv_ * sizeof(float)), f32SrcStride,
                                                   static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(float)), 0U));
                    if (t.writeLse != 0U) {
                        const uint64_t lseBase = t.lseRowBase + static_cast<uint64_t>(hl) * t.lseHeadStride + tok0;
                        AscendC::DataCopyPad(
                            gPartialLse[lseBase], bcast_[done * 8U],
                            AscendC::DataCopyExtParams(static_cast<uint16_t>(seg), sizeof(float), 0U, 0U, 0U));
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

    // scale -> softcap -> mask -> rowmax / alpha / running max -> p -> rowsum.
    __aicore__ inline void Softmax(const MxSoftmaxTask& task, uint32_t sStage)
    {
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        __ubuf__ float* rowMaxPtr = reinterpret_cast<__ubuf__ float*>(rowMax_.GetPhyAddr());
        __ubuf__ float* rowSumPtr = reinterpret_cast<__ubuf__ float*>(rowSum_.GetPhyAddr());
        __ubuf__ float* alphaPtr = reinterpret_cast<__ubuf__ float*>(alpha_.GetPhyAddr());
        __ubuf__ float* scratchPtr = reinterpret_cast<__ubuf__ float*>(chunk_.GetPhyAddr());
        const uint32_t absRowBase = task.qRowStart + AscendC::GetSubBlockIdx() * subRows_;
        const int32_t qLen = static_cast<int32_t>(task.qLen);
        const int32_t kvLen = static_cast<int32_t>(task.kvLen);
        const int32_t colStart = static_cast<int32_t>(task.kvColStart);

        // Classify the mask for this tile. Full means every active row sees
        // every column of the tile and the tile is inside kvLen; Causal is
        // the bottom-right diagonal with unlimited left; General handles
        // arbitrary lengths and sliding windows.
        uint32_t maskMode = 2U;
        if (activeRows_ == 0U) {
            maskMode = 0U;
        } else {
            const int32_t kvLast = kvLen - 1;
            int32_t firstRow = static_cast<int32_t>(absRowBase);
            int32_t lastRow = firstRow + static_cast<int32_t>(activeRows_) - 1;
            if (rowsPerHead_ > 0U) {
                // Fused rows map to token = physicalRow % rowsPerHead (qLen).
                // When the sub-core's contiguous physical rows wrap a head
                // boundary, conservatively intersect over all qLen tokens.
                const uint32_t tokStart = absRowBase % rowsPerHead_;
                if (tokStart + activeRows_ > rowsPerHead_) {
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
            const int32_t colLast = colStart + 127;
            if (lo <= colStart && hi >= colLast && colLast <= kvLast) {
                maskMode = 0U;
            } else if (windowLeft_ < 0 && windowRight_ == 0) {
                maskMode = 1U;
            }
        }

        if (softcapValue_ > 0.0f) {
            switch (maskMode) {
            case 0U:
                MxSoftmaxVf<true, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            case 1U:
                MxSoftmaxVf<true, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            default:
                MxSoftmaxVf<true, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                      task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                      softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            }
        } else {
            switch (maskMode) {
            case 0U:
                MxSoftmaxVf<false, 0U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            case 1U:
                MxSoftmaxVf<false, 1U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            default:
                MxSoftmaxVf<false, 2U>(sStagePtr, rowMaxPtr, rowSumPtr, alphaPtr, scratchPtr, absRowBase,
                                       task.kvColStart, qLen, kvLen, windowLeft_, windowRight_, scaleValue_,
                                       softcapValue_, subRows_, activeRows_, rowsPerHead_);
                break;
            }
        }
    }

    // Dynamic per-32 E8M0 quantization of the sub-core's rows.
    __aicore__ inline void Quantize(uint32_t sStage)
    {
        __ubuf__ float* sStagePtr = reinterpret_cast<__ubuf__ float*>(sBase_.GetPhyAddr()) + sStage * sStageFloats_;
        MxQuantizeVf(sStagePtr, reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ uint8_t*>(pScale_.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ float*>(chunk_.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ float*>(quantMul_.GetPhyAddr()), subRows_, activeRows_);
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
        const uint32_t fractalsPerSubCore = subRows_ / 16U;
        const uint32_t colBlocks = kvTile_ / 32U;
        const uint32_t znColBlockStride = fa950_mx_plan::RoundUpTo(qRows_, 16U) * 32U;

        auto pDataBytes = L1PDataBytes(resource_, l1Plan_, pStage);
        AscendC::DataCopyParams dataParams;
        dataParams.blockCount = static_cast<uint16_t>(subRows_);
        dataParams.blockLen = 1U;
        dataParams.srcStride = kvTile_ / 32U - 1U;
        dataParams.dstStride = 0U;
        for (uint32_t g = 0U; g < colBlocks; ++g) {
            const uint32_t srcOffset = 32U * g;
            const uint32_t dstOffset = g * znColBlockStride + subBlockIdx * fractalsPerSubCore * 512U;
            AscendC::DataCopy(pDataBytes[dstOffset], p_[srcOffset], dataParams);
        }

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
    __aicore__ inline void AccumulateO(uint32_t oStage)
    {
        __ubuf__ float* oTmpPtr = reinterpret_cast<__ubuf__ float*>(oTmpBase_.GetPhyAddr()) + oStage * oTmpStageFloats_;
        MxAccumulateOVf(reinterpret_cast<__ubuf__ float*>(oAcc_.GetPhyAddr()), oTmpPtr,
                        reinterpret_cast<__ubuf__ float*>(alpha_.GetPhyAddr()), activeRows_, dvPad_);
    }

    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    fa950_mx_plan::UbPlanStaged ubPlan_;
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
    AscendC::LocalTensor<float> quantAbs_;
    AscendC::LocalTensor<float> quantMul_;
    AscendC::LocalTensor<float> rowMax_;
    AscendC::LocalTensor<float> rowSum_;
    AscendC::LocalTensor<float> alpha_;
};

} // namespace FaMxBlock

#endif // FA950_COMMON_MXFP8_ONLINE_SOFTMAX_MX_FWD_HPP
