// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_L1_PLAN_HPP
#define FA950_COMMON_MXFP8_MX_L1_PLAN_HPP

// MXFP8 L1 / L0 / UB budget for the Ascend950 forward path (design doc 10.3).
//
// The plan is plain constexpr arithmetic with no CATLASS dependency, so the
// host (torch) TU and the device (ASC) TU both compile it and both agree on
// every offset. The scale-tile byte formulas mirror FaMx::L1ScaleTileBytesA /
// L1ScaleTileBytesB from mx_layout.hpp; the device blocks static_assert the two
// against each other, so a drift here breaks the build instead of silently
// aliasing a scale slot onto data.
//
// Every data slot size comes from the L1 fractal geometry
// (ZnBytes / NzBytes), never from a raw row * col product: the hardware pads
// the short axis of a zN / nZ tile to 16 / 32 elements, so a product that
// ignores the padding would hand the next slot a few hundred bytes of live
// data.
//
// Slots are 512 B aligned. That is finer than the 32 B the hardware needs, but
// it keeps every slot a whole number of fractals and makes the budget table
// below readable.

#include <cstdint>

#if defined(__CCE__)
#define FA950_MX_PLAN_INLINE __forceinline__[host, aicore]
#else
#define FA950_MX_PLAN_INLINE inline
#endif

namespace fa950_mx_plan {

// ─── capacities ─────────────────────────────────────────────────────────────

// UB is per AIV sub-core: the two vector sub-cores of a block each own a full
// UB instance at the same logical addresses.
constexpr uint32_t UB_CAPACITY = 248U * 1024U;
constexpr uint32_t L1_CAPACITY = 512U * 1024U;
constexpr uint32_t L0A_CAPACITY = 64U * 1024U;
constexpr uint32_t L0B_CAPACITY = 64U * 1024U;
constexpr uint32_t L0C_CAPACITY = 256U * 1024U;

// ─── hardware constants ─────────────────────────────────────────────────────

constexpr uint32_t GROUP_SIZE = 32U;
constexpr uint32_t SCALE_ROWS_PER_BLOCK = 16U;
constexpr uint32_t SCALE_GROUPS_PER_BLOCK = 2U;
constexpr uint32_t SLOT_ALIGN = 512U;
constexpr uint32_t UB_SLICE_ALIGN = 32U;

// L1 fractal geometry for an 8-bit element: zN pads rows to 16 and columns to
// 32, nZ pads rows to 32 and columns to 16.
constexpr uint32_t ZN_ROW_ALIGN = 16U;
constexpr uint32_t ZN_COL_ALIGN = 32U;
constexpr uint32_t NZ_ROW_ALIGN = 32U;
constexpr uint32_t NZ_COL_ALIGN = 16U;

FA950_MX_PLAN_INLINE constexpr uint32_t RoundUpTo(uint32_t value, uint32_t align)
{
    return ((value + align - 1U) / align) * align;
}

FA950_MX_PLAN_INLINE constexpr uint32_t CeilDivTo(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align;
}

FA950_MX_PLAN_INLINE constexpr uint32_t AlignSlot(uint32_t bytes)
{
    return RoundUpTo(bytes, SLOT_ALIGN);
}

FA950_MX_PLAN_INLINE constexpr uint32_t AlignUb(uint32_t bytes)
{
    return RoundUpTo(bytes, UB_SLICE_ALIGN);
}

// ─── L1 data tile bytes (MXFP8 E4M3 data, one byte per element) ─────────────

// L1 zN: shape ((16, ceil(rows/16)), (32, ceil(cols/32))), 512 B per fractal.
FA950_MX_PLAN_INLINE constexpr uint32_t ZnBytes(uint32_t rows, uint32_t cols)
{
    return RoundUpTo(rows, ZN_ROW_ALIGN) * RoundUpTo(cols, ZN_COL_ALIGN);
}

// L1 nZ: shape ((32, ceil(rows/32)), (16, ceil(cols/16))), 512 B per fractal.
FA950_MX_PLAN_INLINE constexpr uint32_t NzBytes(uint32_t rows, uint32_t cols)
{
    return RoundUpTo(rows, NZ_ROW_ALIGN) * RoundUpTo(cols, NZ_COL_ALIGN);
}

// ─── scale tile bytes (mirror FaMx::L1ScaleTileBytesA / B) ───────────────────

// A side (zZ): rows are data rows, groups are K groups.
FA950_MX_PLAN_INLINE constexpr uint32_t ScaleTileBytesA(uint32_t rows, uint32_t groups)
{
    return CeilDivTo(rows, SCALE_ROWS_PER_BLOCK) * RoundUpTo(groups, SCALE_GROUPS_PER_BLOCK) * SCALE_ROWS_PER_BLOCK;
}

// B side (nN): rows are K groups, cols are data columns.
FA950_MX_PLAN_INLINE constexpr uint32_t ScaleTileBytesB(uint32_t groups, uint32_t cols)
{
    return CeilDivTo(cols, SCALE_ROWS_PER_BLOCK) * RoundUpTo(groups, SCALE_GROUPS_PER_BLOCK) * SCALE_ROWS_PER_BLOCK;
}

// ─── L1 plan ────────────────────────────────────────────────────────────────

// Operand orientation of the gate kernel (deliberately the M1 hardware-verified
// one, see the report): QK is NOT transposed.
//
//   Q  A side  GM RowMajor [sq][d]          -> L1 zN  (rows = qRows,  cols = dqkPad)
//   K  B side  GM ColumnMajor (d, kv)       -> L1 nZ  (rows = dqkPad, cols = kvTile)
//   V  B side  GM RowMajor (kv, dvPad)      -> L1 zN  (rows = kvTile, cols = dvPad)
//   P  A side  AIV writes L1P directly      -> L1 zN  (rows = qRows,  cols = kvTile)
//
// The matching scale tiles are A side zZ (Q, P) and B side nN (K, V).
struct L1Plan {
    // byte offsets inside L1
    uint32_t qData;
    uint32_t qScale;
    uint32_t kData;
    uint32_t kScale;
    uint32_t vData;
    uint32_t vScale;
    uint32_t pData;
    uint32_t pScale;
    // per-slot byte sizes (one stage each)
    uint32_t qDataBytes;
    uint32_t qScaleBytes;
    uint32_t kDataBytes;
    uint32_t kScaleBytes;
    uint32_t vDataBytes;
    uint32_t vScaleBytes;
    uint32_t pDataBytes;
    uint32_t pScaleBytes;
    uint32_t total;
};

// Q is persistent (one tile). K / V / P are staged; the gate kernel uses one
// stage of each because it runs a strict per-tile sequence, while the budget
// table below also covers the double-buffered shape the production pipeline
// will need.
FA950_MX_PLAN_INLINE constexpr L1Plan MakeL1Plan(uint32_t qRows, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad,
                                                 uint32_t kvStages, uint32_t pStages)
{
    const uint32_t kGroups = dqkPad / GROUP_SIZE;
    const uint32_t kvGroups = kvTile / GROUP_SIZE;

    L1Plan plan{};
    plan.qDataBytes = AlignSlot(ZnBytes(qRows, dqkPad));
    plan.qScaleBytes = AlignSlot(ScaleTileBytesA(qRows, kGroups));
    plan.kDataBytes = AlignSlot(NzBytes(dqkPad, kvTile));
    plan.kScaleBytes = AlignSlot(ScaleTileBytesB(kGroups, kvTile));
    plan.vDataBytes = AlignSlot(ZnBytes(kvTile, dvPad));
    plan.vScaleBytes = AlignSlot(ScaleTileBytesB(kvGroups, dvPad));
    plan.pDataBytes = AlignSlot(ZnBytes(qRows, kvTile));
    plan.pScaleBytes = AlignSlot(ScaleTileBytesA(qRows, kvGroups));

    plan.qData = 0U;
    plan.qScale = plan.qData + plan.qDataBytes;
    plan.kData = plan.qScale + plan.qScaleBytes;
    plan.kScale = plan.kData + plan.kDataBytes * kvStages;
    plan.vData = plan.kScale + plan.kScaleBytes * kvStages;
    plan.vScale = plan.vData + plan.vDataBytes * kvStages;
    plan.pData = plan.vScale + plan.vScaleBytes * kvStages;
    plan.pScale = plan.pData + plan.pDataBytes * pStages;
    plan.total = plan.pScale + plan.pScaleBytes * pStages;
    return plan;
}

FA950_MX_PLAN_INLINE constexpr uint32_t KDataOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.kData + stage * plan.kDataBytes;
}

FA950_MX_PLAN_INLINE constexpr uint32_t KScaleOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.kScale + stage * plan.kScaleBytes;
}

FA950_MX_PLAN_INLINE constexpr uint32_t VDataOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.vData + stage * plan.vDataBytes;
}

FA950_MX_PLAN_INLINE constexpr uint32_t VScaleOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.vScale + stage * plan.vScaleBytes;
}

FA950_MX_PLAN_INLINE constexpr uint32_t PDataOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.pData + stage * plan.pDataBytes;
}

FA950_MX_PLAN_INLINE constexpr uint32_t PScaleOffset(const L1Plan& plan, uint32_t stage)
{
    return plan.pScale + stage * plan.pScaleBytes;
}

// The two AIV sub-cores own rows [0, qRows/2) and [qRows/2, qRows) of the zZ
// P-scale tile, so sub-core i writes its half at a fixed offset inside the
// slot. Both halves must tile the slot exactly; the gate static_assert below
// checks it.
FA950_MX_PLAN_INLINE constexpr uint32_t PScaleHalfBytes(uint32_t qRows, uint32_t kvTile)
{
    return AlignSlot(ScaleTileBytesA(qRows / 2U, kvTile / GROUP_SIZE));
}

FA950_MX_PLAN_INLINE constexpr uint32_t PScaleSubCoreOffset(const L1Plan& plan, uint32_t qRows, uint32_t kvTile,
                                                            uint32_t subBlockIdx)
{
    return plan.pScale + subBlockIdx * PScaleHalfBytes(qRows, kvTile);
}

// ─── UB plan (per AIV sub-core) ─────────────────────────────────────────────

// Explicit slice list. Nothing here is a shared "scratch" bucket: the vector
// and reduce stores cover a whole 32 B block, so two logically different
// slices must never share one, and every slice is 32 B aligned.
struct UbPlan {
    uint32_t s;         // [subRows, kvStride] fp32 : AIC fixpipe target, AIV in-place softmax work area
    uint32_t oTmp;      // [subRows, dvPad]    fp32 : AIC fixpipe target of the PV tile
    uint32_t oAcc;      // [subRows, dvPad]    fp32 : online accumulator
    uint32_t p;         // [subRows, kvStride] u8   : row-major P staging before the L1P write
    uint32_t pScale;    // [subRows, kvGroups] u8   : already in L1 zZ order for this sub-core
    uint32_t maskChunk; // [chunkRows, kvStride] fp32
    uint32_t bcast;     // [chunkRows, kvStride] fp32 : rowmax / subtrahend broadcast
    uint32_t chunk;     // [chunkRows, kvStride] fp32 : softcap scratch, later the l broadcast
    uint32_t quantAbs;  // [2 * GROUP_SIZE]    fp32 : |p| of the two groups of one pass
    uint32_t quantMul;  // [2 * GROUP_SIZE]    fp32 : broadcast scale reciprocal
    uint32_t quantQ;    // [2 * GROUP_SIZE]    fp32 : scaled values before the FP8 store
    uint32_t rowMax;    // [subRows]           fp32 : running m, and the p subtrahend once updated
    uint32_t rowSum;    // [subRows]           fp32 : running l
    uint32_t alpha;     // [subRows]           fp32 : exp(m_prev - m_new), held until the O rescale
    uint32_t amax0;     // 32 B                     : group amax, group 0 of the pass
    uint32_t amax1;     // 32 B                     : group amax, group 1 of the pass
    uint32_t ln;        // 32 B (8 fp32)            : per-chunk ln scratch for the LSE
    uint32_t redTmp;    // adv_api reduction scratch
    uint32_t readback;  // AIC L1 -> UB readback of the consumed L1P P-scale tile
    uint32_t total;
};

FA950_MX_PLAN_INLINE constexpr UbPlan MakeUbPlan(uint32_t subRows, uint32_t kvStride, uint32_t dvPad,
                                                 uint32_t chunkRows, uint32_t redTmpBytes, uint32_t readbackBytes)
{
    const uint32_t kvGroups = kvStride / GROUP_SIZE;
    const uint32_t rowFloats = subRows * sizeof(float);
    const uint32_t chunkBytes = chunkRows * kvStride * sizeof(float);
    const uint32_t quantBytes = 2U * GROUP_SIZE * sizeof(float);

    UbPlan plan{};
    plan.s = 0U;
    plan.oTmp = plan.s + AlignUb(subRows * kvStride * sizeof(float));
    plan.oAcc = plan.oTmp + AlignUb(subRows * dvPad * sizeof(float));
    plan.p = plan.oAcc + AlignUb(subRows * dvPad * sizeof(float));
    plan.pScale = plan.p + AlignUb(subRows * kvStride);
    plan.maskChunk = plan.pScale + AlignUb(ScaleTileBytesA(subRows, kvGroups));
    plan.bcast = plan.maskChunk + AlignUb(chunkBytes);
    plan.chunk = plan.bcast + AlignUb(chunkBytes);
    plan.quantAbs = plan.chunk + AlignUb(chunkBytes);
    plan.quantMul = plan.quantAbs + AlignUb(quantBytes);
    plan.quantQ = plan.quantMul + AlignUb(quantBytes);
    plan.rowMax = plan.quantQ + AlignUb(quantBytes);
    plan.rowSum = plan.rowMax + AlignUb(rowFloats);
    plan.alpha = plan.rowSum + AlignUb(rowFloats);
    plan.amax0 = plan.alpha + AlignUb(rowFloats);
    plan.amax1 = plan.amax0 + UB_SLICE_ALIGN;
    plan.ln = plan.amax1 + UB_SLICE_ALIGN;
    plan.redTmp = plan.ln + UB_SLICE_ALIGN;
    plan.readback = plan.redTmp + AlignUb(redTmpBytes);
    plan.total = plan.readback + AlignUb(readbackBytes);
    return plan;
}

// ─── budget guards ──────────────────────────────────────────────────────────

FA950_MX_PLAN_INLINE constexpr bool L1Fits(const L1Plan& plan)
{
    return plan.total <= L1_CAPACITY;
}

FA950_MX_PLAN_INLINE constexpr bool UbFits(const UbPlan& plan)
{
    return plan.total <= UB_CAPACITY;
}

// ─── gate configuration budget table ────────────────────────────────────────
//
// qRows = 128, kvTile = 256, one K / V / P stage each (the gate kernel runs a
// strict per-tile sequence, so it needs no double buffering).

// D = 128: dqkPad = 128, dvPad = 128.
static_assert(L1Fits(MakeL1Plan(128U, 256U, 128U, 128U, 1U, 1U)), "L1 budget, D=128 single stage");
static_assert(MakeL1Plan(128U, 256U, 128U, 128U, 1U, 1U).total == 118272U, "L1 budget table, D=128");
static_assert(MakeL1Plan(128U, 256U, 128U, 128U, 1U, 1U).pScaleBytes == 1024U,
              "L1P P-scale area for one 128x256 P buffer");

// D = 80: dqkPad = 128, dvPad = 80.
static_assert(L1Fits(MakeL1Plan(128U, 256U, 128U, 80U, 1U, 1U)), "L1 budget, D=80 single stage");
static_assert(MakeL1Plan(128U, 256U, 128U, 80U, 1U, 1U).total == 110080U, "L1 budget table, D=80");

// D = 128 with the double-buffered K / V and triple-buffered P the production
// pipeline needs.
static_assert(L1Fits(MakeL1Plan(128U, 256U, 128U, 128U, 2U, 3U)), "L1 budget, D=128 staged");
static_assert(MakeL1Plan(128U, 256U, 128U, 128U, 2U, 3U).total == 253440U, "L1 budget table, D=128 staged");

// D = 256 with the same staging.
static_assert(L1Fits(MakeL1Plan(128U, 256U, 256U, 256U, 2U, 3U)), "L1 budget, D=256 staged");
static_assert(MakeL1Plan(128U, 256U, 256U, 256U, 2U, 3U).total == 405504U, "L1 budget table, D=256 staged");

// A P scale slot must be exactly qBaseTile * kvBaseTile / 32 bytes when both
// axes are block aligned: 128 * 256 / 32 = 1024.
static_assert(ScaleTileBytesA(128U, 8U) == 128U * 256U / GROUP_SIZE, "L1P P-scale area formula");

// The two sub-core halves must tile the P-scale slot exactly, otherwise the
// AIV writer of sub-core 1 would run into the next slot.
static_assert(2U * PScaleHalfBytes(128U, 256U) == MakeL1Plan(128U, 256U, 128U, 128U, 1U, 1U).pScaleBytes,
              "L1P P-scale halves tile the slot");

// L0 budget of the gate kernel. QK and PV run strictly one after the other
// behind a PipeBarrier<PIPE_ALL>, so they share the same L0 buffers and the
// larger of the two is what has to fit.
static_assert(ZnBytes(128U, 128U) <= L0A_CAPACITY, "L0A budget, QK A tile");
static_assert(NzBytes(128U, 256U) <= L0B_CAPACITY, "L0B budget, QK B tile");
static_assert(ZnBytes(128U, 256U) <= L0A_CAPACITY, "L0A budget, PV A tile");
static_assert(NzBytes(256U, 128U) <= L0B_CAPACITY, "L0B budget, PV B tile");
static_assert(128U * 256U * sizeof(float) <= L0C_CAPACITY, "L0C budget, QK accumulator");
static_assert(128U * 128U * sizeof(float) <= L0C_CAPACITY, "L0C budget, PV accumulator");

// UB budget of the gate kernel's AIV sub-core. The gate kernel is scoped to
// dvPad <= 128; at dvPad = 256 this layout needs 257120 B and no longer fits,
// which is why the production D = 256 path uses a smaller tile shape and a
// different O staging instead of this slice list.
static_assert(UbFits(MakeUbPlan(64U, 256U, 128U, 8U, 16384U, 1024U)), "UB budget, dvPad=128");
static_assert(MakeUbPlan(64U, 256U, 128U, 8U, 16384U, 1024U).total == 191584U, "UB budget table, dvPad=128");
static_assert(UbFits(MakeUbPlan(64U, 256U, 80U, 8U, 16384U, 1024U)), "UB budget, dvPad=80");

} // namespace fa950_mx_plan

#endif // FA950_COMMON_MXFP8_MX_L1_PLAN_HPP
