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
// slot.
//
// The half size is deliberately NOT slot aligned. Aligning it to 512 B makes
// sub-core 1 start at +512 B, which for a 64-row tile is the FIRST byte of the
// next P stage: sub-core 1 would silently overwrite the neighbouring stage's
// scale tile. The unaligned value is exactly the zZ extent of the half tile
// (rows [0, qRows/2) of a qRows-row zZ tile occupy the first
// ScaleTileBytesA(qRows/2, groups) bytes, because the zZ row-fractal axis is
// the outer stride), so the two halves tile the tile exactly and never spill.
FA950_MX_PLAN_INLINE constexpr uint32_t PScaleHalfBytes(uint32_t qRows, uint32_t kvTile)
{
    return ScaleTileBytesA(qRows / 2U, kvTile / GROUP_SIZE);
}

FA950_MX_PLAN_INLINE constexpr uint32_t PScaleSubCoreOffset(const L1Plan& plan, uint32_t qRows, uint32_t kvTile,
                                                            uint32_t subBlockIdx)
{
    return plan.pScale + subBlockIdx * PScaleHalfBytes(qRows, kvTile);
}

// ─── production staging and cross-core flag ids (design doc 10.5 decision 4) ──
//
// Production runs a rotating pipeline: two K / V L1 stages, two S UB stages, two
// O-tmp UB stages and three L1P P stages. Every hand-over uses ONE flag id per
// stage, so the id rotates with the stage and the ids never collide.
//
// Mode 4 addresses the two AIV sub-cores as id and id + 16, and Catlass::Arch
// only allows ids 0..7 (8 / 9 / 10 are barrier ids), so the whole production
// set must stay inside 0..6 and id 7 is reserved for the debug-only P-scale
// readback, which production does not compile in.
constexpr uint32_t KV_L1_BUF_NUM = 2U;
constexpr uint32_t P_L1_BUF_NUM = 3U;
constexpr uint32_t UB_S_BUF_STAGES = 2U;
constexpr uint32_t UB_OTMP_BUF_STAGES = 2U;

constexpr uint32_t kFlagIdSBase = 0U;
constexpr uint32_t kFlagIdPBase = kFlagIdSBase + UB_S_BUF_STAGES;
constexpr uint32_t kFlagIdOBase = kFlagIdPBase + P_L1_BUF_NUM;
constexpr uint32_t kProductionFlagIdMax = kFlagIdOBase + UB_OTMP_BUF_STAGES - 1U;
constexpr uint32_t kFlagIdDebugReadback = 7U;

static_assert(kFlagIdSBase == 0U, "S hand-over owns flag ids 0..1");
static_assert(kFlagIdPBase == 2U, "L1P P hand-over owns flag ids 2..4");
static_assert(kFlagIdOBase == 5U, "O tmp hand-over owns flag ids 5..6");
static_assert(kProductionFlagIdMax == 6U, "production never reaches the debug id");
static_assert(kProductionFlagIdMax < kFlagIdDebugReadback, "production flag ids stay below the debug id");
static_assert(kFlagIdSBase + UB_S_BUF_STAGES == kFlagIdPBase, "S and P id ranges must not overlap");
static_assert(kFlagIdPBase + P_L1_BUF_NUM == kFlagIdOBase, "P and O id ranges must not overlap");

FA950_MX_PLAN_INLINE constexpr uint32_t SFlagId(uint32_t sStage)
{
    return kFlagIdSBase + sStage;
}

FA950_MX_PLAN_INLINE constexpr uint32_t PFlagId(uint32_t pStage)
{
    return kFlagIdPBase + pStage;
}

FA950_MX_PLAN_INLINE constexpr uint32_t OFlagId(uint32_t oStage)
{
    return kFlagIdOBase + oStage;
}

// The P-scale halves must fit inside one P stage, otherwise sub-core 1 would
// write into the next stage.
FA950_MX_PLAN_INLINE constexpr bool PScaleHalvesFit(uint32_t qRows, uint32_t kvTile, uint32_t pStages)
{
    return 2U * PScaleHalfBytes(qRows, kvTile) <=
           MakeL1Plan(qRows, kvTile, 64U, 64U, KV_L1_BUF_NUM, pStages).pScaleBytes;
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

// ─── staged UB plan (per AIV sub-core, production) ──────────────────────────
//
// Same slice discipline as UbPlan, but S and O-tmp are multi-stage and two extra
// slices exist: the BF16 RNE staging buffer the final store casts through, and
// a bcast slice sized for max(kvStride, dvPad) because the O rescale and the
// final normalize broadcast dvPad floats per row, which is wider than the KV
// tile at D = 512.
struct UbPlanStaged {
    uint32_t s;         // base of the S stages, [subRows, kvStride] fp32
    uint32_t sBytes;    // one S stage
    uint32_t oTmp;      // base of the O tmp stages, [subRows, dvPad] fp32
    uint32_t oTmpBytes; // one O tmp stage
    uint32_t oAcc;      // [subRows, dvPad] fp32 : online accumulator
    uint32_t oOut;      // [subRows, dvPad] bf16 : RNE staging for the final store
    uint32_t p;         // [subRows, kvStride] u8
    uint32_t pScale;    // [subRows, kvGroups] u8, already L1 zZ for this sub-core
    uint32_t maskChunk; // [chunkRows, kvStride] fp32
    uint32_t bcast;     // [chunkRows, max(kvStride, dvPad)] fp32
    uint32_t chunk;     // [chunkRows, max(kvStride, dvPad)] fp32
    uint32_t quantAbs;  // [2 * GROUP_SIZE] fp32
    uint32_t quantMul;  // [4 * 2 * GROUP_SIZE] fp32 : E2B-expanded scale reciprocals for one fractal
    uint32_t quantQ;    // [2 * GROUP_SIZE] fp32
    uint32_t rowMax;    // [subRows] fp32
    uint32_t rowSum;    // [subRows] fp32
    uint32_t alpha;     // [subRows] fp32
    uint32_t amax0;     // 32 B
    uint32_t amax1;     // 32 B
    uint32_t ln;        // 32 B (8 fp32)
    uint32_t redTmp;    // adv_api reduction scratch
    uint32_t readback;  // debug-only L1 -> UB readback of the consumed L1P P scale
    uint32_t total;
};

FA950_MX_PLAN_INLINE constexpr UbPlanStaged MakeUbPlanStaged(uint32_t subRows, uint32_t kvStride, uint32_t dvPad,
                                                             uint32_t chunkRows, uint32_t redTmpBytes, uint32_t sStages,
                                                             uint32_t oStages, uint32_t readbackBytes)
{
    const uint32_t kvGroups = kvStride / GROUP_SIZE;
    const uint32_t rowBytes = subRows * sizeof(float);
    const uint32_t wideFloats = chunkRows * (kvStride > dvPad ? kvStride : dvPad);
    const uint32_t wideBytes = wideFloats * sizeof(float);
    const uint32_t quantBytes = 2U * GROUP_SIZE * sizeof(float);
    const uint32_t quantMulBytes = 4U * 2U * GROUP_SIZE * sizeof(float);

    UbPlanStaged plan{};
    plan.sBytes = AlignUb(subRows * kvStride * sizeof(float));
    plan.oTmpBytes = AlignUb(subRows * dvPad * sizeof(float));
    plan.s = 0U;
    plan.oTmp = plan.s + plan.sBytes * sStages;
    plan.oAcc = plan.oTmp + plan.oTmpBytes * oStages;
    plan.oOut = plan.oAcc + AlignUb(subRows * dvPad * sizeof(float));
    plan.p = plan.oOut + AlignUb(subRows * dvPad * 2U);
    plan.pScale = plan.p + AlignUb(subRows * kvStride);
    plan.maskChunk = plan.pScale + AlignUb(ScaleTileBytesA(subRows, kvGroups));
    plan.bcast = plan.maskChunk + AlignUb(chunkRows * kvStride * sizeof(float));
    plan.chunk = plan.bcast + AlignUb(wideBytes);
    plan.quantAbs = plan.chunk + AlignUb(wideBytes);
    plan.quantMul = plan.quantAbs + AlignUb(quantBytes);
    plan.quantQ = plan.quantMul + AlignUb(quantMulBytes);
    plan.rowMax = plan.quantQ + AlignUb(quantBytes);
    plan.rowSum = plan.rowMax + AlignUb(rowBytes);
    plan.alpha = plan.rowSum + AlignUb(rowBytes);
    plan.amax0 = plan.alpha + AlignUb(rowBytes);
    plan.amax1 = plan.amax0 + UB_SLICE_ALIGN;
    plan.ln = plan.amax1 + UB_SLICE_ALIGN;
    plan.redTmp = plan.ln + UB_SLICE_ALIGN;
    plan.readback = plan.redTmp + AlignUb(redTmpBytes);
    plan.total = plan.readback + AlignUb(readbackBytes);
    return plan;
}

FA950_MX_PLAN_INLINE constexpr bool UbFits(const UbPlanStaged& plan)
{
    return plan.total <= UB_CAPACITY;
}

// ─── production transposed UB plan (design doc 10.11) ───────────────────────
//
// Tight slice list actually used by BlockOnlineSoftmaxMxFwd (the legacy
// UbPlanStaged above stays untouched for the gate / tree / verify paths).
// The BF16 final-store staging buffer oOut aliases oTmp[0] instead of owning a
// slice: StoreBf16 runs only after every tile's deferred O accumulation has
// drained, and kStoreEventId orders that MTE3 store before the next task may
// overwrite oTmp (AIC's next PV fixpipe cannot start before AIV writes the
// next P, which happens after ResetState waits kStoreEventId). Alpha is no
// longer allowed to borrow oOut and has its own two-stage slice.
struct UbPlanTransposed {
    uint32_t s;         // 2 stages, each AlignUb(subRows * kvStride * 4) fp32
    uint32_t sBytes;    // one S stage
    uint32_t oTmp;      // 2 stages, each AlignUb(subRows * dvPad * 4) fp32
    uint32_t oTmpBytes; // one O tmp stage (stage 0 is also the oOut BF16 alias)
    uint32_t oAcc;      // [subRows, dvPad] fp32 : online accumulator
    uint32_t p;         // [subRows, kvStride] u8
    uint32_t pScale;    // ScaleTileBytesA(subRows, kvGroups) u8, already L1 zZ
    uint32_t bcast;     // [subRows, 8] fp32 : 32 B per row for Brcb
    uint32_t chunk;     // [subRows] fp32 : LSE scratch
    uint32_t rowMax;    // [subRows] fp32
    uint32_t rowSum;    // [subRows] fp32
    uint32_t alpha;     // 2 stages, each AlignUb(subRows * 4) fp32
    uint32_t alphaBytes;
    uint32_t redTmp;      // reduction / quant scratch (>= AlignUb(kMxScratchBytes = 11008))
    uint32_t redTmpBytes; // one redTmp slice
    uint32_t readback;    // debug-only L1 -> UB readback of the consumed L1P P scale
    uint32_t total;
};

FA950_MX_PLAN_INLINE constexpr UbPlanTransposed MakeUbPlanTransposed(uint32_t subRows, uint32_t kvStride,
                                                                     uint32_t dvPad, uint32_t redTmpBytes,
                                                                     uint32_t sStages, uint32_t oStages,
                                                                     uint32_t readbackBytes)
{
    const uint32_t kvGroups = kvStride / GROUP_SIZE;
    const uint32_t rowBytes = AlignUb(subRows * sizeof(float));
    const uint32_t sBytes = AlignUb(subRows * kvStride * sizeof(float));
    const uint32_t oTmpBytes = AlignUb(subRows * dvPad * sizeof(float));

    UbPlanTransposed plan{};
    plan.sBytes = sBytes;
    plan.oTmpBytes = oTmpBytes;
    plan.alphaBytes = rowBytes;
    plan.redTmpBytes = AlignUb(redTmpBytes);

    plan.s = 0U;
    plan.oTmp = plan.s + plan.sBytes * sStages;
    plan.oAcc = plan.oTmp + plan.oTmpBytes * oStages;
    plan.p = plan.oAcc + AlignUb(subRows * dvPad * sizeof(float));
    plan.pScale = plan.p + AlignUb(subRows * kvStride);
    plan.bcast = plan.pScale + AlignUb(ScaleTileBytesA(subRows, kvGroups));
    plan.chunk = plan.bcast + AlignUb(subRows * 32U);
    plan.rowMax = plan.chunk + rowBytes;
    plan.rowSum = plan.rowMax + rowBytes;
    plan.alpha = plan.rowSum + rowBytes;
    plan.redTmp = plan.alpha + plan.alphaBytes * 2U;
    plan.readback = plan.redTmp + AlignUb(redTmpBytes);
    plan.total = plan.readback + AlignUb(readbackBytes);
    return plan;
}

FA950_MX_PLAN_INLINE constexpr bool UbFits(const UbPlanTransposed& plan)
{
    return plan.total <= UB_CAPACITY;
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

// ─── production configuration budget table (design doc 10.2 / 10.5) ─────────
//
// Production geometry: kvTile = 128, two K / V L1 stages, three L1P P stages,
// two S UB stages, two O-tmp UB stages, no P-scale readback (production never
// reads the consumed L1P P scale back, so readbackBytes = 0 and the debug id 7
// stays unused). The host picks qRows per shape from {128, 64, 32}: qRows = 128
// (subRows = 64) fits at D <= 128, qRows = 64 (subRows = 32) is the generic
// fallback, and D = 512 is the one shape that cannot keep qRows = 64 because
// the staged UB slice list needs 320864 B there, over the 248 KiB per-sub-core
// budget, so D512 uses qRows = 32 (subRows = 16) and 187488 B.

constexpr uint32_t kProdQRowsD128 = 128U;
constexpr uint32_t kProdQRowsD256 = 96U;
constexpr uint32_t kProdQRows = 64U;
constexpr uint32_t kProdQRowsD512 = 32U;
constexpr uint32_t kProdKvTile = 128U;
constexpr uint32_t kProdKvTile256 = 256U;
constexpr uint32_t kProdChunkRows = 8U;
constexpr uint32_t kProdRedTmpBytes = 16384U; // legacy UbPlanStaged / tree / verify
// Production transposed AIV scratch covers the quantizer / softmax working set
// (kMxScratchBytes in online_softmax_mx_fwd.hpp, pinned by the device build).
constexpr uint32_t kProdTransposedRedTmpBytes = 11008U;

static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 64U, 64U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, D=64");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 64U, 64U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 65536U,
              "L1 budget table, D=64");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, D=128");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 102400U,
              "L1 budget table, D=128");
static_assert(L1Fits(MakeL1Plan(kProdQRowsD128, kProdKvTile, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM)),
              "L1, D=128 with qRows=128");
static_assert(MakeL1Plan(kProdQRowsD128, kProdKvTile, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 135168U,
              "L1 budget table, D=128 with qRows=128");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 192U, 192U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, D=192");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 192U, 192U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 141312U,
              "L1 budget table, D=192");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 256U, 256U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, D=256");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 256U, 256U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 178176U,
              "L1 budget table, D=256");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 128U, 80U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, Dqk=128 Dv=80");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 128U, 80U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 94208U,
              "L1 budget table, Dqk=128 Dv=80");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 64U, 512U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, Dqk=64 Dv=512");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 64U, 512U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 183296U,
              "L1 budget table, Dqk=64 Dv=512");
static_assert(L1Fits(MakeL1Plan(kProdQRows, kProdKvTile, 256U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM)),
              "L1, Dqk=256 Dv=128");
static_assert(MakeL1Plan(kProdQRows, kProdKvTile, 256U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 144384U,
              "L1 budget table, Dqk=256 Dv=128");
static_assert(L1Fits(MakeL1Plan(kProdQRowsD512, kProdKvTile, 512U, 512U, KV_L1_BUF_NUM, P_L1_BUF_NUM)), "L1, D=512");
static_assert(MakeL1Plan(kProdQRowsD512, kProdKvTile, 512U, 512U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 301056U,
              "L1 budget table, D=512");
static_assert(L1Fits(MakeL1Plan(kProdQRowsD512, kProdKvTile, 256U, 256U, KV_L1_BUF_NUM, P_L1_BUF_NUM)),
              "L1, D=256 at qRows=32");
static_assert(MakeL1Plan(kProdQRowsD512, kProdKvTile, 256U, 256U, KV_L1_BUF_NUM, P_L1_BUF_NUM).total == 157696U,
              "L1 budget table, D=256 at qRows=32");

// The P-scale halves must stay inside one P stage for every production tile.
static_assert(PScaleHalvesFit(kProdQRowsD128, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, qRows=128");
static_assert(PScaleHalvesFit(kProdQRows, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, qRows=64");
static_assert(PScaleHalvesFit(kProdQRowsD512, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, qRows=32");
static_assert(2U * PScaleHalfBytes(kProdQRowsD128, kProdKvTile) == 512U, "P-scale half bytes, qRows=128 kvTile=128");
static_assert(2U * PScaleHalfBytes(kProdQRows, kProdKvTile) == 256U, "P-scale half bytes, qRows=64 kvTile=128");
static_assert(2U * PScaleHalfBytes(kProdQRowsD512, kProdKvTile) == 128U, "P-scale half bytes, qRows=32 kvTile=128");

static_assert(UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 64U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=64");
static_assert(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 64U, kProdChunkRows, kProdRedTmpBytes, UB_S_BUF_STAGES,
                               UB_OTMP_BUF_STAGES, 0U)
                      .total == 96352U,
              "UB budget table, D=64");
static_assert(UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 128U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=128");
static_assert(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 128U, kProdChunkRows, kProdRedTmpBytes, UB_S_BUF_STAGES,
                               UB_OTMP_BUF_STAGES, 0U)
                      .total == 125024U,
              "UB budget table, D=128");
static_assert(UbFits(MakeUbPlanStaged(kProdQRowsD128 / 2U, kProdKvTile, 128U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=128 with qRows=128");
static_assert(MakeUbPlanStaged(kProdQRowsD128 / 2U, kProdKvTile, 128U, kProdChunkRows, kProdRedTmpBytes,
                               UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)
                      .total == 219744U,
              "UB budget table, D=128 with qRows=128");
static_assert(UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 192U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=192");
static_assert(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 192U, kProdChunkRows, kProdRedTmpBytes, UB_S_BUF_STAGES,
                               UB_OTMP_BUF_STAGES, 0U)
                      .total == 157792U,
              "UB budget table, D=192");
static_assert(UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 256U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=256");
static_assert(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 256U, kProdChunkRows, kProdRedTmpBytes, UB_S_BUF_STAGES,
                               UB_OTMP_BUF_STAGES, 0U)
                      .total == 190560U,
              "UB budget table, D=256");
static_assert(UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 80U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, Dv=80");
static_assert(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 80U, kProdChunkRows, kProdRedTmpBytes, UB_S_BUF_STAGES,
                               UB_OTMP_BUF_STAGES, 0U)
                      .total == 103520U,
              "UB budget table, Dv=80");
static_assert(UbFits(MakeUbPlanStaged(kProdQRowsD512 / 2U, kProdKvTile, 512U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=512");
static_assert(MakeUbPlanStaged(kProdQRowsD512 / 2U, kProdKvTile, 512U, kProdChunkRows, kProdRedTmpBytes,
                               UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)
                      .total == 188256U,
              "UB budget table, D=512");
static_assert(UbFits(MakeUbPlanStaged(kProdQRowsD512 / 2U, kProdKvTile, 256U, kProdChunkRows, kProdRedTmpBytes,
                                      UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "UB, D=256 at qRows=32");
static_assert(MakeUbPlanStaged(kProdQRowsD512 / 2U, kProdKvTile, 256U, kProdChunkRows, kProdRedTmpBytes,
                               UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)
                      .total == 114528U,
              "UB budget table, D=256 at qRows=32");

// D = 512 cannot keep qRows = 64: the staged slice list needs 320864 B, over the
// 248 KiB per-sub-core budget. This is the reason D512 has its own qTile.
static_assert(!UbFits(MakeUbPlanStaged(kProdQRows / 2U, kProdKvTile, 512U, kProdChunkRows, kProdRedTmpBytes,
                                       UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U)),
              "D=512 at qRows=64 must not fit the staged UB plan");

// L0 budget of the production geometry. QK and PV run strictly one after the
// other behind a PipeBarrier<PIPE_ALL>, so they share L0A / L0B / L0C and the
// larger of the two is what has to fit.
static_assert(ZnBytes(kProdQRows, 512U) <= L0A_CAPACITY, "L0A, QK A tile at dqkPad=512");
static_assert(NzBytes(512U, kProdKvTile) <= L0B_CAPACITY, "L0B, QK B tile at dqkPad=512");
static_assert(ZnBytes(kProdQRows, kProdKvTile) <= L0A_CAPACITY, "L0A, PV A tile");
static_assert(NzBytes(kProdKvTile, 512U) <= L0B_CAPACITY, "L0B, PV B tile at dvPad=512");
static_assert(kProdQRows * kProdKvTile * sizeof(float) <= L0C_CAPACITY, "L0C, QK accumulator");
static_assert(kProdQRows * 512U * sizeof(float) <= L0C_CAPACITY, "L0C, PV accumulator at dvPad=512");
static_assert(kProdQRowsD512 * kProdKvTile * sizeof(float) <= L0C_CAPACITY, "L0C, QK accumulator at qRows=32");
static_assert(kProdQRowsD512 * 512U * sizeof(float) <= L0C_CAPACITY, "L0C, PV accumulator at qRows=32 dvPad=512");

// ─── production transposed budget table (design doc 10.11 P1-1/P1-2) ────────
//
// Exact contract table: UB totals include alpha double buffering and oOut
// aliasing oTmp[0]; L1 totals come from the shared MakeL1Plan. Every entry
// must fit UB_CAPACITY = 253952 B and L1_CAPACITY = 524288 B.
constexpr auto kUbProdD128Q128 =
    MakeUbPlanTransposed(64U, 128U, 128U, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);
constexpr auto kUbProdD192Q128 =
    MakeUbPlanTransposed(64U, 128U, 192U, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);
constexpr auto kUbProdD256Q96 =
    MakeUbPlanTransposed(48U, 128U, 256U, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);
constexpr auto kUbProdD512Q64 =
    MakeUbPlanTransposed(32U, 128U, 512U, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);
constexpr auto kUbProdD128Q96Kv256 =
    MakeUbPlanTransposed(48U, 256U, 128U, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);

static_assert(UbFits(kUbProdD128Q128) && kUbProdD128Q128.total == 186624U,
              "UB budget table, production transposed D=128 q=128");
static_assert(UbFits(kUbProdD192Q128) && kUbProdD192Q128.total == 235776U,
              "UB budget table, production transposed D=192 q=128");
static_assert(UbFits(kUbProdD256Q96) && kUbProdD256Q96.total == 216448U,
              "UB budget table, production transposed D=256 q=96");
static_assert(UbFits(kUbProdD512Q64) && kUbProdD512Q64.total == 246272U,
              "UB budget table, production transposed D=512 q=64");
static_assert(UbFits(kUbProdD128Q96Kv256) && kUbProdD128Q96Kv256.total == 198208U,
              "UB budget table, production transposed D=128 q=96 kv=256");

constexpr auto kL1ProdD128Q128 = MakeL1Plan(128U, 128U, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM);
constexpr auto kL1ProdD192Q128 = MakeL1Plan(128U, 128U, 192U, 192U, KV_L1_BUF_NUM, P_L1_BUF_NUM);
constexpr auto kL1ProdD256Q96 = MakeL1Plan(96U, 128U, 256U, 256U, KV_L1_BUF_NUM, P_L1_BUF_NUM);
constexpr auto kL1ProdD512Q64 = MakeL1Plan(64U, 128U, 512U, 512U, KV_L1_BUF_NUM, P_L1_BUF_NUM);
constexpr auto kL1ProdD128Q96Kv256 = MakeL1Plan(96U, 256U, 128U, 128U, KV_L1_BUF_NUM, P_L1_BUF_NUM);

static_assert(L1Fits(kL1ProdD128Q128) && kL1ProdD128Q128.total == 135168U,
              "L1 budget table, production transposed D=128 q=128");
static_assert(L1Fits(kL1ProdD192Q128) && kL1ProdD192Q128.total == 178688U,
              "L1 budget table, production transposed D=192 q=128");
static_assert(L1Fits(kL1ProdD256Q96) && kL1ProdD256Q96.total == 199168U,
              "L1 budget table, production transposed D=256 q=96");
static_assert(L1Fits(kL1ProdD512Q64) && kL1ProdD512Q64.total == 330240U,
              "L1 budget table, production transposed D=512 q=64");
static_assert(L1Fits(kL1ProdD128Q96Kv256) && kL1ProdD128Q96Kv256.total == 224768U,
              "L1 budget table, production transposed D=128 q=96 kv=256");

// Transposed production QK is A = K (kvTile x dqkPad, zN) and B = Q
// (dqkPad x qRows, nZ); PV keeps A = P (qRows x kvTile, zN) and B = V
// (kvTile x dvPad, nZ). L0C holds QK qRows*kvTile fp32 and PV qRows*dvPad fp32
// (the two-pass deferred scheme would require their sum <= L0C, see 10.11).
static_assert(ZnBytes(kProdKvTile, 128U) <= L0A_CAPACITY && NzBytes(128U, 128U) <= L0B_CAPACITY,
              "L0 transposed QK, D=128 q=128 kv=128");
static_assert(ZnBytes(kProdKvTile, 192U) <= L0A_CAPACITY && NzBytes(192U, 128U) <= L0B_CAPACITY,
              "L0 transposed QK, D=192 q=128 kv=128");
static_assert(ZnBytes(kProdKvTile, 256U) <= L0A_CAPACITY && NzBytes(256U, 96U) <= L0B_CAPACITY,
              "L0 transposed QK, D=256 q=96 kv=128");
static_assert(ZnBytes(kProdKvTile, 512U) <= L0A_CAPACITY && NzBytes(512U, 64U) <= L0B_CAPACITY,
              "L0 transposed QK, D=512 q=64 kv=128 (A=K Zn=65536 at capacity)");
static_assert(ZnBytes(kProdKvTile256, 128U) <= L0A_CAPACITY && NzBytes(128U, 96U) <= L0B_CAPACITY,
              "L0 transposed QK, D=128 q=96 kv=256");
static_assert(ZnBytes(128U, kProdKvTile256) <= L0A_CAPACITY && NzBytes(kProdKvTile256, 128U) <= L0B_CAPACITY,
              "L0 PV, D=128 kv=256");
static_assert(ZnBytes(128U, kProdKvTile) <= L0A_CAPACITY && NzBytes(kProdKvTile, 128U) <= L0B_CAPACITY,
              "L0 PV, D=128 q=128 kv=128");
static_assert(128U * kProdKvTile * sizeof(float) <= L0C_CAPACITY && 128U * 128U * sizeof(float) <= L0C_CAPACITY,
              "L0C, D=128 q=128 kv=128");
static_assert(128U * kProdKvTile * sizeof(float) <= L0C_CAPACITY && 128U * 192U * sizeof(float) <= L0C_CAPACITY,
              "L0C, D=192 q=128 kv=128");
static_assert(96U * kProdKvTile * sizeof(float) <= L0C_CAPACITY && 96U * 256U * sizeof(float) <= L0C_CAPACITY,
              "L0C, D=256 q=96 kv=128");
static_assert(64U * kProdKvTile * sizeof(float) <= L0C_CAPACITY && 64U * 512U * sizeof(float) <= L0C_CAPACITY,
              "L0C, D=512 q=64 kv=128");
static_assert(96U * kProdKvTile256 * sizeof(float) <= L0C_CAPACITY && 96U * 128U * sizeof(float) <= L0C_CAPACITY,
              "L0C, D=128 q=96 kv=256");

// Two-pass fixed-max path (design doc 10.11 #3/#4): the PV accumulator lives at
// l0c offset qRows * kvTile * 4, so QK and PV L0C regions must not overlap.
static_assert(128U * kProdKvTile * sizeof(float) + 128U * 128U * sizeof(float) <= L0C_CAPACITY,
              "L0C two-pass non-overlap, D=128 q=128 kv=128");
static_assert(128U * kProdKvTile * sizeof(float) + 128U * 192U * sizeof(float) <= L0C_CAPACITY,
              "L0C two-pass non-overlap, D=192 q=128 kv=128");
static_assert(96U * kProdKvTile * sizeof(float) + 96U * 256U * sizeof(float) <= L0C_CAPACITY,
              "L0C two-pass non-overlap, D=256 q=96 kv=128");
static_assert(64U * kProdKvTile * sizeof(float) + 64U * 512U * sizeof(float) <= L0C_CAPACITY,
              "L0C two-pass non-overlap, D=512 q=64 kv=128");
static_assert(96U * kProdKvTile256 * sizeof(float) + 96U * 128U * sizeof(float) <= L0C_CAPACITY,
              "L0C two-pass non-overlap, D=128 q=96 kv=256");

// P-scale halves must stay inside one P stage for kvGroups = 4 and 8.
static_assert(PScaleHalvesFit(128U, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, q=128 kv=128");
static_assert(PScaleHalvesFit(96U, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, q=96 kv=128");
static_assert(PScaleHalvesFit(64U, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, q=64 kv=128");
static_assert(PScaleHalvesFit(32U, kProdKvTile, P_L1_BUF_NUM), "P-scale halves, q=32 kv=128");
static_assert(PScaleHalvesFit(96U, kProdKvTile256, P_L1_BUF_NUM), "P-scale halves, q=96 kv=256");
static_assert(PScaleHalvesFit(64U, kProdKvTile256, P_L1_BUF_NUM), "P-scale halves, q=64 kv=256");
static_assert(PScaleHalvesFit(32U, kProdKvTile256, P_L1_BUF_NUM), "P-scale halves, q=32 kv=256");
static_assert(2U * PScaleHalfBytes(96U, 128U) == 384U, "P-scale half bytes, q=96 kv=128");
static_assert(2U * PScaleHalfBytes(96U, 256U) == 768U, "P-scale half bytes, q=96 kv=256");
static_assert(ScaleTileBytesA(48U, 8U) == 384U, "P-scale tile bytes, subRows=48 kvGroups=8");
static_assert(ScaleTileBytesA(48U, 4U) == 192U, "P-scale tile bytes, subRows=48 kvGroups=4");
static_assert(48U % 16U == 0U && 8U % 8U == 0U, "subRows=48 fused VF row/fractal alignment");
static_assert(96U / 2U == 48U, "qRows=96 maps to subRows=48");

} // namespace fa950_mx_plan

#endif // FA950_COMMON_MXFP8_MX_L1_PLAN_HPP
