// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_FWD_KERNEL_HPP
#define FA950_COMMON_MXFP8_MX_FWD_KERNEL_HPP

// Production native-MXFP8 forward attention kernel for Ascend950
// (design doc 10.2 / 10.3 / 10.5).
//
// This is a self-contained production entry, NOT an integration into
// fwd_kernel.cpp. Production MX QK is transposed like the BF16 pipeline:
// A = K / B = Q, so S lands in each AIV's UB kv-major as [kvTile][qRows/2]
// through a SPLIT_N fixpipe and one softmax lane owns one query row. The
// blocks themselves (qk_matmul_mx.hpp BlockQkMatmulMxT / pv_matmul_mx.hpp /
// online_softmax_mx_fwd.hpp) are the production siblings of the ones the M2-0
// gate validated on hardware.
//
// Pipeline per KV tile (kvStages = 2, pStages = 3, sStages = 2, oStages = 2):
//
//   AIC   LoadK -> ComputeQK -> LoadV -> ComputePV -> ReleasePBuffer
//   AIV   wait S -> softmax -> quantize -> set S
//         wait P -> write L1P -> set P
//         wait O -> rescale + accumulate -> set O
//
// The AIC therefore runs tile t+1's QK while the AIV runs tile t's softmax: the
// AIC <-> AIV overlap is real. LoadK / LoadV order their MTE2 copies against
// the consuming MTE1 L1 -> L0 loads with targeted MTE2_MTE1 event pairs
// (EVENT_ID0 / EVENT_ID1) instead of a full PIPE_ALL barrier.
//
// Flag protocol (mode 4, ids 0..6; the AIC addresses the two AIV sub-cores as
// id and id + 16, each AIV only ever touches id):
//
//   SFlagId(sStage)  0..1   AIV releases S UB -> AIC fixpipes S -> AIV consumes
//   PFlagId(pStage)  2..4   AIC releases L1P -> AIV writes P -> AIC loads P
//   OFlagId(oStage)  5..6   AIV releases O tmp -> AIC fixpipes O -> AIV accumulates
//   id 7                    debug-only P-scale readback, never compiled into
//                           the production instance
//
// In mode 4 each direction has its own hardware counter (the AIC's set of id
// feeds AIV0 and id + 16 feeds AIV1, while an AIV's set of id feeds the AIC),
// so one id can carry both directions of one hand-over and every per-tile
// wait/set pair is balanced. Each counter is therefore back at its seeded value
// after every tile, which is what lets a task with zero KV tiles skip all flag
// traffic entirely.
//
// Scheduling: tasks are (batch, qTile, split, head), head fastest, and are dealt
// round-robin over the blocks, so both halves of a block walk exactly the same
// task list in the same order. Each task owns one Q tile and a contiguous KV
// tile range. Head-fastest ordering spreads the triangular causal workload
// across the blocks instead of pinning every task of one qTile index to the
// same block.

#include <cstdint>

#include "kernel_operator.h"

#include "acl/acl.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"

#include "mxfp8/mx_block_common.hpp"
#include "mxfp8/mx_fwd_args.hpp"
#include "mxfp8/mx_quant.hpp"
#include "mxfp8/online_softmax_mx_fwd.hpp"
#include "mxfp8/pv_matmul_mx.hpp"
#include "mxfp8/qk_matmul_mx.hpp"

namespace FaMxFwd {

using namespace FaMxBlock;

// ─── compile-time guards ────────────────────────────────────────────────────

// Production flag ids stay strictly below the debug readback id, so the
// production instance can never touch id 7 even by accident.
static_assert(fa950_mx_plan::kProductionFlagIdMax < fa950_mx_plan::kFlagIdDebugReadback,
              "production flag ids must stay below the debug readback id");
static_assert(fa950_mx_plan::kProductionFlagIdMax <= Catlass::Arch::FFTS_MAX_FLAG,
              "production flag ids must be addressable in mode 4");

// The stage counts are what the flag-id bases were derived from.
static_assert(fa950_mx_plan::UB_S_BUF_STAGES == 2U, "S hand-over owns flag ids 0..1");
static_assert(fa950_mx_plan::P_L1_BUF_NUM == 3U, "L1P P hand-over owns flag ids 2..4");
static_assert(fa950_mx_plan::UB_OTMP_BUF_STAGES == 2U, "O tmp hand-over owns flag ids 5..6");
static_assert(fa950_mx_plan::KV_L1_BUF_NUM == 2U, "K / V L1 double buffering");

// The production transposed geometry must fit both budgets with the production
// staging and WITHOUT any readback bytes: production never reads the consumed
// L1P P scale back (design doc 10.5 decision 5). The exact UB / L1 budget table
// lives in mx_l1_plan.hpp (design doc 10.11); these guards pin the device-side
// plan to the production constants and to the AIV scratch block.
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD128 / 2U,
                                                                        fa950_mx_plan::kProdKvTile, 128U,
                                                                        fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                        fa950_mx_plan::UB_S_BUF_STAGES,
                                                                        fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)),
              "production transposed UB plan must fit at D=128");
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD128 / 2U,
                                                                        fa950_mx_plan::kProdKvTile, 192U,
                                                                        fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                        fa950_mx_plan::UB_S_BUF_STAGES,
                                                                        fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)),
              "production transposed UB plan must fit at D=192");
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD256 / 2U,
                                                                        fa950_mx_plan::kProdKvTile, 256U,
                                                                        fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                        fa950_mx_plan::UB_S_BUF_STAGES,
                                                                        fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)),
              "production transposed UB plan must fit at D=256 qRows=96");
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD512 / 2U,
                                                                        fa950_mx_plan::kProdKvTile, 512U,
                                                                        fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                        fa950_mx_plan::UB_S_BUF_STAGES,
                                                                        fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)),
              "production transposed UB plan must fit at D=512 qRows=32");
static_assert(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRows / 2U, fa950_mx_plan::kProdKvTile, 512U,
                                                  fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                  fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)
                      .total == 246272U,
              "production transposed UB plan must fit D=512 qRows=64 (246272 B)");
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD256 / 2U,
                                                                        fa950_mx_plan::kProdKvTile256, 128U,
                                                                        fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                        fa950_mx_plan::UB_S_BUF_STAGES,
                                                                        fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)),
              "production transposed UB plan must fit at D=128 qRows=96 kvTile=256");
static_assert(fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD128 / 2U, fa950_mx_plan::kProdKvTile, 128U,
                                                  fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                  fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)
                      .readback == fa950_mx_plan::MakeUbPlanTransposed(fa950_mx_plan::kProdQRowsD128 / 2U,
                                                                       fa950_mx_plan::kProdKvTile, 128U,
                                                                       fa950_mx_plan::kProdTransposedRedTmpBytes,
                                                                       fa950_mx_plan::UB_S_BUF_STAGES,
                                                                       fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)
                                       .total,
              "the production instance reserves no readback bytes at all");

// The AIV chunk height must divide a sub-core's row block for every production
// tile, otherwise the chunk loop would silently drop rows.
static_assert((fa950_mx_plan::kProdQRows / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows must be a whole number of 8-row chunks");
static_assert((fa950_mx_plan::kProdQRowsD128 / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows must be a whole number of 8-row chunks at qRows=128");
static_assert((fa950_mx_plan::kProdQRowsD256 / 2U) % 16U == 0U &&
                  (fa950_mx_plan::kProdQRowsD256 / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows=48 must be 16-aligned and a whole number of 8-row chunks");
static_assert((fa950_mx_plan::kProdQRowsD512 / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows must be a whole number of 8-row chunks at D512");

// The host picks the tile geometry by budgeting the SAME plan (mx_fwd_host.hpp
// calls fa950_mx_plan::MakeUbPlanTransposed / MakeL1Plan with
// kProdTransposedRedTmpBytes), while the device builds it from the block
// constants below. Pin the two pairs together so a drift breaks the build
// instead of making the host budget a UB plan the kernel never uses.
static_assert(fa950_mx_plan::kProdChunkRows == FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows,
              "host-budgeted chunk rows must equal the AIV block's chunk rows");
static_assert(fa950_mx_plan::kProdTransposedRedTmpBytes == FaMxBlock::kMxScratchBytes &&
                  fa950_mx_plan::kProdTransposedRedTmpBytes == 11008U,
              "host-budgeted reduction scratch must equal the production AIV scratch layout");
static_assert(fa950_mx_plan::kProdKvTile / fa950_mx_plan::GROUP_SIZE == 4U &&
                  fa950_mx_plan::kProdKvTile256 / fa950_mx_plan::GROUP_SIZE == 8U,
              "production kvTile values must map to 4 / 8 KV groups");

// Conservative tile visibility predicate, shared by the AIC and both AIVs so
// every consumer skips exactly the same causal / sliding-window KV tiles. A tile
// is executed iff at least one real Q row owned by the tile can see at least one
// column of the tile. The union of the per-row keep ranges over consecutive rows
// is contiguous, so checking the first row's lower bound and the last row's
// upper bound is exact.
__aicore__ inline bool MxTileHasVisible(const MxSoftmaxTask& task, uint32_t qRows, uint32_t kvTile, uint32_t t,
                                        int32_t windowLeft, int32_t windowRight)
{
    if (task.qRowStart >= task.qLen || task.kvLen == 0U) {
        return false;
    }
    uint32_t rLast = task.qRowStart + qRows;
    if (rLast > task.qLen) {
        rLast = task.qLen;
    }
    --rLast;
    const int64_t kvLast = static_cast<int64_t>(task.kvLen) - 1;
    const int64_t centerFirst =
        static_cast<int64_t>(task.qRowStart) + static_cast<int64_t>(task.kvLen) - static_cast<int64_t>(task.qLen);
    const int64_t centerLast =
        static_cast<int64_t>(rLast) + static_cast<int64_t>(task.kvLen) - static_cast<int64_t>(task.qLen);
    int64_t loMin = 0;
    int64_t hiMax = kvLast;
    if (windowLeft >= 0) {
        loMin = centerFirst - static_cast<int64_t>(windowLeft);
        if (loMin < 0) {
            loMin = 0;
        }
    }
    if (windowRight >= 0) {
        hiMax = centerLast + static_cast<int64_t>(windowRight);
        if (hiMax > kvLast) {
            hiMax = kvLast;
        }
    }
    if (loMin > hiMax) {
        return false;
    }
    const int64_t tileFirst = static_cast<int64_t>(t) * static_cast<int64_t>(kvTile);
    const int64_t tileLast = tileFirst + static_cast<int64_t>(kvTile) - 1;
    return tileFirst <= hiMax && tileLast >= loMin;
}

// Two-pass fixed-max path eligibility, shared by AIC and both AIVs so they
// agree on every task. The path keeps the task-wide max and the O accumulator
// in L0C across KV tiles, so softcap (online-only), FlashDecode partials and
// fused GQA heads stay on the online path, and QK + PV must fit in L0C at once.
// Round 8 A/B benchmark: two-pass fixed max re-runs QK on every visible tile,
// which regressed fa4_mx prefill wall/device by 1.26x-1.55x across D128/192/
// 256/512 causal and non-causal shapes (every shape slower). The path is kept
// for reference/debug but disabled in production until a shape-specific win is
// demonstrated.
__aicore__ constexpr bool kMxEnableTwoPass = false;

__aicore__ inline bool MxTwoPassBaseEligible(const MxFwdArgs& a, uint32_t qRows, uint32_t kvTile, uint32_t dvPad)
{
    if constexpr (!kMxEnableTwoPass) {
        (void)a;
        (void)qRows;
        (void)kvTile;
        (void)dvPad;
        return false;
    }
    const uint64_t qkBytes = static_cast<uint64_t>(qRows) * kvTile * sizeof(float);
    const uint64_t pvBytes = static_cast<uint64_t>(qRows) * dvPad * sizeof(float);
    return a.softcap <= 0.0f && a.flashDecode == 0U && a.maxQSeqlen > 64U && a.headFusion == 1U &&
           qkBytes + pvBytes <= static_cast<uint64_t>(fa950_mx_plan::L0C_CAPACITY);
}

// Count the visible KV tiles in [tileStart, tileEnd), saturating at cap. Both
// halves of the block must see the same count.
__aicore__ inline uint32_t MxCountVisibleTiles(uint32_t qRowStart, uint32_t qLen, uint32_t kvLen, uint32_t qRows,
                                               uint32_t kvTile, uint32_t tileStart, uint32_t tileEnd,
                                               int32_t windowLeft, int32_t windowRight, uint32_t cap)
{
    uint32_t count = 0U;
    for (uint32_t t = tileStart; t < tileEnd && count < cap; ++t) {
        MxSoftmaxTask probe{};
        probe.qRowStart = qRowStart;
        probe.kvColStart = t * kvTile;
        probe.qLen = qLen;
        probe.kvLen = kvLen;
        if (MxTileHasVisible(probe, qRows, kvTile, t, windowLeft, windowRight)) {
            ++count;
        }
    }
    return count;
}

// Task decomposition shared by the AIC and both AIVs. Ordering is
// [batch][qTile][split][head] with head fastest, so consecutive tasks cover the
// same Q tile / split for different heads and a round-robin core assignment
// balances the causal triangle.
struct MxTaskCoord {
    uint32_t b;
    uint32_t h;
    uint32_t qTileIdx;
    uint32_t split;
};

__aicore__ inline MxTaskCoord MxDecodeTask(uint32_t task, uint32_t qTilesPerBatch, uint32_t numHeads,
                                           uint32_t numSplits)
{
    const uint32_t tasksPerQ = numHeads * numSplits;
    const uint32_t tasksPerBatch = qTilesPerBatch * tasksPerQ;
    const uint32_t b = task / tasksPerBatch;
    uint32_t rem = task - b * tasksPerBatch;
    const uint32_t qTileIdx = rem / tasksPerQ;
    rem -= qTileIdx * tasksPerQ;
    const uint32_t split = rem / numHeads;
    const uint32_t h = rem - split * numHeads;
    return MxTaskCoord{b, h, qTileIdx, split};
}

// ─── kernel body ────────────────────────────────────────────────────────────
//
// kDumpPScale = false is the production instance. kDumpPScale = true adds the
// debug-only L1P P-scale readback on flag id 7 and is compiled into its own ASC
// TU (mx_fwd_dump_kernel.cpp) that only the mx_fwd_pscale_dump operator can
// reach; the production launcher never instantiates it.

template <bool kDumpPScale>
__aicore__ inline void MxFwdBody(const MxFwdArgs& a)
{
    using namespace AscendC;

    // ── geometry ──
    const uint32_t qRows = a.qTile;
    const uint32_t kvTile = a.kvTile;
    const uint32_t subRows = qRows / 2U;
    const uint32_t dqkPad = a.dqkPad;
    const uint32_t dvPad = a.dvPad;
    const uint32_t dv = a.dv;
    const uint32_t kGroups = dqkPad / FaMx::GROUP_SIZE;
    const uint32_t kvGroups = kvTile / FaMx::GROUP_SIZE;
    const uint32_t batch = a.batch;
    const uint32_t numHeads = a.numHeads;
    const uint32_t numHeadsKv = a.numHeadsKv;
    const uint32_t numSplits = a.numSplits;
    const uint32_t qSeqPad = a.qSeqPad;
    const uint32_t kvSeqPad = a.kvSeqPad;
    const uint32_t maxQSeqlen = a.maxQSeqlen;
    const uint32_t maxKvSeqlen = a.maxKvSeqlen;
    const uint32_t kvTilesPerSplit = a.kvTilesPerSplit;
    const uint32_t partialLayout = a.partialLayout;
    const uint32_t headFusion = a.headFusion;

    ASCENDC_ASSERT((qRows % 32U == 0U), { KERNEL_LOG(KERNEL_ERROR, "qTile must be a multiple of 32"); });
    ASCENDC_ASSERT((kvTile % 64U == 0U), { KERNEL_LOG(KERNEL_ERROR, "kvTile must be 64-aligned for MX"); });
    ASCENDC_ASSERT((dqkPad % 64U == 0U && dqkPad >= 64U && dqkPad <= 512U),
                   { KERNEL_LOG(KERNEL_ERROR, "dqkPad must be 64-aligned and within [64, 512]"); });
    ASCENDC_ASSERT((a.dqk >= 1U && a.dqk <= dqkPad),
                   { KERNEL_LOG(KERNEL_ERROR, "dqk must fit inside the padded dqkPad"); });
    ASCENDC_ASSERT((dv >= 1U && dv <= dvPad && dvPad % 16U == 0U && dvPad <= 512U),
                   { KERNEL_LOG(KERNEL_ERROR, "dv must fit inside a 16-aligned dvPad <= 512"); });
    ASCENDC_ASSERT((numHeadsKv > 0U && numHeads % numHeadsKv == 0U),
                   { KERNEL_LOG(KERNEL_ERROR, "KV head count must divide the query head count"); });
    ASCENDC_ASSERT((qSeqPad % qRows == 0U && kvSeqPad % kvTile == 0U),
                   { KERNEL_LOG(KERNEL_ERROR, "padded sequence lengths must be whole tiles"); });
    ASCENDC_ASSERT((numSplits >= 1U), { KERNEL_LOG(KERNEL_ERROR, "numSplits must be at least 1"); });
    ASCENDC_ASSERT((headFusion >= 1U && numHeads % headFusion == 0U),
                   { KERNEL_LOG(KERNEL_ERROR, "headFusion must divide the query head count"); });

    // ── schedule ──
    const uint32_t gqaGroup = numHeads / numHeadsKv;
    ASCENDC_ASSERT((headFusion == 1U || headFusion == gqaGroup),
                   { KERNEL_LOG(KERNEL_ERROR, "headFusion must be 1 or the full GQA group"); });
    ASCENDC_ASSERT((headFusion == 1U || (maxQSeqlen > 0U && headFusion * maxQSeqlen <= qRows)),
                   { KERNEL_LOG(KERNEL_ERROR, "fused heads must pack into one qTile"); });
    const uint32_t taskHeads = numHeads / headFusion;
    const uint32_t qTilesPerBatch = (maxQSeqlen + qRows - 1U) / qRows;
    ASCENDC_ASSERT((headFusion == 1U || qTilesPerBatch == 1U),
                   { KERNEL_LOG(KERNEL_ERROR, "fused heads require a single qTile per batch"); });
    const uint32_t tasksPerBatchHead = qTilesPerBatch * numSplits;
    const uint32_t totalTasks = batch * taskHeads * tasksPerBatchHead;

    // Each task walks the exact tile count of its own batch (read from the
    // per-batch device metadata), split evenly over the task's splits. An empty
    // split is legal: it writes the -FLT_MAX / +inf sentinel rows the combine
    // already handles.
    ASCENDC_ASSERT((kvTilesPerSplit >= 1U &&
                    (maxKvSeqlen + kvTile - 1U) / kvTile <= static_cast<uint64_t>(kvTilesPerSplit) * numSplits),
                   { KERNEL_LOG(KERNEL_ERROR, "kvTilesPerSplit must cover every KV tile"); });
    ASCENDC_ASSERT((a.flashDecode == 0U || a.partialOSeqStride == dv),
                   { KERNEL_LOG(KERNEL_ERROR, "FlashDecode partial O rows must be exactly dv apart"); });
    ASCENDC_ASSERT((partialLayout <= 1U), { KERNEL_LOG(KERNEL_ERROR, "partialLayout must be 0 or 1"); });

    // ── plans ──
    const uint32_t readbackBytes = kDumpPScale ? 2U * fa950_mx_plan::PScaleHalfBytes(qRows, kvTile) : 0U;
    const auto l1Plan = fa950_mx_plan::MakeL1Plan(qRows, kvTile, dqkPad, dvPad, fa950_mx_plan::KV_L1_BUF_NUM,
                                                  fa950_mx_plan::P_L1_BUF_NUM);
    const auto stagedPlan = fa950_mx_plan::MakeUbPlanStaged(
        subRows, kvTile, dvPad, FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows, FaMx::kReduceTmpBytes,
        fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, readbackBytes);
    const auto transposedPlan = fa950_mx_plan::MakeUbPlanTransposed(
        subRows, kvTile, dvPad, fa950_mx_plan::kProdTransposedRedTmpBytes, fa950_mx_plan::UB_S_BUF_STAGES,
        fa950_mx_plan::UB_OTMP_BUF_STAGES, readbackBytes);
    // Keep the Round 6 staged plan + fixed-group VF path for kvTile=128
    // geometries that fit it (D128 prefill / decode / small-Q tiles); new
    // geometries (D192 q128, D256 q96, D512 q64) and the kvTile=256 hook use the
    // slim transposed plan + parameterized g4/g8 VF path.
    const bool useLegacyPlan =
        (kvTile == fa950_mx_plan::kProdKvTile) && (subRows <= 64U) && fa950_mx_plan::UbFits(stagedPlan);
    const auto ubView = useLegacyPlan ? FaMxBlock::MakeMxSoftmaxUbView(stagedPlan)
                                      : FaMxBlock::MakeMxSoftmaxUbView(transposedPlan);
    fa950_mx_plan::UbPlan ubAicPlan{};
    ubAicPlan.s = ubView.s;
    ubAicPlan.oTmp = ubView.oTmp;
    ASCENDC_ASSERT((fa950_mx_plan::L1Fits(l1Plan)), { KERNEL_LOG(KERNEL_ERROR, "L1 plan does not fit"); });
    ASCENDC_ASSERT((useLegacyPlan ? fa950_mx_plan::UbFits(stagedPlan) : fa950_mx_plan::UbFits(transposedPlan)),
                   { KERNEL_LOG(KERNEL_ERROR, "UB plan does not fit"); });
    ASCENDC_ASSERT((!kDumpPScale || (readbackBytes % 32U == 0U && readbackBytes > 0U)),
                   { KERNEL_LOG(KERNEL_ERROR, "the debug readback must be a whole number of 32 B blocks"); });

    // GM scale row strides. dqkPad is 64-aligned, so kGroups is even and the
    // A-side / B-side ColumnMajor scale layouts' RoundUp(groups, 2) row stride
    // is exactly kGroups; the assertion keeps that from silently drifting.
    const uint32_t kScaleRowStride = fa950_mx_plan::RoundUpTo(kGroups, 2U);
    ASCENDC_ASSERT((kScaleRowStride == kGroups),
                   { KERNEL_LOG(KERNEL_ERROR, "dqkPad must be 64-aligned so the scale row stride is kGroups"); });
    // One V scale plane per (batch, kv head) is ceil(S / 64) group pairs of
    // dvPad * 2 bytes; one tile is kvGroups / 2 group pairs. These are BYTE
    // counts: ElementScale is one byte wide, so they are added to a
    // __gm__ ElementScale* directly.
    const uint32_t vScalePlaneBytes = (kvSeqPad / 64U) * dvPad * 2U;
    const uint32_t vScaleTileBytes = (kvGroups / 2U) * dvPad * 2U;

    Catlass::Arch::Resource<ArchTag> resource;

#ifdef __DAV_CUBE__
    // ───────────────────────────── AIC ─────────────────────────────
    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t blockNum = AscendC::GetBlockNum();

    GlobalTensor<ElementData> gQ;
    GlobalTensor<ElementData> gK;
    GlobalTensor<ElementData> gV;
    GlobalTensor<ElementScale> gQScale;
    GlobalTensor<ElementScale> gKScale;
    GlobalTensor<ElementScale> gVScale;
    GlobalTensor<int32_t> gSeqlenMeta;
    GlobalTensor<int32_t> gSequsedK;
    GlobalTensor<int32_t> gCuSeqQ;
    if (a.seqlenMetaAddr != 0U) {
        gSeqlenMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.seqlenMetaAddr));
    }
    if (a.sequsedKAddr != 0U) {
        gSequsedK.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.sequsedKAddr));
    }
    if (a.cuSeqQAddr != 0U) {
        gCuSeqQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.cuSeqQAddr));
    }
    GlobalTensor<int32_t> gPageTable;
    GlobalTensor<int64_t> gDirectMeta;
    const bool direct = a.directMode != 0U;
    const bool directPaged = direct && a.directPaged != 0U;
    if (directPaged) {
        gPageTable.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.pageTableAddr));
    }
    if (direct && a.directMetaAddr != 0U) {
        gDirectMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(a.directMetaAddr));
    }

    BlockQkMatmulMxT qk(resource, l1Plan, ubAicPlan, qRows, kvTile, dqkPad);
    BlockPvMatmulMx pv(resource, l1Plan, ubAicPlan, qRows, kvTile, dvPad);

    // Every L1P P stage starts free. The counters are never re-seeded: each tile
    // is a balanced wait/set pair on both sides, so every counter is back at its
    // seeded value at every tile boundary.
    for (uint32_t p = 0U; p < fa950_mx_plan::P_L1_BUF_NUM; ++p) {
        AicSetCrossCore<PIPE_MTE1>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(p)));
    }

    // Seed the intra-AIC buffer-free events once for the whole launch. K / V
    // L1 stages own MTE1_MTE2 ids 0..3, the shared L0A / L0B buffers own
    // M_MTE1 ids 0 / 1 and the shared L0C buffer owns FIX_M id 0. Every tile
    // consumes and restores them, so they are still all set at the task loop
    // boundary and are drained right below it.
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    // Two-pass PV accumulates in a second L0C region and orders its fixpipe
    // with EVENT_ID1, independent of QK's EVENT_ID0.
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubView.readback);

    for (uint32_t task = coreIdx; task < totalTasks; task += blockNum) {
        const MxTaskCoord tc = MxDecodeTask(task, qTilesPerBatch, taskHeads, numSplits);
        const uint32_t b = tc.b;
        const uint32_t h = tc.h;
        const uint32_t qTileIdx = tc.qTileIdx;
        const uint32_t split = tc.split;
        const uint32_t bh = b * taskHeads + h;
        const uint32_t hkv = (headFusion > 1U) ? h : (h / gqaGroup);

        // Per-batch exact KV tile count; both halves of the block read the same
        // metadata, so they agree on the split intervals.
        const bool deviceKvLen = a.sequsedKAddr != 0U;
        const bool deviceTndMeta = a.cuSeqQAddr != 0U;
        const bool inlineMeta = a.seqlenMetaAddr == 0U;
        uint32_t qStart = 0U;
        uint32_t qLen = 0U;
        if (deviceTndMeta) {
            qStart = static_cast<uint32_t>(gCuSeqQ.GetValue(b));
            qLen = static_cast<uint32_t>(gCuSeqQ.GetValue(b + 1U)) - qStart;
        } else {
            qLen = (deviceKvLen || inlineMeta) ? static_cast<uint32_t>(a.reservedAddr >> 32)
                                               : static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U));
        }
        const uint32_t kvLen = deviceKvLen ? static_cast<uint32_t>(gSequsedK.GetValue(b))
                                           : (inlineMeta ? static_cast<uint32_t>(a.reservedAddr & 0xFFFFFFFFULL)
                                                         : static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U + 1U)));
        const uint32_t kvTiles = (kvLen + kvTile - 1U) / kvTile;
        const uint32_t tileStart = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * split / numSplits);
        const uint32_t tileEnd = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * (split + 1U) / numSplits);
        if (tileStart >= tileEnd) {
            // A task with no KV tile does no flag traffic at all; the AIV still
            // stores the empty-row sentinel for it.
            continue;
        }

        uint64_t directQTokOff = 0U;
        uint64_t directKTokOff = 0U;
        uint64_t directVScaleGroupOff = 0U;
        if (deviceTndMeta) {
            directQTokOff = static_cast<uint64_t>(qStart);
        }
        if (direct && a.directMetaAddr != 0U) {
            const uint32_t metaRow = b * 3U;
            directQTokOff = static_cast<uint64_t>(gDirectMeta.GetValue(metaRow));
            directKTokOff = static_cast<uint64_t>(gDirectMeta.GetValue(metaRow + 1U));
            directVScaleGroupOff = static_cast<uint64_t>(gDirectMeta.GetValue(metaRow + 2U));
        }
        const uint64_t b64 = static_cast<uint64_t>(b);
        if (!direct) {
            const uint64_t qRowBase = static_cast<uint64_t>(bh) * qSeqPad + static_cast<uint64_t>(qTileIdx) * qRows;
            gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr + qRowBase * dqkPad));
            gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr + qRowBase * kScaleRowStride));
            qk.LoadQ(gQ, gQScale);
        } else if (a.directQKind == 2U) {
            // Fused GQA heads: one task packs headFusion heads of qLen rows.
            // Each head's Q data rows land at L1 row hl * qLen (32 B aligned).
            // The A-scale L1 destination must start on a 32 B boundary, so a
            // fused run of qLen == 1 rows (row offsets 0, 2, 4, ... bytes inside
            // the first scale block) is copied as one Dn2Nz over all fused heads
            // from row 0; the heads sit at the scale head stride because a
            // single token cannot advance the token axis.
            if (qLen == 1U && maxQSeqlen == 1U) {
                for (uint32_t hl = 0U; hl < headFusion; ++hl) {
                    const uint32_t hq = h * headFusion + hl;
                    const uint64_t qDataOff = directQTokOff * a.directQTokenStride +
                                              static_cast<uint64_t>(hq) * a.directQHeadStride +
                                              b64 * a.directQBatchStride;
                    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr + qDataOff));
                    qk.LoadQDirectDataRows(gQ, 1U, a.directQTokenStride, hl);
                }
                const uint64_t qScaleBaseOff = directQTokOff * a.directQScaleTokenStride +
                                               static_cast<uint64_t>(h) * headFusion * a.directQScaleHeadStride +
                                               b64 * a.directQScaleBatchStride;
                gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr + qScaleBaseOff));
                qk.LoadQDirectScaleRows(gQScale, headFusion, a.directQScaleHeadStride, 0U);
            } else {
                // Each head's rows land at physical row hl * maxQSeqlen so the
                // fused A-scale copy always starts on a 16-row fractal block.
                for (uint32_t hl = 0U; hl < headFusion; ++hl) {
                    const uint32_t hq = h * headFusion + hl;
                    const uint64_t qDataOff = directQTokOff * a.directQTokenStride +
                                              static_cast<uint64_t>(hq) * a.directQHeadStride +
                                              b64 * a.directQBatchStride;
                    const uint64_t qScaleOff = directQTokOff * a.directQScaleTokenStride +
                                               static_cast<uint64_t>(hq) * a.directQScaleHeadStride +
                                               b64 * a.directQScaleBatchStride;
                    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr + qDataOff));
                    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr + qScaleOff));
                    qk.LoadQDirectRows(gQ, gQScale, qLen, a.directQTokenStride, a.directQScaleTokenStride,
                                       hl * maxQSeqlen);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            const uint32_t qRowStart = qTileIdx * qRows;
            const uint32_t rows = (qLen > qRowStart) ? ((qLen - qRowStart < qRows) ? (qLen - qRowStart) : qRows) : 0U;
            const uint64_t qTok = directQTokOff + qRowStart;
            const uint64_t qDataOff = qTok * a.directQTokenStride + static_cast<uint64_t>(h) * a.directQHeadStride +
                                      b64 * a.directQBatchStride;
            const uint64_t qScaleOff = qTok * a.directQScaleTokenStride +
                                       static_cast<uint64_t>(h) * a.directQScaleHeadStride +
                                       b64 * a.directQScaleBatchStride;
            gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr + qDataOff));
            gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr + qScaleOff));
            qk.LoadQDirectRows(gQ, gQScale, rows, a.directQTokenStride, a.directQScaleTokenStride, 0U);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        const uint64_t kvPlaneBase = static_cast<uint64_t>(b) * numHeadsKv + hkv;
        auto setKvTile = [&](uint32_t t) __aicore__ {
            if (!direct) {
                const uint64_t kvRowBase = kvPlaneBase * kvSeqPad + static_cast<uint64_t>(t) * kvTile;
                gK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.kAddr + kvRowBase * dqkPad));
                gKScale.SetGlobalBuffer(
                    reinterpret_cast<__gm__ ElementScale*>(a.kScaleAddr + kvRowBase * kScaleRowStride));
                gV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.vAddr + kvRowBase * dvPad));
                gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                    a.vScaleAddr + kvPlaneBase * vScalePlaneBytes + static_cast<uint64_t>(t) * vScaleTileBytes));
                return;
            }
            const uint64_t tileToken = static_cast<uint64_t>(t) * kvTile;
            uint64_t kDataOff = 0U;
            uint64_t vDataOff = 0U;
            if (directPaged) {
                const uint64_t pageSlot = b64 * a.directPageTableCols + tileToken / a.directPageBlock;
                const uint64_t pageBase = static_cast<uint64_t>(gPageTable.GetValue(static_cast<uint32_t>(pageSlot)));
                const uint64_t inPage = tileToken % a.directPageBlock;
                kDataOff = pageBase * a.directKPageStride + static_cast<uint64_t>(hkv) * a.directKHeadStride +
                           inPage * a.directKTokenStride;
                vDataOff = pageBase * a.directVPageStride + static_cast<uint64_t>(hkv) * a.directVHeadStride +
                           inPage * a.directVTokenStride;
            } else {
                const uint64_t tok = directKTokOff + tileToken;
                kDataOff = b64 * a.directKBatchStride + static_cast<uint64_t>(hkv) * a.directKHeadStride +
                           tok * a.directKTokenStride;
                vDataOff = b64 * a.directVBatchStride + static_cast<uint64_t>(hkv) * a.directVHeadStride +
                           tok * a.directVTokenStride;
            }
            const uint64_t kScaleOff = b64 * a.directKScaleBatchStride +
                                       static_cast<uint64_t>(hkv) * a.directKScaleHeadStride +
                                       (directKTokOff + tileToken) * a.directKScaleTokenStride;
            const uint64_t vScaleOff = b64 * a.directVScaleBatchStride +
                                       static_cast<uint64_t>(hkv) * a.directVScaleHeadStride +
                                       (directVScaleGroupOff + tileToken / 64U) * a.directVScalePairStride;
            gK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.kAddr + kDataOff));
            gKScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.kScaleAddr + kScaleOff));
            gV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.vAddr + vDataOff));
            gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.vScaleAddr + vScaleOff));
        };
        // Locate the first visible KV tile for this task. Causal / window
        // masking can leave a whole task empty; such a task does no flag or
        // L1 traffic at all, exactly like the old per-tile skip loop.
        uint32_t tCur = tileStart;
        bool found = false;
        while (tCur < tileEnd) {
            MxSoftmaxTask probe{};
            probe.qRowStart = qTileIdx * qRows;
            probe.kvColStart = tCur * kvTile;
            probe.qLen = qLen;
            probe.kvLen = kvLen;
            if (MxTileHasVisible(probe, qRows, kvTile, tCur, a.windowLeft, a.windowRight)) {
                found = true;
                break;
            }
            ++tCur;
        }

        const bool twoPass = found && MxTwoPassBaseEligible(a, qRows, kvTile, dvPad) &&
                             MxCountVisibleTiles(qTileIdx * qRows, qLen, kvLen, qRows, kvTile, tileStart, tileEnd,
                                                 a.windowLeft, a.windowRight, 2U) >= 2U;
        if (twoPass) {
            // Pass 1: QK for every visible tile; AIVs reduce the task-wide max.
            uint32_t exec1 = 0U;
            for (uint32_t t = tCur; t < tileEnd; ++t) {
                MxSoftmaxTask probe{};
                probe.qRowStart = qTileIdx * qRows;
                probe.kvColStart = t * kvTile;
                probe.qLen = qLen;
                probe.kvLen = kvLen;
                if (!MxTileHasVisible(probe, qRows, kvTile, t, a.windowLeft, a.windowRight)) {
                    continue;
                }
                setKvTile(t);
                const uint32_t kvStage = exec1 % fa950_mx_plan::KV_L1_BUF_NUM;
                const uint32_t sStage = exec1 % fa950_mx_plan::UB_S_BUF_STAGES;
                const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, kvStage);
                const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, kvStage);
                const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
                if (direct) {
                    qk.LoadKPipeDirect(gK, gKScale, a.directKTokenStride, a.directKScaleTokenStride, kDataOff,
                                       kScaleOff, kvStage);
                } else {
                    qk.LoadKPipe(gK, gKScale, kDataOff, kScaleOff, kvStage);
                }
                qk.ComputeQKPipe(kDataOff, kScaleOff, ubView.s + sStage * ubView.sBytes, sFlag, kvStage);
                ++exec1;
            }

            // Pass 2: QK again plus PV accumulated across tiles in L0C; only
            // the final tile fixpipes the O tile into the AIVs' oAcc.
            const uint32_t l0cPvOffset = static_cast<uint32_t>(qRows * kvTile * sizeof(float));
            const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(0U));
            uint32_t exec2 = 0U;
            uint32_t tP = tCur;
            {
                const uint32_t kvStage = 0U;
                const uint32_t sStage = 0U;
                setKvTile(tP);
                const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, kvStage);
                const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, kvStage);
                const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, kvStage);
                const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, kvStage);
                const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
                if (direct) {
                    qk.LoadKPipeDirect(gK, gKScale, a.directKTokenStride, a.directKScaleTokenStride, kDataOff,
                                       kScaleOff, kvStage);
                    pv.LoadVPipeDirect(gV, gVScale, a.directVTokenStride, a.directVScalePairStride, vDataOff,
                                       vScaleOff, kvStage);
                } else {
                    qk.LoadKPipe(gK, gKScale, kDataOff, kScaleOff, kvStage);
                    pv.LoadVPipe(gV, gVScale, vDataOff, vScaleOff, kvStage);
                }
                qk.ComputeQKPipe(kDataOff, kScaleOff, ubView.s + sStage * ubView.sBytes, sFlag, kvStage);
            }
            while (true) {
                uint32_t tNext = tP + 1U;
                bool hasNext = false;
                while (tNext < tileEnd) {
                    MxSoftmaxTask probe{};
                    probe.qRowStart = qTileIdx * qRows;
                    probe.kvColStart = tNext * kvTile;
                    probe.qLen = qLen;
                    probe.kvLen = kvLen;
                    if (MxTileHasVisible(probe, qRows, kvTile, tNext, a.windowLeft, a.windowRight)) {
                        hasNext = true;
                        break;
                    }
                    ++tNext;
                }
                if (hasNext) {
                    const uint32_t nextExec = exec2 + 1U;
                    const uint32_t nextKvStage = nextExec % fa950_mx_plan::KV_L1_BUF_NUM;
                    const uint32_t nextSStage = nextExec % fa950_mx_plan::UB_S_BUF_STAGES;
                    setKvTile(tNext);
                    const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, nextKvStage);
                    const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, nextKvStage);
                    const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, nextKvStage);
                    const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, nextKvStage);
                    const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(nextSStage));
                    if (direct) {
                        qk.LoadKPipeDirect(gK, gKScale, a.directKTokenStride, a.directKScaleTokenStride, kDataOff,
                                           kScaleOff, nextKvStage);
                        pv.LoadVPipeDirect(gV, gVScale, a.directVTokenStride, a.directVScalePairStride, vDataOff,
                                           vScaleOff, nextKvStage);
                    } else {
                        qk.LoadKPipe(gK, gKScale, kDataOff, kScaleOff, nextKvStage);
                        pv.LoadVPipe(gV, gVScale, vDataOff, vScaleOff, nextKvStage);
                    }
                    qk.ComputeQKPipe(kDataOff, kScaleOff, ubView.s + nextSStage * ubView.sBytes, sFlag, nextKvStage);
                }
                const uint32_t kvStage = exec2 % fa950_mx_plan::KV_L1_BUF_NUM;
                const uint32_t pStage = exec2 % fa950_mx_plan::P_L1_BUF_NUM;
                const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, kvStage);
                const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, kvStage);
                const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));
                pv.ComputePVTwoPass(vDataOff, vScaleOff, pStage, ubView.oAcc, pFlag, oFlag, kvStage, exec2 == 0U,
                                    !hasNext, l0cPvOffset);
                if constexpr (kDumpPScale) {
                    const auto readbackFlag =
                        static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::kFlagIdDebugReadback);
                    AicWaitCrossCoreOne<PIPE_MTE1>(readbackFlag);
                    DataCopyParams readbackParams;
                    readbackParams.blockCount = 1U;
                    readbackParams.blockLen = readbackBytes / 32U;
                    readbackParams.srcStride = 0U;
                    readbackParams.dstStride = 0U;
                    DataCopyL1ToUB<uint8_t, 0U>(readbackUb, L1PScaleBytes(resource, l1Plan, pStage), readbackParams);
                    AicSetCrossCoreOne<PIPE_MTE1>(readbackFlag);
                }
                pv.ReleasePBuffer(pFlag);
                ++exec2;
                if (!hasNext) {
                    break;
                }
                tP = tNext;
            }
        } else if (found) {
            uint32_t exec = 0U;
            // Prologue: load Q/K/V for the first tile and run its QK.
            {
                const uint32_t kvStage = exec % fa950_mx_plan::KV_L1_BUF_NUM;
                const uint32_t sStage = exec % fa950_mx_plan::UB_S_BUF_STAGES;
                const uint32_t pStage = exec % fa950_mx_plan::P_L1_BUF_NUM;
                setKvTile(tCur);
                const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, kvStage);
                const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, kvStage);
                const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, kvStage);
                const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, kvStage);
                const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
                if (direct) {
                    qk.LoadKPipeDirect(gK, gKScale, a.directKTokenStride, a.directKScaleTokenStride, kDataOff,
                                       kScaleOff, kvStage);
                    pv.LoadVPipeDirect(gV, gVScale, a.directVTokenStride, a.directVScalePairStride, vDataOff, vScaleOff,
                                       kvStage);
                } else {
                    qk.LoadKPipe(gK, gKScale, kDataOff, kScaleOff, kvStage);
                    pv.LoadVPipe(gV, gVScale, vDataOff, vScaleOff, kvStage);
                }
                qk.ComputeQKPipe(kDataOff, kScaleOff, ubView.s + sStage * ubView.sBytes, sFlag, kvStage);
            }

            // Steady state: produce tile t+1's S (its K/V load and QK) while
            // the AIV consumes tile t's S, then run tile t's PV. This keeps
            // the AIC one tile ahead of the AIV without adding a second P/O
            // stage that the flag budget cannot address.
            while (true) {
                uint32_t tNext = tCur + 1U;
                bool hasNext = false;
                while (tNext < tileEnd) {
                    MxSoftmaxTask probe{};
                    probe.qRowStart = qTileIdx * qRows;
                    probe.kvColStart = tNext * kvTile;
                    probe.qLen = qLen;
                    probe.kvLen = kvLen;
                    if (MxTileHasVisible(probe, qRows, kvTile, tNext, a.windowLeft, a.windowRight)) {
                        hasNext = true;
                        break;
                    }
                    ++tNext;
                }

                if (hasNext) {
                    const uint32_t nextExec = exec + 1U;
                    const uint32_t nextKvStage = nextExec % fa950_mx_plan::KV_L1_BUF_NUM;
                    const uint32_t nextSStage = nextExec % fa950_mx_plan::UB_S_BUF_STAGES;
                    setKvTile(tNext);
                    const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, nextKvStage);
                    const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, nextKvStage);
                    const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, nextKvStage);
                    const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, nextKvStage);
                    const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(nextSStage));
                    if (direct) {
                        qk.LoadKPipeDirect(gK, gKScale, a.directKTokenStride, a.directKScaleTokenStride, kDataOff,
                                           kScaleOff, nextKvStage);
                        pv.LoadVPipeDirect(gV, gVScale, a.directVTokenStride, a.directVScalePairStride, vDataOff,
                                           vScaleOff, nextKvStage);
                    } else {
                        qk.LoadKPipe(gK, gKScale, kDataOff, kScaleOff, nextKvStage);
                        pv.LoadVPipe(gV, gVScale, vDataOff, vScaleOff, nextKvStage);
                    }
                    qk.ComputeQKPipe(kDataOff, kScaleOff, ubView.s + nextSStage * ubView.sBytes, sFlag, nextKvStage);
                }

                const uint32_t kvStage = exec % fa950_mx_plan::KV_L1_BUF_NUM;
                const uint32_t oStage = exec % fa950_mx_plan::UB_OTMP_BUF_STAGES;
                const uint32_t pStage = exec % fa950_mx_plan::P_L1_BUF_NUM;
                const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, kvStage);
                const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, kvStage);
                const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));
                const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(oStage));
                pv.ComputePVPipe(vDataOff, vScaleOff, pStage, ubView.oTmp + oStage * ubView.oTmpBytes, pFlag, oFlag,
                                 kvStage);

                if constexpr (kDumpPScale) {
                    // Debug-only: copy the L1P P-scale tile the PV just consumed into
                    // AIV sub-core 0's UB. It runs BEFORE the slot is released, which
                    // is why the PV block exposes ReleasePBuffer separately. Only
                    // sub-core 0 takes part, so the AIC uses the single-flag helpers.
                    const auto readbackFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::kFlagIdDebugReadback);
                    AicWaitCrossCoreOne<PIPE_MTE1>(readbackFlag);
                    DataCopyParams readbackParams;
                    readbackParams.blockCount = 1U;
                    readbackParams.blockLen = readbackBytes / 32U;
                    readbackParams.srcStride = 0U;
                    readbackParams.dstStride = 0U;
                    DataCopyL1ToUB<uint8_t, 0U>(readbackUb, L1PScaleBytes(resource, l1Plan, pStage), readbackParams);
                    AicSetCrossCoreOne<PIPE_MTE1>(readbackFlag);
                }

                pv.ReleasePBuffer(pFlag);
                ++exec;
                if (!hasNext) {
                    break;
                }
                tCur = tNext;
            }
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
#endif

#ifdef __DAV_VEC__
    // ───────────────────────────── AIV ─────────────────────────────
    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    const uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const uint32_t blockNum = AscendC::GetBlockNum();
    const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
    const uint32_t rowBase = subBlockIdx * subRows;

    GlobalTensor<int32_t> gSeqlenMeta;
    GlobalTensor<int32_t> gSequsedK;
    GlobalTensor<int32_t> gCuSeqQ;
    GlobalTensor<int64_t> gTokenBase;
    if (a.seqlenMetaAddr != 0U) {
        gSeqlenMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.seqlenMetaAddr));
    }
    if (a.sequsedKAddr != 0U) {
        gSequsedK.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.sequsedKAddr));
    }
    if (a.cuSeqQAddr != 0U) {
        gCuSeqQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.cuSeqQAddr));
    }
    if (a.tokenBaseAddr != 0U) {
        gTokenBase.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(a.tokenBaseAddr));
    }

    GlobalTensor<bfloat16_t> gOut;
    GlobalTensor<float> gLse;
    GlobalTensor<float> gPartialO;
    GlobalTensor<float> gPartialLse;
    if (a.flashDecode != 0U) {
        gPartialO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.partialOAddr));
        gPartialLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.partialLseAddr));
    } else {
        gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.outAddr));
        if (a.returnLse != 0U) {
            gLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.lseAddr));
        }
    }

    GlobalTensor<uint8_t> gDump;
    if constexpr (kDumpPScale) {
        gDump.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a.pScaleDumpAddr));
    }

    // The host folds the 2 / softcap factor into scaleValue, exactly like
    // production (mha_fwd.cpp: launchRuntime.scaleValue).
    const float scaleValue = a.softcap > 0.0f ? 2.0f * a.softmaxScale / a.softcap : a.softmaxScale;

    BlockOnlineSoftmaxMxFwd softmax(resource, l1Plan, ubView, qRows, kvTile, dvPad, dv, scaleValue, a.softcap,
                                    a.windowLeft, a.windowRight);

    // Hand every S UB stage and every O tmp UB stage to the AIC once, before the
    // task loop. The L1P stages are seeded by the AIC.
    softmax.InitFlags();

    const bool isReadbackSubCore = kDumpPScale && (subBlockIdx == 0U);
    if constexpr (kDumpPScale) {
        if (isReadbackSubCore) {
            AivSetCrossCore<PIPE_MTE3>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::kFlagIdDebugReadback));
        }
    }

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubView.readback);

    for (uint32_t task = coreIdx; task < totalTasks; task += blockNum) {
        const MxTaskCoord tc = MxDecodeTask(task, qTilesPerBatch, taskHeads, numSplits);
        const uint32_t b = tc.b;
        const uint32_t h = tc.h;
        const uint32_t qTileIdx = tc.qTileIdx;
        const uint32_t split = tc.split;
        const uint32_t hStart = h * headFusion;

        // Per-batch metadata, read once per task. Both halves of the block read
        // the same buffer, so they always agree on the task geometry.
        const bool deviceKvLen = a.sequsedKAddr != 0U;
        const bool deviceTndMeta = a.cuSeqQAddr != 0U;
        const bool inlineMeta = a.seqlenMetaAddr == 0U;
        const bool inlineTokenBase = a.tokenBaseAddr == 0U;
        uint32_t qStart = 0U;
        uint32_t qLen = 0U;
        if (deviceTndMeta) {
            qStart = static_cast<uint32_t>(gCuSeqQ.GetValue(b));
            qLen = static_cast<uint32_t>(gCuSeqQ.GetValue(b + 1U)) - qStart;
        } else {
            qLen = (deviceKvLen || inlineMeta) ? static_cast<uint32_t>(a.reservedAddr >> 32)
                                               : static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U));
        }
        const uint32_t kvLen = deviceKvLen ? static_cast<uint32_t>(gSequsedK.GetValue(b))
                                           : (inlineMeta ? static_cast<uint32_t>(a.reservedAddr & 0xFFFFFFFFULL)
                                                         : static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U + 1U)));
        const uint64_t outTokBase = deviceTndMeta
                                        ? static_cast<uint64_t>(qStart) * numHeads * dv
                                        : (inlineTokenBase ? 0ULL : static_cast<uint64_t>(gTokenBase.GetValue(b * 2U)));
        const uint64_t lseTokBase =
            deviceTndMeta ? static_cast<uint64_t>(qStart)
                          : (inlineTokenBase ? 0ULL : static_cast<uint64_t>(gTokenBase.GetValue(b * 2U + 1U)));

        const uint32_t qRowStart = qTileIdx * qRows;
        const uint32_t kvTiles = (kvLen + kvTile - 1U) / kvTile;
        const uint32_t tileStart = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * split / numSplits);
        const uint32_t tileEnd = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * (split + 1U) / numSplits);

        // Only the online state is reset; the flags are left exactly as the
        // previous task's last tile left them.
        softmax.ResetState(qRowStart, qLen, headFusion, maxQSeqlen);

        const bool twoPass = MxTwoPassBaseEligible(a, qRows, kvTile, dvPad) &&
                             MxCountVisibleTiles(qRowStart, qLen, kvLen, qRows, kvTile, tileStart, tileEnd,
                                                 a.windowLeft, a.windowRight, 2U) >= 2U;

        if (twoPass) {
            // Pass 1: reduce the task-wide row max over every visible tile.
            uint32_t exec1 = 0U;
            for (uint32_t t = tileStart; t < tileEnd; ++t) {
                MxSoftmaxTask softmaxTask{};
                softmaxTask.qRowStart = qRowStart;
                softmaxTask.kvColStart = t * kvTile;
                softmaxTask.qLen = qLen;
                softmaxTask.kvLen = kvLen;
                if (!MxTileHasVisible(softmaxTask, qRows, kvTile, t, a.windowLeft, a.windowRight)) {
                    continue;
                }
                const uint32_t sStage = exec1 % fa950_mx_plan::UB_S_BUF_STAGES;
                softmax.RowMaxPass(softmaxTask, sStage);
                ++exec1;
            }
            // Pass 2: fixed-max softmax + quantize + L1P write, then receive
            // the fully accumulated O tile from the AIC once.
            uint32_t exec2 = 0U;
            for (uint32_t t = tileStart; t < tileEnd; ++t) {
                MxSoftmaxTask softmaxTask{};
                softmaxTask.qRowStart = qRowStart;
                softmaxTask.kvColStart = t * kvTile;
                softmaxTask.qLen = qLen;
                softmaxTask.kvLen = kvLen;
                if (!MxTileHasVisible(softmaxTask, qRows, kvTile, t, a.windowLeft, a.windowRight)) {
                    continue;
                }
                const uint32_t local = t - tileStart;
                const uint32_t sStage = exec2 % fa950_mx_plan::UB_S_BUF_STAGES;
                const uint32_t pStage = exec2 % fa950_mx_plan::P_L1_BUF_NUM;
                softmax.FixedMaxPass(softmaxTask, sStage, pStage);
                if constexpr (kDumpPScale) {
                    if (isReadbackSubCore) {
                        const auto readbackFlag =
                            static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::kFlagIdDebugReadback);
                        AivWaitCrossCore<PIPE_MTE3>(readbackFlag);
                        DataCopy(gDump[(static_cast<uint64_t>(task) * kvTilesPerSplit + local) * readbackBytes],
                                 readbackUb, readbackBytes);
                        AivSetCrossCore<PIPE_MTE3>(readbackFlag);
                    }
                }
                ++exec2;
            }
            softmax.AcquireTwoPassO();
        } else {
        uint32_t exec = 0U;
        for (uint32_t t = tileStart; t < tileEnd; ++t) {
            MxSoftmaxTask softmaxTask{};
            softmaxTask.qRowStart = qRowStart;
            softmaxTask.kvColStart = t * kvTile;
            softmaxTask.qLen = qLen;
            softmaxTask.kvLen = kvLen;
            if (!MxTileHasVisible(softmaxTask, qRows, kvTile, t, a.windowLeft, a.windowRight)) {
                continue;
            }
            const uint32_t local = t - tileStart;
            const uint32_t sStage = exec % fa950_mx_plan::UB_S_BUF_STAGES;
            const uint32_t oStage = exec % fa950_mx_plan::UB_OTMP_BUF_STAGES;
            const uint32_t pStage = exec % fa950_mx_plan::P_L1_BUF_NUM;
            softmax(softmaxTask, sStage, pStage, oStage);

            if constexpr (kDumpPScale) {
                if (isReadbackSubCore) {
                    const auto readbackFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::kFlagIdDebugReadback);
                    AivWaitCrossCore<PIPE_MTE3>(readbackFlag);
                    DataCopy(gDump[(static_cast<uint64_t>(task) * kvTilesPerSplit + local) * readbackBytes], readbackUb,
                             readbackBytes);
                    AivSetCrossCore<PIPE_MTE3>(readbackFlag);
                }
            }
            ++exec;
        }
        }
        softmax.DrainPendingO();

        // Rows this sub-core owns inside this Q tile.
        //
        // FlashDecode writes EVERY row of [0, maxQSeqlen): a row past qLen is
        // masked to 0 and to the empty-row sentinel, which is exactly what
        // fwd_combine needs to weight it to zero. The non-FlashDecode path
        // additionally clamps by qLen so a TND batch can never clobber its
        // neighbour's rows.
        uint32_t rowsInTile;
        if (headFusion > 1U) {
            // Fused GQA heads pack headFusion heads at stride maxQSeqlen rows
            // into this tile; the store skips each head's padding rows past qLen.
            const uint32_t perHead = maxQSeqlen;
            rowsInTile = headFusion * perHead;
            if (rowsInTile > qRows) {
                rowsInTile = qRows;
            }
            if (qRowStart >= rowsInTile) {
                rowsInTile = 0U;
            } else {
                rowsInTile -= qRowStart;
            }
        } else if (a.flashDecode != 0U && partialLayout == 0U) {
            rowsInTile = (maxQSeqlen - qRowStart < qRows) ? (maxQSeqlen - qRowStart) : qRows;
        } else {
            // Both the direct path and the TND FlashDecode partials are laid out
            // per packed token, so a batch writes only its own used rows and
            // must never touch a neighbour's tokens.
            rowsInTile = (qLen > qRowStart) ? ((qLen - qRowStart < qRows) ? (qLen - qRowStart) : qRows) : 0U;
        }
        const uint32_t nrows =
            (rowsInTile > rowBase) ? ((rowsInTile - rowBase < subRows) ? (rowsInTile - rowBase) : subRows) : 0U;

        MxStoreTarget target{};
        target.nrows = nrows;
        if (headFusion > 1U) {
            target.headFusion = headFusion;
            target.rowsPerHead = maxQSeqlen;
            target.validRowsPerHead = qLen;
            target.rowBase = rowBase;
            if (a.flashDecode != 0U) {
                uint64_t splitHead = 0U;
                if (partialLayout != 0U) {
                    // TND head-major partials [splits, numHeads, total_q, dv] /
                    // [splits, numHeads, total_q]: base at token 0 of head hStart.
                    splitHead = static_cast<uint64_t>(split) * numHeads + hStart;
                    target.outRowBase = splitHead * a.partialOHeadStride + lseTokBase * a.partialOSeqStride;
                    target.lseRowBase = splitHead * a.partialLseHeadStride + lseTokBase;
                } else {
                    splitHead = (static_cast<uint64_t>(split) * batch + b) * numHeads + hStart;
                    target.outRowBase = splitHead * a.partialOHeadStride;
                    target.lseRowBase = splitHead * a.partialLseHeadStride;
                }
                target.outHeadStride = a.partialOHeadStride;
                target.outSeqStride = a.partialOSeqStride;
                target.lseHeadStride = a.partialLseHeadStride;
                target.writeLse = 1U;
                MxSoftmaxTask storeTask{};
                storeTask.qRowStart = qRowStart;
                storeTask.kvColStart = 0U;
                storeTask.qLen = qLen;
                storeTask.kvLen = kvLen;
                softmax.StorePartialFp32(target, storeTask, gPartialO, gPartialLse);
            } else {
                target.outRowBase = outTokBase + static_cast<uint64_t>(hStart) * a.outHeadStride;
                target.outHeadStride = a.outHeadStride;
                target.outSeqStride = a.outSeqStride;
                target.lseRowBase = lseTokBase + static_cast<uint64_t>(hStart) * a.lseHeadStride;
                target.lseHeadStride = a.lseHeadStride;
                target.writeLse = a.returnLse;
                softmax.StoreBf16(target, gOut, gLse);
            }
        } else if (a.flashDecode != 0U) {
            uint64_t splitHead = 0U;
            uint64_t tokenRow = qRowStart + rowBase;
            if (partialLayout != 0U) {
                // TND: partials are head-major token contiguous
                // [numSplits, numHeads, total_q, dv]; the batch's token base is
                // lseTokBase, i.e. cu_seqlens_q[b].
                splitHead = static_cast<uint64_t>(split) * numHeads + h;
                tokenRow = lseTokBase + qRowStart + rowBase;
            } else {
                splitHead = (static_cast<uint64_t>(split) * batch + b) * numHeads + h;
            }
            target.outRowBase = splitHead * a.partialOHeadStride + tokenRow * a.partialOSeqStride;
            // The partial rows are exactly dv apart, so StorePartialFp32 needs no
            // GM row stride; the in-kernel assert above pins partialOSeqStride.
            target.outSeqStride = 0U;
            target.lseRowBase = splitHead * a.partialLseHeadStride + tokenRow;
            target.writeLse = 1U;
            // The store needs the batch's own geometry to tell a partial that is
            // empty only in this split (-FLT_MAX) from a row no split can ever
            // see (+inf). kvColStart is irrelevant: the check is absolute.
            MxSoftmaxTask storeTask{};
            storeTask.qRowStart = qRowStart;
            storeTask.kvColStart = 0U;
            storeTask.qLen = qLen;
            storeTask.kvLen = kvLen;
            softmax.StorePartialFp32(target, storeTask, gPartialO, gPartialLse);
        } else {
            target.outRowBase = outTokBase + static_cast<uint64_t>(h) * a.outHeadStride +
                                static_cast<uint64_t>(qRowStart + rowBase) * a.outSeqStride;
            target.outSeqStride = a.outSeqStride;
            target.lseRowBase = lseTokBase + static_cast<uint64_t>(h) * a.lseHeadStride + (qRowStart + rowBase);
            target.writeLse = a.returnLse;
            softmax.StoreBf16(target, gOut, gLse);
        }
    }
    softmax.FinalizeFlags();
#endif
}

// ─── kernel entries ─────────────────────────────────────────────────────────
//
// The production entry and the debug-readback entry are guarded so exactly one
// TU defines each: the ASC frontend gives a CATLASS_GLOBAL function external
// linkage, so two TUs including this header would otherwise define both twice.
// mx_fwd_kernel.cpp defines FA950_MX_FWD_NO_DUMP_ENTRY; mx_fwd_dump_kernel.cpp
// defines FA950_MX_FWD_NO_PROD_ENTRY.

#ifndef FA950_MX_FWD_NO_PROD_ENTRY
// Production instance: no P-scale readback, flag ids 0..6 only.
CATLASS_GLOBAL void MxFwd(MxFwdArgs a)
{
    MxFwdBody<false>(a);
}

inline void LaunchMxFwd(const MxFwdArgs& a, aclrtStream stream)
{
    MxFwd<<<a.blockDim, nullptr, stream>>>(a);
}
#endif // FA950_MX_FWD_NO_PROD_ENTRY

#ifndef FA950_MX_FWD_NO_DUMP_ENTRY
// Debug-only DFX instance: identical pipeline plus the L1P P-scale readback on
// flag id 7. It is compiled into its own TU and is reachable only through the
// separate mx_fwd_pscale_dump operator, never through mha_fwd.
CATLASS_GLOBAL void MxFwdPscaleDump(MxFwdArgs a)
{
    MxFwdBody<true>(a);
}

inline void LaunchMxFwdPscaleDump(const MxFwdArgs& a, aclrtStream stream)
{
    MxFwdPscaleDump<<<a.blockDim, nullptr, stream>>>(a);
}
#endif // FA950_MX_FWD_NO_DUMP_ENTRY

} // namespace FaMxFwd

#endif // FA950_COMMON_MXFP8_MX_FWD_KERNEL_HPP
