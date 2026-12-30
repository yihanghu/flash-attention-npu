// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_FWD_KERNEL_HPP
#define FA950_COMMON_MXFP8_MX_FWD_KERNEL_HPP

// Production native-MXFP8 forward attention kernel for Ascend950
// (design doc 10.2 / 10.3 / 10.5).
//
// This is a self-contained production entry, NOT an integration into
// fwd_kernel.cpp. The reason is design doc 10.5 decision 3: production MX QK
// must keep A = Q / B = K so that S lands in UB row-major as [qRows][kvTile],
// while the existing production pipeline transposes QK (A = K, B = Q) to get a
// kv-major S. Bolting the MX blocks into that pipeline would have silently
// violated the contract, so the MX path gets its own schedule instead. The
// blocks themselves (qk_matmul_mx.hpp / pv_matmul_mx.hpp /
// online_softmax_mx_fwd.hpp) are the ones the M2-0 gate validated on hardware.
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
// Scheduling: tasks are (batch, head, qTile, split) and are dealt round-robin
// over the blocks, so both halves of a block walk exactly the same task list in
// the same order. Each task owns one Q tile and a contiguous KV tile range.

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

// The production geometry must fit both budgets with the production staging and
// WITHOUT any readback bytes: production never reads the consumed L1P P scale
// back (design doc 10.5 decision 5).
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanStaged(
                  fa950_mx_plan::kProdQRows / 2U, fa950_mx_plan::kProdKvTile, 256U, fa950_mx_plan::kProdChunkRows,
                  fa950_mx_plan::kProdRedTmpBytes, fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES,
                  0U)),
              "production staged UB plan must fit at D=256");
static_assert(fa950_mx_plan::UbFits(fa950_mx_plan::MakeUbPlanStaged(
                  fa950_mx_plan::kProdQRowsD512 / 2U, fa950_mx_plan::kProdKvTile, 512U, fa950_mx_plan::kProdChunkRows,
                  fa950_mx_plan::kProdRedTmpBytes, fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES,
                  0U)),
              "production staged UB plan must fit at D=512");
static_assert(fa950_mx_plan::MakeUbPlanStaged(fa950_mx_plan::kProdQRows / 2U, fa950_mx_plan::kProdKvTile, 128U,
                                              fa950_mx_plan::kProdChunkRows, fa950_mx_plan::kProdRedTmpBytes,
                                              fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)
                      .readback ==
                  fa950_mx_plan::MakeUbPlanStaged(fa950_mx_plan::kProdQRows / 2U, fa950_mx_plan::kProdKvTile, 128U,
                                                  fa950_mx_plan::kProdChunkRows, fa950_mx_plan::kProdRedTmpBytes,
                                                  fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U)
                      .total,
              "the production instance reserves no readback bytes at all");

// The AIV chunk height must divide a sub-core's row block for every production
// tile, otherwise the chunk loop would silently drop rows.
static_assert((fa950_mx_plan::kProdQRows / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows must be a whole number of 8-row chunks");
static_assert((fa950_mx_plan::kProdQRowsD512 / 2U) % FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows == 0U,
              "subRows must be a whole number of 8-row chunks at D512");

// The host picks the tile geometry by budgeting the SAME plan (mx_fwd_host.hpp
// calls fa950_mx_plan::MakeUbPlanStaged / MakeL1Plan with kProdChunkRows and
// kProdRedTmpBytes), while the device builds it from the block constants below.
// Pin the two pairs together so a drift breaks the build instead of making the
// host budget a UB plan the kernel never uses.
static_assert(fa950_mx_plan::kProdChunkRows == FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows,
              "host-budgeted chunk rows must equal the AIV block's chunk rows");
static_assert(fa950_mx_plan::kProdRedTmpBytes == FaMx::kReduceTmpBytes,
              "host-budgeted reduction scratch must equal the quant block's reduction scratch");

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

    // ── schedule ──
    const uint32_t qTilesPerBatch = (maxQSeqlen + qRows - 1U) / qRows;
    const uint32_t tasksPerBatchHead = qTilesPerBatch * numSplits;
    const uint32_t totalTasks = batch * numHeads * tasksPerBatchHead;
    const uint32_t gqaGroup = numHeads / numHeadsKv;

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
    const auto ubPlan = fa950_mx_plan::MakeUbPlanStaged(
        subRows, kvTile, dvPad, FaMxBlock::BlockOnlineSoftmaxMxFwd::kChunkRows, FaMx::kReduceTmpBytes,
        fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, readbackBytes);
    ASCENDC_ASSERT((fa950_mx_plan::L1Fits(l1Plan)), { KERNEL_LOG(KERNEL_ERROR, "L1 plan does not fit"); });
    ASCENDC_ASSERT((fa950_mx_plan::UbFits(ubPlan)), { KERNEL_LOG(KERNEL_ERROR, "UB plan does not fit"); });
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
    gSeqlenMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.seqlenMetaAddr));

    BlockQkMatmulMx qk(resource, l1Plan, ubPlan, qRows, kvTile, dqkPad);
    BlockPvMatmulMx pv(resource, l1Plan, ubPlan, qRows, kvTile, dvPad);

    // Every L1P P stage starts free. The counters are never re-seeded: each tile
    // is a balanced wait/set pair on both sides, so every counter is back at its
    // seeded value at every tile boundary.
    for (uint32_t p = 0U; p < fa950_mx_plan::P_L1_BUF_NUM; ++p) {
        AicSetCrossCore<PIPE_MTE1>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(p)));
    }

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubPlan.readback);

    for (uint32_t task = coreIdx; task < totalTasks; task += blockNum) {
        const uint32_t bh = task / tasksPerBatchHead;
        const uint32_t taskInBh = task - bh * tasksPerBatchHead;
        const uint32_t qTileIdx = taskInBh / numSplits;
        const uint32_t split = taskInBh - qTileIdx * numSplits;
        const uint32_t b = bh / numHeads;
        const uint32_t h = bh - b * numHeads;
        const uint32_t hkv = h / gqaGroup;

        // Per-batch exact KV tile count; both halves of the block read the same
        // metadata, so they agree on the split intervals.
        const uint32_t kvLen = static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U + 1U));
        const uint32_t kvTiles = (kvLen + kvTile - 1U) / kvTile;
        const uint32_t tileStart = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * split / numSplits);
        const uint32_t tileEnd = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * (split + 1U) / numSplits);
        if (tileStart >= tileEnd) {
            // A task with no KV tile does no flag traffic at all; the AIV still
            // stores the empty-row sentinel for it.
            continue;
        }

        const uint64_t qRowBase = static_cast<uint64_t>(bh) * qSeqPad + static_cast<uint64_t>(qTileIdx) * qRows;
        gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr + qRowBase * dqkPad));
        gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr + qRowBase * kScaleRowStride));
        qk.LoadQ(gQ, gQScale);

        const uint64_t kvPlaneBase = static_cast<uint64_t>(b) * numHeadsKv + hkv;
        for (uint32_t t = tileStart; t < tileEnd; ++t) {
            const uint32_t local = t - tileStart;
            const uint32_t kvStage = local % fa950_mx_plan::KV_L1_BUF_NUM;
            const uint32_t sStage = local % fa950_mx_plan::UB_S_BUF_STAGES;
            const uint32_t oStage = local % fa950_mx_plan::UB_OTMP_BUF_STAGES;
            const uint32_t pStage = local % fa950_mx_plan::P_L1_BUF_NUM;

            const uint64_t kvRowBase = kvPlaneBase * kvSeqPad + static_cast<uint64_t>(t) * kvTile;
            // Per-tile GM offsets are applied by pre-offsetting the GlobalTensor:
            // tla::GetTile linearizes with HadamardU32(coord, shape), which is
            // only valid for row-major flattening and would be wrong for the
            // ColumnMajor K tensor.
            gK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.kAddr + kvRowBase * dqkPad));
            gKScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.kScaleAddr + kvRowBase * kScaleRowStride));
            gV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.vAddr + kvRowBase * dvPad));
            gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                a.vScaleAddr + kvPlaneBase * vScalePlaneBytes + static_cast<uint64_t>(t) * vScaleTileBytes));

            const uint32_t kDataOff = fa950_mx_plan::KDataOffset(l1Plan, kvStage);
            const uint32_t kScaleOff = fa950_mx_plan::KScaleOffset(l1Plan, kvStage);
            const uint32_t vDataOff = fa950_mx_plan::VDataOffset(l1Plan, kvStage);
            const uint32_t vScaleOff = fa950_mx_plan::VScaleOffset(l1Plan, kvStage);
            const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
            const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));
            const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(oStage));

            qk.LoadK(gK, gKScale, kDataOff, kScaleOff);
            qk.ComputeQK(kDataOff, kScaleOff, ubPlan.s + sStage * ubPlan.sBytes, sFlag);
            pv.LoadV(gV, gVScale, vDataOff, vScaleOff);
            pv.ComputePV(vDataOff, vScaleOff, pStage, ubPlan.oTmp + oStage * ubPlan.oTmpBytes, pFlag, oFlag);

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
        }
    }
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
    GlobalTensor<int64_t> gTokenBase;
    gSeqlenMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.seqlenMetaAddr));
    gTokenBase.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(a.tokenBaseAddr));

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

    BlockOnlineSoftmaxMxFwd softmax(resource, l1Plan, ubPlan, qRows, kvTile, dvPad, dv, scaleValue, a.softcap,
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

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubPlan.readback);

    for (uint32_t task = coreIdx; task < totalTasks; task += blockNum) {
        const uint32_t bh = task / tasksPerBatchHead;
        const uint32_t taskInBh = task - bh * tasksPerBatchHead;
        const uint32_t qTileIdx = taskInBh / numSplits;
        const uint32_t split = taskInBh - qTileIdx * numSplits;
        const uint32_t b = bh / numHeads;
        const uint32_t h = bh - b * numHeads;

        // Per-batch metadata, read once per task. Both halves of the block read
        // the same buffer, so they always agree on the task geometry.
        const uint32_t qLen = static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U));
        const uint32_t kvLen = static_cast<uint32_t>(gSeqlenMeta.GetValue(b * 2U + 1U));
        const uint64_t outTokBase = static_cast<uint64_t>(gTokenBase.GetValue(b * 2U));
        const uint64_t lseTokBase = static_cast<uint64_t>(gTokenBase.GetValue(b * 2U + 1U));

        const uint32_t qRowStart = qTileIdx * qRows;
        const uint32_t kvTiles = (kvLen + kvTile - 1U) / kvTile;
        const uint32_t tileStart = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * split / numSplits);
        const uint32_t tileEnd = static_cast<uint32_t>(static_cast<uint64_t>(kvTiles) * (split + 1U) / numSplits);

        // Only the online state is reset; the flags are left exactly as the
        // previous task's last tile left them.
        softmax.ResetState();

        for (uint32_t t = tileStart; t < tileEnd; ++t) {
            const uint32_t local = t - tileStart;
            const uint32_t sStage = local % fa950_mx_plan::UB_S_BUF_STAGES;
            const uint32_t oStage = local % fa950_mx_plan::UB_OTMP_BUF_STAGES;
            const uint32_t pStage = local % fa950_mx_plan::P_L1_BUF_NUM;

            MxSoftmaxTask softmaxTask{};
            softmaxTask.qRowStart = qRowStart;
            softmaxTask.kvColStart = t * kvTile;
            softmaxTask.qLen = qLen;
            softmaxTask.kvLen = kvLen;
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
        }

        // Rows this sub-core owns inside this Q tile.
        //
        // FlashDecode writes EVERY row of [0, maxQSeqlen): a row past qLen is
        // masked to 0 and to the empty-row sentinel, which is exactly what
        // fwd_combine needs to weight it to zero. The non-FlashDecode path
        // additionally clamps by qLen so a TND batch can never clobber its
        // neighbour's rows.
        uint32_t rowsInTile;
        if (a.flashDecode != 0U && partialLayout == 0U) {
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
        if (a.flashDecode != 0U) {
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
