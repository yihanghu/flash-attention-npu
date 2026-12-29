// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_VERIFY_HPP
#define FA950_COMMON_MXFP8_MX_VERIFY_HPP

// M2-0 gate kernel: a fused AIC/AIV forward attention that drives the three
// repo-internal MX blocks (qk_matmul_mx.hpp, pv_matmul_mx.hpp,
// online_softmax_mx.hpp) end to end with NO GM transit of P or the P scale
// (design doc 10.3).
//
// Scope, deliberately narrow — this is gate evidence, not a production entry:
//
//   * one batch, one head, ND layout, no paged cache;
//   * one Q tile padded to kQRows and up to kMaxKvTiles KV tiles of kKvTile;
//   * launched as ONE block: one AIC plus its two AIV sub-cores, no thread
//     spreading and no block-level swizzle;
//   * a strict per-tile sequence, so one K / V / P L1 stage each is enough;
//   * dqkPad <= 128 and dvPad <= 128 (the UB slice list does not fit at
//     dvPad = 256, see mx_l1_plan.hpp).
//
// Deliberate deviations from production, all of which the report has to state:
//
//   1. QK is NOT transposed. A = Q, B = K, so S lands in UB as [qRows][kvTile]
//      row-major. Production transposes (A = K, B = Q) only to get a kv-major
//      S; the gate kernel does not need that, and this is the orientation M1
//      measured on hardware.
//   2. KV tiles are always FULL kKvTile-wide. The host pads skv up to a multiple
//      of kKvTile with zero data / scale 127 and masks the padded columns, so
//      there is no partial-tile path at all.
//   3. The debug readback of the consumed L1P P-scale tile is always on. It is
//      the gate's evidence that the AIC consumed exactly the bytes the AIV
//      wrote, and it costs one L1 -> UB copy plus one UB -> GM copy per tile.
//   4. The O rescale-by-alpha and the tile accumulate live inside
//      online_softmax_mx.hpp, because they share the O tmp UB hand-over window
//      with the softmax. Only the final normalize and the LSE are here.
//
// Cross-core flags (mode 4, ids 0..7; the AIC addresses the two AIVs as id and
// id + 16, each AIV only ever touches id):
//
//   0  S UB            AIV releases -> AIC fixpipes S -> AIV consumes
//   2  L1P P buffer    AIC releases -> AIV writes P data + P scale -> AIC loads
//   5  O tmp UB        AIV releases -> AIC fixpipes O -> AIV accumulates
//   7  readback UB     AIV0 releases -> AIC copies L1P scale to UB -> AIV0 to GM
//
// Nothing here reuses the CATLASS FAI MX blocks' {9, 10} / {7, 8} events.

#include <cstdint>

#include "kernel_operator.h"

#include "acl/acl.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"

#include "mxfp8/mx_block_common.hpp"
#include "mxfp8/mx_quant.hpp"
#include "mxfp8/mx_verify_args.hpp"
#include "mxfp8/online_softmax_mx.hpp"
#include "mxfp8/pv_matmul_mx.hpp"
#include "mxfp8/qk_matmul_mx.hpp"

namespace FaMxVerify {

using namespace FaMxBlock;

// ─── cross-core flag ids ────────────────────────────────────────────────────

constexpr Catlass::Arch::FlagID kSFlag = 0U;
constexpr Catlass::Arch::FlagID kPFlag = 2U;
constexpr Catlass::Arch::FlagID kOFlag = 5U;
// Only AIV sub-core 0 takes part, so the AIC uses the single-flag helpers.
constexpr Catlass::Arch::FlagID kReadbackFlag = 7U;

// ─── gate geometry guards ───────────────────────────────────────────────────

static_assert(kQRows % 16U == 0U, "the AIV splits the Q tile into two sub-core halves");
static_assert(kKvTile % 64U == 0U, "MX K axis is 64-aligned");
static_assert(kKvTile % FaMx::GROUP_SIZE == 0U, "a KV tile is a whole number of E8M0 groups");
static_assert(kMaxKvTiles >= 2U, "the gate must exercise the online rescale");
static_assert(fa950_mx_plan::ScaleTileBytesA(kQRows, kKvTile / FaMx::GROUP_SIZE) == kReadbackBytes,
              "the readback buffer is exactly one L1P P-scale tile");
static_assert(fa950_mx_plan::AlignSlot(fa950_mx_plan::ScaleTileBytesA(kQRows, kKvTile / FaMx::GROUP_SIZE)) ==
                  kReadbackBytes,
              "the L1P P-scale slot is exactly kReadbackBytes");

// ─── kernel ─────────────────────────────────────────────────────────────────

CATLASS_GLOBAL void MxVerifyFwd(MxVerifyArgs a)
{
    using namespace AscendC;

    const uint32_t qRows = kQRows;
    const uint32_t kvTile = kKvTile;
    const uint32_t dqkPad = a.dqkPad;
    const uint32_t dvPad = a.dvPad;
    const uint32_t kvTiles = a.kvTiles;
    const uint32_t kGroups = dqkPad / FaMx::GROUP_SIZE;
    const uint32_t kvGroups = kvTile / FaMx::GROUP_SIZE;

    ASCENDC_ASSERT((kvTiles >= 1U && kvTiles <= kMaxKvTiles),
                   { KERNEL_LOG(KERNEL_ERROR, "kvTiles out of gate range"); });
    ASCENDC_ASSERT((a.sqPad == qRows), { KERNEL_LOG(KERNEL_ERROR, "sqPad must be kQRows"); });
    ASCENDC_ASSERT((dqkPad > 0U && dqkPad <= 128U && dqkPad % 64U == 0U),
                   { KERNEL_LOG(KERNEL_ERROR, "dqkPad must be 64-aligned and <= 128"); });
    ASCENDC_ASSERT((dvPad > 0U && dvPad <= 128U && dvPad % 16U == 0U),
                   { KERNEL_LOG(KERNEL_ERROR, "dvPad must be 16-aligned and <= 128"); });
    ASCENDC_ASSERT((a.sq > 0U && a.sq <= a.sqPad && a.skv > 0U && a.skv <= kvTiles * kvTile && a.dqk > 0U &&
                    a.dqk <= dqkPad && a.dv > 0U && a.dv <= dvPad),
                   { KERNEL_LOG(KERNEL_ERROR, "logical extents must fit inside the padded shapes"); });

    const auto l1Plan = fa950_mx_plan::MakeL1Plan(qRows, kvTile, dqkPad, dvPad, 1U, 1U);
    const auto ubPlan = fa950_mx_plan::MakeUbPlan(qRows / 2U, kvTile, dvPad, BlockOnlineSoftmaxMx::kChunkRows,
                                                  FaMx::kReduceTmpBytes, kReadbackBytes);
    ASCENDC_ASSERT((fa950_mx_plan::L1Fits(l1Plan)), { KERNEL_LOG(KERNEL_ERROR, "L1 plan does not fit"); });
    ASCENDC_ASSERT((fa950_mx_plan::UbFits(ubPlan)), { KERNEL_LOG(KERNEL_ERROR, "UB plan does not fit"); });

    Catlass::Arch::Resource<ArchTag> resource;

#ifdef __DAV_CUBE__
    GlobalTensor<ElementData> gQ;
    GlobalTensor<ElementData> gK;
    GlobalTensor<ElementData> gV;
    GlobalTensor<ElementScale> gQScale;
    GlobalTensor<ElementScale> gKScale;
    GlobalTensor<ElementScale> gVScale;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.qAddr));
    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.qScaleAddr));

    BlockQkMatmulMx qk(resource, l1Plan, ubPlan, qRows, kvTile, dqkPad);
    BlockPvMatmulMx pv(resource, l1Plan, ubPlan, qRows, kvTile, dvPad);

    // The L1P P slot starts free.
    AicSetCrossCore<PIPE_MTE1>(kPFlag);

    // Q is persistent across the KV tile loop.
    qk.LoadQ(gQ, gQScale);

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubPlan.readback);
    auto l1PScale = L1PScaleBytes(resource, l1Plan, 0U);

    for (uint32_t t = 0U; t < kvTiles; ++t) {
        // Per-tile GM offsets are applied by pre-offsetting the GlobalTensor.
        // tla::GetTile linearizes with HadamardU32(coord, shape), which is only
        // valid for row-major flattening and would be wrong for the ColumnMajor
        // K tensor.
        const uint64_t kTileOff = static_cast<uint64_t>(t) * kvTile * dqkPad;
        const uint64_t kScaleTileOff = static_cast<uint64_t>(t) * kvTile * fa950_mx_plan::RoundUpTo(kGroups, 2U);
        const uint64_t vTileOff = static_cast<uint64_t>(t) * kvTile * dvPad;
        // kvGroups is even (kvTile is 256), so no group pair straddles two tiles.
        const uint64_t vScaleTileOff = static_cast<uint64_t>(t) * kvGroups * dvPad;

        gK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.kAddr + kTileOff));
        gKScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.kScaleAddr + kScaleTileOff));
        gV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementData*>(a.vAddr + vTileOff));
        gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(a.vScaleAddr + vScaleTileOff));

        qk(gK, gKScale, kSFlag);
        pv(gV, gVScale, kPFlag, kOFlag);

        // Debug readback of the L1P P-scale tile the PV just consumed, into
        // AIV sub-core 0's UB. It runs BEFORE the slot is released, which is
        // why the PV block exposes ReleasePBuffer separately.
        AicWaitCrossCoreOne<PIPE_MTE1>(kReadbackFlag);
        DataCopyParams readbackParams;
        readbackParams.blockCount = 1U;
        readbackParams.blockLen = kReadbackBytes / 32U;
        readbackParams.srcStride = 0U;
        readbackParams.dstStride = 0U;
        DataCopyL1ToUB<uint8_t, 0U>(readbackUb, l1PScale, readbackParams);
        AicSetCrossCoreOne<PIPE_MTE1>(kReadbackFlag);

        pv.ReleasePBuffer(kPFlag);
    }
#endif

#ifdef __DAV_VEC__
    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    GlobalTensor<float> gMask;
    GlobalTensor<float> gOut;
    GlobalTensor<float> gLse;
    GlobalTensor<uint8_t> gReadback;
    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.maskAddr));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.outAddr));
    gLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.lseAddr));
    gReadback.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a.readbackAddr));

    // The host folds the 2 / softcap factor into scaleValue, exactly like
    // production (mha_fwd.cpp: launchRuntime.scaleValue).
    const float scaleValue = a.softcap > 0.0f ? 2.0f * a.softmaxScale / a.softcap : a.softmaxScale;

    BlockOnlineSoftmaxMx softmax(resource, l1Plan, ubPlan, qRows, kvTile, dvPad, a.sqPad, scaleValue, a.softcap);

    softmax.Init(kSFlag, kOFlag);
    const bool isReadbackSubCore = (GetSubBlockIdx() == 0U);
    if (isReadbackSubCore) {
        AivSetCrossCore<PIPE_MTE3>(kReadbackFlag);
    }

    auto readbackUb = resource.ubBuf.template GetBufferByByte<uint8_t>(ubPlan.readback);

    for (uint32_t t = 0U; t < kvTiles; ++t) {
        softmax(gMask, t, kSFlag, kPFlag, kOFlag);
        if (isReadbackSubCore) {
            AivWaitCrossCore<PIPE_MTE3>(kReadbackFlag);
            DataCopy(gReadback[t * kReadbackBytes], readbackUb, kReadbackBytes);
            AivSetCrossCore<PIPE_MTE3>(kReadbackFlag);
        }
    }

    softmax.Store(gOut, gLse);
#endif
}

// ─── launcher ───────────────────────────────────────────────────────────────

inline void LaunchMxVerify(const MxVerifyArgs& a, aclrtStream stream)
{
    // One block: one AIC plus its two AIV sub-cores.
    MxVerifyFwd<<<1, nullptr, stream>>>(a);
}

} // namespace FaMxVerify

#endif // FA950_COMMON_MXFP8_MX_VERIFY_HPP
