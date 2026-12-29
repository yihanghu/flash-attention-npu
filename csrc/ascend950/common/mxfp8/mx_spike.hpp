// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_SPIKE_HPP
#define FA950_COMMON_MXFP8_MX_SPIKE_HPP

// M1 native-MXFP8 spike: single-tile forward attention with native
// head-major MXFP8 scales and a dynamic per-32 E8M0 P scale.
//
// What this proves (design doc 7.2, T2/T3/T4):
//   * Q/K and V scale tensors can be handed to CATLASS unchanged in the native
//     head-major GM order (mx_layout.hpp), and the MX QK / PV matmuls produce
//     the FP32 scores / PV the CPU golden expects;
//   * the AIV side can derive the dynamic per-32 E8M0 P scale (RNE to E4M3FN,
//     zero group written as E8M0 127, FP32 denominator) without the CATLASS
//     all-ones / static pScale path;
//   * a head_dim that is not 64-aligned works when the data is zero-padded and
//     the padded scale groups are 127.
//
// What this deliberately does NOT prove: the UB -> L1 E8M0 write that a fused
// AIC/AIV kernel needs (the P scale travels through GM here), the dual-AIV
// stripe handshake, and any multi-tile / online-rescale behaviour. Those are
// M2 work; the P scale is written in the exact GM order a fused kernel would
// have to produce in L1, so the layout claim carries over.

#include <cstdint>

#include "kernel_operator.h"

#include "acl/acl.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"

#include "mxfp8/mx_layout.hpp"
#include "mxfp8/mx_spike_args.hpp"

namespace FaMxSpike {

using ArchTag = Catlass::Arch::Ascend950;
using ElementData = float8_e4m3_t;
using ElementScale = float8_e8m0_t;
using ElementAcc = float;
using LayoutTagA = Catlass::layout::RowMajor;
using LayoutTagC = Catlass::layout::RowMajor;

using L1TileShape = tla::Shape<tla::Int<kTileM>, tla::Int<kTileN>, tla::Int<kTileK>>;
using L0TileShape = tla::Shape<tla::Int<kTileM>, tla::Int<kTileN>, tla::Int<kTileK>>;

// One L1 scale tile per L1 K strip (L1_SCALE_FACTOR_K = 1). Budget with the
// default two stages per operand:
//   A 128x64 fp8 = 8 KiB, B 128x64 fp8 = 8 KiB, A scale 128x2 = 256 B,
//   B scale 2x128 = 256 B  ->  (8192 + 256) * 2 * 2 = 33792 B of the 512 KiB L1.
//   L0A / L0B 8192 B x 2 stages = 16 KiB of 64 KiB, L0C 128x128x4 = 64 KiB of
//   256 KiB. See mx_layout.hpp for the scale-tile byte formulas.
using DispatchPolicy = Catlass::Gemm::MmadMx<ArchTag, /*ENABLE_UNIT_FLAG=*/true, /*L1_SCALE_FACTOR_K=*/1>;

// Scratch for the adv_api reductions: with isReuseSource=false the AR path
// stages dimA * mainR elements in it, i.e. up to one whole source tile.
constexpr uint32_t kReduceTmpBytes = 8192;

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

// P scale rows are only 4 bytes wide at D = 128, so a single row is not a
// 32B-aligned write. Rows are grouped into chunks whose scale bytes add up to
// a whole 32B block; the chunk size always divides 32 and sqPad.
__aicore__ inline uint32_t RowsPerChunk(uint32_t groups)
{
    return 32U / Gcd(groups, 32U);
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

// ─── AIV: softmax + dynamic per-32 E8M0 P quantization ──────────────────────

CATLASS_GLOBAL void MxSpikeSoftmaxQuant(MxSpikeArgs a)
{
#ifdef __DAV_VEC__
    using namespace AscendC;

    const uint32_t sqPad = a.sqPad;
    const uint32_t skvPad = a.skvPad;
    const uint32_t groups = skvPad / kGroupSize;
    const uint32_t rowsPerChunk = RowsPerChunk(groups);
    const uint32_t numChunks = sqPad / rowsPerChunk;
    const uint32_t chunkFloats = rowsPerChunk * skvPad;
    const uint32_t chunkBytes = chunkFloats;
    const uint32_t pairFloats = 2U * kGroupSize;

    Catlass::Arch::Resource<ArchTag> resource;
    // Every UB slice stays 32B aligned: GetBufferByByte is a raw byte offset and
    // the vector / reduce stores write a whole 32B block.
    const uint32_t rowStatFloats = (rowsPerChunk + 7U) / 8U * 8U;
    uint32_t off = 0U;
    auto sUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += chunkFloats * sizeof(float);
    auto maskUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += chunkFloats * sizeof(float);
    auto bcastUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += chunkFloats * sizeof(float);
    auto rowMaxUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += rowStatFloats * sizeof(float);
    auto rowSumUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += rowStatFloats * sizeof(float);
    // One 32B slice per group amax: a reduce store may cover a whole block, so
    // the two groups never share one.
    auto amax0Ub = resource.ubBuf.template GetBufferByByte<float>(off);
    off += 8U * sizeof(float);
    auto amax1Ub = resource.ubBuf.template GetBufferByByte<float>(off);
    off += 8U * sizeof(float);
    auto absUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += pairFloats * sizeof(float);
    auto mulUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += pairFloats * sizeof(float);
    auto qUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += pairFloats * sizeof(float);
    auto statsUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += rowsPerChunk * kStatsFloats * sizeof(float);
    auto redTmpUb = resource.ubBuf.template GetBufferByByte<uint8_t>(off);
    off += kReduceTmpBytes;
    auto pUb = resource.ubBuf.template GetBufferByByte<uint8_t>(off);
    off += chunkBytes;
    auto scaleChunkUb = resource.ubBuf.template GetBufferByByte<uint8_t>(off);
    off += rowsPerChunk * groups;

    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    GlobalTensor<float> gS;
    GlobalTensor<float> gMask;
    GlobalTensor<float> gStats;
    GlobalTensor<uint8_t> gP;
    GlobalTensor<uint8_t> gPScale;
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.sAddr));
    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.maskAddr));
    gStats.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.statsAddr));
    gP.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a.pAddr));
    gPScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a.pScaleAddr));

    // The mask is one column vector; replicate it so the chunk add is a plain
    // element-wise add over [rowsPerChunk, skvPad].
    for (uint32_t i = 0U; i < rowsPerChunk; ++i) {
        DataCopy(maskUb[i * skvPad], gMask, skvPad);
    }
    PipeBarrier<PIPE_ALL>();

    uint32_t rowShape[2] = {rowsPerChunk, skvPad};
    uint32_t groupShape[2] = {1U, kGroupSize};
    const uint32_t threads = GetBlockNum() * GetSubBlockNum();

    for (uint32_t chunk = GetBlockIdx(); chunk < numChunks; chunk += threads) {
        const uint32_t row0 = chunk * rowsPerChunk;

        DataCopy(sUb, gS[row0 * skvPad], chunkFloats);
        PipeBarrier<PIPE_ALL>();

        // scores * softmax_scale, then kill the padded KV columns.
        Muls(sUb, sUb, a.softmaxScale, static_cast<int32_t>(chunkFloats));
        Add(sUb, sUb, maskUb, static_cast<int32_t>(chunkFloats));

        // p = exp(scores - rowmax); the denominator stays the FP32 row sum.
        ReduceMax<float, Pattern::Reduce::AR, false>(rowMaxUb, sUb, redTmpUb, rowShape, true);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < rowsPerChunk; ++i) {
            Duplicate(bcastUb[i * skvPad], rowMaxUb.GetValue(i), static_cast<int32_t>(skvPad));
        }
        PipeBarrier<PIPE_ALL>();
        Sub(sUb, sUb, bcastUb, static_cast<int32_t>(chunkFloats));
        Exp(sUb, sUb, static_cast<int32_t>(chunkFloats));
        ReduceSum<float, Pattern::Reduce::AR, false>(rowSumUb, sUb, redTmpUb, rowShape, true);
        PipeBarrier<PIPE_ALL>();

        Duplicate(statsUb, 0.0f, static_cast<int32_t>(rowsPerChunk * kStatsFloats));
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < rowsPerChunk; ++i) {
            statsUb.SetValue(i * kStatsFloats, rowMaxUb.GetValue(i));
            statsUb.SetValue(i * kStatsFloats + 1U, rowSumUb.GetValue(i));
        }

        // Dynamic per-32 E8M0: two groups per register-sized pass so the FP8
        // cast always covers a whole 64-lane register.
        for (uint32_t i = 0U; i < rowsPerChunk; ++i) {
            auto rowUb = sUb[i * skvPad];
            for (uint32_t g = 0U; g < groups; g += 2U) {
                const uint32_t col = g * kGroupSize;
                Abs(absUb, rowUb[col], static_cast<int32_t>(pairFloats));
                ReduceMax<float, Pattern::Reduce::AR, false>(amax0Ub, absUb, redTmpUb, groupShape, true);
                ReduceMax<float, Pattern::Reduce::AR, false>(amax1Ub, absUb[kGroupSize], redTmpUb, groupShape, true);
                PipeBarrier<PIPE_ALL>();

                const int32_t e0 = GroupExponent(amax0Ub.GetValue(0));
                const int32_t e1 = GroupExponent(amax1Ub.GetValue(0));
                scaleChunkUb.SetValue(i * groups + g, ScaleByte(e0));
                scaleChunkUb.SetValue(i * groups + g + 1U, ScaleByte(e1));

                Duplicate(mulUb, ScaleReciprocal(e0), static_cast<int32_t>(kGroupSize));
                Duplicate(mulUb[kGroupSize], ScaleReciprocal(e1), static_cast<int32_t>(kGroupSize));
                PipeBarrier<PIPE_ALL>();
                Mul(qUb, rowUb[col], mulUb, static_cast<int32_t>(pairFloats));
                PipeBarrier<PIPE_ALL>();

                StoreFp8Rne(reinterpret_cast<__ubuf__ float*>(qUb.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ uint8_t*>(pUb.GetPhyAddr()) + i * skvPad + col);
                PipeBarrier<PIPE_ALL>();
            }
        }

        DataCopy(gP[row0 * skvPad], pUb, chunkBytes);
        DataCopy(gPScale[row0 * groups], scaleChunkUb, rowsPerChunk * groups);
        DataCopy(gStats[row0 * kStatsFloats], statsUb, rowsPerChunk * kStatsFloats);
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
#endif
}

// ─── AIV: out = PV / rowsum, lse = rowmax + log(rowsum) ─────────────────────

CATLASS_GLOBAL void MxSpikeNormalize(MxSpikeArgs a)
{
#ifdef __DAV_VEC__
    using namespace AscendC;

    const uint32_t sqPad = a.sqPad;
    const uint32_t dvPad = a.dvPad;

    Catlass::Arch::Resource<ArchTag> resource;
    uint32_t off = 0U;
    auto pvUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += dvPad * sizeof(float);
    auto divUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += dvPad * sizeof(float);
    auto statsUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += kStatsFloats * sizeof(float);
    auto lnUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += kStatsFloats * sizeof(float);
    auto lseUb = resource.ubBuf.template GetBufferByByte<float>(off);
    off += kStatsFloats * sizeof(float);

    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    GlobalTensor<float> gPv;
    GlobalTensor<float> gStats;
    GlobalTensor<float> gOut;
    GlobalTensor<float> gLse;
    gPv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.pvAddr));
    gStats.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.statsAddr));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.outAddr));
    gLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.lseAddr));

    const uint32_t threads = GetBlockNum() * GetSubBlockNum();
    for (uint32_t row = GetBlockIdx(); row < sqPad; row += threads) {
        DataCopy(pvUb, gPv[row * dvPad], dvPad);
        DataCopy(statsUb, gStats[row * kStatsFloats], kStatsFloats);
        PipeBarrier<PIPE_ALL>();

        const float rowMax = statsUb.GetValue(0);
        const float rowSum = statsUb.GetValue(1);
        Duplicate(divUb, rowSum, static_cast<int32_t>(dvPad));
        // A true division, not a reciprocal multiply: the golden divides too.
        Div(pvUb, pvUb, divUb, static_cast<int32_t>(dvPad));
        Ln(lnUb, divUb, static_cast<int32_t>(kStatsFloats));
        PipeBarrier<PIPE_ALL>();

        Duplicate(lseUb, 0.0f, static_cast<int32_t>(kStatsFloats));
        lseUb.SetValue(0, rowMax + lnUb.GetValue(0));
        PipeBarrier<PIPE_ALL>();

        DataCopy(gOut[row * dvPad], pvUb, dvPad);
        DataCopy(gLse[row * kStatsFloats], lseUb, kStatsFloats);
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
#endif
}

// ─── launcher ───────────────────────────────────────────────────────────────

template <class LayoutTagB>
inline void LaunchMxMatmul(aclrtStream stream, uint32_t coreNum, uint32_t m, uint32_t n, uint32_t k, uint8_t* a,
                           uint8_t* aScale, uint8_t* b, uint8_t* bScale, uint8_t* c)
{
    const uint32_t groups = k / kGroupSize;
    auto layoutA = tla::MakeLayout<ElementData, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementData, LayoutTagB>(k, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementScale, LayoutTagA, false>(m, groups);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementScale, LayoutTagB, true>(groups, n);
    auto layoutC = tla::MakeLayout<ElementAcc, LayoutTagC>(m, n);

    using TileCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<ArchTag, ElementData, LayoutTagA, ElementData, LayoutTagB,
                                                              ElementScale, decltype(layoutMxScaleA), ElementScale,
                                                              decltype(layoutMxScaleB), ElementAcc, LayoutTagC, void>;
    using BlockMmad = Catlass::Gemm::Block::BlockMmadTla<DispatchPolicy, L1TileShape, L0TileShape, ElementData,
                                                         ElementData, ElementAcc, void, TileCopy>;
    using BlockScheduler = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = Catlass::Gemm::Kernel::MxMatmulTla<BlockMmad, void, BlockScheduler>;
    using MatmulAdapter = Catlass::Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{Catlass::GemmCoord(m, n, k),
                                               a,
                                               layoutA,
                                               b,
                                               layoutB,
                                               aScale,
                                               layoutMxScaleA,
                                               bScale,
                                               layoutMxScaleB,
                                               c,
                                               layoutC,
                                               nullptr};

    const uint32_t taskNum = CeilDiv(m, kTileM) * CeilDiv(n, kTileN);
    MatmulAdapter matmulOp;
    matmulOp.Initialize(arguments, nullptr);
    matmulOp(stream, coreNum < taskNum ? coreNum : taskNum);
}

inline void LaunchMxSpike(const MxSpikeArgs& a, aclrtStream stream)
{
    // QK: Q is RowMajor A, K is stored naturally as [skvPad, dqkPad], which is
    // exactly ColumnMajor B, and its scale is the native head-major K scale.
    LaunchMxMatmul<Catlass::layout::ColumnMajor>(
        stream, a.aicCoreNum, a.sqPad, a.skvPad, a.dqkPad, reinterpret_cast<uint8_t*>(a.qAddr),
        reinterpret_cast<uint8_t*>(a.qScaleAddr), reinterpret_cast<uint8_t*>(a.kAddr),
        reinterpret_cast<uint8_t*>(a.kScaleAddr), reinterpret_cast<uint8_t*>(a.sAddr));

    // The AIV kernels are launched with the *cube* block count, exactly like the
    // proven in-tree combine kernel: one block owns one AIC plus its vector
    // sub-blocks, and the AIV side spreads the work over
    // GetBlockNum() * GetSubBlockNum() threads. aivCoreNum only records what the
    // device reports.
    MxSpikeSoftmaxQuant<<<a.aicCoreNum, nullptr, stream>>>(a);

    // PV: P is RowMajor A with the dynamic scale written above; V is natural
    // [skvPad, dvPad], which is RowMajor B, and its scale is the native V scale.
    LaunchMxMatmul<Catlass::layout::RowMajor>(
        stream, a.aicCoreNum, a.sqPad, a.dvPad, a.skvPad, reinterpret_cast<uint8_t*>(a.pAddr),
        reinterpret_cast<uint8_t*>(a.pScaleAddr), reinterpret_cast<uint8_t*>(a.vAddr),
        reinterpret_cast<uint8_t*>(a.vScaleAddr), reinterpret_cast<uint8_t*>(a.pvAddr));

    MxSpikeNormalize<<<a.aicCoreNum, nullptr, stream>>>(a);
}

} // namespace FaMxSpike

#endif // FA950_COMMON_MXFP8_MX_SPIKE_HPP
