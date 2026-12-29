// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_SPIKE_ARGS_HPP
#define FA950_COMMON_MXFP8_MX_SPIKE_ARGS_HPP

// Host/device launch ABI of the M1 native-MXFP8 spike.
//
// The spike is a chain of single-core-type kernel launches on one stream, not a
// fused AIC/AIV kernel (see mx_spike.hpp):
//
//   1. AIC  QK MX matmul    S  = Q * K^T            [sqPad, skvPad] fp32
//   2. AIV  softmax + P quant  P (fp8), P scale (E8M0), rowmax/rowsum
//   3. AIC  PV MX matmul    PV = P * V              [sqPad, dvPad] fp32
//   4. AIV  normalize       out = PV / rowsum, lse = rowmax + log(rowsum)
//
// Every buffer is allocated by the host and passed by address, so this header
// stays a POD contract that both the torch-facing host TU and the ASC TU can
// compile. All shapes are the *padded* shapes; the caller keeps the logical
// extents to slice the results.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace FaMxSpike {

// One E8M0 factor per 32 data elements.
constexpr uint32_t kGroupSize = 32;
// Row stride of the rowmax/rowsum and LSE scratch buffers, in fp32 elements.
// 8 floats = 32 bytes, which keeps every per-row write 32B aligned.
constexpr uint32_t kStatsFloats = 8;
// The spike only runs whole tiles: no partial-tile paths are exercised.
constexpr uint32_t kTileM = 128;
constexpr uint32_t kTileN = 128;
constexpr uint32_t kTileK = 64;
// Mask value written for a KV column that does not exist. exp() of it is
// exactly 0 in fp32, so a padded column contributes nothing to P.
constexpr float kMaskValue = -3.0e38f;

struct MxSpikeArgs {
    // ── operands, native head-major (mx_layout.hpp) ──
    uint64_t qAddr{0};      // [sqPad, dqkPad] fp8, RowMajor A
    uint64_t qScaleAddr{0}; // [sqPad, dqkPad / 32] E8M0, RowMajor-A GM
    uint64_t kAddr{0};      // [skvPad, dqkPad] fp8; natural K is ColumnMajor B
    uint64_t kScaleAddr{0}; // [skvPad, dqkPad / 32] E8M0, ColumnMajor-B GM
    uint64_t vAddr{0};      // [skvPad, dvPad] fp8; natural V is RowMajor B
    uint64_t vScaleAddr{0}; // [skvPad / 64, dvPad, 2] E8M0, RowMajor-B GM
    uint64_t maskAddr{0};   // [skvPad] fp32, 0 for a live column, kMaskValue otherwise

    // ── intermediates ──
    uint64_t sAddr{0};      // [sqPad, skvPad] fp32, QK result
    uint64_t pAddr{0};      // [sqPad, skvPad] fp8, quantized P
    uint64_t pScaleAddr{0}; // [sqPad, skvPad / 32] E8M0, RowMajor-A GM
    uint64_t pvAddr{0};     // [sqPad, dvPad] fp32, PV result
    uint64_t statsAddr{0};  // [sqPad, kStatsFloats] fp32, {rowmax, rowsum}

    // ── results ──
    uint64_t outAddr{0}; // [sqPad, dvPad] fp32
    uint64_t lseAddr{0}; // [sqPad, kStatsFloats] fp32, element 0 is the LSE

    // ── shapes (padded) ──
    uint32_t sqPad{0};
    uint32_t skvPad{0};
    uint32_t dqkPad{0};
    uint32_t dvPad{0};

    uint32_t aicCoreNum{1};
    uint32_t aivCoreNum{1};
    float softmaxScale{1.0f};
    uint32_t reserved{0};
};

// Cross-frontend ABI guard: the host TU fills this struct and the ASC TU reads
// it, so any layout divergence has to break the build instead of silently
// reading the wrong address.
static_assert(std::is_trivially_copyable<MxSpikeArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<MxSpikeArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, qAddr) == 0, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, maskAddr) == 48, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, sAddr) == 56, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, statsAddr) == 88, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, outAddr) == 96, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, lseAddr) == 104, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, sqPad) == 112, "cross-frontend launch ABI");
static_assert(offsetof(MxSpikeArgs, softmaxScale) == 136, "cross-frontend launch ABI");
static_assert(sizeof(MxSpikeArgs) == 144, "cross-frontend launch ABI");

// Defined in the ASC translation unit (mx_spike_kernel.cpp); the host TU must
// not use ASC launch syntax.
void mx_spike_launch(const MxSpikeArgs& args, void* stream);

} // namespace FaMxSpike

#endif // FA950_COMMON_MXFP8_MX_SPIKE_ARGS_HPP
