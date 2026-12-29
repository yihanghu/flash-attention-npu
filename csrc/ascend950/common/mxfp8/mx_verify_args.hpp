// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_VERIFY_ARGS_HPP
#define FA950_COMMON_MXFP8_MX_VERIFY_ARGS_HPP

// Host/device launch ABI of the M2-0 gate kernel (design doc 10.3).
//
// This is the fused AIC/AIV verification kernel that exercises the three
// repo-internal MX blocks end to end with NO GM transit of P or the P scale.
// It is a gate artifact, not a production entry: it runs a single batch/head,
// an ND layout, one Q tile and at most two KV tiles, and it is launched as ONE
// block (one AIC plus its two AIV sub-cores).
//
// The host allocates and pads every operand and passes it by address, so this
// header stays a POD contract that both the torch-facing host TU and the ASC TU
// compile. All the *Pad fields are the padded extents the kernel actually
// walks; the logical sq / skv / dqk / dv are only carried so the device can
// assert that they fit and so the ABI is self-describing.
//
// Padded geometry the kernel requires (see mx_verify.hpp):
//   q        [qRows, dqkPad]              fp8   RowMajor A
//   qScale   [qRows, RoundUp(kGroups, 2)] E8M0  RowMajor-A GM
//   k        [kvTiles * kvTile, dqkPad]   fp8   natural row-major == ColumnMajor B
//   kScale   [kvTiles * kvTile, RoundUp(kGroups, 2)] E8M0 ColumnMajor-B GM
//   v        [kvTiles * kvTile, dvPad]    fp8   RowMajor B
//   vScale   [kvTiles * kvTile / 64, dvPad, 2]   E8M0 RowMajor-B GM
//   mask     [kvTiles, sqPad, kvTile]     fp32  0 = keep, kMaskValue = masked
//   out      [qRows, dvPad]               fp32
//   lse      [qRows]                      fp32
//   readback [kvTiles, kReadbackBytes]    u8    the consumed L1P P-scale tile

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace FaMxVerify {

// One E8M0 factor per 32 data elements.
constexpr uint32_t kGroupSize = 32U;

// The gate kernel's fixed Q tile height. The AIV halves it between its two
// sub-cores, so it must stay a multiple of 16.
constexpr uint32_t kQRows = 128U;

// The gate kernel's fixed KV tile width. It is a multiple of 64 (the MX K
// alignment) and of 32 (one E8M0 group), and the AIV always walks a FULL tile:
// the host mask, not a partial-tile path, kills everything outside the live
// region.
constexpr uint32_t kKvTile = 256U;

// kvTiles <= kMaxKvTiles, i.e. skv <= 512. The gate only needs two tiles to
// exercise the online rescale.
constexpr uint32_t kMaxKvTiles = 2U;

// Byte size of one L1P P-scale tile for the gate geometry:
// kQRows * kKvTile / kGroupSize = 128 * 256 / 32 = 1024.
constexpr uint32_t kReadbackBytes = kQRows * kKvTile / kGroupSize;

// Mask value the host writes for a KV column or a Q row that does not exist.
// exp() of it is exactly 0 in fp32, so a masked entry contributes nothing to P.
// It matches FaMx::kMaskValue on the device side.
constexpr float kMaskValue = -3.0e38f;

struct MxVerifyArgs {
    // ── operands, native head-major (mx_layout.hpp) ──
    uint64_t qAddr{0};
    uint64_t qScaleAddr{0};
    uint64_t kAddr{0};
    uint64_t kScaleAddr{0};
    uint64_t vAddr{0};
    uint64_t vScaleAddr{0};
    uint64_t maskAddr{0};

    // ── results ──
    uint64_t outAddr{0};
    uint64_t lseAddr{0};
    uint64_t readbackAddr{0};

    // ── logical extents (host slices the results with them) ──
    uint32_t sq{0};
    uint32_t skv{0};
    uint32_t dqk{0};
    uint32_t dv{0};

    // ── padded extents the kernel walks ──
    uint32_t kvTiles{0};
    uint32_t sqPad{0};
    uint32_t dqkPad{0};
    uint32_t dvPad{0};

    float softmaxScale{1.0f};
    float softcap{0.0f};
    uint32_t reserved{0};
};

// Cross-frontend ABI guard: the host TU fills this struct and the ASC TU reads
// it, so any layout divergence has to break the build instead of silently
// reading the wrong address.
static_assert(std::is_trivially_copyable<MxVerifyArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<MxVerifyArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, qAddr) == 0, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, qScaleAddr) == 8, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, kAddr) == 16, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, kScaleAddr) == 24, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, vAddr) == 32, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, vScaleAddr) == 40, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, maskAddr) == 48, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, outAddr) == 56, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, lseAddr) == 64, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, readbackAddr) == 72, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, sq) == 80, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, skv) == 84, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, dqk) == 88, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, dv) == 92, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, kvTiles) == 96, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, sqPad) == 100, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, dqkPad) == 104, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, dvPad) == 108, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, softmaxScale) == 112, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, softcap) == 116, "cross-frontend launch ABI");
static_assert(offsetof(MxVerifyArgs, reserved) == 120, "cross-frontend launch ABI");
static_assert(sizeof(MxVerifyArgs) == 128, "cross-frontend launch ABI");

// Defined in the ASC translation unit (mx_verify_kernel.cpp); the host TU must
// not use ASC launch syntax.
void mx_verify_launch(const MxVerifyArgs& args, void* stream);

} // namespace FaMxVerify

#endif // FA950_COMMON_MXFP8_MX_VERIFY_ARGS_HPP
