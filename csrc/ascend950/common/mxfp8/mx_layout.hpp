// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_LAYOUT_HPP
#define FA950_COMMON_MXFP8_MX_LAYOUT_HPP

// MXFP8 scale layout contract shared by the Ascend950 FA3/FA4 kernels.
//
// Two layouts are involved and they are not interchangeable.
//
//   GM, native head-major (design doc 3.2): what the C++ entry receives from
//   flash_attn_npu_common. Q/K scale is [..., S, ceil(Dqk / 64), 2]; V scale is
//   [..., ceil(S / 64), Dv, 2]. Both match the element order of
//   tla::MakeMxScaleLayout's RowMajor A / RowMajor B variants, so the CATLASS
//   GM->L1 scale copies consume them unchanged.
//
//   L1, hardware 32-byte scale blocks: what LoadData2DMxParams reads. Block
//   (x, y) lives at (x * srcStride + y) * 32 bytes, where x indexes the
//   16-element axis and y indexes group pairs, so a group pair always advances
//   by exactly one 32-byte block.
//
// The L1 tiles below are byte-for-byte identical to
// tla::MakeMxScaleLayout<e8m0, zZ> (A side) and <e8m0, nN> (B side): same
// shape, same strides, and the same 32-byte group-pair step (tla/layout.hpp
// sets ELE_NUM_PER_FRACTAL = 32 for both tags). They are spelled out here so
// the offsets stay usable from host code that cannot name the device-only
// float8_e8m0_t, and so the injectivity / density guards below are checked
// without a device build. The agreement with the CATLASS layouts is asserted
// against tla::MakeMxScaleLayout itself, not against a transcription.

#include <cstdint>

#include "catlass/catlass.hpp"
#include "tla/layout.hpp"

namespace FaMx {

// ─── hardware constants ─────────────────────────────────────────────────────

// One E8M0 factor covers GROUP_SIZE data elements. A scale block is 32 bytes:
// the A side (zZ) packs 16 rows x 2 groups, the B side (nN) packs 2 groups x
// 16 columns.
constexpr uint32_t GROUP_SIZE = 32;
constexpr uint32_t SCALE_BLOCK_BYTES = 32;
constexpr uint32_t SCALE_ROWS_PER_BLOCK = 16;
constexpr uint32_t SCALE_GROUPS_PER_BLOCK = 2;

// The K axis of an MX matmul must be a multiple of 64 data elements
// (Catlass::MX_BASEK_FACTOR), i.e. an even number of scale groups. A head_dim
// that is not 64-aligned is padded with zeros; an all-zero group is written as
// E8M0_ONE, which is also what the CPU golden emits for a zero group.
constexpr uint32_t K_ALIGN = 64;
constexpr uint8_t E8M0_ONE = 127; // 2^0

// ─── GM, native head-major ──────────────────────────────────────────────────

constexpr uint32_t PaddedHeadDim(uint32_t headDim)
{
    return RoundUp<K_ALIGN>(headDim);
}

// Scale bytes per token for Q/K: ceil(headDim / 64) * 2.
constexpr uint32_t ScaleGroups(uint32_t headDim)
{
    return PaddedHeadDim(headDim) / GROUP_SIZE;
}

constexpr uint32_t ScaleRowBytes(uint32_t headDim)
{
    return ScaleGroups(headDim);
}

// Q/K: [..., S, ceil(Dqk / 64), 2].
constexpr uint32_t QkScaleOffset(uint32_t token, uint32_t group, uint32_t headDim)
{
    return token * ScaleRowBytes(headDim) + group;
}

// V: [..., ceil(S / 64), Dv, 2].
constexpr uint32_t VScaleGroupPairs(uint32_t kvLen)
{
    return CeilDiv<2 * GROUP_SIZE>(kvLen);
}

constexpr uint32_t VScaleOffset(uint32_t group, uint32_t dim, uint32_t dv)
{
    return (group / SCALE_GROUPS_PER_BLOCK) * (dv * SCALE_GROUPS_PER_BLOCK) + dim * SCALE_GROUPS_PER_BLOCK +
           (group % SCALE_GROUPS_PER_BLOCK);
}

// ─── L1 scale tiles ─────────────────────────────────────────────────────────

// A side: rows are data rows, cols are K groups. Same shape and strides as
// tla::MakeMxScaleLayout<float8_e8m0_t, layout::zZ, false>.
//   offset = (row % 16) * 2 + (group % 2) + (row / 16) * RoundUp(groups, 2) * 16 + (group / 2) * 32
template <class T, class U>
CATLASS_HOST_DEVICE constexpr auto MakeL1ScaleLayoutA(T const& rows, U const& cols)
{
    return tla::MakeLayout(
        tla::MakeShape(
            tla::MakeShape(tla::Int<SCALE_ROWS_PER_BLOCK>{}, CeilDiv(rows, tla::Int<SCALE_ROWS_PER_BLOCK>{})),
            tla::MakeShape(tla::Int<SCALE_GROUPS_PER_BLOCK>{}, CeilDiv(cols, tla::Int<SCALE_GROUPS_PER_BLOCK>{}))),
        tla::MakeStride(
            tla::MakeStride(tla::Int<SCALE_GROUPS_PER_BLOCK>{},
                            RoundUp((int64_t)cols, tla::Int<SCALE_GROUPS_PER_BLOCK>{}) * SCALE_ROWS_PER_BLOCK),
            tla::MakeStride(tla::Int<1>{}, tla::Int<SCALE_BLOCK_BYTES>{})),
        tla::MakeShape(rows, cols));
}

// B side: rows are K groups, cols are data columns. Same shape and strides as
// tla::MakeMxScaleLayout<float8_e8m0_t, layout::nN, true>.
//   offset = (group % 2) + (col % 16) * 2 + (group / 2) * 32 + (col / 16) * RoundUp(groups, 2) * 16
template <class T, class U>
CATLASS_HOST_DEVICE constexpr auto MakeL1ScaleLayoutB(T const& rows, U const& cols)
{
    return tla::MakeLayout(
        tla::MakeShape(
            tla::MakeShape(tla::Int<SCALE_GROUPS_PER_BLOCK>{}, CeilDiv(rows, tla::Int<SCALE_GROUPS_PER_BLOCK>{})),
            tla::MakeShape(tla::Int<SCALE_ROWS_PER_BLOCK>{}, CeilDiv(cols, tla::Int<SCALE_ROWS_PER_BLOCK>{}))),
        tla::MakeStride(
            tla::MakeStride(tla::Int<1>{}, tla::Int<SCALE_BLOCK_BYTES>{}),
            tla::MakeStride(tla::Int<SCALE_GROUPS_PER_BLOCK>{},
                            RoundUp((int64_t)rows, tla::Int<SCALE_GROUPS_PER_BLOCK>{}) * SCALE_ROWS_PER_BLOCK)),
        tla::MakeShape(rows, cols));
}

// Bytes one L1 scale tile occupies. The fractal axis stride already covers
// every group pair, so the tile is dense: rows * groups when both axes are
// block-aligned.
constexpr uint32_t L1ScaleTileBytesA(uint32_t rows, uint32_t groups)
{
    return CeilDiv<SCALE_ROWS_PER_BLOCK>(rows) * RoundUp<SCALE_GROUPS_PER_BLOCK>(groups) * SCALE_ROWS_PER_BLOCK;
}

constexpr uint32_t L1ScaleTileBytesB(uint32_t groups, uint32_t cols)
{
    return CeilDiv<SCALE_ROWS_PER_BLOCK>(cols) * RoundUp<SCALE_GROUPS_PER_BLOCK>(groups) * SCALE_ROWS_PER_BLOCK;
}

// ─── compile-time guards ────────────────────────────────────────────────────

// CATLASS_HOST_DEVICE because the AIV quantizer writes the L1P P-scale staging
// buffer straight into zZ order with this offset: a plain constexpr helper is
// host-only, and calling it from __aicore__ code leaves an undefined symbol at
// device link time.
CATLASS_HOST_DEVICE constexpr uint32_t L1ScaleOffsetA(uint32_t row, uint32_t group, uint32_t groups)
{
    return (row % SCALE_ROWS_PER_BLOCK) * SCALE_GROUPS_PER_BLOCK + (group % SCALE_GROUPS_PER_BLOCK) +
           (row / SCALE_ROWS_PER_BLOCK) * RoundUp<SCALE_GROUPS_PER_BLOCK>(groups) * SCALE_ROWS_PER_BLOCK +
           (group / SCALE_GROUPS_PER_BLOCK) * SCALE_BLOCK_BYTES;
}

CATLASS_HOST_DEVICE constexpr uint32_t L1ScaleOffsetB(uint32_t group, uint32_t col, uint32_t groups)
{
    return (group % SCALE_GROUPS_PER_BLOCK) + (col % SCALE_ROWS_PER_BLOCK) * SCALE_GROUPS_PER_BLOCK +
           (group / SCALE_GROUPS_PER_BLOCK) * SCALE_BLOCK_BYTES +
           (col / SCALE_ROWS_PER_BLOCK) * RoundUp<SCALE_GROUPS_PER_BLOCK>(groups) * SCALE_ROWS_PER_BLOCK;
}

// A scale tile must map every (row, group) pair to a distinct byte and must not
// spill past its own allocation.
constexpr bool L1ScaleTileAIsInjective(uint32_t rows, uint32_t groups)
{
    if (rows * groups > 4096) {
        return false;
    }
    bool used[4096] = {};
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t group = 0; group < groups; ++group) {
            uint32_t offset = L1ScaleOffsetA(row, group, groups);
            if (offset >= L1ScaleTileBytesA(rows, groups) || used[offset]) {
                return false;
            }
            used[offset] = true;
        }
    }
    return true;
}

constexpr bool L1ScaleTileBIsInjective(uint32_t groups, uint32_t cols)
{
    if (groups * cols > 4096) {
        return false;
    }
    bool used[4096] = {};
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t col = 0; col < cols; ++col) {
            uint32_t offset = L1ScaleOffsetB(group, col, groups);
            if (offset >= L1ScaleTileBytesB(groups, cols) || used[offset]) {
                return false;
            }
            used[offset] = true;
        }
    }
    return true;
}

// Representative FA tile shapes: Q/K scale (D = 64 / 128 / 192 / 256 groups),
// P scale (KV tile 128 / 256) and V scale (D = 128 / 192 / 256).
static_assert(L1ScaleTileAIsInjective(128, 2), "Q/K scale tile, D=64");
static_assert(L1ScaleTileAIsInjective(128, 4), "Q/K scale tile, D=128");
static_assert(L1ScaleTileAIsInjective(128, 6), "Q/K scale tile, D=192");
static_assert(L1ScaleTileAIsInjective(128, 8), "Q/K scale tile, D=256");
static_assert(L1ScaleTileBIsInjective(4, 128), "V scale tile, KV=128 D=128");
static_assert(L1ScaleTileBIsInjective(4, 192), "V scale tile, KV=128 D=192");
static_assert(L1ScaleTileBIsInjective(8, 128), "V scale tile, KV=256 D=128");

// The group-pair axis advances by one whole 32-byte block, which is what keeps
// the tile dense; a 16-byte step would alias (row 8, group 0) with (row 0,
// group 2). tla::MakeMxScaleLayout uses the same 32-byte step.
static_assert(SCALE_BLOCK_BYTES == 32, "hardware scale block is 32 bytes");
static_assert(L1ScaleTileBytesA(128, 4) == 128 * 4, "dense A-side scale tile");
static_assert(L1ScaleTileBytesB(4, 128) == 4 * 128, "dense B-side scale tile");

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
// Drift guard: the constants above must keep matching the CATLASS MX contract
// the tile copies are written against.
static_assert(GROUP_SIZE == Catlass::MX_SCALE_GROUP_NUM, "one E8M0 factor per 32 elements");
static_assert(SCALE_GROUPS_PER_BLOCK == Catlass::MX_SCALE_COPY_GROUP_NUM, "two groups per scale block");
static_assert(K_ALIGN == Catlass::MX_BASEK_FACTOR, "MX K axis is 64-aligned");
static_assert(SCALE_BLOCK_BYTES == Catlass::BYTE_PER_C0, "scale block is one C0");
static_assert(SCALE_ROWS_PER_BLOCK == Catlass::C0_NUM_PER_FRACTAL, "16 rows per scale fractal");
#endif

// Native head-major GM rows: ceil(D / 64) * 2 == RoundUp(ceil(D / 32), 2).
static_assert(ScaleRowBytes(128) == 4, "D=128 has four scale groups");
static_assert(ScaleRowBytes(80) == 4, "D=80 pads to 128, so four scale groups");
static_assert(ScaleRowBytes(64) == 2, "D=64 has two scale groups");
static_assert(ScaleRowBytes(59) == 2, "D=59 pads to 64, so two scale groups");
static_assert(ScaleRowBytes(1) == 2, "D=1 pads to 64, so two scale groups");
static_assert(VScaleGroupPairs(128) == 2, "128 KV tokens are two V group pairs");

} // namespace FaMx

#endif // FA950_COMMON_MXFP8_MX_LAYOUT_HPP
