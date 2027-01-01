// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_BLOCK_COMMON_HPP
#define FA950_COMMON_MXFP8_MX_BLOCK_COMMON_HPP

// Shared vocabulary of the repo-internal MXFP8 blocks (design doc 10.3):
// element / layout / tensor / tile-copy aliases plus the plan-derived L1P
// views. qk_matmul_mx.hpp, pv_matmul_mx.hpp and online_softmax_mx.hpp all
// build on this header, so the AIC consumer of the L1P P scale and the AIV
// producer of it cannot drift apart.
//
// Why the aliases are declared with float8_e4m3_t while the L0 tensors carry
// AscendC::mx_fp8_e4m3_t: the TileCopyTla specializations are selected by the
// *declared* tensor types (class-level enable_if), while every operator()
// static_asserts the *actual* tensor types. The MX L1 -> L0 copies require
// exactly that split (source float8_e4m3_t, destination mx_fp8_e4m3_t), which
// is what CATLASS's own block_mmad_mx_tla.hpp does through
// helper::GetL0Element<Element, true>.
//
// This header is device-only (kernel_operator.h). The budget arithmetic lives
// in mx_l1_plan.hpp, which stays host-compilable.

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/detail/tag_to_layout.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/numeric_size.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#include "mxfp8/mx_l1_plan.hpp"
#include "mxfp8/mx_layout.hpp"

namespace FaMxBlock {

// ─── elements ───────────────────────────────────────────────────────────────

using ArchTag = Catlass::Arch::Ascend950;

// L1 / GM data element. Also the element the copy aliases are declared with.
using ElementData = float8_e4m3_t;
// L0 data element: the MX load path only accepts the mx_* spelling on the
// destination side (see copy_l1_to_l0a.hpp / copy_l1_to_l0b.hpp).
using ElementDataMx = Catlass::Gemm::helper::GetL0Element<ElementData, true>::Element;
using ElementScale = float8_e8m0_t;
using ElementAcc = float;

static_assert(std::is_same_v<ElementDataMx, AscendC::mx_fp8_e4m3_t>, "MX L0 element is mx_fp8_e4m3_t");
static_assert(Catlass::SizeOfBits<ElementData>::value == 8, "E4M3FN data is one byte");
static_assert(Catlass::SizeOfBits<ElementDataMx>::value == 8, "MX E4M3FN L0 data is one byte");
static_assert(Catlass::SizeOfBits<ElementScale>::value == 8, "E8M0 scale is one byte");

// ─── layout tags ────────────────────────────────────────────────────────────

using TagRow = Catlass::layout::RowMajor;
using TagCol = Catlass::layout::ColumnMajor;
using TagZn = Catlass::layout::zN;
using TagNz = Catlass::layout::nZ;
using TagZz = Catlass::layout::zZ;
using TagNn = Catlass::layout::nN;

// ─── runtime layouts ────────────────────────────────────────────────────────

using LayoutGmRow = Catlass::detail::TagToLayout_t<ElementData, TagRow>;
using LayoutGmCol = Catlass::detail::TagToLayout_t<ElementData, TagCol>;
using LayoutL1Zn = Catlass::detail::TagToLayout_t<ElementData, TagZn>;
using LayoutL1Nz = Catlass::detail::TagToLayout_t<ElementData, TagNz>;
// The L0 layouts are built from ElementData (exactly like CATLASS's own MX
// blocks do); the empty mx_fp8_e4m3_t has the same bit width, so the resulting
// type is identical to the one TagToLayout would produce for ElementDataMx.
using LayoutL0Zn = Catlass::detail::TagToLayout_t<ElementData, TagZn>;
using LayoutL0Nz = Catlass::detail::TagToLayout_t<ElementData, TagNz>;
using LayoutL0C = Catlass::detail::LayoutL0C;
using LayoutScaleL1A = Catlass::detail::TagToLayout_t<ElementScale, TagZz>;
using LayoutScaleL1B = Catlass::detail::TagToLayout_t<ElementScale, TagNn>;
using LayoutUbAccRow = Catlass::detail::TagToLayout_t<ElementAcc, TagRow>;

// GM scale layouts, native head-major (mx_layout.hpp):
//   Q / P  A side, RowMajor  [rows][groups]
//   K      B side, ColumnMajor (groups, cols) -> native [cols][groups]
//   V      B side, RowMajor  (groups, cols) -> native [groupPairs][cols][2]
using LayoutScaleGmA = decltype(tla::MakeMxScaleLayout<ElementScale, TagRow, false>(uint32_t{}, uint32_t{}));
using LayoutScaleGmBCol = decltype(tla::MakeMxScaleLayout<ElementScale, TagCol, true>(uint32_t{}, uint32_t{}));
using LayoutScaleGmBRow = decltype(tla::MakeMxScaleLayout<ElementScale, TagRow, true>(uint32_t{}, uint32_t{}));

// ─── tensors ────────────────────────────────────────────────────────────────

using Coord2 = tla::Coord<tla::_0, tla::_0>;

using TensorGmRow = tla::Tensor<AscendC::GlobalTensor<ElementData>, LayoutGmRow, Coord2, AscendC::TPosition::GM>;
using TensorGmCol = tla::Tensor<AscendC::GlobalTensor<ElementData>, LayoutGmCol, Coord2, AscendC::TPosition::GM>;
using TensorGmScaleA = tla::Tensor<AscendC::GlobalTensor<ElementScale>, LayoutScaleGmA, Coord2, AscendC::TPosition::GM>;
using TensorGmScaleBCol =
    tla::Tensor<AscendC::GlobalTensor<ElementScale>, LayoutScaleGmBCol, Coord2, AscendC::TPosition::GM>;
using TensorGmScaleBRow =
    tla::Tensor<AscendC::GlobalTensor<ElementScale>, LayoutScaleGmBRow, Coord2, AscendC::TPosition::GM>;

using TensorL1Zn = tla::Tensor<AscendC::LocalTensor<ElementData>, LayoutL1Zn, Coord2, AscendC::TPosition::A1>;
using TensorL1Nz = tla::Tensor<AscendC::LocalTensor<ElementData>, LayoutL1Nz, Coord2, AscendC::TPosition::A1>;
using TensorL1ScaleA = tla::Tensor<AscendC::LocalTensor<ElementScale>, LayoutScaleL1A, Coord2, AscendC::TPosition::A1>;
using TensorL1ScaleB = tla::Tensor<AscendC::LocalTensor<ElementScale>, LayoutScaleL1B, Coord2, AscendC::TPosition::A1>;

// L0 tensor types as the tile copies are *declared* with (ElementData). The
// B8/B4 L1 -> L0B specializations gate on the declared element, so this is
// what selects them; the tensors actually passed carry ElementDataMx, which
// every MX operator() requires. Same split as PackedTileCopyTla, whose
// TensorL0A / TensorL0B use ElementA / ElementB while the block hands it
// LocalTensor<GetL0Element<Element, true>::Element>.
using TensorL0ADeclared = tla::Tensor<AscendC::LocalTensor<ElementData>, LayoutL0Zn, Coord2, AscendC::TPosition::A2>;
using TensorL0BDeclared = tla::Tensor<AscendC::LocalTensor<ElementData>, LayoutL0Nz, Coord2, AscendC::TPosition::B2>;
// L0 tensor types as they are actually passed (ElementDataMx).
using TensorL0A = tla::Tensor<AscendC::LocalTensor<ElementDataMx>, LayoutL0Zn, Coord2, AscendC::TPosition::A2>;
using TensorL0B = tla::Tensor<AscendC::LocalTensor<ElementDataMx>, LayoutL0Nz, Coord2, AscendC::TPosition::B2>;
using TensorL0C = tla::Tensor<AscendC::LocalTensor<ElementAcc>, LayoutL0C, Coord2, AscendC::TPosition::CO1>;
using TensorUbAccRow =
    tla::Tensor<AscendC::LocalTensor<ElementAcc>, LayoutUbAccRow, Coord2, AscendC::TPosition::VECCALC>;

// ─── tile copies / mmad ─────────────────────────────────────────────────────

using CopyGmToL1RowZn = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorGmRow, TensorL1Zn>;
using CopyGmToL1ColNz = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorGmCol, TensorL1Nz>;

using CopyGmToL1ScaleA = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorGmScaleA, TensorL1ScaleA>;
using CopyGmToL1ScaleBCol = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorGmScaleBCol, TensorL1ScaleB>;
using CopyGmToL1ScaleBRow = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorGmScaleBRow, TensorL1ScaleB>;

using CopyL1ToL0A = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorL1Zn, TensorL0ADeclared>;
// V goes L1 zN -> L0B nZ through the transposing MX load; K goes L1 nZ -> L0B nZ.
using CopyL1ToL0BFromZn = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorL1Zn, TensorL0BDeclared>;
using CopyL1ToL0BFromNz = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorL1Nz, TensorL0BDeclared>;

// SPLIT_M: sub-core 0 owns rows [0, m/2) and sub-core 1 rows [m/2, m) of the
// destination tile. The dst tensor must be the FULL tile, because the hardware
// writes mSize/2 rows into each sub-core's own UB at the same logical base.
using CopyL0CToUbSplitM = Catlass::Gemm::Tile::CopyL0CToUBTla<ArchTag, TensorL0C, TensorUbAccRow,
                                                              Catlass::Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
// SPLIT_N: sub-core 0 owns cols [0, n/2) and sub-core 1 cols [n/2, n) of the
// destination tile, written row-major into each sub-core's own UB. The dst
// tensor carries the full [kvTile][qRows] origin shape but a half-width row
// stride (qRows / 2), because each AIV receives only its half contiguously.
using CopyL0CToUbSplitN = Catlass::Gemm::Tile::CopyL0CToUBTla<ArchTag, TensorL0C, TensorUbAccRow,
                                                              Catlass::Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;

// LayoutTagL1A is zN for both matmuls, so disableGemv stays true.
using Mmad = Catlass::Gemm::Tile::TileMmadTla<ArchTag, ElementData, TagZn>;

// ─── runtime-coord tensor helpers ───────────────────────────────────────────
//
// Every tensor handed to a tile copy is built with an explicit RUNTIME zero
// coord. The 3-arg MakeTensor deduces tla::Coord<tla::_0, tla::_0>, and the
// MX L1 -> L0 copies push srcCoord / scaleCoord through CeilDiv<N>, whose return
// type is the argument type: it cannot return tla::C<0>, so a deduced coord
// fails to compile. (Verified: the copy bodies only instantiate when called.)

// (Rt* rather than Tensor*: TensorL0A / TensorL0B / TensorL0C already name the
// type aliases above.)
template <class Builtin, class Layout>
__aicore__ inline auto RtGm(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionGM{});
}

template <class Builtin, class Layout>
__aicore__ inline auto RtL1(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionL1{});
}

template <class Builtin, class Layout>
__aicore__ inline auto RtL0A(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionL0A{});
}

template <class Builtin, class Layout>
__aicore__ inline auto RtL0B(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionL0B{});
}

template <class Builtin, class Layout>
__aicore__ inline auto RtL0C(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionL0C{});
}

template <class Builtin, class Layout>
__aicore__ inline auto RtUb(Builtin const& tensor, Layout const& layout)
{
    return tla::MakeTensor(tensor, layout, tla::MakeCoord(0U, 0U), Catlass::Arch::PositionUB{});
}

// ─── L1P views (the P buffer the AIV writes and the AIC consumes) ────────────

// Raw byte view of the L1P P-data slot, for the AIV UB -> L1 DataCopy.
__aicore__ inline AscendC::LocalTensor<uint8_t> L1PDataBytes(Catlass::Arch::Resource<ArchTag>& resource,
                                                             const fa950_mx_plan::L1Plan& plan, uint32_t stage)
{
    return resource.l1Buf.template GetBufferByByte<uint8_t>(fa950_mx_plan::PDataOffset(plan, stage));
}

// Raw byte view of the L1P P-scale slot, for the AIV UB -> L1 DataCopy.
__aicore__ inline AscendC::LocalTensor<uint8_t> L1PScaleBytes(Catlass::Arch::Resource<ArchTag>& resource,
                                                              const fa950_mx_plan::L1Plan& plan, uint32_t stage)
{
    return resource.l1Buf.template GetBufferByByte<uint8_t>(fa950_mx_plan::PScaleOffset(plan, stage));
}

// AIC-side tla tensor of the L1P P-data slot (L1 zN, rows x kvTile).
__aicore__ inline auto L1PDataTensor(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& plan,
                                     uint32_t qRows, uint32_t kvTile, uint32_t stage)
{
    return RtL1(resource.l1Buf.template GetBufferByByte<ElementData>(fa950_mx_plan::PDataOffset(plan, stage)),
                tla::MakeLayout<ElementData, TagZn>(qRows, kvTile));
}

// AIC-side tla tensor of the L1P P-scale slot (L1 zZ, rows x kvTile/32).
__aicore__ inline auto L1PScaleTensor(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& plan,
                                      uint32_t qRows, uint32_t kvTile, uint32_t stage)
{
    return RtL1(resource.l1Buf.template GetBufferByByte<ElementScale>(fa950_mx_plan::PScaleOffset(plan, stage)),
                FaMx::MakeL1ScaleLayoutA(qRows, kvTile / FaMx::GROUP_SIZE));
}

// ─── AIC / AIV handshake ────────────────────────────────────────────────────
//
// Mode 4 is the intra-block AIC <-> 2 AIV handshake. In mode 4 the AIC has to
// address the two AIVs separately, so it sets and waits BOTH id and
// id + kV0V1FlagIdOffset while each AIV only ever touches id. Every flag is
// bidirectional: one id carries both directions of one buffer hand-over, which
// is why the same id appears as a wait on one side and a set on the other.
//
// The ids themselves are caller supplied. Nothing in the repo-internal blocks
// hardcodes a flag id, and in particular nothing reuses the FAI MX blocks'
// {9, 10} / {7, 8} events.

constexpr uint32_t kCrossCoreMode = 4U;
constexpr Catlass::Arch::FlagID kV0V1FlagIdOffset = 16U;

static_assert(Catlass::Arch::FFTS_MAX_FLAG == 7U, "flag ids 0..7 are usable, 8/9/10 are barrier ids");

template <pipe_t PIPE>
__aicore__ inline void AicSetCrossCore(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flagV0(id);
    Catlass::Arch::CrossCoreFlag flagV1(static_cast<Catlass::Arch::FlagID>(id + kV0V1FlagIdOffset));
    Catlass::Arch::CrossCoreSetFlag<kCrossCoreMode, PIPE>(flagV0);
    Catlass::Arch::CrossCoreSetFlag<kCrossCoreMode, PIPE>(flagV1);
}

template <pipe_t PIPE>
__aicore__ inline void AicWaitCrossCore(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flagV0(id);
    Catlass::Arch::CrossCoreFlag flagV1(static_cast<Catlass::Arch::FlagID>(id + kV0V1FlagIdOffset));
    Catlass::Arch::CrossCoreWaitFlag<kCrossCoreMode, PIPE>(flagV0);
    Catlass::Arch::CrossCoreWaitFlag<kCrossCoreMode, PIPE>(flagV1);
}

template <pipe_t PIPE>
__aicore__ inline void AivSetCrossCore(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flag(id);
    Catlass::Arch::CrossCoreSetFlag<kCrossCoreMode, PIPE>(flag);
}

template <pipe_t PIPE>
__aicore__ inline void AivWaitCrossCore(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flag(id);
    Catlass::Arch::CrossCoreWaitFlag<kCrossCoreMode, PIPE>(flag);
}

// Single-AIV variants. A handshake that only one of the two sub-cores takes part
// in must NOT also set / wait id + kV0V1FlagIdOffset on the AIC, or the other
// sub-core's counter would be left unbalanced.
template <pipe_t PIPE>
__aicore__ inline void AicSetCrossCoreOne(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flag(id);
    Catlass::Arch::CrossCoreSetFlag<kCrossCoreMode, PIPE>(flag);
}

template <pipe_t PIPE>
__aicore__ inline void AicWaitCrossCoreOne(Catlass::Arch::FlagID id)
{
    Catlass::Arch::CrossCoreFlag flag(id);
    Catlass::Arch::CrossCoreWaitFlag<kCrossCoreMode, PIPE>(flag);
}

// ─── drift guards ───────────────────────────────────────────────────────────

// The plan's constants must keep meaning what mx_layout.hpp says they mean.
static_assert(fa950_mx_plan::GROUP_SIZE == FaMx::GROUP_SIZE, "one E8M0 factor per 32 elements");
static_assert(fa950_mx_plan::SCALE_ROWS_PER_BLOCK == FaMx::SCALE_ROWS_PER_BLOCK, "16 rows per scale block");
static_assert(fa950_mx_plan::SCALE_GROUPS_PER_BLOCK == FaMx::SCALE_GROUPS_PER_BLOCK, "2 groups per scale block");
static_assert(fa950_mx_plan::GROUP_SIZE == Catlass::MX_SCALE_GROUP_NUM, "CATLASS MX group size");
static_assert(fa950_mx_plan::SCALE_GROUPS_PER_BLOCK == Catlass::MX_SCALE_COPY_GROUP_NUM, "CATLASS MX group pair");
static_assert(fa950_mx_plan::SCALE_ROWS_PER_BLOCK == Catlass::C0_NUM_PER_FRACTAL, "CATLASS fractal rows");

// The host-compilable plan and the device layout contract must agree on the
// byte size of every scale tile, otherwise a slot would alias the next one.
static_assert(fa950_mx_plan::ScaleTileBytesA(128U, 4U) == FaMx::L1ScaleTileBytesA(128U, 4U), "A scale tile bytes");
static_assert(fa950_mx_plan::ScaleTileBytesA(128U, 8U) == FaMx::L1ScaleTileBytesA(128U, 8U), "P scale tile bytes");
static_assert(fa950_mx_plan::ScaleTileBytesB(4U, 128U) == FaMx::L1ScaleTileBytesB(4U, 128U), "B scale tile bytes");
static_assert(fa950_mx_plan::ScaleTileBytesB(8U, 128U) == FaMx::L1ScaleTileBytesB(8U, 128U), "V scale tile bytes");
static_assert(fa950_mx_plan::ScaleTileBytesB(8U, 80U) == FaMx::L1ScaleTileBytesB(8U, 80U), "V scale tile, D=80");

// mx_layout.hpp's hand-written L1 scale tiles must stay byte-identical to the
// CATLASS layouts the tile copies are written against. mx_layout.hpp's own
// comment claims this; nothing in that file enforces it, so enforce it here.
static_assert(std::is_same_v<decltype(FaMx::MakeL1ScaleLayoutA(uint32_t{}, uint32_t{})), LayoutScaleL1A>,
              "FaMx::MakeL1ScaleLayoutA must be TagToLayout_t<e8m0, zZ>");
static_assert(std::is_same_v<decltype(FaMx::MakeL1ScaleLayoutB(uint32_t{}, uint32_t{})), LayoutScaleL1B>,
              "FaMx::MakeL1ScaleLayoutB must be TagToLayout_t<e8m0, nN>");
static_assert(std::is_same_v<decltype(tla::MakeMxScaleLayout<ElementScale, TagZz, false>(uint32_t{}, uint32_t{})),
                             LayoutScaleL1A>,
              "tla::MakeMxScaleLayout<e8m0, zZ> must be TagToLayout_t<e8m0, zZ>");
static_assert(
    std::is_same_v<decltype(tla::MakeMxScaleLayout<ElementScale, TagNn, true>(uint32_t{}, uint32_t{})), LayoutScaleL1B>,
    "tla::MakeMxScaleLayout<e8m0, nN> must be TagToLayout_t<e8m0, nN>");

// isMxScaleForzZ / isMxScaleFornN are RANK-ONLY predicates: both accept the
// A-side zZ tile and the B-side nN tile. A swapped A/B scale slot therefore
// compiles and silently produces wrong results, so the only guard available at
// compile time is that each slot is at least the layout its copy expects.
// Keep the pairing visible at every call site instead (see the blocks).
static_assert(tla::detail::isMxScaleForzZ<ElementScale, LayoutScaleL1A>::value, "A scale tile must be zZ");
static_assert(tla::detail::isMxScaleFornN<ElementScale, LayoutScaleL1B>::value, "B scale tile must be nN");
static_assert(tla::detail::isMxScaleForzZ<ElementScale, LayoutScaleL1B>::value, "rank-only predicate, documented");
static_assert(tla::detail::isMxScaleFornN<ElementScale, LayoutScaleL1A>::value, "rank-only predicate, documented");

// The GM -> L1 scale copies derive every stride from the layout they are given,
// so pin the strides they read for the layouts the blocks pass: a silent change
// here would corrupt a scale tile without any compile error.
//   A RowMajor -> zZ reads src stride<0>   and dst stride<0,1>
//   B ColumnMajor -> nN reads src stride<1>   and dst stride<1,1>
//   B RowMajor -> nN reads src stride<0,1> and dst stride<1,1>
constexpr auto kCheckScaleGmA = tla::MakeMxScaleLayout<ElementScale, TagRow, false>(uint32_t{128}, uint32_t{4});
static_assert(tla::get<0>(kCheckScaleGmA.stride()) == 4U, "A RowMajor scale row stride is RoundUp(groups, 2)");
constexpr auto kCheckScaleGmBCol = tla::MakeMxScaleLayout<ElementScale, TagCol, true>(uint32_t{4}, uint32_t{256});
static_assert(tla::get<1>(kCheckScaleGmBCol.stride()) == 4U, "B ColumnMajor scale row stride is RoundUp(groups, 2)");
constexpr auto kCheckScaleGmBRow = tla::MakeMxScaleLayout<ElementScale, TagRow, true>(uint32_t{8}, uint32_t{128});
static_assert(tla::get<0, 1>(kCheckScaleGmBRow.stride()) == 256U, "B RowMajor scale row stride is cols * 2");

constexpr auto kCheckScaleL1A = FaMx::MakeL1ScaleLayoutA(uint32_t{128}, uint32_t{4});
static_assert(tla::get<0, 1>(kCheckScaleL1A.stride()) == 64U, "A zZ scale block stride is RoundUp(groups, 2) * 16");
constexpr auto kCheckScaleL1BQk = FaMx::MakeL1ScaleLayoutB(uint32_t{4}, uint32_t{256});
static_assert(tla::get<1, 1>(kCheckScaleL1BQk.stride()) == 64U, "B nN scale block stride is RoundUp(groups, 2) * 16");
constexpr auto kCheckScaleL1BPv = FaMx::MakeL1ScaleLayoutB(uint32_t{8}, uint32_t{128});
static_assert(tla::get<1, 1>(kCheckScaleL1BPv.stride()) == 128U, "B nN scale block stride, kvGroups = 8");

// The L0 layouts must be the same type whichever element they are built from.
static_assert(std::is_same_v<Catlass::detail::TagToLayout_t<ElementDataMx, TagZn>, LayoutL0Zn>,
              "L0A zN layout is element independent");
static_assert(std::is_same_v<Catlass::detail::TagToLayout_t<ElementDataMx, TagNz>, LayoutL0Nz>,
              "L0B nZ layout is element independent");

} // namespace FaMxBlock

#endif // FA950_COMMON_MXFP8_MX_BLOCK_COMMON_HPP
