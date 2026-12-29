// Copyright (c) 2026, Minghua Shen.
//
// Single source of truth for the tri-state quantization mode shared by the
// host entries (mha_fwd / get_scheduler_metadata), the AICPU metadata kernels
// (fa_metadata.aicpu), the host tiling code (tiling.cpp) and the device
// dispatch / epilogue blocks.
//
// Before this header every consumer re-derived "am I quantized?" from a local
// binary test, and the two possible answers meant different things:
//
//   * `q.scalar_type() == Float8_e4m3fn`  -> "tensorwise FP8"
//   * `dataType == DataType::FP8`         -> "tensorwise FP8"
//   * `ElementKV == float8_e4m3_t`        -> "tensorwise FP8"
//   * `quantMode != 0`                    -> "some kind of FP8"
//
// Native MXFP8 stores its *data* as float8_e4m3_t as well, so every one of
// those predicates silently classifies MXFP8 as tensorwise FP8 and would hand
// it the tensorwise epilogue (fixed P scale 1/256, LN_P_SCALE, the FP8
// FlashDecode layout and the FP8-only descale pointers). This header makes the
// mode an explicit value so each predicate can be tri-state instead.
//
// This file is deliberately dependency-free (no torch, no catlass, no ASC
// types): it is compiled by the torch host frontend, by the AICPU cross
// compiler and by the bisheng ASC frontend.

#ifndef CSRC_ASCEND950_COMMON_QUANT_MODE_HPP
#define CSRC_ASCEND950_COMMON_QUANT_MODE_HPP

#include <cstdint>

namespace fa_quant {

// The wire value of the mode. The numeric values are part of the device tiling
// ABI (FAInferTilingData::quantMode) and of FAMetadataArgs::quantMode, so they
// must never be renumbered.
enum class QuantKind : uint32_t {
    None = 0,          // FP16 / BF16, no scales at all
    TensorwiseFp8 = 1, // one FP32 descale per (batch, kv head); P quantized with a fixed 1/256 scale
    MxFp8 = 2,         // native MXFP8: E8M0 block scales, dynamic P scale living in L1P
};

constexpr uint32_t ToWire(QuantKind kind)
{
    return static_cast<uint32_t>(kind);
}

constexpr QuantKind FromWire(uint32_t wire)
{
    return wire == 2U ? QuantKind::MxFp8 : (wire == 1U ? QuantKind::TensorwiseFp8 : QuantKind::None);
}

constexpr bool IsTensorwiseFp8(QuantKind kind)
{
    return kind == QuantKind::TensorwiseFp8;
}

constexpr bool IsMxFp8(QuantKind kind)
{
    return kind == QuantKind::MxFp8;
}

// "Data is FP8" - true for both FP8 modes. Only use this where the two modes
// genuinely share behaviour; anything that touches the P scale, the LSE
// denominator, the FlashDecode partial layout or the scale pointers must test
// IsTensorwiseFp8 / IsMxFp8 instead.
constexpr bool IsQuantized(QuantKind kind)
{
    return kind != QuantKind::None;
}

// Type-level carrier for a QuantKind. A non-type template parameter cannot be
// appended to Catlass' variadic `BlockEpilogue<DispatchPolicy, class... Args>`
// pack, so the kind travels through the pack as a type.
template <QuantKind kKind>
struct QuantKindTag {
    static constexpr QuantKind value = kKind;
};

} // namespace fa_quant

// Plain uint32_t constants for the launch / tiling / metadata ABI fields.
constexpr uint32_t kQuantModeNone = fa_quant::ToWire(fa_quant::QuantKind::None);
constexpr uint32_t kQuantModeTensorwiseFp8 = fa_quant::ToWire(fa_quant::QuantKind::TensorwiseFp8);
constexpr uint32_t kQuantModeMxFp8 = fa_quant::ToWire(fa_quant::QuantKind::MxFp8);

static_assert(kQuantModeNone == 0U, "quantMode wire ABI changed");
static_assert(kQuantModeTensorwiseFp8 == 1U, "quantMode wire ABI changed");
static_assert(kQuantModeMxFp8 == 2U, "quantMode wire ABI changed");

#endif // CSRC_ASCEND950_COMMON_QUANT_MODE_HPP
