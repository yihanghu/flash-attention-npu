# Copyright (c) 2026, Minghua Shen.

"""Backend-independent building blocks shared by the Ascend attention packages.

Only ``torch`` and the standard library may be imported here: no ``torch_npu``,
no ``flash_attn_npu_*`` package and no ``*_950`` native extension. That keeps
the package importable on a CPU-only host and lets FA3 and FA4 share one set of
scale types.

``BlockScales`` and ``TensorwiseScales`` are re-exported from
:mod:`flash_attn_npu_common.scales`, which also holds the (not yet wired)
MXFP8 validation, canonicalization, native-layout and padding contracts.
:mod:`flash_attn_npu_common.mxfp8_utils` holds the paged-KV logical scale
contract.
"""

from .scales import (
    E8M0_ONE as E8M0_ONE,
    FP8_E4M3_DTYPE as FP8_E4M3_DTYPE,
    LAYOUTS as LAYOUTS,
    MX_BLOCK_SIZE as MX_BLOCK_SIZE,
    MX_GROUP_SIZE as MX_GROUP_SIZE,
    MX_PAIR as MX_PAIR,
    MX_SCALE_DTYPES as MX_SCALE_DTYPES,
    MX_V_COLUMN_ALIGN as MX_V_COLUMN_ALIGN,
    BlockScales as BlockScales,
    TensorwiseScales as TensorwiseScales,
    canonicalize_scale as canonicalize_scale,
    dv_pad as dv_pad,
    expected_block_scale_shapes as expected_block_scale_shapes,
    is_mx_scale_dtype as is_mx_scale_dtype,
    pad_qk_scale_pairs as pad_qk_scale_pairs,
    pad_v_scale_columns as pad_v_scale_columns,
    pad_v_scale_groups as pad_v_scale_groups,
    require_fp8_qkv as require_fp8_qkv,
    require_inference_only as require_inference_only,
    require_mx_scale_tensors as require_mx_scale_tensors,
    require_supported_head_dims as require_supported_head_dims,
    scale_groups as scale_groups,
    scale_pairs as scale_pairs,
    to_native_block_scales as to_native_block_scales,
    to_native_scale as to_native_scale,
    validate_block_scales as validate_block_scales,
)

__all__ = [
    "BlockScales",
    "TensorwiseScales",
    "FP8_E4M3_DTYPE",
    "MX_SCALE_DTYPES",
    "MX_GROUP_SIZE",
    "MX_PAIR",
    "MX_BLOCK_SIZE",
    "MX_V_COLUMN_ALIGN",
    "E8M0_ONE",
    "LAYOUTS",
    "is_mx_scale_dtype",
    "scale_groups",
    "scale_pairs",
    "dv_pad",
    "require_fp8_qkv",
    "require_inference_only",
    "require_mx_scale_tensors",
    "require_supported_head_dims",
    "expected_block_scale_shapes",
    "validate_block_scales",
    "canonicalize_scale",
    "to_native_scale",
    "to_native_block_scales",
    "pad_qk_scale_pairs",
    "pad_v_scale_groups",
    "pad_v_scale_columns",
]
