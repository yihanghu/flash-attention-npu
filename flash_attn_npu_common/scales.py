# Copyright (c) 2026, Minghua Shen.

"""Shared FP8/MXFP8 scale containers and scale contracts.

This module is the single source of truth for ``BlockScales`` and
``TensorwiseScales``.  FA3 and FA4 re-export these exact objects from their
Ascend 950 interfaces, so ``flash_attn_npu_3.BlockScales is
flash_attn_npu_4.BlockScales`` holds and a value built for one package can be
passed to the other.

Hard dependency rule: this module may import ``torch`` and the standard
library only.  It must never import ``torch_npu``, any ``flash_attn_npu_*``
package or any ``*_950`` native extension, so it stays importable on a
CPU-only host for contract tests.

The validation, canonicalization, layout and padding helpers below define the
public scale contract consumed by the native MXFP8 entry points and the FA4
DSL Flex route.  Keep them side-effect free and independent of runtime state.
"""

from typing import NamedTuple, Optional

import torch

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


class TensorwiseScales(NamedTuple):
    """Native AscendC FP32 descales of shape (batch, KV heads) for E4M3FN Q/K/V.

    A missing member means scale 1. Forward inference only, head_dim=128; rejects
    Flex score/mask callbacks, sparse metadata or auxiliary inputs.
    """

    q: Optional[torch.Tensor] = None
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None


class BlockScales(NamedTuple):
    """MXFP8 E8M0 group32 scales in Ascend BSND/TND packing.

    q/k: E4M3FN Q/K, scaled in 32-channel blocks.
    v: E4M3FN V, scaled in 32-key blocks; required on Ascend 950.
    All scales use uint8 or float8_e8m0fnu; CUDA interleave_sf is unsupported.
    Forward inference only, head_dim=128; output BF16, optional LSE FP32.
    See catlass_dsl/README.md for scale shapes and encoding.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor | None = None


# --- MXFP8 encoding constants -------------------------------------------------

#: Q/K/V operands of an MXFP8 call must use this dtype.
FP8_E4M3_DTYPE = torch.float8_e4m3fn

#: Accepted E8M0 scale dtypes. ``float8_e8m0fnu`` is looked up defensively so
#: that this module keeps importing on torch builds that do not expose it.
MX_SCALE_DTYPES = tuple(
    dtype for dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if dtype is not None
)

#: Elements covered by one E8M0 exponent.
MX_GROUP_SIZE = 32

#: E8M0 bytes packed per 64-element block (the trailing ``2`` of every public
#: scale shape).
MX_PAIR = 2

#: Head-dim (Q/K) and key (V) block size implied by ``MX_GROUP_SIZE * MX_PAIR``.
MX_BLOCK_SIZE = MX_GROUP_SIZE * MX_PAIR

#: Native V column alignment (design doc 3.2 / 10.2). The kernel reads the V
#: scale with ``MakeMxScaleLayout<e8m0, RowMajor, true>``, whose group-pair row
#: is ``2 * DvPad`` bytes and must stay 32 B aligned with a 16-column scale
#: fractal, so the native V extent is ``DvPad = RoundUp(Dv, 16)``, matching the
#: production ``pvL1TileN = RoundUp(Dv, 16)``. Only the native contract uses it:
#: the public ``BlockScales`` V scale stays ``[..., Dv, 2]``.
MX_V_COLUMN_ALIGN = 16

#: E8M0 byte that encodes ``2 ** 0``. Padding groups and columns use it so that
#: zero-padded data dequantizes to zero.
E8M0_ONE = 127

#: Public operand layouts understood by the helpers below. ``TND`` is the
#: cu-seqlens packed layout; paged KV uses the dense layouts with a logical
#: capacity sequence length (see ``flash_attn_npu_common.mxfp8_utils``).
LAYOUTS = ("BSND", "BNSD", "TND")


def is_mx_scale_dtype(dtype):
    """Return True if ``dtype`` may hold E8M0 scale bytes."""
    return dtype in MX_SCALE_DTYPES


def scale_groups(length):
    """Number of 32-element E8M0 groups covered by ``length`` elements."""
    if not isinstance(length, int) or length < 0:
        raise ValueError("length must be a nonnegative integer")
    return -(-length // MX_GROUP_SIZE)


def scale_pairs(length):
    """Number of 64-element blocks, i.e. the trailing ``ceil(length / 64)`` axis."""
    if not isinstance(length, int) or length < 0:
        raise ValueError("length must be a nonnegative integer")
    return -(-length // MX_BLOCK_SIZE)


def dv_pad(head_dim_v):
    """Native V column count ``DvPad = RoundUp(Dv, 16)`` (design doc 10.2).

    ``head_dim_v`` is the public V head dim; the returned value is the column
    extent of the native V data and of the native V scale. An already 16-aligned
    ``head_dim_v`` is returned unchanged, which is the zero-copy case.
    """
    if not isinstance(head_dim_v, int) or head_dim_v <= 0:
        raise ValueError("head_dim_v must be a positive integer")
    return -(-head_dim_v // MX_V_COLUMN_ALIGN) * MX_V_COLUMN_ALIGN


# --- validation ---------------------------------------------------------------


def require_fp8_qkv(q, k, v):
    """Validate E4M3FN Q/K/V operands and return them unchanged.

    Raises ``TypeError`` for non-tensors and ``ValueError`` for a wrong dtype or
    a device mismatch. Shared with the FA4 DSL contract, which rejects exactly
    the same conditions.
    """
    if any(not isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("MXFP8 q/k/v must be tensors")
    if any(t.dtype != FP8_E4M3_DTYPE for t in (q, k, v)):
        raise ValueError("MXFP8 q/k/v must all have dtype torch.float8_e4m3fn")
    if k.device != q.device or v.device != q.device:
        raise ValueError("MXFP8 q/k/v must be on the same device")
    return q, k, v


def require_inference_only(*tensors):
    """Reject autograd-tracked operands: MXFP8 is forward inference only.

    MXFP8 has no backward kernel, so a tensor with ``requires_grad=True``
    raises ``NotImplementedError`` on both the native and the DSL route. The
    Python adapters and the native C++ MX hosts enforce this contract.
    """
    if any(t is not None and t.requires_grad for t in tensors):
        raise NotImplementedError(
            "MXFP8 supports inference forward only; inputs must not require gradients"
        )


def require_mx_scale_tensors(scales, *, device=None):
    """Validate the three scale members (presence, dtype, device, strides).

    ``device`` is the query device the scales must live on; pass ``None`` to
    skip that check. Negative strides and scale tensors beyond the int32 device
    offset range are rejected, matching the FA4 DSL contract.
    """
    if any(t is None for t in scales):
        raise ValueError("MXFP8 requires all three tensors in scales.q, scales.k and scales.v")
    if any(not isinstance(t, torch.Tensor) for t in scales):
        raise TypeError("MXFP8 dequant scales must be tensors")
    for t in scales:
        if not is_mx_scale_dtype(t.dtype):
            raise ValueError("MXFP8 dequant scales must be uint8 or float8_e8m0fnu")
        if device is not None and t.device != device:
            raise ValueError("MXFP8 dequant scales must be on the query device")
        if any(s < 0 for s in t.stride()):
            raise ValueError("MXFP8 dequant scales must have nonnegative strides")
        if t.numel() >= 2**31:
            raise ValueError("MXFP8 scale tensors exceed the int32 device offset range")
    return tuple(scales)


def require_supported_head_dims(qk_dim, v_dim, *, minimum=1, maximum=256, extra=(512,)):
    """Reject head dims outside the BF16-aligned MXFP8 forward contract.

    ``q``/``k`` must share one head dim in ``[minimum, maximum]``; ``v`` may
    differ but must stay in the same range. ``extra`` holds the exact sizes
    outside the range that are still supported (D512). Sizes that are not
    64-aligned are padded by the helpers below; M1 must confirm on hardware
    which of them the MX primitives accept before this contract is wired.
    """
    for name, dim in (("q/k", qk_dim), ("v", v_dim)):
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"MXFP8 {name} head dimension must be a positive integer")
        if dim in extra:
            continue
        if not minimum <= dim <= maximum:
            raise ValueError(
                f"MXFP8 {name} head dimension {dim} is outside [{minimum}, {maximum}] "
                f"and is not one of {tuple(extra)}"
            )


def expected_block_scale_shapes(q, k, v, *, layout="BSND"):
    """Return the public ``(qs, ks, vs)`` scale shapes for ``layout``.

    ``G`` is ``ceil(Dqk / 64)`` and ``P`` is ``ceil(Sk / 64)``:

    ==========  ==========================  ==========================  =========================
    layout      q scale                     k scale                     v scale
    ==========  ==========================  ==========================  =========================
    BSND        ``[B, Sq, Hq, G, 2]``       ``[B, Sk, Hkv, G, 2]``      ``[B, P, Hkv, Dv, 2]``
    BNSD        ``[B, Hq, Sq, G, 2]``       ``[B, Hkv, Sk, G, 2]``      ``[B, Hkv, P, Dv, 2]``
    TND         ``[Tq, Hq, G, 2]``          ``[Tk, Hkv, G, 2]``         ``[capacity, Hkv, Dv, 2]``
    ==========  ==========================  ==========================  =========================

    Q/K are quantized along the head dimension and V along the key dimension.
    For ``TND`` the returned V shape is the minimum capacity ``ceil(Tk / 64)``;
    a larger capacity is accepted because each packed sequence starts a new
    group. ``Dv`` may differ from ``Dqk``.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if any(not isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("q/k/v must be tensors")
    if q.dim() != k.dim() or k.dim() != v.dim():
        raise ValueError("q/k/v must have the same rank")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("MXFP8 q/k head dimensions must match")
    if k.shape[:-1] != v.shape[:-1]:
        raise ValueError("MXFP8 k/v must agree outside the head dimension")
    dqk, dv = q.shape[-1], v.shape[-1]
    pairs = scale_pairs(dqk)
    if layout == "TND":
        if q.dim() != 3:
            raise ValueError("packed TND q/k/v must be rank 3")
        return (
            (q.shape[0], q.shape[1], pairs, MX_PAIR),
            (k.shape[0], k.shape[1], pairs, MX_PAIR),
            (scale_pairs(k.shape[0]), k.shape[1], dv, MX_PAIR),
        )
    if q.dim() != 4:
        raise ValueError("BSND/BNSD q/k/v must be rank 4")
    if layout == "BSND":
        return (
            (q.shape[0], q.shape[1], q.shape[2], pairs, MX_PAIR),
            (k.shape[0], k.shape[1], k.shape[2], pairs, MX_PAIR),
            (k.shape[0], scale_pairs(k.shape[1]), k.shape[2], dv, MX_PAIR),
        )
    return (
        (q.shape[0], q.shape[1], q.shape[2], pairs, MX_PAIR),
        (k.shape[0], k.shape[1], k.shape[2], pairs, MX_PAIR),
        (k.shape[0], k.shape[1], scale_pairs(k.shape[2]), dv, MX_PAIR),
    )


def validate_block_scales(scales, q, k, v, *, layout="BSND", check_head_dims=True):
    """Validate a public ``BlockScales`` against its Q/K/V operands.

    This is the shape/dtype/device/grad contract of the public layout. It
    generalizes the FA4 DSL ``head_dim == 128`` contract to any head dimension
    that ``require_supported_head_dims`` accepts; for ``D == 128`` the expected
    shapes are exactly the DSL ones (``(2, 2)`` replaces the head dimension).
    """
    require_fp8_qkv(q, k, v)
    require_mx_scale_tensors(scales, device=q.device)
    require_inference_only(q, k, v, *scales)
    if check_head_dims:
        require_supported_head_dims(q.shape[-1], v.shape[-1])
    qs_shape, ks_shape, vs_shape = expected_block_scale_shapes(q, k, v, layout=layout)
    if tuple(scales[0].shape) != tuple(qs_shape):
        raise ValueError(
            f"MXFP8 Q scale shape must be {tuple(qs_shape)}, got {tuple(scales[0].shape)}"
        )
    if tuple(scales[1].shape) != tuple(ks_shape):
        raise ValueError(
            f"MXFP8 K scale shape must be {tuple(ks_shape)}, got {tuple(scales[1].shape)}"
        )
    vs = scales[2]
    if layout == "TND":
        if vs.dim() != 4 or tuple(vs.shape[1:]) != tuple(vs_shape[1:]) or vs.shape[0] < vs_shape[0]:
            raise ValueError(
                "packed MXFP8 V scales require [capacity, Hkv, Dv, 2] with sufficient capacity"
            )
    elif tuple(vs.shape) != tuple(vs_shape):
        raise ValueError(f"MXFP8 V scale shape must be {tuple(vs_shape)}, got {tuple(vs.shape)}")
    return tuple(scales)


# --- canonicalization and native layout ---------------------------------------


def canonicalize_scale(scale, *, allow_strided=False):
    """Return a contiguous ``uint8`` scale with 16-byte aligned storage.

    Byte views avoid requiring E8M0 copy kernels while preserving the caller's
    encoded values instead of converting them numerically. Mirrors the FA4 DSL
    ``_resolve_mxfp8_scales(canonical=True)`` behaviour.

    With ``allow_strided=True`` a byte view whose innermost pair axes are
    packed (``stride(-1) == 1`` and ``stride(-2) == size(-1) == 2``) and whose
    base pointer is 16-byte aligned is returned without a copy. That is the
    native direct-read contract: the kernel walks the strided token/head/batch
    axes itself. Any other layout still copies so the canonical path stays
    valid.
    """
    if not isinstance(scale, torch.Tensor):
        raise TypeError("MXFP8 dequant scales must be tensors")
    # Fast path for already-canonical uint8 storage: avoid two no-op dispatch
    # calls per scale on every forward (the common native MX caller shape).
    if scale.dtype == torch.uint8:
        view = scale
    else:
        view = scale.view(torch.uint8)
    if (
        allow_strided
        and view.dim() >= 2
        and view.size(-1) == 2
        and view.stride(-1) == 1
        and view.stride(-2) == 2
    ):
        if not view.numel() or view.data_ptr() % 16 == 0:
            return view
    if not view.is_contiguous():
        view = view.contiguous()
    if view.numel() and view.data_ptr() % 16:
        view = view.clone(memory_format=torch.contiguous_format)
    return view


def to_native_scale(scale, *, layout, role, copy=True):
    """Convert one public scale tensor to the native head-major layout.

    The native entry takes ``[B, H, S, G, 2]`` for dense Q/K and
    ``[B, H, P, Dv, 2]`` for dense V (``[T, H, G, 2]`` / ``[capacity, H, Dv, 2]``
    when packed). ``BSND`` needs a small permute; by default it is materialized
    with a copy because scales are only about 1/32 of the data volume.
    ``BNSD`` and ``TND`` are already head-major and are returned unchanged
    (zero copy). Paged KV scales are stored in the logical sequence layout, so
    they follow the dense rule of their layout.

    ``copy=False`` keeps the permuted ``BSND`` view as a strided byte tensor so
    the native host can read it in place through its direct-read stride plan.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if role not in ("q", "k", "v"):
        raise ValueError("role must be 'q', 'k' or 'v'")
    if not isinstance(scale, torch.Tensor):
        raise TypeError("MXFP8 dequant scales must be tensors")
    expected_dim = 4 if layout == "TND" else 5
    if scale.dim() != expected_dim:
        raise ValueError(f"{layout} {role} scales must be rank {expected_dim}")
    if layout != "BSND":
        return scale
    # View as uint8 before the layout copy: NPU has no float8_e8m0fnu copy
    # (AICPU Transpose rejects the dtype), while a byte view moves the exact
    # same bytes through the supported uint8 kernel.
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    viewed = scale.permute(0, 2, 1, *range(3, scale.dim()))
    return viewed.contiguous() if copy else viewed


def to_native_block_scales(scales, *, layout, v_head_dim=None):
    """Return ``(q, k, v)`` scale tensors in the native head-major layout.

    ``v_head_dim`` is the public (unpadded) V head dim. When it is given, the V
    scale is additionally padded on its column axis to the native ``DvPad =
    RoundUp(Dv, 16)`` with E8M0 ``1.0``, so the result is exactly what the
    kernel reads; an already 16-aligned ``v_head_dim`` keeps the zero-copy path.
    """
    require_mx_scale_tensors(scales)
    q, k, v = (
        to_native_scale(scale, layout=layout, role=role)
        for role, scale in zip(("q", "k", "v"), scales)
    )
    if v_head_dim is not None:
        v = pad_v_scale_columns(v, head_dim_v=v_head_dim)
    return q, k, v


# --- padding for head dims that are not 64-aligned -----------------------------


def pad_qk_scale_pairs(scale, *, head_dim, fill=E8M0_ONE):
    """Fill the E8M0 slots of a Q/K scale that only cover zero padding.

    A Q/K scale holds ``ceil(D / 64)`` pairs of 32-element groups. When ``D``
    is not a multiple of 32 the last used group is partial (its data is zero
    padded) and when ``ceil(D / 32)`` is odd the trailing slot of the last pair
    covers padding only; those slots are set to ``fill`` (E8M0 ``1.0``). The
    input is returned unchanged when it has no padding slot.
    """
    if not isinstance(scale, torch.Tensor):
        raise TypeError("MXFP8 dequant scales must be tensors")
    if scale.dim() < 2:
        raise ValueError("Q/K scales need at least the pair and group axes")
    used = scale_groups(head_dim)
    slots = scale.shape[-2] * scale.shape[-1]
    if used >= slots:
        return scale
    result = scale.view(torch.uint8).contiguous().clone()
    flat = result.reshape(*result.shape[:-2], slots)
    flat[..., used:] = fill
    return result


def pad_v_scale_groups(scale, *, seqlen, fill=E8M0_ONE):
    """Fill the key-axis E8M0 slots of a dense V scale that only cover padding.

    Dense V scales have shape ``[..., P, Dv, 2]`` where ``P = ceil(Sk / 64)``
    and the trailing ``2`` packs two 32-key groups. Slots at or beyond
    ``ceil(Sk / 32)`` cover padding only and are set to ``fill``. Packed TND V
    scales have no per-tensor key axis (every sequence starts a new group) and
    must not be passed here.
    """
    if not isinstance(scale, torch.Tensor):
        raise TypeError("MXFP8 dequant scales must be tensors")
    if scale.dim() < 3:
        raise ValueError("dense V scales need the key, head-dim and pair axes")
    used = scale_groups(seqlen)
    groups, pair = scale.shape[-3], scale.shape[-1]
    if used >= groups * pair:
        return scale
    result = scale.view(torch.uint8).contiguous().clone()
    # Slot ``p * pair + j`` covers keys ``[32 * slot, 32 * slot + 32)``, so the
    # padding slots are the trailing key groups plus (when ``used`` is not a
    # multiple of ``pair``) the trailing slots of one group row. Fill them with
    # slices instead of ``masked_fill_``: the NPU ``MaskedFill`` kernel has no
    # DT_UINT8 implementation, while a uint8 slice assignment works on both CPU
    # and NPU.
    full_rows, remainder = divmod(used, pair)
    padding_rows = full_rows + (1 if remainder else 0)
    if padding_rows < groups:
        result[..., padding_rows:, :, :] = fill
    if remainder:
        result[..., full_rows, :, remainder:] = fill
    return result


def pad_v_scale_columns(scale, *, head_dim_v, align=MX_V_COLUMN_ALIGN, fill=E8M0_ONE):
    """Pad the ``Dv`` axis of a V scale to the native ``DvPad`` with ``fill``.

    The kernel zero-pads ``V`` along ``Dv`` to ``DvPad = RoundUp(Dv, 16)``
    columns and reads the V scale with a ``2 * DvPad``-byte group-pair row, so
    the matching scale columns must exist and encode ``1.0`` (E8M0 ``127``); a
    scale that still had the public ``Dv`` extent would be read with an
    unaligned ``2 * Dv`` stride (design doc 10.2). ``align`` exists so M2 can
    raise the native alignment if hardware or blocking requires it without
    touching the public contract. The input itself is returned (zero copy) when
    ``head_dim_v`` is already aligned.
    """
    if not isinstance(scale, torch.Tensor):
        raise TypeError("MXFP8 dequant scales must be tensors")
    if scale.dim() < 2:
        raise ValueError("V scales need at least the head-dim and pair axes")
    if scale.shape[-2] != head_dim_v:
        raise ValueError(
            f"V scale head-dim axis is {scale.shape[-2]}, expected head_dim_v={head_dim_v}"
        )
    if head_dim_v % align == 0:
        return scale
    aligned = -(-head_dim_v // align) * align
    result = scale.view(torch.uint8).contiguous()
    tail_shape = list(result.shape)
    tail_shape[-2] = aligned - head_dim_v
    tail = torch.full(tail_shape, fill, dtype=result.dtype, device=result.device)
    return torch.cat((result, tail), dim=-2)
