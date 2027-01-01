# Copyright (c) 2023, Tri Dao.
# Modified by Minghua Shen, 2026.

import weakref
from typing import Any, Callable, Optional, Tuple

import torch
from torch.utils import _python_dispatch

from flash_attn_npu_common.mxfp8_utils import (
    expected_paged_logical_scale_shapes as _expected_paged_logical_scale_shapes,
)
from flash_attn_npu_common.scales import (
    MX_PAIR as _MX_PAIR,
    BlockScales as BlockScales,
    TensorwiseScales as TensorwiseScales,
    canonicalize_scale as _canonicalize_scale,
    expected_block_scale_shapes as _expected_block_scale_shapes,
    pad_qk_scale_pairs as _pad_qk_scale_pairs,
    pad_v_scale_groups as _pad_v_scale_groups,
    require_fp8_qkv as _require_fp8_qkv,
    require_inference_only as _require_inference_only,
    require_mx_scale_tensors as _require_mx_scale_tensors,
    require_supported_head_dims as _require_supported_head_dims,
    scale_pairs as _scale_pairs,
    to_native_scale as _to_native_scale,
)

from .catlass_dsl import utils as _catlass_utils

# isort: off
import flash_attn_npu_4_950
# isort: on


if torch.__version__ >= "2.4.0":
    _torch_custom_op_wrapper = torch.library.custom_op
    _torch_register_fake_wrapper = torch.library.register_fake
else:

    def _noop_custom_op_wrapper(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def _noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    _torch_custom_op_wrapper = _noop_custom_op_wrapper
    _torch_register_fake_wrapper = _noop_register_fake_wrapper


_LAYOUT_TND = 0
_LAYOUT_BSND = 1
_LAYOUT_BNSD = 2


# ─── tri-state quantization mode (csrc/ascend950/common/quant_mode.hpp) ───
# The Q/K/V dtype alone must never select the schedule: native MXFP8 stores
# float8_e4m3fn data exactly like tensorwise FP8. The *scale kind* does.
_QUANT_MODE_NONE = 0
_QUANT_MODE_TENSORWISE_FP8 = 1
_QUANT_MODE_MXFP8 = 2


def _is_e8m0_scale(scale):
    """True for an E8M0 block-scale tensor (uint8 bytes or float8_e8m0fnu)."""
    if scale is None:
        return False
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    return scale.dtype == torch.uint8 or (e8m0 is not None and scale.dtype == e8m0)


def _quant_mode(
    q,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    mx_scale_q=None,
    mx_scale_k=None,
    mx_scale_v=None,
):
    """Return the wire quantization mode for this call.

    E8M0 bytes on either the native ``mx_scale_*`` slots or the descale slots
    select native MXFP8; otherwise FP8 data means tensorwise FP8 and anything
    else is unquantized.
    """
    if any(x is not None for x in (mx_scale_q, mx_scale_k, mx_scale_v)):
        return _QUANT_MODE_MXFP8
    if any(_is_e8m0_scale(x) for x in (q_descale, k_descale, v_descale)):
        return _QUANT_MODE_MXFP8
    return _QUANT_MODE_TENSORWISE_FP8 if q.dtype == torch.float8_e4m3fn else _QUANT_MODE_NONE


def _backward_head_dims(qk_dim, v_dim):
    """Round asymmetric backward inputs up to an implemented head-dim bucket."""
    if not 0 < v_dim < qk_dim <= 512:
        return qk_dim, v_dim
    qk_bucket = ((qk_dim + 63) // 64) * 64
    v_bucket = 128 if qk_bucket == 192 and v_dim <= 128 else qk_bucket
    return qk_bucket, v_bucket


def _maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _full_contiguous(x):
    """Linear GM operands (backward tensors and descales) need full contiguity;
    ``_maybe_contiguous`` only guarantees stride(-1) == 1, which
    permuted last-dim-minor views also satisfy."""
    return x.contiguous() if x is not None and not x.is_contiguous() else x


def _window_to_npu(window_size: Optional[int]) -> int:
    return -1 if window_size is None else int(window_size)


def _transposed_bnsd_view(t):
    """``t.transpose(1, 2)`` if ``t`` is packed BNSD storage seen as a BSND view, else ``None``."""
    if t is None or t.dim() != 4:
        return None
    _, n1, _, n3 = t.shape
    if t.stride(3) == 1 and t.stride(1) == n3 and t.stride(2) == n1 * n3:
        return t.transpose(1, 2)
    return None


def _detect_layout(q, k, v, page_table, cu_seqlens_k):
    """Return ``(layout, q, k, v, out_transposed)``: the layout code shared with the C++
    host, the operands to hand the kernel, and whether ``out`` must be transposed back to
    match the shape of the query the caller passed in.

    Only a stride match selects BNSD; otherwise rank-4 operands are read as BSND. Paged and
    cu-packed (TND) Q/K/V are never BNSD.
    """
    if k is not None and v is not None and v.dim() != k.dim():
        raise RuntimeError(
            "flash_attn_npu_3_950: key and value must have the same rank for layout detection"
        )

    if q.dim() != 4 or k.dim() != 4 or page_table is not None or cu_seqlens_k is not None:
        return _LAYOUT_BSND, q, k, v, False

    q_bnsd = _transposed_bnsd_view(q)
    k_bnsd = _transposed_bnsd_view(k)
    v_bnsd = _transposed_bnsd_view(v)
    # A singleton sequence/head axis has identical BSND and BNSD storage.
    # Let a non-degenerate FP8 operand anchor layout detection for MQA and Q=1.
    if q.dtype == torch.float8_e4m3fn and any(x is not None for x in (q_bnsd, k_bnsd, v_bnsd)):
        if q_bnsd is None and q.is_contiguous() and (q.shape[1] == 1 or q.shape[2] == 1):
            q_bnsd = q.transpose(1, 2)
        if k_bnsd is None and k.is_contiguous() and (k.shape[1] == 1 or k.shape[2] == 1):
            k_bnsd = k.transpose(1, 2)
        if v_bnsd is None and v.is_contiguous() and (v.shape[1] == 1 or v.shape[2] == 1):
            v_bnsd = v.transpose(1, 2)
    if q_bnsd is not None and k_bnsd is not None and v_bnsd is not None:
        return _LAYOUT_BNSD, q_bnsd, k_bnsd, v_bnsd, True

    return _LAYOUT_BSND, q, k, v, False


# Ascend950 FA4 metadata contains only serialized FAInferStaticTilingData. Keep
# this in sync with fa_metadata::MetadataBytes(false) in
# csrc/ascend950/flash_attn_npu_4/fa_metadata_args.h.  Unlike the FA3
# metadata, its size does not depend on the input sequence lengths or mask.
_SCHEDULER_METADATA_TILING_BYTES = 5976


def _paged_kv_inner_layout(x):
    """Return the packed inner layout of a logical [page, token, head, dim] cache."""
    if x is None or x.dim() != 4:
        return None
    page_size, num_heads, head_dim = x.shape[1:]
    if x.stride(1) == num_heads * head_dim and x.stride(2) == head_dim and x.stride(3) == 1:
        return "BBND"
    if x.stride(1) == head_dim and x.stride(2) == page_size * head_dim and x.stride(3) == 1:
        return "BNBD"
    return None


def _prepare_forward_qkv(q, k, v, page_table, *, append_kv, native_mx=False):
    """Apply the same forward stride policy as FA4 and FIA.

    Dense operands use fixed packed kernel strides and are materialized. Paged
    K/V remain zero-copy when both caches have the same packed BBND or BNBD
    inner layout; dimension 0 may still be strided. Other paged views fall
    back to packed BBND storage. FP8 caches always use packed BBND storage.

    Append-KV is the exception: replacing a cache with a temporary contiguous
    copy would lose the API's in-place cache update, so an unsupported cache
    view is rejected instead of copied.

    ``native_mx`` selects the native MXFP8 host, which canonicalizes K/V itself
    and reads paged caches through the logical ``[page, token, head, dim]``
    view, so no forced contiguous copy is made here (design doc 10.2: paged
    non-contiguous K/V views are accepted for MX only).
    """
    q = q.contiguous()
    if native_mx:
        return q, k, v
    # The FP8 kernel still uses packed page addressing.
    if page_table is None or q.dtype == torch.float8_e4m3fn:
        if append_kv and (not k.is_contiguous() or not v.is_contiguous()):
            raise RuntimeError(
                "FA3 append-KV requires contiguous dense K/V caches because the caches are updated in place"
            )
        return q, k.contiguous(), v.contiguous()

    key_layout = _paged_kv_inner_layout(k)
    value_layout = _paged_kv_inner_layout(v)
    if key_layout is not None and key_layout == value_layout:
        return q, k, v
    if append_kv:
        raise RuntimeError(
            "FA3 append-KV requires paged K/V caches with the same packed BBND or BNBD inner layout"
        )
    return q, k.contiguous(), v.contiguous()


_MX_LAYOUT_NAMES = {
    _LAYOUT_TND: "TND",
    _LAYOUT_BSND: "BSND",
    _LAYOUT_BNSD: "BNSD",
}


def _to_native_mx_scales(
    q, k, v, *, layout, page_table, mx_scale_q, mx_scale_k, mx_scale_v, cu_seqlens_q=None
):
    """Convert public E8M0 block scales into the native head-major MX form.

    The native MX host walks contiguous uint8 buffers shaped
    ``[B, H, S, G, 2]`` (Q/K), ``[T, H, G, 2]`` (packed TND Q/K) and
    ``[B, H, P, Dv, 2]`` / ``[capacity, H, Dv, 2]`` (V), so the public
    ``BlockScales`` layout is permuted here (``BSND`` only; ``BNSD`` and
    ``TND`` are already head-major). Padding-only E8M0 slots are filled with
    ``1.0`` so a caller-supplied ``NaN`` byte can never reach the zero-padded
    data, while the V column padding to ``DvPad`` stays in C++ (the host
    accepts either ``Dv`` or ``DvPad`` columns and zero-fills the canonical
    tail itself).

    Paged K/V scales follow the logical sequence layout of
    :mod:`flash_attn_npu_common.mxfp8_utils` and are independent of
    ``page_table``: the data is gathered by the host, the scales are not.
    Paged K/V scale caches are always logical BSND, including when the query
    is packed TND, so their batch size comes from ``cu_seqlens_q``.
    """
    name = _MX_LAYOUT_NAMES.get(layout)
    if name is None:
        raise ValueError(f"950 backend (v4) received an unsupported layout code ({layout})")
    if page_table is not None and name == "BNSD":
        # Match the BF16 FA4 950 host: same RuntimeError and exact same text
        # (design doc 10.9: paged+BNSD stays rejected, no mode-specific class).
        raise RuntimeError(
            "950 backend (v4) BNSD layout requires rank-4, non-paged key/value tensors with "
            "the same (B, H, S, D) layout as the query"
        )
    is_varlen_q = cu_seqlens_q is not None
    if (name == "TND") != is_varlen_q:
        raise ValueError(
            "950 backend (v4) layout code conflicts with cu_seqlens_q: TND requires it, "
            "BSND and BNSD forbid it"
        )
    if name == "TND":
        if q.dim() != 3:
            raise ValueError("query must be rank 3 in TND layout")
        expected_kv_dim = 3 if page_table is None else 4
    else:
        if q.dim() != 4:
            raise ValueError("query must be rank 4 in BSND layout")
        expected_kv_dim = 4
    if k.dim() != expected_kv_dim or v.dim() != expected_kv_dim:
        raise ValueError(f"key and value must both be rank {expected_kv_dim}")
    _require_fp8_qkv(q, k, v)
    _require_mx_scale_tensors((mx_scale_q, mx_scale_k, mx_scale_v), device=q.device)
    _require_inference_only(q, k, v, mx_scale_q, mx_scale_k, mx_scale_v)
    dqk, dv = q.shape[-1], v.shape[-1]
    _require_supported_head_dims(dqk, dv)

    kv_scale_layout = name
    v_pad_groups = True
    if page_table is None:
        if name == "TND":
            expected_q, expected_k, expected_v = _expected_block_scale_shapes(q, k, v, layout="TND")
            kv_capacity = mx_scale_k.shape[1]
            v_pad_groups = False
        else:
            expected = _expected_block_scale_shapes(q, k, v, layout=name)
            kv_capacity = mx_scale_k.shape[1] if name == "BSND" else mx_scale_k.shape[2]
    else:
        # Paged K/V are [page, token, head, dim]; the scale caches stay in the
        # logical sequence layout (always BSND for MX), so the capacity comes
        # from the K scale and the batch comes from the query layout.
        if name == "TND":
            batch = cu_seqlens_q.numel() - 1
        else:
            batch = q.shape[0]
        kv_capacity = mx_scale_k.shape[1]
        expected_k, expected_v = _expected_paged_logical_scale_shapes(
            batch, kv_capacity, k.shape[2], dqk, dv, layout="BSND"
        )
        q_shape = (
            (q.shape[0], q.shape[1], _scale_pairs(dqk), _MX_PAIR)
            if name == "TND"
            else (q.shape[0], q.shape[1], q.shape[2], _scale_pairs(dqk), _MX_PAIR)
        )
        expected = (q_shape, expected_k, expected_v)
        kv_scale_layout = "BSND"

    if name == "TND" and page_table is None:
        for scale, want, role in zip(
            (mx_scale_q, mx_scale_k), (expected_q, expected_k), ("q", "k")
        ):
            if tuple(scale.shape) != tuple(want):
                raise ValueError(
                    f"native MXFP8 {role} scale shape must be {tuple(want)}, got {tuple(scale.shape)}"
                )
        v_shape = tuple(mx_scale_v.shape)
        want_v = tuple(expected_v)
        if len(v_shape) != 4 or v_shape[1:] != want_v[1:] or v_shape[0] < want_v[0]:
            raise ValueError(
                f"native MXFP8 v scale shape must be [capacity>= {want_v[0]}, {want_v[1]}, "
                f"{want_v[2]}, 2] with any capacity >= {want_v[0]} covering the packed keys, "
                f"got {v_shape}"
            )
    else:
        for scale, want, role in zip(
            (mx_scale_q, mx_scale_k, mx_scale_v), expected, ("q", "k", "v")
        ):
            if tuple(scale.shape) != tuple(want):
                raise ValueError(
                    f"native MXFP8 {role} scale shape must be {tuple(want)}, got {tuple(scale.shape)}"
                )

    q_native = _canonicalize_scale(
        _pad_qk_scale_pairs(
            _to_native_scale(mx_scale_q, layout=name, role="q", copy=False), head_dim=dqk
        ),
        allow_strided=True,
    )
    k_native = _canonicalize_scale(
        _pad_qk_scale_pairs(
            _to_native_scale(mx_scale_k, layout=kv_scale_layout, role="k", copy=False),
            head_dim=dqk,
        ),
        allow_strided=True,
    )
    v_scale_native = _to_native_scale(mx_scale_v, layout=kv_scale_layout, role="v", copy=False)
    if v_pad_groups:
        v_scale_native = _pad_v_scale_groups(v_scale_native, seqlen=kv_capacity)
    v_native = _canonicalize_scale(v_scale_native, allow_strided=True)
    return q_native, k_native, v_native


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950::_get_scheduler_metadata",
    mutates_args=(),
    device_types="npu",
)
def _get_scheduler_metadata_op(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    seqused_q: Optional[torch.Tensor] = None,
    quant_mode: int = 0,
    cu_seqlens_k: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Keep the raw pybind call behind a torch.library op.  Calling a pybind
    # function directly from a torch.compile graph is treated as an opaque
    # Python/C++ builtin and causes a Dynamo graph break.
    return flash_attn_npu_4_950.get_scheduler_metadata(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        num_heads_q,
        num_heads_kv,
        headdim,
        headdim_v,
        cache_seqlens,
        cu_seqlens_q,
        causal,
        window_size_left,
        window_size_right,
        num_splits,
        pack_gqa,
        sm_margin,
        seqused_q,
        quant_mode,
        cu_seqlens_k=cu_seqlens_k,
    )


@_torch_register_fake_wrapper("flash_attn_npu_4_950::_get_scheduler_metadata")
def _get_scheduler_metadata_fake(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    seqused_q: Optional[torch.Tensor] = None,
    quant_mode: int = 0,
    cu_seqlens_k: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # The metadata is an opaque byte buffer during tracing.  Ascend950 FA4
    # serializes one fixed-size FAInferStaticTilingData object, so returning
    # a static shape lets Dynamo keep the custom op in the graph.
    kv_lengths = cache_seqlens if cache_seqlens is not None else cu_seqlens_k
    if kv_lengths is None:
        raise ValueError("cache_seqlens or cu_seqlens_k is required")
    return torch.empty(
        (_SCHEDULER_METADATA_TILING_BYTES,),
        dtype=torch.uint8,
        device=kv_lengths.device,
    )


# Host-side record of the quantMode every scheduler_metadata was built for.
#
# Design doc 10.5 decision 6 requires the host to reject a metadata reused
# across quantization modes. The recorded mode lives in the device tensor, and
# reading a device value on the host is illegal while the stream is capturing
# (aclrtMemcpy 107030), so the mode is remembered here at build time. That keeps
# the rejection enforceable inside an NPUGraph capture, where the C++ check has
# to skip the device read.
_METADATA_MODES = {}


def _record_metadata_mode(metadata, quant_mode):
    """Remember the quantization mode a metadata tensor was built for."""
    if metadata is None:
        return
    if len(_METADATA_MODES) > 256:
        for key in [k for k, (ref, _) in _METADATA_MODES.items() if ref() is None]:
            del _METADATA_MODES[key]
    _METADATA_MODES[metadata.data_ptr()] = (weakref.ref(metadata), int(quant_mode))


def _check_metadata_mode(metadata, quant_mode):
    """Reject a scheduler_metadata built for another quantization mode."""
    if metadata is None:
        return
    entry = _METADATA_MODES.get(metadata.data_ptr())
    if entry is not None:
        ref, recorded = entry
        if ref() is metadata:
            if recorded != quant_mode:
                raise RuntimeError(
                    f"scheduler_metadata was built for quantMode={recorded} but this forward "
                    f"runs quantMode={quant_mode}: the two schedules are not interchangeable "
                    "(design doc 10.5 decision 6)"
                )
            return
        del _METADATA_MODES[metadata.data_ptr()]
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError(
            "scheduler_metadata was not produced by get_scheduler_metadata, so its recorded "
            "quantMode cannot be verified while the current stream is capturing "
            "(design doc 10.5 decision 6)"
        )


def get_scheduler_metadata(
    max_seqlen_q,
    max_seqlen_k,
    nheads,
    nheads_kv,
    headdim,
    num_splits,
    headdim_v=None,
    pack_gqa=None,
    causal=False,
    window_size_left=None,
    window_size_right=None,
    seqlen_k_new=0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqlen_k_per_split: Optional[int] = None,
    _arch: Optional[int] = None,
    qkv_dtype: Optional[torch.dtype] = None,
    quant_mode: Optional[int] = None,
):
    """Precompute Ascend 950 FA4 metadata using the Tri Dao FA4 signature.

    Ascend FA4 does not support KV updates, padded BSND Q lengths, left padding, or
    fixed split lengths. Those Tri Dao parameters remain as compatibility
    placeholders and must retain their default unsupported values.
    """
    if seqlen_k_new != 0:
        raise ValueError("Ascend 950 FA4 does not support seqlen_k_new")
    if cu_seqlens_k_new is not None:
        raise ValueError("Ascend 950 FA4 does not support cu_seqlens_k_new")
    if leftpad_k is not None:
        raise ValueError("Ascend 950 FA4 does not support leftpad_k")
    if seqlen_k_per_split is not None:
        raise ValueError("Ascend 950 FA4 does not support seqlen_k_per_split")
    if _arch is not None:
        raise ValueError("Ascend 950 FA4 does not accept _arch")
    if cu_seqlens_q is not None:
        cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
    if seqused_q is not None:
        seqused_q = _maybe_contiguous(seqused_q)
    if seqused_k is not None:
        batch_size = seqused_k.numel()
    elif cu_seqlens_k is not None:
        batch_size = cu_seqlens_k.numel() - 1
    else:
        raise ValueError("seqused_k or cu_seqlens_k is required")
    if cu_seqlens_q is not None and cu_seqlens_q.numel() != batch_size + 1:
        raise ValueError("cu_seqlens_q batch size does not match seqused_k")
    if seqused_q is not None and seqused_q.numel() != batch_size:
        raise ValueError("seqused_q batch size does not match seqused_k")
    if headdim_v is None:
        headdim_v = headdim
    if window_size_left is None:
        window_size_left = -1
    if window_size_right is None:
        window_size_right = -1
    if pack_gqa is not None and pack_gqa:
        raise ValueError("Ascend 950 FA4 does not support pack_gqa=True")
    recorded_mode = (
        (_QUANT_MODE_TENSORWISE_FP8 if qkv_dtype == torch.float8_e4m3fn else _QUANT_MODE_NONE)
        if quant_mode is None
        else quant_mode
    )
    metadata = _get_scheduler_metadata_op(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        nheads,
        nheads_kv,
        headdim,
        headdim_v,
        seqused_k,
        cu_seqlens_q,
        causal,
        window_size_left,
        window_size_right,
        num_splits,
        pack_gqa,
        0,
        seqused_q,
        recorded_mode,
        cu_seqlens_k=cu_seqlens_k,
    )
    _record_metadata_mode(metadata, recorded_mode)
    return metadata


def _flash_attn_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    layout: int = _LAYOUT_BSND,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    build_scheduler_metadata: bool = False,
    mx_scale_q: Optional[torch.Tensor] = None,
    mx_scale_k: Optional[torch.Tensor] = None,
    mx_scale_v: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if qv is not None:
        raise NotImplementedError("Ascend950 FA4 forward does not support qv")
    quant_mode = _quant_mode(q, q_descale, k_descale, v_descale, mx_scale_q, mx_scale_k, mx_scale_v)
    _check_metadata_mode(scheduler_metadata, quant_mode)
    native_mx = quant_mode == _QUANT_MODE_MXFP8
    q, k, v = _prepare_forward_qkv(q, k, v, page_table, append_kv=False, native_mx=native_mx)
    cu_seqlens_q, cu_seqlens_k = (_maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k))
    seqused_q, seqused_k = (_maybe_contiguous(x) for x in (seqused_q, seqused_k))
    # Native MX validates page_table contiguity in C++ exactly like BF16; do not
    # silently canonicalize a non-contiguous table on the MX route.
    page_table = page_table if native_mx else _maybe_contiguous(page_table)
    q_descale, k_descale, v_descale = (
        _full_contiguous(x) for x in (q_descale, k_descale, v_descale)
    )
    if native_mx:
        # E8M0 block scales may arrive on either slot; move them onto the native
        # mx_scale_* slots (the C++ host rejects both at once) and hand the host
        # the contiguous head-major buffers it walks. Column padding of the V
        # scale stays in C++, which owns the canonical buffers.
        if mx_scale_q is None:
            mx_scale_q, q_descale = q_descale, None
        if mx_scale_k is None:
            mx_scale_k, k_descale = k_descale, None
        if mx_scale_v is None:
            mx_scale_v, v_descale = v_descale, None
        mx_scale_q, mx_scale_k, mx_scale_v = _to_native_mx_scales(
            q,
            k,
            v,
            layout=layout,
            page_table=page_table,
            mx_scale_q=mx_scale_q,
            mx_scale_k=mx_scale_k,
            mx_scale_v=mx_scale_v,
            cu_seqlens_q=cu_seqlens_q,
        )

    out_t, softmax_lse = flash_attn_npu_4_950.fwd(
        q,
        k,
        v,
        qv,
        out_,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_k,
        page_table,
        gather_kv_indices,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        num_splits,
        pack_gqa,
        learnable_sink,
        return_lse,
        scheduler_metadata,
        layout,
        q_descale,
        k_descale,
        v_descale,
        build_scheduler_metadata=build_scheduler_metadata,
        mx_scale_q=mx_scale_q,
        mx_scale_k=mx_scale_k,
        mx_scale_v=mx_scale_v,
    )

    return out_t, softmax_lse


_flash_attn_forward = _torch_custom_op_wrapper(
    "flash_attn_npu_4_C::_flash_attn_forward", mutates_args=(), device_types="npu"
)(_flash_attn_forward_impl)


def _can_use_eager_impl(tensors, *, require_no_grad=True):
    # Tracing, transforms and tensor overrides use the registered operators.
    if torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.jit.is_scripting():
        return False
    in_dispatch_mode = getattr(_python_dispatch, "is_in_torch_dispatch_mode", None)
    if (
        in_dispatch_mode is None
        or in_dispatch_mode()
        or torch.overrides._get_current_function_mode() is not None
    ):
        return False
    if (
        torch._C._are_functorch_transforms_active()
        or torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Functionalize)
    ):
        return False
    return all(
        t is None or (type(t) is torch.Tensor and (not require_no_grad or not t.requires_grad))
        for t in tensors
    )


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950_C::_flash_attn_backward_op",
    mutates_args=("dq", "dk", "dv"),
    device_types="npu",
)
def _flash_attn_backward_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    deterministic: bool,
) -> torch.Tensor:
    # Same storage detection as forward; retain logical BSND shapes for host/output.
    if cu_seqlens_q is not None:
        layout = _LAYOUT_TND
    else:
        layout = _detect_layout(q, k, v, None, cu_seqlens_k)[0]

    dout, q, k, v, out = [x.contiguous() if x.stride(-1) != 1 else x for x in (dout, q, k, v, out)]
    softmax_lse = softmax_lse.contiguous()
    _dq, _dk, _dv, softmax_d = flash_attn_npu_4_950.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        0,  # sm_margin
        layout,
    )
    return softmax_d


@_torch_register_fake_wrapper("flash_attn_npu_4_950_C::_flash_attn_backward_op")
def _flash_attn_backward_op_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    deterministic: bool,
) -> torch.Tensor:
    """Metadata-only fake for V4 A2 backward_op. Returns softmax_d; mutates dq/dk/dv."""
    is_varlen_q = cu_seqlens_q is not None
    if is_varlen_q:
        batch_size = cu_seqlens_q.shape[0] - 1
        nheads = q.shape[1]
        # Real mha_bwd always allocates (batch, nheads, max_seqlen_q).
        seqlen_q = max_seqlen_q
    else:
        batch_size = q.shape[0]
        nheads = q.shape[2]
        seqlen_q = q.shape[1]

    softmax_d = torch.empty((batch_size, nheads, seqlen_q), dtype=torch.float32, device=q.device)
    return softmax_d


def _flash_attn_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: float = 0.0,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    dlse: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[Any] = None,
    qv: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    pack_gqa: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dlse

    assert score_mod is None, "flash_attn_npu_v4 950 bwd does not support score_mod"
    assert score_mod_bwd is None, "flash_attn_npu_v4 950 bwd does not support score_mod_bwd"
    assert mask_mod is None, "flash_attn_npu_v4 950 bwd does not support mask_mod"
    assert aux_tensors is None, "flash_attn_npu_v4 950 bwd does not support aux_tensors"
    assert aux_scalars is None, "flash_attn_npu_v4 950 bwd does not support aux_scalars"
    assert block_sparse_tensors is None, (
        "flash_attn_npu_v4 950 bwd does not support block_sparse_tensors"
    )
    assert not pack_gqa, "flash_attn_npu_v4 950 bwd does not support pack_gqa=True"
    assert qv is None, "flash_attn_npu_v4 950 bwd does not support qv"
    assert page_table is None, "flash_attn_npu_v4 950 bwd does not support page_table"
    assert gather_kv_indices is None, "flash_attn_npu_v4 950 bwd does not support gather_kv_indices"
    assert learnable_sink is None, "flash_attn_npu_v4 950 bwd does not support learnable_sink"

    # Keep logical BSND/TND shapes, including views backed by BNSD storage.
    # Layout detection and strided input addressing are handled by the backend.
    if dq is None:
        dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if dk is None:
        dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if dv is None:
        dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    seqused_q_c = _full_contiguous(seqused_q) if seqused_q is not None else None
    seqused_k_c = _full_contiguous(seqused_k) if seqused_k is not None else None

    qk_head_dim, v_head_dim = q.shape[-1], v.shape[-1]
    qk_bucket, v_bucket = _backward_head_dims(qk_head_dim, v_head_dim)
    if (qk_bucket, v_bucket) == (192, 128) and deterministic and cu_seqlens_q is None:
        raise ValueError("flash_attn_npu_v4 950 MLA backward with deterministic=True requires TND")
    pad_heads = (qk_bucket, v_bucket) != (qk_head_dim, v_head_dim)
    if pad_heads:
        if softmax_scale is None:
            softmax_scale = qk_head_dim ** (-0.5)
        q_kernel, k_kernel = [
            torch.nn.functional.pad(x, (0, qk_bucket - qk_head_dim))
            if qk_bucket != qk_head_dim
            else x
            for x in (q, k)
        ]
        v_kernel, out_kernel, dout_kernel = [
            torch.nn.functional.pad(x, (0, v_bucket - v_head_dim)) if v_bucket != v_head_dim else x
            for x in (v, out, dout)
        ]
        dq_kernel = torch.empty(q_kernel.shape, dtype=q.dtype, device=q.device)
        dk_kernel = torch.empty(k_kernel.shape, dtype=k.dtype, device=k.device)
        dv_kernel = torch.empty(v_kernel.shape, dtype=v.dtype, device=v.device)
    else:
        q_kernel, k_kernel, v_kernel, out_kernel, dout_kernel = q, k, v, out, dout
        dq_kernel, dk_kernel, dv_kernel = dq, dk, dv

    _flash_attn_backward_op(
        dout_kernel,
        q_kernel,
        k_kernel,
        v_kernel,
        out_kernel,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q_c,
        seqused_k_c,
        max_seqlen_q,
        max_seqlen_k,
        dq_kernel,
        dk_kernel,
        dv_kernel,
        softmax_scale,
        causal,
        _window_to_npu(window_size_left),
        _window_to_npu(window_size_right),
        softcap,
        deterministic,
    )
    if pad_heads:
        dq.copy_(dq_kernel[..., :qk_head_dim])
        dk.copy_(dk_kernel[..., :qk_head_dim])
        dv.copy_(dv_kernel[..., :v_head_dim])

    return dq, dk, dv


_flash_attn_bwd = _flash_attn_backward


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        qv=None,
        gather_kv_indices=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        learnable_sink=None,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=None,
        aux_tensors=None,
        aux_scalars=None,
        block_sparse_tensors=None,
        block_sparse_tensors_bwd=None,
        return_lse=False,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mx_scale_q=None,
        mx_scale_k=None,
        mx_scale_v=None,
    ):
        assert k.stride(-1) == 1, "k must have contiguous last dimension"
        assert v.stride(-1) == 1, "v must have contiguous last dimension"

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        # The fixed-length interface leaves scheduler metadata unset so the C++
        # host tiler selects the schedule. Building metadata on every forward
        # (as the Ascend910 dense path does) costs an extra AI CPU launch, so
        # metadata stays opt-in through the varlen interface.
        batch_size = q.shape[0]
        seqlen_k = k.shape[1]

        q_in, k_in, v_in = q, k, v
        native_mx = (
            _quant_mode(q_in, q_descale, k_descale, v_descale, mx_scale_q, mx_scale_k, mx_scale_v)
            == _QUANT_MODE_MXFP8
        )
        layout, q, k, v, out_transposed = _detect_layout(q, k, v, None, None)
        if layout == _LAYOUT_BNSD and native_mx:
            # `_detect_layout` handed the kernel transposed (BNSD-logical) views
            # of BSND-shaped operands. Native MX scales follow the caller's
            # logical operand shape, so convert them to the native head-major
            # form here; `_flash_attn_forward` then revalidates them against the
            # BNSD layout it sees and the conversion is a no-op.
            if mx_scale_q is None:
                mx_scale_q, q_descale = q_descale, None
            if mx_scale_k is None:
                mx_scale_k, k_descale = k_descale, None
            if mx_scale_v is None:
                mx_scale_v, v_descale = v_descale, None
            mx_scale_q, mx_scale_k, mx_scale_v = _to_native_mx_scales(
                q_in,
                k_in,
                v_in,
                layout=_LAYOUT_BSND,
                page_table=None,
                mx_scale_q=mx_scale_q,
                mx_scale_k=mx_scale_k,
                mx_scale_v=mx_scale_v,
            )

        # Native MXFP8 dense calls derive the KV extent from the allocated
        # operands on the host (no synthetic length tensor or D2H read).
        seqused_k = (
            None
            if native_mx
            else torch.full(
                (batch_size,),
                seqlen_k,
                dtype=torch.int32,
                device=q.device,
            )
        )

        forward = _flash_attn_forward
        if native_mx and _can_use_eager_impl(
            (
                q,
                k,
                v,
                qv,
                gather_kv_indices,
                seqused_k,
                learnable_sink,
                mx_scale_q,
                mx_scale_k,
                mx_scale_v,
            )
        ):
            forward = _flash_attn_forward_impl
        out, softmax_lse = forward(
            q,
            k,
            v,
            qv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            seqused_k,
            gather_kv_indices,
            None,
            softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            True,
            None,  # scheduler_metadata: host tiling instead of a metadata launch
            layout,
            q_descale,
            k_descale,
            v_descale,
            mx_scale_q=mx_scale_q,
            mx_scale_k=mx_scale_k,
            mx_scale_v=mx_scale_v,
        )

        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.pack_gqa = pack_gqa
        ctx.qv = qv
        ctx.gather_kv_indices = gather_kv_indices
        ctx.learnable_sink = learnable_sink
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.block_sparse_tensors = block_sparse_tensors
        ctx.aux_tensors = aux_tensors
        ctx.aux_scalars = aux_scalars

        if return_lse:
            return out, softmax_lse
        return out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        win_l, win_r = ctx.window_size
        if win_l is not None and win_l < 0:
            win_l = None
        if win_r is not None and win_r < 0:
            win_r = None

        dq, dk, dv = _flash_attn_backward(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            softcap=ctx.softcap,
            window_size_left=win_l,
            window_size_right=win_r,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=None,
            max_seqlen_k=None,
            deterministic=ctx.deterministic,
            pack_gqa=bool(ctx.pack_gqa) if ctx.pack_gqa is not None else False,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=ctx.aux_tensors,
            aux_scalars=ctx.aux_scalars,
            block_sparse_tensors=ctx.block_sparse_tensors,
            qv=ctx.qv,
            page_table=None,
            gather_kv_indices=ctx.gather_kv_indices,
            learnable_sink=ctx.learnable_sink,
        )
        return (
            dq,
            dk,
            dv,
            None,  # qv
            None,  # gather_kv_indices
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            None,  # learnable_sink
            None,  # softcap
            None,  # num_splits
            None,  # pack_gqa
            None,  # deterministic
            None,  # score_mod
            None,  # score_mod_bwd
            None,  # mask_mod
            None,  # aux_tensors
            None,  # aux_scalars
            None,  # block_sparse_tensors
            None,  # block_sparse_tensors_bwd
            None,  # return_lse
            None,  # q_descale
            None,  # k_descale
            None,  # v_descale
            None,  # mx_scale_q
            None,  # mx_scale_k
            None,  # mx_scale_v
        )


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        qv=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        min_seqlen_k=None,
        seqused_q=None,
        seqused_k=None,
        gather_kv_indices=None,
        page_table=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        learnable_sink=None,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=None,
        block_sparse_tensors=None,
        aux_tensors=None,
        aux_scalars=None,
        return_lse=False,
        scheduler_metadata=None,
        disable_scheduler_metadata=False,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mx_scale_q=None,
        mx_scale_k=None,
        mx_scale_v=None,
    ):
        assert k.stride(-1) == 1, "k must have contiguous last dimension"
        assert v.stride(-1) == 1, "v must have contiguous last dimension"
        # BNSD is not a varlen layout, so this path only picks TND or BSND.
        layout = _LAYOUT_TND if cu_seqlens_q is not None else _LAYOUT_BSND

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        if seqused_k is not None and isinstance(seqused_k, int):
            batch_size = cu_seqlens_q.numel() - 1 if cu_seqlens_q is not None else q.shape[0]
            seqused_k = torch.full((batch_size,), seqused_k, dtype=torch.int32, device=k.device)
        seqused_q = _maybe_contiguous(seqused_q)
        seqused_k = _maybe_contiguous(seqused_k)

        native_mx = _quant_mode(
            q, q_descale, k_descale, v_descale, mx_scale_q, mx_scale_k, mx_scale_v
        ) == (_QUANT_MODE_MXFP8)
        auto_metadata_requested = (
            scheduler_metadata is None
            and not disable_scheduler_metadata
            and (seqused_k is not None or cu_seqlens_k is not None)
        )
        # Native MXFP8 self-schedules from the host plan, so the AICPU metadata
        # launch is pure per-call overhead on that route. Explicit metadata
        # still takes the supplied-metadata provenance path below.
        build_scheduler_metadata = auto_metadata_requested and not native_mx
        # The forward launch normalizes the SWA window against max_seqlen_k. A
        # declared bound can be looser than the actual lengths (paged KV: the
        # page capacity), so when the caller does not pin it, use the actual
        # max KV length for both the metadata and the forward launch. Otherwise
        # a finite window that covers the real lengths but not the capacity
        # fails to collapse and produces the wrong mask. Under graph capture a
        # host read of the device lengths is illegal; the native MXFP8 host
        # derives its capture bounds from the static tensor shapes instead,
        # and BF16 keeps its existing explicit-bound requirement for capture.
        fwd_max_seqlen_k = max_seqlen_k
        if (
            auto_metadata_requested
            and max_seqlen_k is None
            and not (native_mx and torch.npu.is_current_stream_capturing())
        ):
            kv_seqlens = seqused_k
            if kv_seqlens is None:
                kv_seqlens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
            fwd_max_seqlen_k = int(kv_seqlens.max().item())

        forward = _flash_attn_forward
        if native_mx and _can_use_eager_impl(
            (
                q,
                k,
                v,
                qv,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                gather_kv_indices,
                page_table,
                learnable_sink,
                mx_scale_q,
                mx_scale_k,
                mx_scale_v,
            )
        ):
            forward = _flash_attn_forward_impl
        out, softmax_lse = forward(
            q,
            k,
            v,
            qv,
            None,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            fwd_max_seqlen_k,
            min_seqlen_k,
            seqused_q,
            seqused_k,
            gather_kv_indices,
            page_table,
            softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            True,
            scheduler_metadata,
            layout,
            q_descale,
            k_descale,
            v_descale,
            build_scheduler_metadata,
            mx_scale_q=mx_scale_q,
            mx_scale_k=mx_scale_k,
            mx_scale_v=mx_scale_v,
        )

        ctx.save_for_backward(
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            _full_contiguous(seqused_q),
            _full_contiguous(seqused_k),
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.pack_gqa = pack_gqa
        ctx.qv = qv
        ctx.page_table = page_table
        ctx.gather_kv_indices = gather_kv_indices
        ctx.learnable_sink = learnable_sink
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.block_sparse_tensors = block_sparse_tensors
        ctx.aux_tensors = aux_tensors
        ctx.aux_scalars = aux_scalars

        return (out, softmax_lse) if return_lse else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k = (
            ctx.saved_tensors
        )
        win_l, win_r = ctx.window_size
        if win_l is not None and win_l < 0:
            win_l = None
        if win_r is not None and win_r < 0:
            win_r = None

        dq, dk, dv = _flash_attn_backward(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            softcap=ctx.softcap,
            window_size_left=win_l,
            window_size_right=win_r,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            deterministic=ctx.deterministic,
            pack_gqa=bool(ctx.pack_gqa) if ctx.pack_gqa is not None else False,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=ctx.aux_tensors,
            aux_scalars=ctx.aux_scalars,
            block_sparse_tensors=ctx.block_sparse_tensors,
            qv=ctx.qv,
            page_table=ctx.page_table,
            gather_kv_indices=ctx.gather_kv_indices,
            learnable_sink=ctx.learnable_sink,
        )
        return (
            dq,
            dk,
            dv,
            None,  # qv
            None,  # cu_seqlens_q
            None,  # cu_seqlens_k
            None,  # max_seqlen_q
            None,  # max_seqlen_k
            None,  # min_seqlen_k
            None,  # seqused_q
            None,  # seqused_k
            None,  # gather_kv_indices
            None,  # page_table
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            None,  # learnable_sink
            None,  # softcap
            None,  # num_splits
            None,  # pack_gqa
            None,  # deterministic
            None,  # score_mod
            None,  # score_mod_bwd
            None,  # mask_mod
            None,  # block_sparse_tensors
            None,  # aux_tensors
            None,  # aux_scalars
            None,  # return_lse
            None,  # scheduler_metadata
            None,  # disable_scheduler_metadata
            # The descale slots were missing here, so an FP8 varlen backward
            # would have returned fewer gradients than forward inputs.
            None,  # q_descale
            None,  # k_descale
            None,  # v_descale
            None,  # mx_scale_q
            None,  # mx_scale_k
            None,  # mx_scale_v
        )


# BlockScales and TensorwiseScales are defined once in flash_attn_npu_common and
# re-exported above, so FA3 and FA4 share the exact same types.


def _require_tensorwise_scales(q, k, v, scales, cu_seqlens_q=None):
    _catlass_utils.require_fp8_inputs(q, k, v)
    if q.dim() == 3:
        if cu_seqlens_q is None:
            raise ValueError("packed tensorwise Q requires cu_seqlens_q")
        batch = cu_seqlens_q.numel() - 1
    else:
        batch = q.shape[0]
    for scale in scales:
        if scale is None:
            continue
        if not isinstance(scale, torch.Tensor):
            raise TypeError("TensorwiseScales members must be tensors or None")
        if scale.dtype != torch.float32 or scale.device != q.device:
            raise ValueError("TensorwiseScales must be FP32 on the query device")
        if scale.shape != (batch, k.shape[-2]):
            raise ValueError("TensorwiseScales must have shape [batch, num_kv_heads]")
        if scale.requires_grad:
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")


def _reject_ambiguous_mx_scales(
    scales,
    mx_scale_q,
    mx_scale_k,
    mx_scale_v,
    *,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    block_sparse_tensors=None,
    block_sparse_tensors_bwd=None,
    aux_tensors=None,
    aux_scalars=None,
):
    """Guard the native-MXFP8 entry: one scale route and no Flex callbacks.

    The native MX kernel takes its E8M0 block scales on ``mx_scale_q/k/v`` and
    runs the fixed production schedule, so it can be combined neither with the
    ``scales=`` container (which routes to the DSL / tensorwise paths) nor with
    Flex score/mask callbacks.
    """
    if all(x is None for x in (mx_scale_q, mx_scale_k, mx_scale_v)):
        return
    if scales is not None:
        raise NotImplementedError(
            "Ascend 950 FA4 native MXFP8 takes its E8M0 block scales on mx_scale_q/k/v; "
            "pass either those or scales=..., not both"
        )
    if _catlass_utils.has_flex(
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    ):
        raise NotImplementedError(
            "Ascend 950 FA4 native MXFP8 does not support Flex score/mask callbacks"
        )


def flash_attn_func(
    q,
    k,
    v,
    qv=None,
    gather_kv_indices=None,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    learnable_sink=None,
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    block_sparse_tensors_bwd=None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
    mx_scale_q: Optional[torch.Tensor] = None,
    mx_scale_k: Optional[torch.Tensor] = None,
    mx_scale_v: Optional[torch.Tensor] = None,
):
    """Attention with optional FP8 dequantization scales.

    TensorwiseScales uses native AscendC FP32 descales and rejects Flex features.
    BlockScales uses MXFP8 group32 DSL attention. None keeps existing dispatch.
    ``mx_scale_q`` / ``mx_scale_k`` / ``mx_scale_v`` select the native C++
    MXFP8 kernel instead, taking public E8M0 block scales in the same shapes as
    ``BlockScales`` (design doc 10.2 / 10.5).
    ``config`` is reserved; only ``None`` is supported.
    ``gather_bwd_recompute_p`` / ``gather_bwd_token_chunk`` are not supported on NPU.
    """
    if gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Ascend 950 FA4 does not support gather_bwd_* options")
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    _reject_ambiguous_mx_scales(
        scales,
        mx_scale_q,
        mx_scale_k,
        mx_scale_v,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    )
    if scales is not None and not isinstance(scales, TensorwiseScales):
        _catlass_utils.require_fp8_inputs(q, k, v)
        _catlass_utils.require_mxfp8_scales(scales)
    if isinstance(scales, BlockScales) or _catlass_utils.has_flex(
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    ):
        if isinstance(scales, TensorwiseScales):
            raise NotImplementedError("FA4 Flex attention does not support TensorwiseScales")
        return _catlass_utils.attention(
            q,
            k,
            v,
            varlen=False,
            qv=qv,
            gather_kv_indices=gather_kv_indices,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            learnable_sink=learnable_sink,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            deterministic=deterministic,
            score_mod=score_mod,
            score_mod_bwd=score_mod_bwd,
            mask_mod=mask_mod,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            block_sparse_tensors=block_sparse_tensors,
            block_sparse_tensors_bwd=block_sparse_tensors_bwd,
            return_lse=return_lse,
            scales=scales,
        )
    if isinstance(scales, TensorwiseScales):
        _require_tensorwise_scales(q, k, v, scales)
    # Empty aux containers are equivalent to omitted auxiliary inputs.
    aux_tensors = aux_scalars = None
    if q.dtype == torch.float8_e4m3fn:
        if qv is not None:
            raise NotImplementedError("Ascend950 V4 FP8 supports q/k/v inputs only")
        if any(t is not None and t.requires_grad for t in (q, k, v)):
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        qv,
        gather_kv_indices,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        aux_tensors,
        aux_scalars,
        block_sparse_tensors,
        block_sparse_tensors_bwd,
        return_lse,
        *((scales.q, scales.k, scales.v) if isinstance(scales, TensorwiseScales) else ()),
        mx_scale_q,
        mx_scale_k,
        mx_scale_v,
    )


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950::_flash_attn_combine",
    mutates_args=("out",),
    device_types="npu",
)
def _flash_attn_combine_op(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    cu_seqlens: Optional[torch.Tensor],
    seqused: Optional[torch.Tensor],
    virtual_batch_idx: Optional[torch.Tensor],
    return_lse: bool,
) -> torch.Tensor:
    result = flash_attn_npu_4_950.fwd_combine(
        out_partial,
        lse_partial,
        out,
        out_dtype,
        cu_seqlens,
        seqused,
        virtual_batch_idx,
        return_lse,
    )
    return result[1] if return_lse else torch.empty(0, dtype=torch.float32, device=result[0].device)


@_torch_register_fake_wrapper("flash_attn_npu_4_950::_flash_attn_combine")
def _flash_attn_combine_fake(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    cu_seqlens: Optional[torch.Tensor],
    seqused: Optional[torch.Tensor],
    virtual_batch_idx: Optional[torch.Tensor],
    return_lse: bool,
) -> torch.Tensor:
    is_dense = out_partial.dim() == 5
    if not return_lse:
        return torch.empty(0, dtype=torch.float32, device=out.device)
    lse_shape = (
        (out_partial.shape[1], out_partial.shape[2], out_partial.shape[3])
        if is_dense
        else (out_partial.shape[1], out_partial.shape[2])
    )
    return torch.empty(lse_shape, dtype=torch.float32, device=out.device)


def flash_attn_combine(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    virtual_batch_idx: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Merge split-KV partial attention outputs (FA4, Ascend 950 backend).

    ``cu_seqlens``/``seqused`` are accepted and validated for API parity but do
    not currently limit the processed rows.
    """
    if out is None:
        output_dtype = out_dtype or out_partial.dtype
        out_shape = (
            out_partial.shape[1:4] + (out_partial.shape[4],)
            if out_partial.dim() == 5
            else out_partial.shape[1:2] + out_partial.shape[2:4]
        )
        out = torch.empty(out_shape, dtype=output_dtype, device=out_partial.device)
    lse = _flash_attn_combine_op(
        out_partial,
        lse_partial,
        out,
        out_dtype,
        cu_seqlens,
        seqused,
        virtual_batch_idx,
        return_lse,
    )
    return out, lse if return_lse else None


@_torch_register_fake_wrapper("flash_attn_npu_4_C::_flash_attn_forward")
def _flash_attn_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    layout: int = _LAYOUT_BSND,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    build_scheduler_metadata: bool = False,
    mx_scale_q: Optional[torch.Tensor] = None,
    mx_scale_k: Optional[torch.Tensor] = None,
    mx_scale_v: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Metadata-only fake for V4 A3 forward returning (out, softmax_lse)."""
    is_varlen_q = cu_seqlens_q is not None
    head_size_v = v.shape[-1]
    # Design doc 10.5 decision 1: both quantized modes narrow the output to
    # BF16 and never inherit Q's fp8 dtype; only an unquantized call keeps the
    # caller's dtype. This matches the C++ entry, which checks out_ against the
    # same rule.
    mode = _quant_mode(q, q_descale, k_descale, v_descale, mx_scale_q, mx_scale_k, mx_scale_v)
    out_dtype = torch.bfloat16 if mode != _QUANT_MODE_NONE else q.dtype

    if is_varlen_q:
        total_q = q.shape[0]
        num_heads = q.shape[1]
        out = torch.empty((total_q, num_heads, head_size_v), dtype=out_dtype, device=q.device)
        if return_lse:
            softmax_lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    elif layout == _LAYOUT_BNSD:
        batch_size, num_heads, seqlen_q = q.shape[0], q.shape[1], q.shape[2]
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v),
            dtype=out_dtype,
            device=q.device,
        )
        if return_lse:
            softmax_lse = torch.empty(
                (batch_size, num_heads, seqlen_q),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    else:
        batch_size = q.shape[0]
        seqlen_q = q.shape[1]
        num_heads = q.shape[2]
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v),
            dtype=out_dtype,
            device=q.device,
        )
        if return_lse:
            softmax_lse = torch.empty(
                (batch_size, num_heads, seqlen_q),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)

    return out, softmax_lse


def flash_attn_varlen_func(
    q,
    k,
    v,
    qv=None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q=None,
    seqused_k=None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    block_sparse_tensors=None,
    aux_tensors=None,
    aux_scalars=None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    disable_scheduler_metadata: bool = False,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
    mx_scale_q: Optional[torch.Tensor] = None,
    mx_scale_k: Optional[torch.Tensor] = None,
    mx_scale_v: Optional[torch.Tensor] = None,
):
    """Attention with optional FP8 dequantization scales.

    TensorwiseScales uses native AscendC FP32 descales and rejects Flex features.
    BlockScales uses MXFP8 group32 DSL attention. None keeps existing dispatch.
    ``mx_scale_q`` / ``mx_scale_k`` / ``mx_scale_v`` select the native C++
    MXFP8 kernel instead, taking public E8M0 block scales in the same shapes as
    ``BlockScales`` (design doc 10.2 / 10.5).
    ``config`` is reserved; only ``None`` is supported.
    """
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    _reject_ambiguous_mx_scales(
        scales,
        mx_scale_q,
        mx_scale_k,
        mx_scale_v,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    )
    if scales is not None and not isinstance(scales, TensorwiseScales):
        _catlass_utils.require_fp8_inputs(q, k, v)
        _catlass_utils.require_mxfp8_scales(scales)
    if isinstance(scales, BlockScales) or _catlass_utils.has_flex(
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    ):
        if isinstance(scales, TensorwiseScales):
            raise NotImplementedError("FA4 Flex attention does not support TensorwiseScales")
        return _catlass_utils.attention(
            q,
            k,
            v,
            varlen=True,
            qv=qv,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            min_seqlen_k=min_seqlen_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            gather_kv_indices=gather_kv_indices,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            learnable_sink=learnable_sink,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            deterministic=deterministic,
            score_mod=score_mod,
            score_mod_bwd=score_mod_bwd,
            mask_mod=mask_mod,
            block_sparse_tensors=block_sparse_tensors,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            return_lse=return_lse,
            scheduler_metadata=scheduler_metadata,
            disable_scheduler_metadata=disable_scheduler_metadata,
            scales=scales,
        )
    if isinstance(scales, TensorwiseScales):
        _require_tensorwise_scales(q, k, v, scales, cu_seqlens_q)
    # Empty aux containers are equivalent to omitted auxiliary inputs.
    aux_tensors = aux_scalars = None
    if q.dtype == torch.float8_e4m3fn:
        if qv is not None:
            raise NotImplementedError("Ascend950 V4 FP8 supports q/k/v inputs only")
        if any(t is not None and t.requires_grad for t in (q, k, v)):
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        qv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_k,
        seqused_q,
        seqused_k,
        gather_kv_indices,
        page_table,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        block_sparse_tensors,
        aux_tensors,
        aux_scalars,
        return_lse,
        scheduler_metadata,
        disable_scheduler_metadata,
        *((scales.q, scales.k, scales.v) if isinstance(scales, TensorwiseScales) else ()),
        mx_scale_q,
        mx_scale_k,
        mx_scale_v,
    )
