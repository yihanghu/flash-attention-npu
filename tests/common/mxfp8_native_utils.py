# Copyright (c) 2026, Minghua Shen.

"""Inputs, launches and comparisons for the native C++ MXFP8 forward (Ascend950 FA4).

The independent CPU golden stays in ``tests/catlass_dsl/mxfp8_reference.py``; this
module only adapts a case built by ``make_case`` to the native public route
(``mx_scale_q`` / ``mx_scale_k`` / ``mx_scale_v``), derives the paged and
BNSD-packed variants of the same logical case, and pins the geometry the
production kernel walks so the online golden restarts its P-quantization groups
at the same KV tile boundary.
"""

import torch

from flash_attn_npu_common.scales import E8M0_ONE
from tests.catlass_dsl.mxfp8_reference import (
    SCALE_NAMES,
    check_quantized_lse,
    make_case,
    reference,
)
from tests.catlass_dsl.test_utils import check

# Production geometry (csrc/ascend950/common/mxfp8/mx_l1_plan.hpp). The kernel
# walks 128-wide KV tiles, so the golden has to use the same tile: the device P
# scale groups restart at every tile boundary.
KV_TILE = 128
Q_TILE = 64

# Head dims the native host accepts (mx_fwd_host.hpp): [1, 256] plus exact D512.
NATIVE_HEAD_DIMS = (31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 192, 256)


def native_case(**kwargs):
    """``make_case`` restricted to the dense BSND layouts native MX supports."""
    kwargs.setdefault("q_packed", False)
    kwargs.setdefault("k_packed", False)
    kwargs.setdefault("layout", "BSND")
    case = make_case(**kwargs)
    assert case["layout"] == "BSND", "native_case builds BSND cases only"
    return case


def default_scale(case):
    """The public default ``softmax_scale`` (1/sqrt(head_dim)) of a case.

    ``_reference`` hardcodes ``128 ** -0.5`` when ``scale`` is omitted, so every
    head dim other than 128 has to pin the scale on both sides.
    """
    return case["qkv"][0].shape[-1] ** -0.5


def public_scales(case, device=None):
    """The public ``BlockScales`` triple of ``case`` in the caller's BSND form."""
    scales = tuple(case["kwargs"][name] for name in SCALE_NAMES)
    if device is not None:
        scales = tuple(scale.to(device) for scale in scales)
    return scales


def golden(case, **options):
    """CPU MX golden walked with the production KV tile.

    The native C++ MX kernel writes ``+inf`` for a row with no visible key
    (design doc 10.7), while the DSL Flex MX reference keeps ``-inf``. The
    native-MX target therefore overrides the golden's default sentinel; the DSL
    Flex path (:func:`run_dsl`) and the DSL tests keep the frozen ``-inf``.
    """
    options.setdefault("kv_tile", KV_TILE)
    options.setdefault("q_tile", Q_TILE)
    options.setdefault("scale", default_scale(case))
    options.setdefault("zero_denominator_lse", torch.inf)
    return reference(case, **options)


def assert_matches_golden(case, out, lse, *, name="out", **reference_options):
    """Compare a native result with the CPU MX golden (BF16 out, FP32 LSE)."""
    expected, expected_lse = golden(case, **reference_options)
    check(out, expected)
    # check_quantized_lse compares in place, so the device tensor has to be
    # brought back to the CPU golden's device first.
    check_quantized_lse(lse.cpu(), expected_lse)
    return expected, expected_lse


def _as_bytes(tensor):
    return tensor.view(torch.uint8) if tensor.dtype == torch.float8_e4m3fn else tensor


def run_dense(case, device, *, bnsd_storage=False, **options):
    """Run the public dense route; ``bnsd_storage`` packs the operands as BNSD."""
    from flash_attn_npu_4 import flash_attn_func

    q, k, v = (t.to(device) for t in case["qkv"])
    if bnsd_storage:
        # BNSD-packed storage exposed through the caller's logical BSND shape.
        q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    qs, ks, vs = public_scales(case, device)
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    out, lse = flash_attn_func(q, k, v, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, **options)
    return out, lse


def paged_cache(case, device, *, page_size=128, inner_layout="BBND", page_stride=1):
    """Scatter the dense K/V of ``case`` into a paged cache.

    Returns ``(k_cache, v_cache, page_table, capacity)`` where both caches are the
    logical ``[page, token, head, dim]`` view the host reads, so a BBND or BNBD
    packing and a strided page axis are all reachable from one logical case. The
    scatter runs on uint8 views because NPU has no FP8 copy kernel.
    """
    _, k, v = case["qkv"]
    batch, kv_len, kv_heads, dqk = k.shape
    dv = v.shape[-1]
    pages_per_batch = (kv_len + page_size - 1) // page_size
    capacity = pages_per_batch * page_size
    blocks = batch * pages_per_batch
    if inner_layout == "BBND":
        shape = (blocks * page_stride, page_size, kv_heads, dqk)
        vshape = (blocks * page_stride, page_size, kv_heads, dv)
    elif inner_layout == "BNBD":
        shape = (blocks * page_stride, kv_heads, page_size, dqk)
        vshape = (blocks * page_stride, kv_heads, page_size, dv)
    else:
        raise ValueError(f"unknown paged inner layout {inner_layout!r}")
    k_store = torch.zeros(shape, dtype=torch.uint8, device=device)
    v_store = torch.zeros(vshape, dtype=torch.uint8, device=device)
    k_store = k_store[::page_stride]
    v_store = v_store[::page_stride]
    page_table = torch.arange(blocks, dtype=torch.int32, device=device).reshape(
        batch, pages_per_batch
    )
    k_bytes = _as_bytes(k).to(device)
    v_bytes = _as_bytes(v).to(device)
    for b in range(batch):
        for token in range(kv_len):
            page = int(page_table[b, token // page_size])
            slot = token % page_size
            if inner_layout == "BBND":
                k_store[page, slot] = k_bytes[b, token]
                v_store[page, slot] = v_bytes[b, token]
            else:
                k_store[page, :, slot] = k_bytes[b, token]
                v_store[page, :, slot] = v_bytes[b, token]
    if inner_layout == "BBND":
        return (
            k_store.view(torch.float8_e4m3fn),
            v_store.view(torch.float8_e4m3fn),
            page_table,
            capacity,
        )
    return (
        k_store.transpose(1, 2).view(torch.float8_e4m3fn),
        v_store.transpose(1, 2).view(torch.float8_e4m3fn),
        page_table,
        capacity,
    )


def padded_scales(case, device, capacity):
    """Public scales extended to a paged cache's logical ``capacity``."""
    qs, ks, vs = public_scales(case)
    batch, kv_len, kv_heads, groups, pair = ks.shape
    assert pair == 2, "MX scale pairs are two E8M0 bytes"
    if capacity > kv_len:
        pad = torch.full(
            (batch, capacity - kv_len, kv_heads, groups, pair), E8M0_ONE, dtype=torch.uint8
        )
        ks = torch.cat([ks, pad], dim=1)
    used = (kv_len + 63) // 64
    wanted = (capacity + 63) // 64
    if wanted > used:
        pad = torch.full(
            (batch, wanted - used, kv_heads, vs.shape[-2], vs.shape[-1]),
            E8M0_ONE,
            dtype=torch.uint8,
        )
        vs = torch.cat([vs, pad], dim=1)
    return tuple(scale.to(device) for scale in (qs, ks, vs))


def run_paged(case, device, *, page_size=128, inner_layout="BBND", page_stride=1, **options):
    """Run the paged route on a cache holding exactly the dense case's tokens."""
    from flash_attn_npu_4 import flash_attn_varlen_func

    q = case["qkv"][0].to(device)
    k_cache, v_cache, page_table, capacity = paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    qs, ks, vs = padded_scales(case, device, capacity)
    batch = q.shape[0]
    kv_len = case["k_lengths"][0]
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    out, lse = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        page_table=page_table,
        seqused_k=torch.full((batch,), kv_len, dtype=torch.int32, device=device),
        max_seqlen_k=kv_len,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        **options,
    )
    return out, lse


def run_dsl(case, device, **options):
    """Run the same logical case through the CATLASS DSL Flex MX kernel."""
    from flash_attn_npu_4.catlass_dsl import BlockScales
    from flash_attn_npu_4.catlass_dsl import flash_attn_varlen_func as dsl_varlen

    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    return dsl_varlen(
        q,
        k,
        v,
        scales=BlockScales(q=qs, k=ks, v=vs),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        **options,
    )


def crafted_case(*, q, k, v, q_scale, k_scale, v_scale, layout="BSND"):
    """Wrap hand-built operands in the ``make_case`` dictionary shape."""
    return dict(
        qkv=(q, k, v),
        kwargs=dict(
            zip(SCALE_NAMES, (q_scale, k_scale, v_scale)),
            max_seqlen_q=q.shape[1],
            max_seqlen_k=k.shape[1],
        ),
        q_lengths=(q.shape[1],),
        k_lengths=(k.shape[1],),
        layout=layout,
    )
