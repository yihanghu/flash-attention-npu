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


def _backend(backend):
    if backend == "fa4":
        import flash_attn_npu_4 as pkg
    elif backend == "fa3":
        import flash_attn_npu_3 as pkg
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return pkg


def _pop_return_lse(options, default=True):
    value = options.pop("return_lse", options.pop("return_attn_probs", default))
    options.pop("return_attn_probs", None)
    return value


def run_dense(case, device, *, bnsd_storage=False, backend="fa4", **options):
    """Run the public dense route; ``bnsd_storage`` packs the operands as BNSD."""
    pkg = _backend(backend)

    q, k, v = (t.to(device) for t in case["qkv"])
    if bnsd_storage:
        # BNSD-packed storage exposed through the caller's logical BSND shape.
        q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    qs, ks, vs = public_scales(case, device)
    if backend == "fa3":
        return_lse = _pop_return_lse(options)
        options.setdefault("softmax_scale", default_scale(case))
        result = pkg.flash_attn_func(
            q,
            k,
            v,
            scales=pkg.BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=return_lse,
            **options,
        )
        return result
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    out, lse = pkg.flash_attn_func(q, k, v, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, **options)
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


def run_paged(
    case,
    device,
    *,
    page_size=128,
    inner_layout="BBND",
    page_stride=1,
    backend="fa4",
    **options,
):
    """Run the paged route on a cache holding exactly the dense case's tokens."""
    pkg = _backend(backend)

    q = case["qkv"][0].to(device)
    k_cache, v_cache, page_table, capacity = paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    qs, ks, vs = padded_scales(case, device, capacity)
    batch = q.shape[0]
    kv_len = case["k_lengths"][0]
    if backend == "fa3":
        return_lse = _pop_return_lse(options)
        options.setdefault("softmax_scale", default_scale(case))
        result = pkg.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=torch.full((batch,), kv_len, dtype=torch.int32, device=device),
            page_table=page_table,
            scales=pkg.BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=return_lse,
            **options,
        )
        return result
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    out, lse = pkg.flash_attn_varlen_func(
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


def tnd_case(**kwargs):
    """A packed ``TND`` case with packed query, packed key/value and scales."""
    kwargs.setdefault("q_packed", True)
    kwargs.setdefault("k_packed", True)
    kwargs.setdefault("layout", "TND")
    case = make_case(**kwargs)
    assert case["layout"] == "TND"
    return case


def run_tnd(
    case,
    device,
    *,
    cu_seqlens_k=True,
    q=None,
    q_scale=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    backend="fa4",
    **options,
):
    """Run a packed ``TND`` case through the native MX varlen route."""
    pkg = _backend(backend)

    q_t, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    if q is not None:
        q_t = q.to(device)
    if q_scale is not None:
        qs = q_scale.to(device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device) if cu_seqlens_q is None else cu_seqlens_q
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device) if cu_seqlens_k else None
    if seqused_k is not None:
        used_k = seqused_k
    elif not cu_seqlens_k:
        used_k = torch.tensor(list(case["k_lengths"]), dtype=torch.int32, device=device)
    else:
        used_k = None
    max_q = case["kwargs"]["max_seqlen_q"] if max_seqlen_q is None else max_seqlen_q
    max_k = case["kwargs"]["max_seqlen_k"] if max_seqlen_k is None else max_seqlen_k
    if backend == "fa3":
        return_lse = _pop_return_lse(options)
        options.setdefault("softmax_scale", default_scale(case))
        result = pkg.flash_attn_varlen_func(
            q_t,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            seqused_q=seqused_q,
            seqused_k=used_k,
            scales=pkg.BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=return_lse,
            **options,
        )
        return result
    kwargs = {}
    if cu_k is not None:
        kwargs["cu_seqlens_k"] = cu_k
    if used_k is not None:
        kwargs["seqused_k"] = used_k
    if seqused_q is not None:
        kwargs["seqused_q"] = seqused_q
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    out_or_tuple = pkg.flash_attn_varlen_func(
        q_t,
        k,
        v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        **kwargs,
        **options,
    )
    return out_or_tuple


def compact_tnd_case(case, used_q, used_k):
    """A packed ``TND`` case with each sequence truncated to its used prefix.

    The public V-scale buffer of ``case`` is laid out from the full packed
    sequence lengths (``case["k_lengths"]``), so the compact case takes the
    first ``ceil(used_k[b] / 64)`` groups at the *full* sequence's group offset.
    """
    q, k, v = (t.detach().cpu() for t in case["qkv"])
    qs, ks, vs = (case["kwargs"][name].detach().cpu() for name in SCALE_NAMES)
    cu_q = case["kwargs"]["cu_seqlens_q"].tolist()
    cu_k = case["kwargs"]["cu_seqlens_k"].tolist()
    vs_off = [0]
    for kn in case["k_lengths"]:
        vs_off.append(vs_off[-1] + (kn + 63) // 64)

    q_parts, qs_parts = [], []
    k_parts, ks_parts, v_parts, vs_parts = [], [], [], []
    for b, (uq, uk) in enumerate(zip(used_q, used_k)):
        qo, ko = cu_q[b], cu_k[b]
        if uq:
            q_parts.append(q[qo : qo + uq])
            qs_parts.append(qs[qo : qo + uq])
        if uk:
            k_parts.append(k[ko : ko + uk])
            ks_parts.append(ks[ko : ko + uk])
            v_parts.append(v[ko : ko + uk])
        groups = (uk + 63) // 64
        if groups:
            vs_parts.append(vs[vs_off[b] : vs_off[b] + groups])

    def cat(parts, trailing, dtype):
        if not parts:
            return torch.empty((0,) + trailing, dtype=dtype)
        if dtype == torch.float8_e4m3fn:
            raw = torch.cat([p.view(torch.uint8) for p in parts])
            return raw.view(dtype)
        return torch.cat(parts)

    q_c = cat(q_parts, (q.shape[1], q.shape[2]), torch.float8_e4m3fn)
    k_c = cat(k_parts, (k.shape[1], k.shape[2]), torch.float8_e4m3fn)
    v_c = cat(v_parts, (v.shape[1], v.shape[2]), torch.float8_e4m3fn)
    qs_c = cat(qs_parts, (qs.shape[1], qs.shape[2], qs.shape[3]), torch.uint8)
    ks_c = cat(ks_parts, (ks.shape[1], ks.shape[2], ks.shape[3]), torch.uint8)
    vs_c = cat(vs_parts, (vs.shape[1], vs.shape[2], vs.shape[3]), torch.uint8)
    cum_q = [0, *torch.tensor(list(used_q)).cumsum(0).tolist()]
    cum_k = [0, *torch.tensor(list(used_k)).cumsum(0).tolist()]
    return dict(
        qkv=(q_c, k_c, v_c),
        kwargs={
            SCALE_NAMES[0]: qs_c,
            SCALE_NAMES[1]: ks_c,
            SCALE_NAMES[2]: vs_c,
            "cu_seqlens_q": torch.tensor(cum_q, dtype=torch.int32),
            "cu_seqlens_k": torch.tensor(cum_k, dtype=torch.int32),
            "max_seqlen_q": max(used_q, default=0),
            "max_seqlen_k": max(used_k, default=0),
        },
        q_lengths=tuple(used_q),
        k_lengths=tuple(used_k),
        layout="TND",
    )


def tnd_used_row_index(case, used_q):
    """Packed host row indices of the used query rows of ``case``."""
    cu_q = case["kwargs"]["cu_seqlens_q"].tolist()
    rows = []
    for b, uq in enumerate(used_q):
        rows.extend(range(cu_q[b], cu_q[b] + uq))
    return torch.tensor(rows, dtype=torch.long)


def tnd_paged_cache(case, device, *, page_size=128, inner_layout="BBND", page_stride=1):
    """Scatter a packed ``TND`` case's K/V into a paged cache plus logical scales.

    Returns ``(q, k_cache, v_cache, page_table, q_scale, k_scale, v_scale,
    seqused_k)`` with the paged scale caches in logical BSND form.
    """
    q, k, v = case["qkv"]
    qs, ks, vs = public_scales(case)
    _, hkv, dqk = k.shape
    dv = v.shape[-1]
    batch = len(case["k_lengths"])
    pages_per_batch = [(n + page_size - 1) // page_size for n in case["k_lengths"]]
    max_pages = max(max(pages_per_batch), 1)
    total_blocks = max(sum(pages_per_batch), 1)
    capacity = max_pages * page_size
    if inner_layout == "BBND":
        shape = (total_blocks * page_stride, page_size, hkv, dqk)
        vshape = (total_blocks * page_stride, page_size, hkv, dv)
    elif inner_layout == "BNBD":
        shape = (total_blocks * page_stride, hkv, page_size, dqk)
        vshape = (total_blocks * page_stride, hkv, page_size, dv)
    else:
        raise ValueError(f"unknown paged inner layout {inner_layout!r}")
    k_store = torch.zeros(shape, dtype=torch.uint8, device=device)
    v_store = torch.zeros(vshape, dtype=torch.uint8, device=device)
    k_store = k_store[::page_stride]
    v_store = v_store[::page_stride]
    k_bytes = _as_bytes(k).to(device)
    v_bytes = _as_bytes(v).to(device)
    seqused_k = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    table = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    next_block = 0
    koff = 0
    voff = 0
    k_scale_store = torch.full(
        (batch, capacity, hkv, ks.shape[-2], ks.shape[-1]),
        E8M0_ONE,
        dtype=torch.uint8,
        device=device,
    )
    kv_heads = hkv
    v_scale_rows = (capacity + 63) // 64
    v_scale_store = torch.full(
        (batch, v_scale_rows, kv_heads, dv, 2),
        E8M0_ONE,
        dtype=torch.uint8,
        device=device,
    )
    for b, length in enumerate(case["k_lengths"]):
        pages = pages_per_batch[b]
        # Unused trailing columns point at a valid block of this batch.
        table[b, :] = next_block
        for token in range(length):
            page = next_block + token // page_size
            slot = token % page_size
            table[b, token // page_size] = page
            if inner_layout == "BBND":
                k_store[page, slot] = k_bytes[koff + token]
                v_store[page, slot] = v_bytes[koff + token]
            else:
                k_store[page, :, slot] = k_bytes[koff + token]
                v_store[page, :, slot] = v_bytes[koff + token]
        groups = (length + 63) // 64
        if length:
            k_scale_store[b, :length] = ks[koff : koff + length]
            v_scale_store[b, :groups] = vs[voff : voff + groups]
        next_block += pages
        koff += length
        voff += groups
    if inner_layout == "BBND":
        k_cache = k_store.view(torch.float8_e4m3fn)
        v_cache = v_store.view(torch.float8_e4m3fn)
    else:
        k_cache = k_store.transpose(1, 2).view(torch.float8_e4m3fn)
        v_cache = v_store.transpose(1, 2).view(torch.float8_e4m3fn)
    q = q.contiguous()
    return (
        q.to(device),
        k_cache,
        v_cache,
        table,
        qs.to(device),
        k_scale_store,
        v_scale_store,
        seqused_k,
    )


def run_tnd_paged(
    case,
    device,
    *,
    page_size=128,
    inner_layout="BBND",
    page_stride=1,
    backend="fa4",
    **options,
):
    """Run a packed ``TND`` case through the native MX paged route."""
    pkg = _backend(backend)

    q, k_cache, v_cache, table, qs, ks, vs, seqused_k = tnd_paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    if backend == "fa3":
        return_lse = _pop_return_lse(options)
        options.setdefault("softmax_scale", default_scale(case))
        result = pkg.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=seqused_k,
            page_table=table,
            cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
            max_seqlen_q=case["kwargs"]["max_seqlen_q"],
            scales=pkg.BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=return_lse,
            **options,
        )
        return result
    options.setdefault("return_lse", True)
    options.setdefault("softmax_scale", default_scale(case))
    return pkg.flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        page_table=table,
        seqused_k=seqused_k,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        **options,
    )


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
