# Copyright (c) 2026, Minghua Shen.

"""Paged-KV logical scale contract for MXFP8 (not wired into any entry point).

Paged KV caches keep their K/V scale tensors in a **logical sequence** layout
that is independent of ``page_table``, the physical page layout and the page
size. A logical token position indexes its own E8M0 groups, so no per-page
gather is needed and ``page_size`` / page strides / ``BBND``-``BNBD`` views do
not affect scale grouping:

* K scale cache: ``[B, S_cap, Hkv, ceil(Dqk / 64), 2]`` (BSND) or
  ``[B, Hkv, S_cap, ceil(Dqk / 64), 2]`` (BNSD);
* V scale cache: ``[B, ceil(S_cap / 64), Hkv, Dv, 2]`` (BSND) or
  ``[B, Hkv, ceil(S_cap / 64), Dv, 2]`` (BNSD).

``S_cap`` is the logical capacity the caller allocated; ``cache_seqlens`` /
``seqused_k`` select the valid prefix, so ``ceil(S_cap / 64)`` must cover every
valid length and entries beyond the prefix only need to be legal E8M0 bytes.

These helpers only validate shapes. Like everything else in
:mod:`flash_attn_npu_common`, they are not called by FA3/FA4 yet; M2/M3 wire
them into the native MXFP8 paged path.
"""

from .scales import MX_PAIR, require_mx_scale_tensors, scale_pairs

__all__ = [
    "expected_paged_logical_scale_shapes",
    "validate_paged_logical_scales",
]


def expected_paged_logical_scale_shapes(
    batch, capacity, kv_heads, head_dim, v_head_dim, *, layout="BSND"
):
    """Return the logical ``(k_scale, v_scale)`` shapes for a paged KV cache.

    ``capacity`` is the logical sequence capacity ``S_cap`` and ``layout`` is
    the dense layout of the logical scale cache (``"BSND"`` or ``"BNSD"``).
    """
    if layout not in ("BSND", "BNSD"):
        raise ValueError('paged logical scale layout must be "BSND" or "BNSD"')
    for name, value in (
        ("batch", batch),
        ("capacity", capacity),
        ("kv_heads", kv_heads),
        ("head_dim", head_dim),
        ("v_head_dim", v_head_dim),
    ):
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    pairs = scale_pairs(head_dim)
    groups = scale_pairs(capacity)
    if layout == "BSND":
        return (
            (batch, capacity, kv_heads, pairs, MX_PAIR),
            (batch, groups, kv_heads, v_head_dim, MX_PAIR),
        )
    return (
        (batch, kv_heads, capacity, pairs, MX_PAIR),
        (batch, kv_heads, groups, v_head_dim, MX_PAIR),
    )


def validate_paged_logical_scales(
    k_scale,
    v_scale,
    *,
    batch,
    capacity,
    kv_heads,
    head_dim,
    v_head_dim,
    layout="BSND",
    device=None,
):
    """Validate the logical K/V scale caches of a paged KV entry point.

    Raises ``ValueError`` when a shape does not match the logical layout for
    ``capacity``; ``device`` optionally pins the scales to the query device.
    """
    expected_k, expected_v = expected_paged_logical_scale_shapes(
        batch, capacity, kv_heads, head_dim, v_head_dim, layout=layout
    )
    require_mx_scale_tensors((k_scale, v_scale), device=device)
    if tuple(k_scale.shape) != tuple(expected_k):
        raise ValueError(
            f"paged K scale shape must be {tuple(expected_k)}, got {tuple(k_scale.shape)}"
        )
    if tuple(v_scale.shape) != tuple(expected_v):
        raise ValueError(
            f"paged V scale shape must be {tuple(expected_v)}, got {tuple(v_scale.shape)}"
        )
    return k_scale, v_scale


# The native entry wants the head-major logical form ``[B, H, S_cap, G, 2]``
# (K) and ``[B, H, ceil(S_cap / 64), Dv, 2]`` (V); because the logical cache is
# dense-shaped, ``flash_attn_npu_common.scales.to_native_scale`` already
# converts it with the rule of its layout.
