# Copyright (c) 2026, Minghua Shen.

"""Native C++ MXFP8 forward (Ascend950 FA4, quantMode=2) gate tests.

Run from the repository root:
    python -m pytest tests/test_flash_attn_npu_v4_mxfp8.py -v

The independent CPU golden stays in ``tests/catlass_dsl/mxfp8_reference.py``;
launch and comparison helpers live in ``tests/common/mxfp8_native_utils.py``.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import torch_npu

if not torch_npu.npu.is_available() or "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("native MXFP8 forward tests require Ascend950", allow_module_level=True)

from flash_attn_npu_4 import (  # noqa: E402
    BlockScales,
    flash_attn_combine,
    flash_attn_func,
    flash_attn_varlen_func,
    get_scheduler_metadata,
)
from flash_attn_npu_4 import flash_attn_npu_interface_950 as fa  # noqa: E402
from tests.catlass_dsl.mxfp8_reference import (  # noqa: E402
    check_quantized_lse,
    decoded_inputs,
)
from tests.catlass_dsl.test_utils import check  # noqa: E402
from tests.common.mxfp8_native_utils import (  # noqa: E402
    assert_matches_golden,
    compact_tnd_case,
    crafted_case,
    default_scale,
    golden,
    native_case,
    paged_cache,
    padded_scales,
    public_scales,
    run_dense,
    run_dsl,
    run_paged,
    run_tnd,
    run_tnd_paged,
    tnd_case,
    tnd_paged_cache,
    tnd_used_row_index,
)

pytestmark = pytest.mark.usefixtures("fp8_cpu_threads")

SEEDS = (42, 123, 2026)


@pytest.fixture(scope="module")
def device():
    return torch.device("npu:0")


# ── Step 1 (design doc 10.5): production kernel on board ─────────────────────
#
# The multi-stage pipeline (kvStages=2, pStages=3 with cross-core flag reuse),
# the multi-core round-robin schedule and the FlashDecode + combine path have to
# be validated on hardware before the shape matrix is widened.


def test_native_mx_multistage_and_flag_reuse(device):
    """5 KV tiles rotate the 2 KV stages and all 3 P buffers."""
    case = native_case(q_lengths=(129,), k_lengths=(513,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


def test_native_mx_multicore_schedule(device):
    """32 (batch, head, q-tile) tasks spread over the AI cores."""
    case = native_case(q_lengths=(65, 65), k_lengths=(257, 257), q_heads=8, kv_heads=2, seed=123)
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("num_splits", [0, 1, 2, 3, 4])
def test_native_mx_flashdecode_and_combine(device, num_splits):
    """Short Q over a long KV: split partials must combine to the same result."""
    # 1537 keys (13 KV tiles) leaves at least three tiles per split for
    # num_splits=4, so the combine path really runs four partials.
    kv_len = 1537 if num_splits == 4 else 1025
    case = native_case(q_lengths=(16,), k_lengths=(kv_len,), q_heads=4, kv_heads=2, seed=2026)
    out, lse = run_dense(case, device, num_splits=num_splits)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 2), (4, 1), (2, 2)], ids=["gqa", "mqa", "mha"])
def test_native_mx_head_layouts_run_the_kernel(device, q_heads, kv_heads):
    """GQA, MQA and MHA must all take the non-empty dense forward kernel."""
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=q_heads, kv_heads=kv_heads, seed=42
    )
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


# ── masks, softcap, scale ───────────────────────────────────────────────────

MASK_CASES = [
    ({}, {}),
    ({"causal": True}, {"causal": True}),
    ({"window_size": (33, 17)}, {"window_size": (33, 17)}),
    ({"softcap": 2.0}, {"softcap": 2.0}),
    ({"softmax_scale": 0.0}, {"scale": 0.0}),
    ({"softmax_scale": -0.125}, {"scale": -0.125}),
    ({"causal": True, "softcap": 10.0}, {"causal": True, "softcap": 10.0}),
]


@pytest.mark.parametrize("options,reference_options", MASK_CASES)
def test_native_mx_masks_softcap_and_scale(device, options, reference_options):
    case = native_case(q_lengths=(129,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, **options)
    assert_matches_golden(case, out, lse, **reference_options)


# ── head dims (design doc 10.5 decision 2: D=256 and Dv>128 are not deferred) ─

HEAD_DIM_CASES = [
    (1, 1),
    (31, 31),
    (59, 59),
    (80, 80),
    (128, 1),
    (128, 59),
    (32, 32),
    (33, 33),
    (63, 63),
    (64, 64),
    (65, 65),
    (96, 96),
    (127, 127),
    (128, 128),
    (129, 129),
    (192, 192),
    (256, 256),
    (64, 128),
    (128, 64),
    (65, 100),
    (256, 128),
    (128, 256),
]


@pytest.mark.parametrize("dim,dim_v", HEAD_DIM_CASES)
def test_native_mx_head_dims(device, dim, dim_v):
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=dim, dim_v=dim_v, seed=42
    )
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("dim,dim_v", [(512, 512), (64, 512)])
def test_native_mx_d512_profile(device, dim, dim_v):
    """D512 has its own profile (qTile=32) and must not fall back to a deferral."""
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=dim, dim_v=dim_v, seed=42
    )
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


# ── length boundaries ───────────────────────────────────────────────────────

LENGTH_CASES = [
    (1, 1),
    (1, 128),
    (31, 31),
    (32, 32),
    (33, 33),
    (63, 63),
    (64, 64),
    (65, 65),
    (95, 95),
    (96, 96),
    (97, 97),
    (127, 127),
    (128, 128),
    (65, 129),
    (129, 65),
    (1, 4096),
]


@pytest.mark.parametrize("sq,skv", LENGTH_CASES)
def test_native_mx_length_boundaries(device, sq, skv):
    case = native_case(q_lengths=(sq,), k_lengths=(skv,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("seed", SEEDS)
def test_native_mx_seeds(device, seed):
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=seed)
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


# ── layouts ─────────────────────────────────────────────────────────────────


def test_native_mx_bnsd_storage(device):
    """BNSD-packed storage seen through the caller's logical BSND shape."""
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, bnsd_storage=True)
    assert_matches_golden(case, out, lse)


def _assert_paged_adapter_zero_copy(q, k_cache, v_cache, table):
    """MX hands paged K/V views to the host without copying or canonicalizing."""
    _, k_mx, v_mx = fa._prepare_forward_qkv(
        q, k_cache, v_cache, table, append_kv=False, native_mx=True
    )
    assert k_mx is k_cache and v_mx is v_cache
    assert k_mx.data_ptr() == k_cache.data_ptr()
    assert v_mx.data_ptr() == v_cache.data_ptr()
    assert k_mx.stride() == k_cache.stride() and v_mx.stride() == v_cache.stride()
    # BF16 also keeps packed BBND/BNBD paged views zero-copy (dim 0 may stride).
    bf16_q = torch.zeros_like(q, dtype=torch.bfloat16)
    _, k_bf16, v_bf16 = fa._prepare_forward_qkv(
        bf16_q, k_cache, v_cache, table, append_kv=False, native_mx=False
    )
    assert k_bf16 is k_cache and v_bf16 is v_cache


def _decoded_paged_bf16(case, device, *, page_size, inner_layout, page_stride):
    """Decoded BF16 operands scattered into the same paged layout as paged_cache."""
    q_dense, k_dense, v_dense = decoded_inputs(case, dtype=torch.bfloat16)
    batch, kv_len, kv_heads, dqk = k_dense.shape
    dv = v_dense.shape[-1]
    pages = (kv_len + page_size - 1) // page_size
    capacity = pages * page_size
    blocks = batch * pages
    if inner_layout == "BBND":
        k_shape = (blocks * page_stride, page_size, kv_heads, dqk)
        v_shape = (blocks * page_stride, page_size, kv_heads, dv)
    else:
        k_shape = (blocks * page_stride, kv_heads, page_size, dqk)
        v_shape = (blocks * page_stride, kv_heads, page_size, dv)
    k_base = torch.zeros(k_shape, dtype=torch.bfloat16)
    v_base = torch.zeros(v_shape, dtype=torch.bfloat16)
    k_view = k_base[::page_stride]
    v_view = v_base[::page_stride]
    for b in range(batch):
        kpad = torch.zeros((capacity, kv_heads, dqk), dtype=torch.bfloat16)
        vpad = torch.zeros((capacity, kv_heads, dv), dtype=torch.bfloat16)
        kpad[:kv_len] = k_dense[b]
        vpad[:kv_len] = v_dense[b]
        kp = kpad.reshape(pages, page_size, kv_heads, dqk)
        vp = vpad.reshape(pages, page_size, kv_heads, dv)
        start = b * pages
        if inner_layout == "BBND":
            k_view[start : start + pages] = kp
            v_view[start : start + pages] = vp
        else:
            k_view[start : start + pages] = kp.transpose(1, 2)
            v_view[start : start + pages] = vp.transpose(1, 2)
    k_base = k_base.to(device)
    v_base = v_base.to(device)
    if inner_layout == "BBND":
        k_cache = k_base[::page_stride]
        v_cache = v_base[::page_stride]
    else:
        k_cache = k_base[::page_stride].transpose(1, 2)
        v_cache = v_base[::page_stride].transpose(1, 2)
    table = torch.arange(blocks, dtype=torch.int32, device=device).reshape(batch, pages)
    return q_dense.to(device), k_cache, v_cache, table


# The frozen P0 matrix only grows. ("BNBD", 64, 1) was replaced per the review
# ruling (design doc 10.8 D1): page_size 64 is outside the contract and is
# rejected below; 512 and 1024 cover the rest of the legal page sizes.
PAGED_CASES = [
    ("BBND", 128, 1),
    ("BNBD", 128, 1),
    ("BBND", 256, 1),
    ("BNBD", 256, 2),
    ("BBND", 512, 1),
    ("BNBD", 512, 1),
    ("BBND", 1024, 1),
    ("BNBD", 1024, 2),
    ("BBND", 128, 2),
]


@pytest.mark.parametrize("inner_layout,page_size,page_stride", PAGED_CASES)
def test_native_mx_paged_noncontiguous_views(device, inner_layout, page_size, page_stride):
    """Paged K/V stay zero-copy for MX, including BNBD and a strided page axis."""
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    qs, ks, vs = padded_scales(case, device, capacity)
    _assert_paged_adapter_zero_copy(q, k_cache, v_cache, table)
    if inner_layout == "BNBD" or page_stride > 1:
        assert not k_cache.is_contiguous() and not v_cache.is_contiguous()
    seqused = torch.full((1,), 257, dtype=torch.int32, device=device)
    out, lse = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        page_table=table,
        seqused_k=seqused,
        max_seqlen_k=257,
        softmax_scale=default_scale(case),
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=True,
    )
    assert_matches_golden(case, out, lse)

    bf16_q, bf16_k, bf16_v, bf16_table = _decoded_paged_bf16(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    bf16_out, bf16_lse = flash_attn_varlen_func(
        bf16_q,
        bf16_k,
        bf16_v,
        page_table=bf16_table,
        seqused_k=seqused,
        max_seqlen_k=257,
        softmax_scale=default_scale(case),
        return_lse=True,
    )
    torch.npu.synchronize()
    assert bf16_out.shape == out.shape and bf16_out.dtype == out.dtype == torch.bfloat16
    assert bf16_lse.shape == lse.shape and bf16_lse.dtype == lse.dtype == torch.float32
    check(out.cpu(), bf16_out.cpu())
    torch.testing.assert_close(lse.cpu(), bf16_lse.cpu(), atol=1e-3, rtol=1e-3)


# ── B1: packed TND / varlen queries ─────────────────────────────────────────

TND_CASES = [
    dict(
        id="packed",
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="equal",
        q_lengths=(64, 64),
        k_lengths=(128, 128),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="causal",
        q_lengths=(33, 65),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        options={"causal": True},
        reference={"causal": True},
    ),
    dict(
        id="softcap",
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        options={"softcap": 2.0},
        reference={"softcap": 2.0},
    ),
    dict(
        id="window",
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        options={"window_size": (33, 17)},
        reference={"window_size": (33, 17)},
    ),
    dict(
        id="mqa",
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=1,
        options={},
        reference={},
    ),
    dict(
        id="mha",
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=2,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-first",
        q_lengths=(0, 17, 33),
        k_lengths=(0, 65, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-middle",
        q_lengths=(17, 0, 33),
        k_lengths=(65, 0, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-last",
        q_lengths=(17, 33, 0),
        k_lengths=(65, 129, 0),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-kv",
        q_lengths=(17, 33),
        k_lengths=(65, 0),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
]


@pytest.mark.parametrize("spec", TND_CASES, ids=[spec["id"] for spec in TND_CASES])
def test_native_mx_tnd_packed_matches_golden(device, spec):
    """Packed TND (including zero-length sequences and empty KV) vs the CPU golden."""
    case = tnd_case(
        q_lengths=spec["q_lengths"],
        k_lengths=spec["k_lengths"],
        q_heads=spec["q_heads"],
        kv_heads=spec["kv_heads"],
        seed=42,
    )
    out, lse = run_tnd(case, device, **spec["options"])
    total_q = sum(spec["q_lengths"])
    assert out.shape == (total_q, spec["q_heads"], 128)
    assert out.dtype == torch.bfloat16
    assert lse.shape == (spec["q_heads"], total_q)
    assert lse.dtype == torch.float32
    assert_matches_golden(case, out, lse, **spec["reference"])


def test_native_mx_tnd_seqused_k_route_modes(device):
    """cu_seqlens_k only, seqused_k only, and both full-length routes agree."""
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    lengths = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    for kwargs in (
        dict(cu_seqlens_k=True),
        dict(cu_seqlens_k=True, seqused_k=lengths),
        dict(cu_seqlens_k=False, seqused_k=lengths),
    ):
        out, lse = run_tnd(case, device, **kwargs)
        assert out.shape == (sum(case["q_lengths"]), 4, 128)
        assert_matches_golden(case, out, lse)


def _assert_tnd_used_rows_match_compact_golden(
    case, device, *, used_q, used_k, options=None, reference_options=None
):
    options = {} if options is None else options
    reference_options = {} if reference_options is None else reference_options
    seqused_q = (
        torch.tensor(used_q, dtype=torch.int32, device=device)
        if tuple(used_q) != tuple(case["q_lengths"])
        else None
    )
    seqused_k = (
        torch.tensor(used_k, dtype=torch.int32, device=device)
        if tuple(used_k) != tuple(case["k_lengths"])
        else None
    )
    out, lse = run_tnd(case, device, seqused_q=seqused_q, seqused_k=seqused_k, **options)
    compact = compact_tnd_case(case, used_q, used_k)
    expected, expected_lse = golden(compact, **reference_options)
    rows = tnd_used_row_index(case, used_q)
    check(out.cpu()[rows], expected)
    check_quantized_lse(lse.cpu()[:, rows], expected_lse)
    return out, lse, compact, expected, expected_lse


def test_native_mx_tnd_seqused_k_truncation_keeps_full_region_v_scale_offsets(device):
    """seqused_k truncation must not shift the next sequence's V-scale group base.

    The caller's packed V-scale buffer restarts groups at each allocated
    sequence region (cu_seqlens_k), so sequence 1 starts at ceil(100/64)=2 even
    though sequence 0 only uses 60 keys (one group).
    """
    case = tnd_case(q_lengths=(65, 33), k_lengths=(100, 129), q_heads=4, kv_heads=2, seed=42)
    _assert_tnd_used_rows_match_compact_golden(case, device, used_q=(32, 0), used_k=(60, 129))


SEQUSED_Q_MASK_CASES = [
    ({}, {}),
    ({"causal": True}, {"causal": True}),
    ({"window_size": (33, 17)}, {"window_size": (33, 17)}),
]


@pytest.mark.parametrize(
    "options,reference_options",
    SEQUSED_Q_MASK_CASES,
    ids=["plain", "causal", "window"],
)
def test_native_mx_tnd_seqused_q_used_rows_match_compact_golden(device, options, reference_options):
    case = tnd_case(q_lengths=(65, 33), k_lengths=(100, 129), q_heads=2, kv_heads=1, seed=42)
    _assert_tnd_used_rows_match_compact_golden(
        case,
        device,
        used_q=(32, 0),
        used_k=(70, 129),
        options=options,
        reference_options=reference_options,
    )


def _raw_tnd_mx_call(
    case,
    device,
    *,
    native=None,
    out=None,
    seqused_q=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
):
    """Call the raw pybind entry on a packed TND case (only route reaching out_)."""
    import flash_attn_npu_4_950 as ext

    q, k, v = (t.to(device) for t in case["qkv"])
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)
    if native is None:
        qs, ks, vs = public_scales(case, device)
        native = fa._to_native_mx_scales(
            q,
            k,
            v,
            layout=fa._LAYOUT_TND,
            page_table=None,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            cu_seqlens_q=cu_q,
        )
    native_q, native_k, native_v = native
    return ext.fwd(
        q,
        k,
        v,
        qv=None,
        out=out,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        seqused_q=seqused_q,
        seqused_k=None,
        max_seqlen_q=(case["kwargs"]["max_seqlen_q"] if max_seqlen_q is None else max_seqlen_q),
        max_seqlen_k=(case["kwargs"]["max_seqlen_k"] if max_seqlen_k is None else max_seqlen_k),
        min_seqlen_k=None,
        page_table=None,
        gather_kv_indices=None,
        softmax_scale=None,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        learnable_sink=None,
        return_lse=True,
        scheduler_metadata=None,
        layout=fa._LAYOUT_TND,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mx_scale_q=native_q,
        mx_scale_k=native_k,
        mx_scale_v=native_v,
    )


def test_native_mx_tnd_seqused_q_writes_used_rows_and_leaves_unused_rows(device):
    """A poisoned preallocated out_ keeps its bytes on every unused Q row."""
    case = tnd_case(q_lengths=(65, 33), k_lengths=(65, 33), q_heads=2, kv_heads=1, seed=42)
    used_q = (32, 0)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    total_q = sum(case["q_lengths"])
    out_pre = torch.full((total_q, 2, 128), 7.0, dtype=torch.bfloat16, device=device)
    result = _raw_tnd_mx_call(case, device, out=out_pre, seqused_q=seqused_q)
    out, lse = result[0], result[1]
    assert out.data_ptr() == out_pre.data_ptr(), "out_ must be returned as-is"

    compact = compact_tnd_case(case, used_q, case["k_lengths"])
    expected, expected_lse = golden(compact)
    rows = tnd_used_row_index(case, used_q)
    check(out.cpu()[rows], expected)
    check_quantized_lse(lse.cpu()[:, rows], expected_lse)

    unused = [r for r in range(total_q) if r not in set(rows.tolist())]
    unused_t = torch.tensor(unused, dtype=torch.long)
    assert len(unused) == total_q - sum(used_q)
    assert torch.equal(
        out.cpu()[unused_t],
        torch.full((len(unused), 2, 128), 7.0, dtype=torch.bfloat16),
    )


def test_native_mx_tnd_seqused_q_matches_bf16_contract(device):
    """BF16 FA4 950 and MX report the same packed output/LSE shapes and dtypes."""
    case = tnd_case(q_lengths=(65, 33), k_lengths=(65, 33), q_heads=2, kv_heads=1, seed=42)
    used_q = (32, 0)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    mx_out, mx_lse = run_tnd(case, device, seqused_q=seqused_q)

    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)
    q = torch.randn((sum(case["q_lengths"]), 2, 128), dtype=torch.bfloat16, device=device)
    k = torch.randn((sum(case["k_lengths"]), 1, 128), dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    bf16_out, bf16_lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=65,
        max_seqlen_k=65,
        seqused_q=seqused_q,
        return_lse=True,
    )
    assert bf16_out.shape == mx_out.shape == (sum(case["q_lengths"]), 2, 128)
    assert bf16_out.dtype == mx_out.dtype == torch.bfloat16
    assert bf16_lse.shape == mx_lse.shape == (2, sum(case["q_lengths"]))
    assert bf16_lse.dtype == mx_lse.dtype == torch.float32


@pytest.mark.parametrize("return_lse", [True, False], ids=["lse", "no-lse"])
def test_native_mx_empty_tnd_dense_matches_bf16(device, return_lse):
    case = tnd_case(q_lengths=(0,), k_lengths=(0,), q_heads=4, kv_heads=2, seed=42)
    result = run_tnd(case, device, return_lse=return_lse)
    if return_lse:
        out, lse = result
        assert lse.shape == (4, 0) and lse.dtype == torch.float32
    else:
        out = result
    assert out.shape == (0, 4, 128) and out.dtype == torch.bfloat16

    q = torch.zeros((0, 4, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((0, 2, 128), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 0], dtype=torch.int32, device=device)
    bf_result = flash_attn_varlen_func(
        q,
        k,
        k,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=0,
        max_seqlen_k=0,
        return_lse=return_lse,
    )
    if return_lse:
        bf_out, bf_lse = bf_result
        assert bf_lse.shape == lse.shape and bf_lse.dtype == lse.dtype
    else:
        bf_out = bf_result
    assert bf_out.shape == out.shape and bf_out.dtype == out.dtype


@pytest.mark.parametrize("return_lse", [True, False], ids=["lse", "no-lse"])
def test_native_mx_empty_tnd_paged_matches_bf16(device, return_lse):
    case = tnd_case(q_lengths=(0,), k_lengths=(0,), q_heads=4, kv_heads=2, seed=42)
    result = run_tnd_paged(case, device, return_lse=return_lse)
    if return_lse:
        out, lse = result
        assert lse.shape == (4, 0) and lse.dtype == torch.float32
    else:
        out = result
    assert out.shape == (0, 4, 128) and out.dtype == torch.bfloat16

    q = torch.zeros((0, 4, 128), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros_like(k_cache)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 0], dtype=torch.int32, device=device)
    seqused_k = torch.zeros((1,), dtype=torch.int32, device=device)
    bf_result = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=cu_q,
        max_seqlen_q=0,
        max_seqlen_k=0,
        seqused_k=seqused_k,
        page_table=table,
        return_lse=return_lse,
    )
    if return_lse:
        bf_out, bf_lse = bf_result
        assert bf_lse.shape == lse.shape and bf_lse.dtype == lse.dtype
    else:
        bf_out = bf_result
    assert bf_out.shape == out.shape and bf_out.dtype == out.dtype


TND_PAGED_CASES = [
    ("BBND", 128, 1),
    ("BNBD", 256, 2),
    ("BBND", 512, 1),
    ("BNBD", 1024, 1),
    ("BBND", 256, 2),
    ("BNBD", 512, 2),
]


def _decoded_tnd_paged_bf16(case, device, *, page_size, inner_layout, page_stride):
    """Decoded BF16 operands scattered like tnd_paged_cache (packed TND queries)."""
    q_dense, k_dense, v_dense = decoded_inputs(case, dtype=torch.bfloat16)
    lengths = case["k_lengths"]
    batch = len(lengths)
    kv_heads, dqk = k_dense.shape[1:]
    dv = v_dense.shape[-1]
    pages_per_batch = [(n + page_size - 1) // page_size for n in lengths]
    max_pages = max(max(pages_per_batch), 1)
    total_blocks = max(sum(pages_per_batch), 1)
    if inner_layout == "BBND":
        k_shape = (total_blocks * page_stride, page_size, kv_heads, dqk)
        v_shape = (total_blocks * page_stride, page_size, kv_heads, dv)
    else:
        k_shape = (total_blocks * page_stride, kv_heads, page_size, dqk)
        v_shape = (total_blocks * page_stride, kv_heads, page_size, dv)
    k_base = torch.zeros(k_shape, dtype=torch.bfloat16)
    v_base = torch.zeros(v_shape, dtype=torch.bfloat16)
    k_view = k_base[::page_stride]
    v_view = v_base[::page_stride]
    table = torch.zeros((batch, max_pages), dtype=torch.int32)
    next_block = 0
    koff = 0
    for b, length in enumerate(lengths):
        pages = pages_per_batch[b]
        table[b, :] = next_block
        for token in range(length):
            table[b, token // page_size] = next_block + token // page_size
        if length:
            kpad = torch.zeros((pages * page_size, kv_heads, dqk), dtype=torch.bfloat16)
            vpad = torch.zeros((pages * page_size, kv_heads, dv), dtype=torch.bfloat16)
            kpad[:length] = k_dense[koff : koff + length]
            vpad[:length] = v_dense[koff : koff + length]
            kp = kpad.reshape(pages, page_size, kv_heads, dqk)
            vp = vpad.reshape(pages, page_size, kv_heads, dv)
            sl = slice(next_block, next_block + pages)
            if inner_layout == "BBND":
                k_view[sl] = kp
                v_view[sl] = vp
            else:
                k_view[sl] = kp.transpose(1, 2)
                v_view[sl] = vp.transpose(1, 2)
        next_block += pages
        koff += length
    k_base = k_base.to(device)
    v_base = v_base.to(device)
    if inner_layout == "BBND":
        k_cache = k_base[::page_stride]
        v_cache = v_base[::page_stride]
    else:
        k_cache = k_base[::page_stride].transpose(1, 2)
        v_cache = v_base[::page_stride].transpose(1, 2)
    return q_dense.to(device), k_cache, v_cache, table.to(device)


@pytest.mark.parametrize("inner_layout,page_size,page_stride", TND_PAGED_CASES)
def test_native_mx_tnd_paged_noncontiguous_views(device, inner_layout, page_size, page_stride):
    """Packed TND queries against a paged KV cache (BBND/BNBD, strided pages)."""
    case = tnd_case(
        q_lengths=(17, 0, 33),
        k_lengths=(130, 0, 260),
        q_heads=4,
        kv_heads=2,
        seed=42,
    )
    q, k_cache, v_cache, table, qs, ks, vs, seqused_k = tnd_paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    _assert_paged_adapter_zero_copy(q, k_cache, v_cache, table)
    if inner_layout == "BNBD" or page_stride > 1:
        assert not k_cache.is_contiguous() and not v_cache.is_contiguous()
    out, lse = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        page_table=table,
        seqused_k=seqused_k,
        softmax_scale=default_scale(case),
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=True,
    )
    assert out.shape == (50, 4, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (4, 50) and lse.dtype == torch.float32
    assert_matches_golden(case, out, lse)

    bf16_q, bf16_k, bf16_v, bf16_table = _decoded_tnd_paged_bf16(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    bf16_out, bf16_lse = flash_attn_varlen_func(
        bf16_q,
        bf16_k,
        bf16_v,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        page_table=bf16_table,
        seqused_k=seqused_k,
        softmax_scale=default_scale(case),
        return_lse=True,
    )
    torch.npu.synchronize()
    assert bf16_out.shape == out.shape and bf16_out.dtype == torch.bfloat16
    assert bf16_lse.shape == lse.shape and bf16_lse.dtype == torch.float32
    check(out.cpu(), bf16_out.cpu())
    torch.testing.assert_close(lse.cpu(), bf16_lse.cpu(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "options,reference_options",
    [
        ({"causal": True}, {"causal": True}),
        ({"window_size": (64, 0)}, {"window_size": (64, 0)}),
    ],
    ids=["causal", "window"],
)
def test_native_mx_tnd_paged_masks(device, options, reference_options):
    case = tnd_case(
        q_lengths=(17, 0, 33),
        k_lengths=(130, 0, 260),
        q_heads=4,
        kv_heads=2,
        seed=42,
    )
    out, lse = run_tnd_paged(case, device, **options)
    assert_matches_golden(case, out, lse, **reference_options)


def _tnd_public_call(case, device, *, qs=None, ks=None, vs=None, **options):
    q, k, v = (t.to(device) for t in case["qkv"])
    s_q, s_k, s_v = public_scales(case, device)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        cu_seqlens_k=case["kwargs"]["cu_seqlens_k"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        mx_scale_q=s_q if qs is None else qs.to(device),
        mx_scale_k=s_k if ks is None else ks.to(device),
        mx_scale_v=s_v if vs is None else vs.to(device),
        return_lse=True,
        **options,
    )


def test_native_mx_tnd_rejects_scale_shape_and_route_mismatches(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(ValueError, match="q scale shape"):
        _tnd_public_call(case, device, qs=qs[:-1])
    with pytest.raises(ValueError, match="k scale shape"):
        _tnd_public_call(case, device, ks=ks[:-1])
    below_min = tnd_case(q_lengths=(65, 65), k_lengths=(65, 65), q_heads=4, kv_heads=2, seed=42)
    _, _, v_below = public_scales(below_min, device)
    with pytest.raises(ValueError, match="v scale shape"):
        _tnd_public_call(below_min, device, vs=v_below[:2])


def test_native_mx_tnd_rejects_v_capacity_below_per_sequence_group_sum(device):
    """Capacity >= ceil(total_k/64) passes Python but misses 1 + 4 packed groups."""
    case = tnd_case(q_lengths=(1, 193), k_lengths=(1, 193), q_heads=4, kv_heads=2, seed=42)
    _, _, vs = public_scales(case, device)
    assert vs.shape[0] == 5
    with pytest.raises(RuntimeError, match="packed sequences need 5"):
        _tnd_public_call(case, device, vs=vs[:4])


def test_native_mx_tnd_ignores_poisoned_v_scale_capacity(device):
    """Unused capacity bytes are 255 (invalid E8M0) and must never be read."""
    case = tnd_case(
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        seed=42,
        v_scale_capacity=8,
    )
    _, _, vs = public_scales(case, device)
    assert bool((vs[5:] == 255).all())
    out, lse = run_tnd(case, device)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("native_scales", [False, True], ids=["uint8", "e8m0"])
def test_native_mx_tnd_accepts_native_e8m0_scales(device, native_scales):
    case = tnd_case(
        q_lengths=(17, 33),
        k_lengths=(65, 129),
        q_heads=4,
        kv_heads=2,
        seed=42,
        native_scales=native_scales,
    )
    out, lse = run_tnd(case, device)
    assert_matches_golden(case, out, lse)


def test_native_mx_dense_accepts_native_e8m0_scales(device):
    case = native_case(
        q_lengths=(17,),
        k_lengths=(65,),
        q_heads=4,
        kv_heads=2,
        seed=42,
        native_scales=True,
    )
    out, lse = run_dense(case, device)
    assert_matches_golden(case, out, lse)


def test_native_mx_tnd_raw_host_rejects_native_scale_layout(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, _ = (t.to(device) for t in case["qkv"])
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    qs, ks, vs = public_scales(case, device)
    native_q, native_k, native_v = fa._to_native_mx_scales(
        q,
        k,
        case["qkv"][2].to(device),
        layout=fa._LAYOUT_TND,
        page_table=None,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        cu_seqlens_q=cu_q,
    )
    total_q, hq, groups = q.shape[0], q.shape[1], native_q.shape[2]
    bad_q = torch.zeros((total_q, hq, groups, 1), dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="mx_scale_q must be the native packed"):
        _raw_tnd_mx_call(case, device, native=(bad_q, native_k, native_v))
    bad_k = torch.zeros((k.shape[0] - 1, k.shape[1], groups, 2), dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="mx_scale_k must be the native packed"):
        _raw_tnd_mx_call(case, device, native=(native_q, bad_k, native_v))


# ── decision 1: output dtype / empty rows ───────────────────────────────────


def test_native_mx_output_is_bf16_and_lse_is_fp32(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device)
    assert out.dtype == torch.bfloat16, "MX output must never inherit Q's fp8 dtype"
    assert lse.dtype == torch.float32
    assert not out.requires_grad and not lse.requires_grad


def test_native_mx_all_masked_rows_are_zero_with_positive_infinity_lse(device):
    """Causal with sq > skv leaves rows with no visible key at all.

    The empty-row contract is design doc 10.7: out = 0 and LSE = +inf, matching
    BF16 FA4 950 / tensorwise FP8. The DSL Flex MX reference still writes -inf,
    which is a documented reference difference, not a kernel divergence.
    """
    case = native_case(q_lengths=(65,), k_lengths=(33,), q_heads=2, kv_heads=1, seed=42)
    out, lse = run_dense(case, device, causal=True, num_splits=1)
    expected, expected_lse = golden(case, causal=True)
    masked = torch.isposinf(expected_lse)
    assert bool(masked.any()), "the case must contain fully masked rows"
    assert_matches_golden(case, out, lse, causal=True)
    rows = masked.transpose(1, 2).unsqueeze(-1).expand_as(out.cpu())
    assert int(torch.count_nonzero(out.cpu()[rows])) == 0
    assert bool(torch.isposinf(lse.cpu()[masked]).all())
    assert not bool(torch.isneginf(lse.cpu()).any()), "no row may keep the M2-0 -inf sentinel"


@pytest.mark.parametrize("num_splits", [1, 2, 3])
def test_native_mx_flashdecode_all_masked_rows_report_positive_infinity(device, num_splits):
    """FlashDecode: a row no split can see must still combine to +inf.

    The partial sentinel is per row: a split that is empty only for this row
    keeps -FLT_MAX so the shared fwd_combine ignores it, while a row with no
    visible key anywhere in the batch's KV writes +inf (design doc 10.7).
    """
    case = native_case(q_lengths=(300,), k_lengths=(256,), q_heads=2, kv_heads=1, seed=42)
    out, lse = run_dense(case, device, causal=True, num_splits=num_splits)
    expected, expected_lse = golden(case, causal=True)
    masked = torch.isposinf(expected_lse)
    assert int(masked.sum()) == 2 * (300 - 256), "the case must mask 44 rows per head"
    assert_matches_golden(case, out, lse, causal=True)
    rows = masked.transpose(1, 2).unsqueeze(-1).expand_as(out.cpu())
    assert int(torch.count_nonzero(out.cpu()[rows])) == 0
    assert bool(torch.isposinf(lse.cpu()[masked]).all())
    assert bool(torch.isfinite(lse.cpu()[~masked]).all()), "a visible row must stay finite"


# ── denormal / tiny probability groups ──────────────────────────────────────

DENORMAL_SCALE = 0.371


def _denormal_probability_case():
    """One dominant column, one weighted column and 126 denormal columns.

    Q is all ones and K is +1 / +0.75 / -1, so with ``DENORMAL_SCALE`` the
    surviving probabilities are exp(-11.9) and exp(-95): the latter is an FP32
    denormal, which is exactly the amax the device P-scale reduction flushes.
    """
    dim, sq, skv = 128, 32, 128
    q = torch.ones((1, sq, 1, dim)).to(torch.float8_e4m3fn)
    kf = torch.full((1, skv, 1, dim), -1.0)
    kf[:, 0] = 1.0
    kf[:, 1] = 0.75
    k = kf.to(torch.float8_e4m3fn)
    v = torch.linspace(-1, 1, skv * dim).reshape(1, skv, 1, dim).to(torch.float8_e4m3fn)
    groups = (dim + 63) // 64
    q_scale = torch.full((1, sq, 1, groups, 2), 127, dtype=torch.uint8)
    k_scale = torch.full((1, skv, 1, groups, 2), 127, dtype=torch.uint8)
    v_scale = torch.full((1, (skv + 63) // 64, 1, dim, 2), 127, dtype=torch.uint8)
    return crafted_case(q=q, k=k, v=v, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)


def test_native_mx_denormal_probability_group(device):
    case = _denormal_probability_case()
    q, k, _ = case["qkv"]
    scores = (q[0, 0, 0].float() @ k[0, :, 0].float().T) * DENORMAL_SCALE
    probabilities = torch.exp(scores - scores.max())
    tiny = torch.finfo(torch.float32).tiny
    denormal = (probabilities > 0) & (probabilities < tiny)
    assert bool(denormal.any()), "the case must produce a denormal probability group"

    out, lse = run_dense(case, device, softmax_scale=DENORMAL_SCALE)
    assert_matches_golden(case, out, lse, scale=DENORMAL_SCALE)


# ── C++ vs DSL cross validation ─────────────────────────────────────────────

CROSS_CASES = [({}, {}), ({"causal": True}, {"causal": True})]


@pytest.mark.parametrize("options,reference_options", CROSS_CASES)
def test_native_mx_matches_dsl_flex(device, options, reference_options):
    """The native kernel and the DSL Flex MX kernel must agree on the same case.

    sq < skv, so no row is fully masked and the LSE comparison covers every row.
    """
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    native_out, native_lse = run_dense(case, device, **options)
    dsl_out, dsl_lse = run_dsl(case, device, **options)
    assert_matches_golden(case, native_out, native_lse, **reference_options)
    check(native_out, dsl_out.cpu())
    check_quantized_lse(native_lse.cpu(), dsl_lse.cpu())


def test_native_mx_matches_dsl_flex_on_visible_rows_only(device):
    """sq > skv causal: the two kernels agree on the rows that see a key.

    Design doc 10.7 flips the native empty-row LSE to +inf while the DSL Flex
    reference keeps -inf, so the cross validation compares LSE only on the rows
    with at least one visible key and pins the sign difference explicitly.
    """
    case = native_case(q_lengths=(65,), k_lengths=(33,), q_heads=2, kv_heads=1, seed=42)
    native_out, native_lse = run_dense(case, device, causal=True)
    dsl_out, dsl_lse = run_dsl(case, device, causal=True)
    _, native_expected_lse = golden(case, causal=True)
    _, dsl_expected_lse = golden(case, causal=True, zero_denominator_lse=-torch.inf)

    empty = torch.isposinf(native_expected_lse)
    assert bool(empty.any()), "the case must contain fully masked rows"
    assert torch.equal(empty, torch.isneginf(dsl_expected_lse))

    check(native_out, dsl_out.cpu())
    native_cpu, dsl_cpu = native_lse.cpu(), dsl_lse.cpu()
    check_quantized_lse(native_cpu[~empty], dsl_cpu[~empty])
    # The documented reference difference: same rows, opposite infinity sign.
    assert bool(torch.isposinf(native_cpu[empty]).all())
    assert bool(torch.isneginf(dsl_cpu[empty]).all())


# ── determinism ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("num_splits", [1, 3])
def test_native_mx_two_runs_are_bitwise_identical(device, num_splits):
    case = native_case(q_lengths=(65,), k_lengths=(513,), q_heads=4, kv_heads=2, seed=2026)
    first_out, first_lse = run_dense(case, device, num_splits=num_splits)
    second_out, second_lse = run_dense(case, device, num_splits=num_splits)
    assert torch.equal(first_out, second_out)
    assert torch.equal(first_lse, second_lse)


# ── decision 5: production carries no P-scale readback ──────────────────────


def test_production_extension_has_no_pscale_readback_or_spike():
    """The debug readback entry and the M1 spike must stay out of the production .so."""
    if os.environ.get("FLASH_ATTN_MX_PSCALE_DUMP") == "1":
        pytest.skip("the dump build intentionally exposes the debug entry")
    import flash_attn_npu_4_950

    assert not hasattr(flash_attn_npu_4_950, "mx_fwd_pscale_dump")
    assert not hasattr(flash_attn_npu_4_950, "mx_spike_fwd")


# ── decision 6: metadata contract ───────────────────────────────────────────

# ``real_tw_diffs`` marks the shapes where the contract pins tensorwise FP8 to a
# genuinely different schedule (tile shape / FlashDecode split); every shape must
# still record its own wire value in the quantMode field.
METADATA_SHAPES = [
    dict(max_seqlen_q=128, max_seqlen_k=512, nheads=4, nheads_kv=4, headdim=128, num_splits=0),
    dict(
        max_seqlen_q=64,
        max_seqlen_k=4096,
        nheads=16,
        nheads_kv=4,
        headdim=128,
        num_splits=0,
        real_tw_diffs=True,
    ),
    dict(
        max_seqlen_q=2,
        max_seqlen_k=4096,
        nheads=16,
        nheads_kv=4,
        headdim=128,
        num_splits=2,
        real_tw_diffs=True,
    ),
    dict(max_seqlen_q=1, max_seqlen_k=1024, nheads=8, nheads_kv=1, headdim=128, num_splits=0),
    dict(max_seqlen_q=16, max_seqlen_k=4096, nheads=8, nheads_kv=2, headdim=128, num_splits=1),
    dict(max_seqlen_q=16, max_seqlen_k=4096, nheads=8, nheads_kv=2, headdim=128, num_splits=4),
    dict(
        max_seqlen_q=8,
        max_seqlen_k=2048,
        nheads=16,
        nheads_kv=4,
        headdim=128,
        num_splits=0,
        auto_fd_core_gated=True,
    ),
]


@pytest.mark.parametrize("shape", METADATA_SHAPES)
def test_native_mx_metadata_keeps_the_unquantized_schedule(device, shape):
    """quantMode is recorded in the tiling, so MX differs from mode 0 only there."""
    real_tw_diffs = shape.get("real_tw_diffs", False)
    auto_fd_core_gated = shape.get("auto_fd_core_gated", False)
    args = {
        name: value
        for name, value in shape.items()
        if name not in ("real_tw_diffs", "auto_fd_core_gated")
    }
    lengths = torch.full((2,), args["max_seqlen_k"], dtype=torch.int32, device=device)
    args["seqused_k"] = lengths
    base = get_scheduler_metadata(**args)
    tensorwise = get_scheduler_metadata(**args, quant_mode=1)
    mx = get_scheduler_metadata(**args, quant_mode=2)

    assert mx.numel() == base.numel() == tensorwise.numel()
    mx_diffs = (mx != base).nonzero().flatten().tolist()
    assert len(mx_diffs) == 1, f"MX must keep the unquantized schedule, diffs at {mx_diffs}"
    mode_pos = mx_diffs[0]
    assert int(base[mode_pos]) == 0
    assert int(mx[mode_pos]) == 2

    tw_diffs = (tensorwise != base).nonzero().flatten().tolist()
    assert mode_pos in tw_diffs
    assert int(tensorwise[mode_pos]) == 1
    if real_tw_diffs:
        assert len(tw_diffs) > 1, f"tensorwise schedule must differ, diffs at {tw_diffs}"
    assert torch.equal(tensorwise, get_scheduler_metadata(**args, qkv_dtype=torch.float8_e4m3fn))

    if auto_fd_core_gated:
        # Heavy-row gate (fwd_tiling_policy.h::FdMultiRowSplitCount):
        # baseNum = batch * nheads_kv = 2 * 4 = 8, so FD is enabled only when
        # baseNum * 4 <= cube_core_num (32 on this board, off on 24-core parts).
        core_num = torch_npu.npu.get_device_properties(torch_npu.npu.current_device()).cube_core_num
        expected_fd = int((2 * args["nheads_kv"]) * 4 <= core_num)
        assert int(base.cpu().view(torch.int32)[24]) == expected_fd
        assert int(mx.cpu().view(torch.int32)[24]) == expected_fd

    with pytest.raises(RuntimeError):
        get_scheduler_metadata(**args, quant_mode=3)


def test_mx_metadata_heavy_row_low_core_policy(tmp_path):
    """The metadata heavy-row auto-FD branch on 32 vs 24 AIC cores.

    The board always runs with its full AIC count, so the low-core side is
    pinned by compiling the shared pure policy header directly.
    """
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the shared scheduler test")
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "fwd_tiling_policy.cpp"
    source.write_text(
        r"""
#include "fwd_tiling_policy.h"
#include <cassert>

int main() {
    // (max_seqlen_q=8, max_seqlen_k=2048, nheads=16, nheads_kv=4) with batch 2:
    // 8 base tasks, 16 KV tiles, 32 rows per base task.
    assert(fa950_plan::FdMultiRowSplitCount(8, 32, 16, 32) == 2);
    assert(fa950_plan::FdMultiRowSplitCount(8, 24, 16, 32) == 1);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "fwd_tiling_policy"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            str(source),
            "-I",
            str(root / "csrc/ascend950/flash_attn_npu_4"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_native_mx_metadata_rejects_bf16_950_unsupported_options(device):
    """The metadata compatibility placeholders stay rejected on the MX route."""
    seqused = torch.full((2,), 129, dtype=torch.int32, device=device)
    args = dict(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
        quant_mode=2,
    )
    unsupported = [
        ("seqlen_k_new", 1, "does not support seqlen_k_new"),
        (
            "cu_seqlens_k_new",
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            "does not support cu_seqlens_k_new",
        ),
        (
            "leftpad_k",
            torch.tensor([1], dtype=torch.int32, device=device),
            "does not support leftpad_k",
        ),
        ("seqlen_k_per_split", 128, "does not support seqlen_k_per_split"),
        ("pack_gqa", True, "does not support pack_gqa=True"),
    ]
    for option, value, match in unsupported:
        with pytest.raises(ValueError, match=match):
            get_scheduler_metadata(**args, **{option: value})


def test_native_mx_metadata_d512_keeps_the_unquantized_schedule(device):
    lengths = torch.full((2,), 4096, dtype=torch.int32, device=device)
    args = dict(
        max_seqlen_q=2,
        max_seqlen_k=4096,
        nheads=16,
        nheads_kv=4,
        headdim=512,
        num_splits=0,
        seqused_k=lengths,
    )
    base = get_scheduler_metadata(**args)
    mx = get_scheduler_metadata(**args, quant_mode=2)
    diffs = (mx != base).nonzero().flatten().tolist()
    assert len(diffs) == 1, f"MX must keep the unquantized schedule, diffs at {diffs}"
    assert int(base[diffs[0]]) == 0 and int(mx[diffs[0]]) == 2


def _bf16_paged(device, *, batch=1, kv_len=129, page_size=128, heads=2, kv_heads=1, dim=128):
    pages = (kv_len + page_size - 1) // page_size
    blocks = batch * pages
    key = torch.randn(blocks, page_size, kv_heads, dim, dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    table = torch.arange(blocks, dtype=torch.int32, device=device).reshape(batch, pages)
    query = torch.randn(batch, 65, heads, dim, dtype=torch.bfloat16, device=device)
    seqused = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    return query, key, value, table, seqused


def test_host_rejects_cross_mode_scheduler_metadata(device):
    """A metadata built for another quantization mode must not be reinterpreted."""
    query, key, value, table, seqused = _bf16_paged(device)
    args = dict(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=2,
        nheads_kv=1,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
    )
    unquantized = get_scheduler_metadata(**args)
    mx = get_scheduler_metadata(**args, quant_mode=2)
    common = dict(page_table=table, seqused_k=seqused, max_seqlen_k=129, return_lse=True)
    # Same-mode reuse stays valid.
    flash_attn_varlen_func(query, key, value, scheduler_metadata=unquantized, **common)
    with pytest.raises(RuntimeError, match="quantMode"):
        flash_attn_varlen_func(query, key, value, scheduler_metadata=mx, **common)
    # A metadata of unknown provenance (a clone the host never built) has no
    # host-side record, so the C++ device read of the recorded field rejects it.
    with pytest.raises(RuntimeError, match="quantMode"):
        flash_attn_varlen_func(query, key, value, scheduler_metadata=mx.clone(), **common)


def test_host_rejects_cross_mode_scheduler_metadata_during_capture(device):
    """The rejection must survive NPUGraph capture, where no device value can be read."""
    query, key, value, table, seqused = _bf16_paged(device)
    args = dict(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=2,
        nheads_kv=1,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
    )
    unquantized = get_scheduler_metadata(**args)
    mx = get_scheduler_metadata(**args, quant_mode=2)
    common = dict(page_table=table, seqused_k=seqused, max_seqlen_k=129, return_lse=True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with pytest.raises(RuntimeError, match="quantMode"):
        with torch.npu.graph(graph):
            flash_attn_varlen_func(query, key, value, scheduler_metadata=mx, **common)
    torch.npu.synchronize()
    # Same-mode reuse still captures.
    graph_ok = torch.npu.NPUGraph()
    with torch.npu.graph(graph_ok):
        out, lse, *_ = flash_attn_varlen_func(
            query, key, value, scheduler_metadata=unquantized, **common
        )
    graph_ok.replay()
    torch.npu.synchronize()


# ── B3: scheduler metadata, provenance, capture and compile ─────────────────


def _mx_dense_metadata_operands(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    metadata = get_scheduler_metadata(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
        quant_mode=2,
    )
    common = dict(
        seqused_k=seqused,
        max_seqlen_k=129,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=True,
    )
    return case, q, k, v, qs, ks, vs, seqused, metadata, common


def test_native_mx_supplied_and_auto_scheduler_metadata_match_golden(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    out_meta, lse_meta = flash_attn_varlen_func(q, k, v, scheduler_metadata=metadata, **common)
    out_dis, lse_dis = flash_attn_varlen_func(q, k, v, disable_scheduler_metadata=True, **common)
    out_auto, lse_auto = flash_attn_varlen_func(q, k, v, **common)
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_dis) and torch.equal(lse_meta, lse_dis)
    assert torch.equal(out_auto, out_dis) and torch.equal(lse_auto, lse_dis)
    assert_matches_golden(case, out_meta, lse_meta)


def test_native_mx_explicit_build_scheduler_metadata_and_conflict(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    out_build, lse_build = fa._flash_attn_forward(
        q,
        k,
        v,
        max_seqlen_k=129,
        seqused_k=seqused,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        build_scheduler_metadata=True,
    )
    out_dis, lse_dis = flash_attn_varlen_func(q, k, v, disable_scheduler_metadata=True, **common)
    torch.npu.synchronize()
    assert torch.equal(out_build, out_dis) and torch.equal(lse_build, lse_dis)
    with pytest.raises(
        RuntimeError, match="cannot request both automatic and supplied scheduler metadata"
    ):
        fa._flash_attn_forward(
            q,
            k,
            v,
            max_seqlen_k=129,
            seqused_k=seqused,
            return_lse=True,
            layout=fa._LAYOUT_BSND,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            scheduler_metadata=metadata,
            build_scheduler_metadata=True,
        )


def test_native_mx_tnd_and_paged_supplied_scheduler_metadata_match(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)
    metadata = get_scheduler_metadata(
        max_seqlen_q=33,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        quant_mode=2,
    )
    out_meta, lse_meta = run_tnd(case, device, scheduler_metadata=metadata)
    out_dis, lse_dis = run_tnd(case, device, disable_scheduler_metadata=True)
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_dis) and torch.equal(lse_meta, lse_dis)
    assert_matches_golden(case, out_meta, lse_meta)

    paged_case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    paged_q = paged_case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(paged_case, device, page_size=128)
    qs, ks, vs = padded_scales(paged_case, device, capacity)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    paged_meta = get_scheduler_metadata(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
        quant_mode=2,
    )
    common = dict(
        page_table=table,
        seqused_k=seqused,
        max_seqlen_k=129,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=True,
    )
    out_pm, lse_pm = flash_attn_varlen_func(
        paged_q, k_cache, v_cache, scheduler_metadata=paged_meta, **common
    )
    out_pd, lse_pd = flash_attn_varlen_func(
        paged_q, k_cache, v_cache, disable_scheduler_metadata=True, **common
    )
    torch.npu.synchronize()
    assert torch.equal(out_pm, out_pd) and torch.equal(lse_pm, lse_pd)
    assert_matches_golden(paged_case, out_pm, lse_pm)


def test_native_mx_scheduler_metadata_validation_and_cross_mode(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    bf16_meta = get_scheduler_metadata(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
        quant_mode=0,
    )
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        flash_attn_varlen_func(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(5976, dtype=torch.uint8),
            **common,
        )
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        flash_attn_varlen_func(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(5976, dtype=torch.int8, device=device),
            **common,
        )
    strided = torch.zeros(5976 * 2, dtype=torch.uint8, device=device)[::2]
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        flash_attn_varlen_func(q, k, v, scheduler_metadata=strided, **common)
    with pytest.raises(RuntimeError, match="incompatible mask/layout size"):
        flash_attn_varlen_func(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(10, dtype=torch.uint8, device=device),
            **common,
        )
    with pytest.raises(RuntimeError, match="quantMode=0"):
        flash_attn_varlen_func(q, k, v, scheduler_metadata=bf16_meta, **common)
    with pytest.raises(RuntimeError, match="quantMode=0"):
        flash_attn_varlen_func(q, k, v, scheduler_metadata=bf16_meta.clone(), **common)
    out_clone, lse_clone = flash_attn_varlen_func(
        q, k, v, scheduler_metadata=metadata.clone(), **common
    )
    out_dis, lse_dis = flash_attn_varlen_func(q, k, v, disable_scheduler_metadata=True, **common)
    torch.npu.synchronize()
    assert torch.equal(out_clone, out_dis) and torch.equal(lse_clone, lse_dis)
    with pytest.raises(RuntimeError, match="unsupported quantization mode"):
        get_scheduler_metadata(
            max_seqlen_q=65,
            max_seqlen_k=129,
            nheads=4,
            nheads_kv=2,
            headdim=128,
            num_splits=0,
            seqused_k=seqused,
            quant_mode=3,
        )


def test_native_mx_capture_scheduler_metadata_provenance(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    bf16_meta = get_scheduler_metadata(
        max_seqlen_q=65,
        max_seqlen_k=129,
        nheads=4,
        nheads_kv=2,
        headdim=128,
        num_splits=0,
        seqused_k=seqused,
        quant_mode=0,
    )
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="was not produced by get_scheduler_metadata"):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            flash_attn_varlen_func(q, k, v, scheduler_metadata=metadata.clone(), **common)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="quantMode=0"):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            flash_attn_varlen_func(q, k, v, scheduler_metadata=bf16_meta, **common)
    torch.npu.synchronize()
    out_eager, lse_eager = flash_attn_varlen_func(q, k, v, scheduler_metadata=metadata, **common)
    torch.npu.synchronize()
    graph_ok = torch.npu.NPUGraph()
    with torch.npu.graph(graph_ok):
        out_graph, lse_graph = flash_attn_varlen_func(
            q, k, v, scheduler_metadata=metadata, **common
        )
    graph_ok.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)


def test_native_mx_capture_auto_metadata_dense_matches_eager_and_golden(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)

    def run():
        return flash_attn_varlen_func(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=None,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )

    out_eager, lse_eager = run()
    torch.npu.synchronize()
    assert_matches_golden(case, out_eager, lse_eager)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph, lse_graph = run()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)


def test_native_mx_capture_auto_metadata_tnd_matches_eager_and_golden(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)

    def run():
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=33,
            max_seqlen_k=None,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )

    out_eager, lse_eager = run()
    torch.npu.synchronize()
    assert_matches_golden(case, out_eager, lse_eager)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph, lse_graph = run()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)


def test_native_mx_capture_auto_metadata_paged_matches_eager_and_golden(device):
    case = native_case(q_lengths=(16,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(case, device, page_size=128)
    qs, ks, vs = padded_scales(case, device, capacity)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)

    def run():
        return flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            page_table=table,
            seqused_k=seqused,
            max_seqlen_q=16,
            max_seqlen_k=None,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )

    out_eager, lse_eager = run()
    torch.npu.synchronize()
    assert_matches_golden(case, out_eager, lse_eager)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph, lse_graph = run()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)


def test_native_mx_torch_compile_matches_eager(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)

    # Use the interface module entry so the test harness's timing wrapper (which
    # reads time.perf_counter) is not inside the compiled graph.
    def fn(q, k, v, qs, ks, vs, cu_q, cu_k):
        return fa.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=33,
            max_seqlen_k=129,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )

    out_eager, lse_eager = fn(q, k, v, qs, ks, vs, cu_q, cu_k)
    torch.npu.synchronize()
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_compiled, lse_compiled = compiled(q, k, v, qs, ks, vs, cu_q, cu_k)
    torch.npu.synchronize()
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(lse_compiled, lse_eager)
    assert_matches_golden(case, out_compiled, lse_compiled)


# ── Phase-A gaps ────────────────────────────────────────────────────────────


def test_native_mx_rejects_unsupported_head_dim(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=300, seed=42)
    query, key, value = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(ValueError, match="head dimension"):
        flash_attn_func(
            query, key, value, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, return_lse=True
        )


def _capture_exception(fn):
    with pytest.raises(Exception) as excinfo:
        fn()
    return excinfo.value


def _assert_same_runtime_error(bf16_fn, mx_fn, expected):
    """BF16 FA4 950 and MX must reject with the same class and exact text."""
    bf16_exc = _capture_exception(bf16_fn)
    mx_exc = _capture_exception(mx_fn)
    assert type(bf16_exc) is RuntimeError
    assert type(mx_exc) is type(bf16_exc)
    assert str(bf16_exc) == expected
    assert str(mx_exc) == expected
    return mx_exc


def _bf16_paged_call(device, q, k_cache, v_cache, table, *, batch, kv_len, layout=fa._LAYOUT_BSND):
    bf16_q = torch.zeros_like(q, dtype=torch.bfloat16)
    bf16_k = torch.zeros_like(k_cache, dtype=torch.bfloat16)
    bf16_v = torch.zeros_like(v_cache, dtype=torch.bfloat16)
    seqused = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    return fa._flash_attn_forward(
        bf16_q,
        bf16_k,
        bf16_v,
        seqused_k=seqused,
        max_seqlen_k=kv_len,
        page_table=table,
        return_lse=True,
        layout=layout,
    )


def test_native_mx_rejects_paged_bnsd(device):
    """Paged + BNSD stays rejected exactly like BF16 FA4 950 (design doc 10.9).

    BF16 v4 rejects BNSD + page_table in mha_fwd.cpp with a RuntimeError. MX
    keeps the same legal combinations, so both the Python adapter and the raw
    C++ host must raise the same RuntimeError and the exact same message.
    """
    expected = (
        "950 backend (v4) BNSD layout requires rank-4, non-paged key/value tensors with "
        "the same (B, H, S, D) layout as the query"
    )
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    query = case["qkv"][0].to(device).transpose(1, 2).contiguous()
    key = case["qkv"][1].to(device).transpose(1, 2).contiguous()
    value = case["qkv"][2].to(device).transpose(1, 2).contiguous()
    qs, ks, vs = (s.transpose(1, 2).contiguous() for s in public_scales(case, device))
    table = torch.arange(2, dtype=torch.int32, device=device).reshape(1, 2)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    bf16_q = torch.zeros_like(query, dtype=torch.bfloat16)
    bf16_k = torch.zeros_like(key, dtype=torch.bfloat16)
    bf16_v = torch.zeros_like(value, dtype=torch.bfloat16)
    _assert_same_runtime_error(
        lambda: fa._flash_attn_forward(
            bf16_q,
            bf16_k,
            bf16_v,
            seqused_k=seqused,
            max_seqlen_k=129,
            page_table=table,
            return_lse=True,
            layout=fa._LAYOUT_BNSD,
        ),
        lambda: fa._flash_attn_forward(
            query,
            key,
            value,
            seqused_k=seqused,
            max_seqlen_k=129,
            page_table=table,
            return_lse=True,
            layout=fa._LAYOUT_BNSD,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        ),
        expected,
    )

    # The raw pybind entry bypasses the Python adapter; the C++ host must
    # enforce the same BNSD+paged rejection with the same class and text.
    import flash_attn_npu_4_950 as ext

    placeholder = torch.zeros(1, dtype=torch.uint8, device=device)
    raw_exc = _capture_exception(
        lambda: ext.fwd(
            query,
            key,
            value,
            qv=None,
            out=None,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=seqused,
            max_seqlen_q=None,
            max_seqlen_k=129,
            min_seqlen_k=None,
            page_table=table,
            gather_kv_indices=None,
            softmax_scale=None,
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            num_splits=0,
            pack_gqa=None,
            learnable_sink=None,
            return_lse=True,
            scheduler_metadata=None,
            layout=fa._LAYOUT_BNSD,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            mx_scale_q=placeholder,
            mx_scale_k=placeholder,
            mx_scale_v=placeholder,
        )
    )
    assert type(raw_exc) is RuntimeError and str(raw_exc) == expected


def test_native_mx_rejects_ambiguous_scale_routes(device):
    """The native MX route takes mx_scale_* only: no scales= container, no Flex."""
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    query, key, value = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(NotImplementedError, match="not both"):
        flash_attn_func(
            query,
            key,
            value,
            scales=BlockScales(q=qs, k=ks, v=vs),
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )
    with pytest.raises(NotImplementedError, match="Flex"):
        flash_attn_func(
            query,
            key,
            value,
            score_mod=lambda score: score,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )


# ── validation coverage: scales, autograd, rejected BF16-950 options, paged ──


def _mx_forward_case(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    return q, k, v, qs, ks, vs


def _mx_paged_inputs(device, *, batch=1, q_len=65, kv_len=129, page_size=128):
    """Paged MX operands including the logical scales padded to page capacity."""
    case = native_case(
        q_lengths=(q_len,) * batch,
        k_lengths=(kv_len,) * batch,
        q_heads=4,
        kv_heads=2,
        dim=128,
        dim_v=128,
        seed=42,
    )
    q = case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(case, device, page_size=page_size)
    qs, ks, vs = padded_scales(case, device, capacity)
    return q, k_cache, v_cache, table, qs, ks, vs


def _mx_paged_call(device, q, k_cache, v_cache, table, qs, ks, vs, *, batch, kv_len):
    return flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        page_table=table,
        seqused_k=torch.full((batch,), kv_len, dtype=torch.int32, device=device),
        max_seqlen_k=kv_len,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=True,
    )


PAGE_SIZE_ERROR = "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024"


@pytest.mark.parametrize("page_size", [1, 2, 3, 64])
def test_native_mx_rejects_invalid_page_size(device, page_size):
    """Only page sizes 128/256/512/1024 are legal, with the exact BF16 rejection."""
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device, page_size=page_size)
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, table, batch=1, kv_len=129),
        lambda: _mx_paged_call(device, q, k_cache, v_cache, table, qs, ks, vs, batch=1, kv_len=129),
        PAGE_SIZE_ERROR,
    )


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.int8, torch.float32], ids=["int64", "int8", "float32"]
)
def test_native_mx_rejects_invalid_page_table_dtype(device, dtype):
    expected = "page_table must have dtype int32"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device)
    bad_table = table.to(dtype)
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, bad_table, batch=1, kv_len=129),
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, bad_table, qs, ks, vs, batch=1, kv_len=129
        ),
        expected,
    )


def test_native_mx_rejects_cpu_page_table(device):
    expected = "page_table must be on the same NPU device as query"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device)
    cpu_table = table.cpu()
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, cpu_table, batch=1, kv_len=129),
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, cpu_table, qs, ks, vs, batch=1, kv_len=129
        ),
        expected,
    )


def test_native_mx_rejects_rank3_page_table(device):
    """MX enforces rank-2 page_table per design doc 10.8 D2.

    BF16 950's host has no rank-2 check and accepts a rank-3 page_table; the MX
    host adds the explicit rank-2 rejection with its fixed text.
    """
    expected = "page_table must be rank 2"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device)
    bad_table = table.unsqueeze(0)
    exc = _capture_exception(
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, bad_table, qs, ks, vs, batch=1, kv_len=129
        )
    )
    assert type(exc) is RuntimeError and str(exc) == expected


def test_native_mx_rejects_page_table_batch_mismatch(device):
    expected = "page_table batch dimension must match query batch size"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device, batch=2)
    bad_table = table[:1]
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, bad_table, batch=2, kv_len=129),
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, bad_table, qs, ks, vs, batch=2, kv_len=129
        ),
        expected,
    )


def test_native_mx_rejects_dim0_strided_page_table(device):
    """A stride(-1)==1 table with a strided batch axis must reach C++ and fail."""
    expected = "page_table must be contiguous"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device, batch=2)
    base = torch.zeros((4, table.shape[1]), dtype=torch.int32, device=device)
    base[::2].copy_(table)
    strided = base[::2]
    assert strided.stride(-1) == 1 and not strided.is_contiguous()
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, strided, batch=2, kv_len=129),
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, strided, qs, ks, vs, batch=2, kv_len=129
        ),
        expected,
    )


def test_native_mx_does_not_canonicalize_noncontiguous_page_table(device):
    """The MX adapter must not silently copy a stride(-1)!=1 page_table.

    BF16's Python adapter canonicalizes this view through _maybe_contiguous; MX
    bypasses that canonicalization per design doc 10.8 D2 and lets the host
    reject it with the shared contiguous error text.
    """
    expected = "page_table must be contiguous"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device, batch=2)
    strided = table.t().contiguous().t()
    assert strided.stride(-1) != 1 and not strided.is_contiguous()
    exc = _capture_exception(
        lambda: _mx_paged_call(
            device, q, k_cache, v_cache, strided, qs, ks, vs, batch=2, kv_len=129
        )
    )
    assert type(exc) is RuntimeError and str(exc) == expected


def test_native_mx_rejects_empty_paged_blocks(device):
    expected = "paged KV cache and page_table must contain at least one block"
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(device)
    empty_k, empty_v, empty_table = k_cache[:0], v_cache[:0], table[:, :0]
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, empty_k, empty_v, empty_table, batch=1, kv_len=129),
        lambda: _mx_paged_call(
            device, q, empty_k, empty_v, empty_table, qs, ks, vs, batch=1, kv_len=129
        ),
        expected,
    )


@pytest.mark.parametrize(
    "variant, match",
    [
        ("page-size-1", PAGE_SIZE_ERROR),
        ("page-size-2", PAGE_SIZE_ERROR),
        ("page-size-3", PAGE_SIZE_ERROR),
        ("page-size-64", PAGE_SIZE_ERROR),
        ("cpu-table", "page_table must be on the same NPU device as query"),
        ("dtype-int64", "page_table must have dtype int32"),
        ("dtype-int8", "page_table must have dtype int32"),
        ("dtype-float32", "page_table must have dtype int32"),
        ("dim0-strided", "page_table must be contiguous"),
        ("rank-3", "page_table must be rank 2"),
        ("non-contiguous", "page_table must be contiguous"),
        ("batch-mismatch", "page_table batch dimension must match query batch size"),
        ("empty-blocks", "paged KV cache and page_table must contain at least one block"),
    ],
)
def test_native_mx_empty_query_still_validates_paged_inputs(device, variant, match):
    """D1/D2 checks run before the seqlen_q == 0 early return.

    BF16-enforced checks are also compared for exact class/text. Rank-3 is
    accepted by BF16 but rejected by MX per 10.8 D2, and BF16 canonicalizes a
    stride(-1)!=1 table while MX rejects it without canonicalization.
    """
    batch = 2 if variant in {"dim0-strided", "non-contiguous", "batch-mismatch"} else 1
    page_size = int(variant.split("-")[-1]) if variant.startswith("page-size-") else 128
    q, k_cache, v_cache, table, qs, ks, vs = _mx_paged_inputs(
        device, batch=batch, page_size=page_size
    )
    empty_k, empty_v = k_cache, v_cache
    if variant == "cpu-table":
        table = table.cpu()
    elif variant == "dtype-int64":
        table = table.to(torch.int64)
    elif variant == "dtype-int8":
        table = table.to(torch.int8)
    elif variant == "dtype-float32":
        table = table.to(torch.float32)
    elif variant == "dim0-strided":
        base = torch.zeros((2 * batch, table.shape[1]), dtype=torch.int32, device=device)
        base[::2].copy_(table)
        table = base[::2]
        assert table.stride(-1) == 1 and not table.is_contiguous()
    elif variant == "rank-3":
        table = table.unsqueeze(0)
    elif variant == "non-contiguous":
        table = table.t().contiguous().t()
        assert table.stride(-1) != 1 and not table.is_contiguous()
    elif variant == "batch-mismatch":
        table = table[:1]
    elif variant == "empty-blocks":
        empty_k, empty_v = k_cache[:0], v_cache[:0]
        table = table[:, :0]

    def mx_call():
        return _mx_paged_call(
            device,
            q[:, :0],
            empty_k,
            empty_v,
            table,
            qs[:, :0],
            ks,
            vs,
            batch=batch,
            kv_len=129,
        )

    if variant in {"rank-3", "non-contiguous"}:
        exc = _capture_exception(mx_call)
        assert type(exc) is RuntimeError and str(exc) == match
    else:
        _assert_same_runtime_error(
            lambda: _bf16_paged_call(
                device,
                q[:, :0],
                empty_k,
                empty_v,
                table,
                batch=batch,
                kv_len=129,
            ),
            mx_call,
            match,
        )


@pytest.mark.parametrize("grad_tensor", ["q", "k", "v"])
def test_native_mx_rejects_requires_grad_inputs(device, grad_tensor):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    tensors = {"q": q, "k": k, "v": v}
    tensors[grad_tensor].requires_grad_(True)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        flash_attn_func(q, k, v, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, return_lse=True)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        flash_attn_varlen_func(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )
    with pytest.raises(NotImplementedError, match="MXFP8 supports inference forward only"):
        fa._flash_attn_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            return_lse=True,
            layout=fa._LAYOUT_BSND,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )
    # The raw pybind entry bypasses the Python adapter; the C++ MX host must
    # reject autograd-tracked operands itself.
    import flash_attn_npu_4_950 as ext

    native = fa._to_native_mx_scales(
        q.detach(),
        k.detach(),
        v.detach(),
        layout=fa._LAYOUT_BSND,
        page_table=None,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    with pytest.raises(NotImplementedError, match="inference forward only"):
        ext.fwd(
            q,
            k,
            v,
            qv=None,
            out=None,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=seqused,
            max_seqlen_q=None,
            max_seqlen_k=129,
            min_seqlen_k=None,
            page_table=None,
            gather_kv_indices=None,
            softmax_scale=None,
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            num_splits=0,
            pack_gqa=None,
            learnable_sink=None,
            return_lse=True,
            scheduler_metadata=None,
            layout=fa._LAYOUT_BSND,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )


@pytest.mark.parametrize("missing", ["q", "k", "v"])
def test_native_mx_rejects_missing_scale(device, missing):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    scales = {"mx_scale_q": qs, "mx_scale_k": ks, "mx_scale_v": vs}
    scales[f"mx_scale_{missing}"] = None
    with pytest.raises(ValueError, match="all three tensors"):
        flash_attn_func(q, k, v, return_lse=True, **scales)


def test_native_mx_rejects_wrong_scale_dtype(device):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        flash_attn_func(
            q,
            k,
            v,
            mx_scale_q=qs.float(),
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )


@pytest.mark.parametrize("role", ["q", "k", "v"])
def test_native_mx_rejects_wrong_scale_shape(device, role):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    scales = {"mx_scale_q": qs, "mx_scale_k": ks, "mx_scale_v": vs}
    scales[f"mx_scale_{role}"] = scales[f"mx_scale_{role}"][:, :-1]
    with pytest.raises(ValueError, match=f"native MXFP8 {role} scale shape must be"):
        flash_attn_func(q, k, v, return_lse=True, **scales)


def test_native_mx_rejects_cpu_scale(device):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    with pytest.raises(ValueError, match="must be on the query device"):
        flash_attn_func(
            q,
            k,
            v,
            mx_scale_q=qs.cpu(),
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )


def test_native_mx_rejects_tensorwise_descale_with_block_scales(device):
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        fa._flash_attn_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            return_lse=True,
            layout=fa._LAYOUT_BSND,
            q_descale=torch.ones((1, 2), dtype=torch.float32, device=device),
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )


def test_native_mx_keeps_bf16_v4_rejections(device):
    """Rejections BF16 FA4 950 applies must stay rejected on the MX route."""
    q, k, v, qs, ks, vs = _mx_forward_case(device)
    bf16_q = torch.zeros((1, 65, 4, 128), dtype=torch.bfloat16, device=device)
    bf16_k = torch.zeros((1, 129, 2, 128), dtype=torch.bfloat16, device=device)
    bf16_v = torch.zeros_like(bf16_k)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    mx_common = dict(
        seqused_k=seqused,
        max_seqlen_k=129,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    bf16_common = dict(
        seqused_k=seqused,
        max_seqlen_k=129,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
    )
    options = [
        ("min_seqlen_k", 1),
        ("gather_kv_indices", torch.zeros(1, dtype=torch.int32, device=device)),
        ("learnable_sink", torch.zeros(4, dtype=torch.float32, device=device)),
        ("pack_gqa", True),
        ("softcap", -1.0),
        ("num_splits", -1),
    ]
    for option, value in options:
        with pytest.raises(RuntimeError, match=option):
            fa._flash_attn_forward(q, k, v, **mx_common, **{option: value})
        with pytest.raises(RuntimeError, match=option):
            fa._flash_attn_forward(bf16_q, bf16_k, bf16_v, **bf16_common, **{option: value})
    with pytest.raises(NotImplementedError, match="does not support qv"):
        fa._flash_attn_forward(q, k, v, qv=v, **mx_common)
    with pytest.raises(NotImplementedError, match="does not support qv"):
        fa._flash_attn_forward(bf16_q, bf16_k, bf16_v, qv=bf16_v, **bf16_common)


# ── design doc 10.7: the empty-row contract, reconciled against BF16 ─────────
#
# Every row that sees no key at all must write out = 0 and LSE = +inf, exactly
# where BF16 FA4 950 writes them. The scenarios below are the four the contract
# names: an empty KV, causal sq > skv, a sliding window that is empty for the
# top rows, and a batch whose KV length is 0 while its neighbour is live.
#
# TND zero-length sequences are covered by the B1 packed-query tests above;
# design doc 10.6 keeps that packed contract aligned with BF16.

EMPTY_ROW_SCENARIOS = [
    dict(
        id="seqused-k-zero",
        batch=1,
        q_len=64,
        kv_len=128,
        seqused_k=(0,),
        options={},
        reference_options=None,
        empty_rows=128,
    ),
    dict(
        id="causal-sq-gt-skv",
        batch=1,
        q_len=65,
        kv_len=33,
        seqused_k=(33,),
        options={"causal": True},
        reference_options={"causal": True},
        empty_rows=64,
    ),
    dict(
        id="swa-empty-window",
        batch=1,
        q_len=65,
        kv_len=33,
        seqused_k=(33,),
        options={"window_size_left": 4, "window_size_right": 0},
        reference_options={"window_size": (4, 0)},
        empty_rows=64,
    ),
    dict(
        id="full-mask-row-batch",
        batch=2,
        q_len=64,
        kv_len=128,
        seqused_k=(0, 128),
        options={},
        reference_options=None,
        empty_rows=128,
    ),
]

EMPTY_ROW_IDS = [scenario["id"] for scenario in EMPTY_ROW_SCENARIOS]


def _empty_row_operands(device, scenario):
    case = native_case(
        q_lengths=(scenario["q_len"],) * scenario["batch"],
        k_lengths=(scenario["kv_len"],) * scenario["batch"],
        q_heads=2,
        kv_heads=1,
        dim=128,
        dim_v=128,
        seed=42,
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.tensor(scenario["seqused_k"], dtype=torch.int32, device=device)
    return case, q, k, v, qs, ks, vs, seqused


@pytest.mark.parametrize("scenario", EMPTY_ROW_SCENARIOS, ids=EMPTY_ROW_IDS)
def test_native_mx_empty_rows_match_bf16(device, scenario):
    """out = 0 / LSE = +inf at exactly the rows BF16 FA4 950 empties."""
    case, q, k, v, qs, ks, vs, seqused = _empty_row_operands(device, scenario)
    mx_out, mx_lse = fa._flash_attn_forward(
        q,
        k,
        v,
        seqused_k=seqused,
        max_seqlen_k=scenario["kv_len"],
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        **scenario["options"],
    )

    bf16_q = torch.zeros(
        (scenario["batch"], scenario["q_len"], 2, 128), dtype=torch.bfloat16, device=device
    )
    bf16_k = torch.zeros(
        (scenario["batch"], scenario["kv_len"], 1, 128), dtype=torch.bfloat16, device=device
    )
    bf16_out, bf16_lse = fa._flash_attn_forward(
        bf16_q,
        bf16_k,
        bf16_k,
        seqused_k=seqused,
        max_seqlen_k=scenario["kv_len"],
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        **scenario["options"],
    )

    mx_lse_cpu = mx_lse.cpu().float()
    bf16_lse_cpu = bf16_lse.cpu().float()
    assert not bool(torch.isnan(mx_lse_cpu).any()), "an empty row must never produce NaN"
    assert not bool(torch.isneginf(mx_lse_cpu).any()), "the M2-0 -inf sentinel is gone"

    empty = torch.isposinf(bf16_lse_cpu)
    assert int(empty.sum()) == scenario["empty_rows"]
    assert torch.equal(torch.isposinf(mx_lse_cpu), empty), "the empty rows must be identical"

    rows = empty.transpose(1, 2).unsqueeze(-1)
    assert int(torch.count_nonzero(mx_out.cpu()[rows.expand_as(mx_out.cpu())])) == 0
    assert int(torch.count_nonzero(bf16_out.cpu()[rows.expand_as(bf16_out.cpu())])) == 0

    if scenario["reference_options"] is not None:
        assert_matches_golden(case, mx_out, mx_lse, **scenario["reference_options"])


# ── design doc 10.6: a dense seqlen_q == 0 ──────────────────────────────────
#
# The host must early-return without a kernel launch, a workspace, device
# metadata or a device synchronize: the whole observable contract is the empty
# BF16 out and the empty FP32 LSE. BNSD also returns the contiguous BSND block.


def _mx_empty_query_operands(device, *, q_heads, kv_heads, kv_len):
    """A real native_case sliced to seqlen_q == 0, public scale shapes preserved."""
    case = native_case(
        q_lengths=(64,),
        k_lengths=(kv_len,),
        q_heads=q_heads,
        kv_heads=kv_heads,
        dim=128,
        dim_v=128,
        seed=42,
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    return q[:, :0], k, v, qs[:, :0], ks, vs


def _bf16_empty_query_operands(device, *, q_heads, kv_heads, kv_len):
    q = torch.zeros((1, 0, q_heads, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, kv_len, kv_heads, 128), dtype=torch.bfloat16, device=device)
    return q, k, torch.zeros_like(k)


@pytest.mark.parametrize("layout", [fa._LAYOUT_BSND, fa._LAYOUT_BNSD], ids=["BSND", "BNSD"])
@pytest.mark.parametrize("return_lse", [True, False], ids=["lse", "no-lse"])
def test_native_mx_empty_query_matches_bf16(device, layout, return_lse):
    """The empty-query contract, shape for shape with BF16 FA4 950."""
    q, k, v, qs, ks, vs = _mx_empty_query_operands(device, q_heads=4, kv_heads=2, kv_len=129)
    bf16_q, bf16_k, bf16_v = _bf16_empty_query_operands(device, q_heads=4, kv_heads=2, kv_len=129)
    if layout == fa._LAYOUT_BNSD:
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        qs, ks, vs = (s.transpose(1, 2).contiguous() for s in (qs, ks, vs))
        bf16_q, bf16_k, bf16_v = (t.transpose(1, 2).contiguous() for t in (bf16_q, bf16_k, bf16_v))
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)

    mx_out, mx_lse = fa._flash_attn_forward(
        q,
        k,
        v,
        seqused_k=seqused,
        max_seqlen_k=129,
        return_lse=return_lse,
        layout=layout,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    bf16_out, bf16_lse = fa._flash_attn_forward(
        bf16_q,
        bf16_k,
        bf16_v,
        seqused_k=seqused,
        max_seqlen_k=129,
        return_lse=return_lse,
        layout=layout,
    )

    # BNSD also returns the contiguous BSND block.
    assert mx_out.shape == bf16_out.shape == (1, 0, 4, 128)
    assert mx_out.dtype == bf16_out.dtype == torch.bfloat16
    assert mx_out.numel() == 0 and bf16_out.numel() == 0
    assert mx_lse.shape == bf16_lse.shape
    assert mx_lse.dtype == bf16_lse.dtype == torch.float32
    assert mx_lse.numel() == 0
    assert mx_lse.shape == ((1, 4, 0) if return_lse else (0,))


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 2), (4, 1), (2, 2)], ids=["gqa", "mqa", "mha"])
def test_native_mx_empty_query_head_layouts(device, q_heads, kv_heads):
    """GQA / MQA / MHA all take the same empty-query path."""
    q, k, v, qs, ks, vs = _mx_empty_query_operands(
        device, q_heads=q_heads, kv_heads=kv_heads, kv_len=129
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    out, lse = fa._flash_attn_forward(
        q,
        k,
        v,
        seqused_k=seqused,
        max_seqlen_k=129,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    assert out.shape == (1, 0, q_heads, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (1, q_heads, 0) and lse.dtype == torch.float32


def _raw_empty_query_call(device, *, out, q, k, v, qs, ks, vs, seqused):
    """The raw pybind entry, which is the only route that reaches out_.

    The raw entry bypasses the Python adapter, so it needs the NATIVE head-major
    scale buffers: the public ``BlockScales`` are converted here exactly the way
    ``_flash_attn_forward`` converts them before calling the same binding.
    """
    import flash_attn_npu_4_950 as ext

    native_q, native_k, native_v = fa._to_native_mx_scales(
        q,
        k,
        v,
        layout=fa._LAYOUT_BSND,
        page_table=None,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )

    return ext.fwd(
        q,
        k,
        v,
        qv=None,
        out=out,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=seqused,
        max_seqlen_q=None,
        max_seqlen_k=129,
        min_seqlen_k=None,
        page_table=None,
        gather_kv_indices=None,
        softmax_scale=None,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        learnable_sink=None,
        return_lse=True,
        scheduler_metadata=None,
        layout=fa._LAYOUT_BSND,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mx_scale_q=native_q,
        mx_scale_k=native_k,
        mx_scale_v=native_v,
    )


def test_native_mx_empty_query_preallocated_out(device):
    """A preallocated out_ is validated and returned as-is.

    ``_flash_attn_forward`` is a ``torch.library.custom_op`` that rejects out_
    for every query length (PyTorch aliasing), so the out_ contract is covered
    through the raw pybind entry.
    """
    q, k, v, qs, ks, vs = _mx_empty_query_operands(device, q_heads=4, kv_heads=2, kv_len=129)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    out_pre = torch.empty((1, 0, 4, 128), dtype=torch.bfloat16, device=device)
    result = _raw_empty_query_call(
        device, out=out_pre, q=q, k=k, v=v, qs=qs, ks=ks, vs=vs, seqused=seqused
    )
    out, lse = result[0], result[1]
    assert out.data_ptr() == out_pre.data_ptr(), "out_ must be returned, not replaced"
    assert out.shape == (1, 0, 4, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (1, 4, 0) and lse.dtype == torch.float32

    with pytest.raises(RuntimeError, match="output dtype"):
        _raw_empty_query_call(
            device,
            out=torch.empty((1, 0, 4, 128), dtype=torch.float32, device=device),
            q=q,
            k=k,
            v=v,
            qs=qs,
            ks=ks,
            vs=vs,
            seqused=seqused,
        )
    with pytest.raises(RuntimeError, match="output shape"):
        _raw_empty_query_call(
            device,
            out=torch.empty((1, 1, 4, 128), dtype=torch.bfloat16, device=device),
            q=q,
            k=k,
            v=v,
            qs=qs,
            ks=ks,
            vs=vs,
            seqused=seqused,
        )


@pytest.mark.parametrize("page_size", [128, 256, 512, 1024])
def test_native_mx_empty_query_paged_kv(device, page_size):
    """Paged KV with a zero-length query takes the same early return."""
    case = native_case(
        q_lengths=(64,), k_lengths=(129,), q_heads=4, kv_heads=2, dim=128, dim_v=128, seed=42
    )
    q = case["qkv"][0].to(device)[:, :0]
    k_cache, v_cache, table, capacity = paged_cache(case, device, page_size=page_size)
    qs, ks, vs = padded_scales(case, device, capacity)
    qs = qs[:, :0]
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    out, lse = fa._flash_attn_forward(
        q,
        k_cache,
        v_cache,
        seqused_k=seqused,
        max_seqlen_k=129,
        page_table=table,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )

    bf16_q = torch.zeros((1, 0, 4, 128), dtype=torch.bfloat16, device=device)
    bf16_cache = torch.zeros_like(k_cache, dtype=torch.bfloat16)
    bf16_out, bf16_lse = fa._flash_attn_forward(
        bf16_q,
        bf16_cache,
        bf16_cache,
        seqused_k=seqused,
        max_seqlen_k=129,
        page_table=table,
        return_lse=True,
        layout=fa._LAYOUT_BSND,
    )
    assert out.shape == bf16_out.shape == (1, 0, 4, 128)
    assert out.dtype == torch.bfloat16 and out.numel() == 0
    assert lse.shape == bf16_lse.shape == (1, 4, 0)
    assert lse.dtype == torch.float32


def test_native_mx_empty_query_still_rejects_zero_batch(device):
    """The empty-query fast path must not weaken the batch > 0 rejection.

    Every operand is cut to batch 0 (q additionally to seqlen_q 0), so the host
    reaches its own ``batch > 0`` check instead of a shape-mismatch check.
    """
    case = native_case(
        q_lengths=(64,), k_lengths=(129,), q_heads=4, kv_heads=2, dim=128, dim_v=128, seed=42
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    q, k, v = q[:0, :0], k[:0], v[:0]
    qs, ks, vs = qs[:0, :0], ks[:0], vs[:0]
    assert q.shape == (0, 0, 4, 128) and k.shape == (0, 129, 2, 128) and v.shape == k.shape
    with pytest.raises(RuntimeError, match="positive batch"):
        fa._flash_attn_forward(
            q,
            k,
            v,
            seqused_k=torch.zeros((0,), dtype=torch.int32, device=device),
            max_seqlen_k=129,
            return_lse=True,
            layout=fa._LAYOUT_BSND,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )


# ── B4: MX FlashDecode, TND partials and combine contract ───────────────────


def _mx_cube_core_num():
    return torch_npu.npu.get_device_properties(torch_npu.npu.current_device()).cube_core_num


def test_native_mx_flashdecode_auto_explicit_and_determinism(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    out_auto, lse_auto = run_dense(case, device, num_splits=0)
    out_auto2, lse_auto2 = run_dense(case, device, num_splits=0)
    out_e1, lse_e1 = run_dense(case, device, num_splits=1)
    out_e2, lse_e2 = run_dense(case, device, num_splits=2)
    out_e2b, lse_e2b = run_dense(case, device, num_splits=2)
    out_e3, lse_e3 = run_dense(case, device, num_splits=3)
    torch.npu.synchronize()
    # Auto split count depends on the base task count, which GQA head fusion
    # reduces; assert auto determinism and golden correctness rather than
    # pinning it to one explicit split.
    assert torch.equal(out_auto, out_auto2)
    assert torch.equal(lse_auto, lse_auto2)
    assert torch.equal(out_e2, out_e2b)
    assert torch.equal(lse_e2, lse_e2b)
    assert_matches_golden(case, out_auto, lse_auto)
    assert_matches_golden(case, out_e1, lse_e1)
    assert_matches_golden(case, out_e3, lse_e3)

    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    out_nl = flash_attn_func(
        q,
        k,
        v,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
        return_lse=False,
        num_splits=2,
    )
    torch.npu.synchronize()
    assert isinstance(out_nl, torch.Tensor)
    assert torch.equal(out_nl, out_e2)


def test_native_mx_flashdecode_eligibility_and_explicit_splits(device):
    # q > 16 is outside the FlashDecode shape gate: auto stays non-FD and an
    # explicit split falls back to the same non-FD result.
    case = native_case(q_lengths=(65,), k_lengths=(513,), q_heads=8, kv_heads=2, seed=42)
    out_auto, lse_auto = run_dense(case, device, num_splits=0)
    out_e1, lse_e1 = run_dense(case, device, num_splits=1)
    out_e2, lse_e2 = run_dense(case, device, num_splits=2)
    torch.npu.synchronize()
    assert torch.equal(out_auto, out_e1) and torch.equal(lse_auto, lse_e1)
    assert torch.equal(out_auto, out_e2) and torch.equal(lse_auto, lse_e2)
    assert_matches_golden(case, out_auto, lse_auto)

    # 13 KV tiles is below the auto-FD minimum of 16 tiles, so auto stays at 1
    # while an explicit split still runs the FlashDecode path.
    case2 = native_case(q_lengths=(16,), k_lengths=(1537,), q_heads=8, kv_heads=2, seed=42)
    out_a, lse_a = run_dense(case2, device, num_splits=0)
    out_1, lse_1 = run_dense(case2, device, num_splits=1)
    out_2, lse_2 = run_dense(case2, device, num_splits=2)
    torch.npu.synchronize()
    assert torch.equal(out_a, out_1) and torch.equal(lse_a, lse_1)
    assert_matches_golden(case2, out_a, lse_a)
    assert_matches_golden(case2, out_2, lse_2)


def test_native_mx_flashdecode_matches_bf16_on_decoded_inputs(device):
    """Decoded MX operands fed to BF16 FlashDecode agree with the MX result."""
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    mx_out, mx_lse = run_dense(case, device, num_splits=0)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=default_scale(case),
        return_lse=True,
        num_splits=0,
    )
    torch.npu.synchronize()
    assert bf16_out.shape == mx_out.shape and bf16_out.dtype == torch.bfloat16
    assert bf16_lse.shape == mx_lse.shape and bf16_lse.dtype == torch.float32
    check(mx_out.cpu(), bf16_out.cpu())
    torch.testing.assert_close(mx_lse.cpu(), bf16_lse.cpu(), atol=1e-3, rtol=1e-3)


def test_native_mx_flashdecode_explicit_split_cap_and_limit(device):
    core_num = _mx_cube_core_num()
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    out4, lse4 = run_dense(case, device, num_splits=4)
    torch.npu.synchronize()
    assert_matches_golden(case, out4, lse4)
    if core_num >= 32:
        # baseNum = 8, so partialCap = 128 // 8 = 16; an explicit 32-split
        # request is accepted (<= blockDim) and clamped to partialCap.
        out16, lse16 = run_dense(case, device, num_splits=16)
        out32, lse32 = run_dense(case, device, num_splits=32)
        torch.npu.synchronize()
        assert torch.equal(out32, out16) and torch.equal(lse32, lse16)
        assert_matches_golden(case, out32, lse32)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(RuntimeError, match=r"requires num_splits in \[0, "):
        flash_attn_func(
            q,
            k,
            v,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
            num_splits=core_num + 1,
        )


def test_native_mx_flashdecode_all_masked_batch(device):
    case = native_case(q_lengths=(4, 4), k_lengths=(2048, 2048), q_heads=2, kv_heads=1, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.tensor([0, 2048], dtype=torch.int32, device=device)
    expected, expected_lse = golden(case)
    for num_splits in (0, 2):
        out, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=2048,
            num_splits=num_splits,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )
        torch.npu.synchronize()
        check(out.cpu()[1], expected[1])
        check_quantized_lse(lse.cpu()[1], expected_lse[1])
        assert torch.all(out.cpu()[0] == 0)
        assert torch.isposinf(lse.cpu()[0]).all()


def test_native_mx_flashdecode_paged_matches_golden(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    expected, expected_lse = golden(case)
    for page_size, split_cases in ((128, (0, 2)), (256, (0, 3))):
        for num_splits in split_cases:
            out, lse = run_paged(case, device, page_size=page_size, num_splits=num_splits)
            torch.npu.synchronize()
            check(out.cpu(), expected)
            check_quantized_lse(lse.cpu(), expected_lse)


def test_native_mx_flashdecode_tnd_matches_golden(device):
    core_num = _mx_cube_core_num()
    case = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    out_auto, lse_auto = run_tnd(case, device, num_splits=0)
    out_e1, lse_e1 = run_tnd(case, device, num_splits=1)
    out_e2, lse_e2 = run_tnd(case, device, num_splits=2)
    torch.npu.synchronize()
    if core_num >= 32:
        assert torch.equal(out_auto, out_e2)
        assert torch.equal(lse_auto, lse_e2)
    else:
        assert torch.equal(out_auto, out_e1)
        assert torch.equal(lse_auto, lse_e1)
    assert_matches_golden(case, out_auto, lse_auto)
    assert_matches_golden(case, out_e2, lse_e2)


def test_native_mx_flashdecode_tnd_paged_matches_golden(device):
    case = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    for num_splits in (0, 2):
        out, lse = run_tnd_paged(case, device, page_size=256, num_splits=num_splits)
        torch.npu.synchronize()
        assert_matches_golden(case, out, lse)


def test_native_mx_flashdecode_tnd_restores_unused_token_rows(device):
    case = tnd_case(q_lengths=(8, 8), k_lengths=(2048, 2048), q_heads=4, kv_heads=2, seed=42)
    used_q = (4, 4)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    total_q = sum(case["q_lengths"])
    out_pre = torch.full((total_q, 4, 128), 7.0, dtype=torch.bfloat16, device=device)
    result = _raw_tnd_mx_call(case, device, out=out_pre, seqused_q=seqused_q)
    out, lse = result[0], result[1]
    torch.npu.synchronize()
    assert out.data_ptr() == out_pre.data_ptr()
    compact = compact_tnd_case(case, used_q, case["k_lengths"])
    expected, expected_lse = golden(compact)
    rows = tnd_used_row_index(case, used_q)
    check(out.cpu()[rows], expected)
    check_quantized_lse(lse.cpu()[:, rows], expected_lse)
    unused = [r for r in range(total_q) if r not in set(rows.tolist())]
    unused_t = torch.tensor(unused, dtype=torch.long)
    assert len(unused) == total_q - sum(used_q)
    assert torch.equal(
        out.cpu()[unused_t],
        torch.full((len(unused), 4, 128), 7.0, dtype=torch.bfloat16),
    )


def test_flash_attn_combine_matches_reference_and_bf16(device):
    torch.manual_seed(0)
    num_splits, batch, seqlen, heads, dim = 3, 1, 5, 2, 128
    out_partial = torch.randn(
        num_splits, batch, seqlen, heads, dim, dtype=torch.float32, device=device
    )
    lse_partial = torch.randn(num_splits, batch, seqlen, heads, dtype=torch.float32, device=device)
    out, lse = flash_attn_combine(out_partial, lse_partial)
    torch.npu.synchronize()
    assert out.shape == (batch, seqlen, heads, dim)
    assert lse.shape == (batch, seqlen, heads)
    assert out.dtype == torch.float32 and lse.dtype == torch.float32
    weights = torch.softmax(lse_partial.cpu(), dim=0)
    ref_out = (weights.unsqueeze(-1) * out_partial.cpu()).sum(0)
    ref_lse = torch.logsumexp(lse_partial.cpu(), dim=0)
    torch.testing.assert_close(out.cpu(), ref_out, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-5, rtol=2e-5)

    out_bf16, lse_bf16 = flash_attn_combine(out_partial, lse_partial, out_dtype=torch.bfloat16)
    torch.npu.synchronize()
    assert out_bf16.dtype == torch.bfloat16
    assert lse_bf16.dtype == torch.float32
    torch.testing.assert_close(out_bf16.cpu().float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_bf16.cpu(), ref_lse, atol=2e-5, rtol=2e-5)

    out_a, lse_a = flash_attn_combine(out_partial, lse_partial)
    out_b, lse_b = flash_attn_combine(out_partial, lse_partial)
    torch.npu.synchronize()
    assert torch.equal(out_a, out_b) and torch.equal(lse_a, lse_b)
    assert torch.equal(out_a, out)

    out_nl, lse_nl = flash_attn_combine(out_partial, lse_partial, return_lse=False)
    torch.npu.synchronize()
    assert lse_nl is None
    assert torch.equal(out_nl, out_a)

    out_tnd_partial = torch.randn(
        num_splits, seqlen, heads, dim, dtype=torch.float32, device=device
    )
    lse_tnd_partial = torch.randn(num_splits, seqlen, heads, dtype=torch.float32, device=device)
    out_tnd, lse_tnd = flash_attn_combine(out_tnd_partial, lse_tnd_partial)
    torch.npu.synchronize()
    assert out_tnd.shape == (seqlen, heads, dim)
    assert lse_tnd.shape == (seqlen, heads)
    weights_t = torch.softmax(lse_tnd_partial.cpu(), dim=0)
    ref_tnd = (weights_t.unsqueeze(-1) * out_tnd_partial.cpu()).sum(0)
    torch.testing.assert_close(out_tnd.cpu(), ref_tnd, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        lse_tnd.cpu(), torch.logsumexp(lse_tnd_partial.cpu(), dim=0), atol=2e-5, rtol=2e-5
    )


def test_flash_attn_combine_sentinel_contract(device):
    torch.manual_seed(0)
    num_splits, batch, seqlen, heads, dim = 3, 1, 4, 2, 128
    out_partial = torch.randn(
        num_splits, batch, seqlen, heads, dim, dtype=torch.float32, device=device
    )
    lse_partial = torch.zeros(num_splits, batch, seqlen, heads, dtype=torch.float32, device=device)
    # Row 0: finite split 0/2 plus an empty split 1 encoded as -FLT_MAX whose
    # huge partial output must receive zero weight.
    lse_partial[0, :, 0, :] = 1.0
    lse_partial[1, :, 0, :] = -torch.finfo(torch.float32).max
    lse_partial[2, :, 0, :] = 2.0
    out_partial[1, :, 0, :, :] = 1e6
    # Row 1: +inf in any split poisons the row to out = 0, lse = +inf.
    lse_partial[:, :, 1, :] = torch.tensor(
        [0.0, float("inf"), 1.0], dtype=torch.float32, device=device
    ).reshape(3, 1, 1)
    # Row 2: NaN in any split gives out = 0, lse = NaN.
    lse_partial[:, :, 2, :] = torch.tensor(
        [0.0, float("nan"), 1.0], dtype=torch.float32, device=device
    ).reshape(3, 1, 1)
    # Row 3: ordinary finite splits to check the rest of the tile is untouched.
    lse_partial[0, :, 3, :] = 0.5
    lse_partial[1, :, 3, :] = -0.5
    lse_partial[2, :, 3, :] = 1.5
    out, lse = flash_attn_combine(out_partial, lse_partial)
    torch.npu.synchronize()

    lse_cpu = lse_partial.cpu()
    out_cpu = out_partial.cpu()
    l0 = lse_cpu[:, :, 0, :]
    weights = torch.exp(l0 - l0.max(0).values)
    weights[1] = 0.0
    weights = weights / weights.sum(0, keepdim=True)
    ref0 = (weights.unsqueeze(-1) * out_cpu[:, :, 0]).sum(0)
    torch.testing.assert_close(out.cpu()[:, 0], ref0, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        lse.cpu()[:, 0], torch.logsumexp(l0[[0, 2]], dim=0), atol=2e-5, rtol=2e-5
    )
    assert torch.all(out.cpu()[:, 1] == 0)
    assert torch.isposinf(lse.cpu()[:, 1]).all()
    assert torch.all(out.cpu()[:, 2] == 0)
    assert torch.isnan(lse.cpu()[:, 2]).all()
    weights3 = torch.softmax(lse_cpu[:, :, 3, :], dim=0)
    ref3 = (weights3.unsqueeze(-1) * out_cpu[:, :, 3]).sum(0)
    torch.testing.assert_close(out.cpu()[:, 3], ref3, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        lse.cpu()[:, 3], torch.logsumexp(lse_cpu[:, :, 3, :], dim=0), atol=2e-5, rtol=2e-5
    )


# ── B5: targeted sync events and exact per-sequence KV tile counts ──────────


@pytest.mark.parametrize("cu_seqlens_k", [True, False], ids=["cu-k", "seqused-k"])
def test_native_mx_tnd_variable_sequences_use_exact_kv_tile_counts(device, cu_seqlens_k):
    case = tnd_case(
        q_lengths=(1, 17, 3, 9, 5),
        k_lengths=(127, 128, 129, 257, 1),
        q_heads=4,
        kv_heads=2,
        seed=42,
    )
    out, lse = run_tnd(case, device, cu_seqlens_k=cu_seqlens_k)
    torch.npu.synchronize()
    assert_matches_golden(case, out, lse)


def test_native_mx_tnd_paged_variable_sequences_use_exact_kv_tile_counts(device):
    case = tnd_case(
        q_lengths=(1, 17, 3, 9, 5),
        k_lengths=(127, 128, 129, 257, 1),
        q_heads=4,
        kv_heads=2,
        seed=42,
    )
    out, lse = run_tnd_paged(case, device, page_size=128)
    torch.npu.synchronize()
    assert_matches_golden(case, out, lse)


def test_native_mx_load_kv_events_replace_full_pipe_barrier():
    root = Path(__file__).resolve().parents[1]
    cases = (
        ("csrc/ascend950/common/mxfp8/qk_matmul_mx.hpp", "LoadK", "ComputeQK"),
        ("csrc/ascend950/common/mxfp8/pv_matmul_mx.hpp", "LoadV", "ComputePV"),
    )
    for rel, loader, consumer in cases:
        text = (root / rel).read_text(encoding="utf-8")
        load_start = text.index(f"void {loader}(")
        compute_start = text.index(f"void {consumer}(", load_start)
        load_body = text[load_start:compute_start]
        assert "PipeBarrier<PIPE_ALL>" not in load_body
        assert "SetFlag<AscendC::HardEvent::MTE2_MTE1>" in load_body
        consume_body = text[compute_start:]
        assert "WaitFlag<AscendC::HardEvent::MTE2_MTE1>" in consume_body
