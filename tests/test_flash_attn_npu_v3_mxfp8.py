# Copyright (c) 2026, Minghua Shen.

"""Native C++ MXFP8 forward (Ascend950 FA3 / v3, quantMode=2) Phase A gate tests.

Run from the repository root:
    python -m pytest tests/test_flash_attn_npu_v3_mxfp8.py -v

The independent CPU golden stays in ``tests/catlass_dsl/mxfp8_reference.py``;
shared launch and comparison helpers live in ``tests/common/mxfp8_native_utils.py``.
"""

import pytest
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode

if not torch_npu.npu.is_available() or "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("native MXFP8 forward tests require Ascend950", allow_module_level=True)

from flash_attn_npu_3 import (  # noqa: E402
    BlockScales,
    TensorwiseScales,
    flash_attn_combine,
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from flash_attn_npu_3 import flash_attn_npu_interface_950 as fa  # noqa: E402
from flash_attn_npu_3.custom_mask import fa3_custom_mask  # noqa: E402
from tests.catlass_dsl.mxfp8_reference import (  # noqa: E402
    check_quantized_lse,
    decoded_inputs,
)
from tests.catlass_dsl.test_utils import check  # noqa: E402
from tests.common.mxfp8_native_utils import (  # noqa: E402
    assert_matches_golden,
    compact_tnd_case,
    default_scale,
    golden,
    native_case,
    paged_cache,
    padded_scales,
    public_scales,
    run_dense,
    run_paged,
    run_tnd,
    run_tnd_paged,
    tnd_case,
    tnd_used_row_index,
)

pytestmark = pytest.mark.usefixtures("fp8_cpu_threads")

SEEDS = (42, 123, 2026)

BF16_QK_HEAD_DIM_ERROR = (
    "FlashAttention supports q/k head dimensions in [1, 256] plus the exact D512 "
    "profile (Dq=Dk=Dv=512)"
)
BF16_V_HEAD_DIM_ERROR = (
    "FlashAttention supports value head dimensions in [1, 256] plus the exact D512 "
    "profile (Dq=Dk=Dv=512)"
)


@pytest.fixture(scope="module")
def device():
    return torch.device("npu:0")


# ── helpers ─────────────────────────────────────────────────────────────────


def _fa3_forward(
    q,
    k,
    v,
    *,
    k_new=None,
    v_new=None,
    qv=None,
    out=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    cu_seqlens_k_new=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    page_table=None,
    kv_batch_idx=None,
    leftpad_k=None,
    rotary_cos=None,
    rotary_sin=None,
    seqlens_rotary=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    causal=False,
    window_size_left=-1,
    window_size_right=-1,
    attention_chunk=0,
    softcap=0.0,
    rotary_interleaved=False,
    scheduler_metadata=None,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=True,
    layout=None,
    attn_mask=None,
    attn_mask_packed_keep=None,
    use_mask_context=False,
    auto_kv_metadata=False,
    mx_scale_q=None,
    mx_scale_k=None,
    mx_scale_v=None,
    build_scheduler_metadata=False,
):
    """Fill the FA3 ``_flash_attn_forward`` required positional arguments."""
    if layout is None:
        layout = fa._LAYOUT_TND if cu_seqlens_q is not None else fa._LAYOUT_BSND
    return fa._flash_attn_forward(
        q,
        k,
        v,
        k_new,
        v_new,
        qv,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        softcap,
        rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin,
        return_softmax_lse,
        layout,
        attn_mask=attn_mask,
        attn_mask_packed_keep=attn_mask_packed_keep,
        use_mask_context=use_mask_context,
        auto_kv_metadata=auto_kv_metadata,
        mx_scale_q=mx_scale_q,
        mx_scale_k=mx_scale_k,
        mx_scale_v=mx_scale_v,
        build_scheduler_metadata=build_scheduler_metadata,
    )


def _assert_lse_matches_bf16(mx_lse, bf16_lse, *, atol=1e-3, rtol=1e-3):
    """Compare LSE including the documented +inf empty-row sentinel."""
    mx_cpu, bf16_cpu = mx_lse.cpu().float(), bf16_lse.cpu().float()
    assert torch.equal(torch.isposinf(mx_cpu), torch.isposinf(bf16_cpu))
    assert torch.equal(torch.isnan(mx_cpu), torch.isnan(bf16_cpu))
    finite = torch.isfinite(bf16_cpu)
    torch.testing.assert_close(mx_cpu[finite], bf16_cpu[finite], atol=atol, rtol=rtol)


def _assert_mx_matches_bf16(case, mx_out, mx_lse, bf16_out, bf16_lse):
    assert mx_out.shape == bf16_out.shape and mx_out.dtype == bf16_out.dtype == torch.bfloat16
    assert mx_lse.shape == bf16_lse.shape and mx_lse.dtype == bf16_lse.dtype == torch.float32
    torch.npu.synchronize()
    check(mx_out.cpu(), bf16_out.cpu())
    _assert_lse_matches_bf16(mx_lse, bf16_lse)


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


# ── dense FA3 MX forward ────────────────────────────────────────────────────


def test_native_mx_multistage_and_flag_reuse(device):
    case = native_case(q_lengths=(129,), k_lengths=(513,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


def test_native_mx_multicore_schedule(device):
    case = native_case(q_lengths=(65, 65), k_lengths=(257, 257), q_heads=8, kv_heads=2, seed=123)
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 2), (4, 1), (2, 2)], ids=["gqa", "mqa", "mha"])
def test_native_mx_head_layouts(device, q_heads, kv_heads):
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=q_heads, kv_heads=kv_heads, seed=42
    )
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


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
    out, lse = run_dense(case, device, backend="fa3", **options)
    assert_matches_golden(case, out, lse, **reference_options)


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
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


def test_native_mx_d512_profile(device):
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=512, dim_v=512, seed=42
    )
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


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
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("seed", SEEDS)
def test_native_mx_seeds(device, seed):
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=seed)
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


def test_native_mx_batch2_output_dtypes(device):
    case = native_case(q_lengths=(65, 65), k_lengths=(129, 129), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, backend="fa3")
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert not out.requires_grad and not lse.requires_grad
    assert_matches_golden(case, out, lse)


def test_native_mx_bnsd_storage(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, backend="fa3", bnsd_storage=True)
    assert_matches_golden(case, out, lse)


def test_native_mx_dense_accepts_native_e8m0_scales(device):
    case = native_case(
        q_lengths=(17,), k_lengths=(65,), q_heads=4, kv_heads=2, seed=42, native_scales=True
    )
    out, lse = run_dense(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


def test_native_mx_two_runs_are_bitwise_identical(device):
    case = native_case(q_lengths=(65,), k_lengths=(513,), q_heads=4, kv_heads=2, seed=2026)
    first_out, first_lse = run_dense(case, device, backend="fa3")
    second_out, second_lse = run_dense(case, device, backend="fa3")
    assert torch.equal(first_out, second_out)
    assert torch.equal(first_lse, second_lse)


def test_native_mx_dense_matches_bf16_on_decoded_inputs(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    mx_out, mx_lse = run_dense(case, device, backend="fa3")
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_func(
        q, k, v, softmax_scale=default_scale(case), return_attn_probs=True
    )
    _assert_mx_matches_bf16(case, mx_out, mx_lse, bf16_out, bf16_lse)


def test_native_mx_public_flash_attn_func_return_lse_false(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_dense(case, device, backend="fa3")
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    out_only = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=default_scale(case),
        scales=BlockScales(q=qs, k=ks, v=vs),
    )
    torch.npu.synchronize()
    assert isinstance(out_only, torch.Tensor)
    assert torch.equal(out_only, out)


# ── packed TND / varlen ─────────────────────────────────────────────────────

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
        id="zero-first-q",
        q_lengths=(0, 17, 33),
        k_lengths=(1, 65, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-middle-q",
        q_lengths=(17, 0, 33),
        k_lengths=(65, 0, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-last-q",
        q_lengths=(17, 33, 0),
        k_lengths=(65, 129, 1),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-first-k",
        q_lengths=(17, 33),
        k_lengths=(0, 129),
        q_heads=4,
        kv_heads=2,
        options={},
        reference={},
    ),
    dict(
        id="zero-last-k",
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
    case = tnd_case(
        q_lengths=spec["q_lengths"],
        k_lengths=spec["k_lengths"],
        q_heads=spec["q_heads"],
        kv_heads=spec["kv_heads"],
        seed=42,
    )
    out, lse = run_tnd(case, device, backend="fa3", **spec["options"])
    total_q = sum(spec["q_lengths"])
    assert out.shape == (total_q, spec["q_heads"], 128)
    assert out.dtype == torch.bfloat16
    assert lse.shape == (spec["q_heads"], total_q)
    assert lse.dtype == torch.float32
    assert_matches_golden(case, out, lse, **spec["reference"])


@pytest.mark.parametrize("route", ["cu-only", "both", "seqused-only"])
def test_native_mx_tnd_seqused_k_route_modes(device, route):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    lengths = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    if route == "cu-only":
        out, lse = run_tnd(case, device, backend="fa3")
    elif route == "both":
        out, lse = run_tnd(case, device, backend="fa3", seqused_k=lengths)
    else:
        out, lse = run_tnd(case, device, backend="fa3", cu_seqlens_k=False, seqused_k=lengths)
    assert_matches_golden(case, out, lse)


def test_native_mx_tnd_seqused_k_truncation_and_v_scale_offsets(device):
    case = tnd_case(
        q_lengths=(65, 33, 17),
        k_lengths=(257, 193, 65),
        q_heads=4,
        kv_heads=2,
        seed=42,
    )
    used_k = (129, 1, 0)
    compact = compact_tnd_case(case, case["q_lengths"], used_k)
    seqused = torch.tensor(used_k, dtype=torch.int32, device=device)
    out, lse = run_tnd(case, device, backend="fa3", seqused_k=seqused)
    assert_matches_golden(compact, out, lse)


@pytest.mark.parametrize("used_q", [(32, 0), (0, 17), (65, 33)])
def test_native_mx_tnd_seqused_q_used_rows(device, used_q):
    case = tnd_case(q_lengths=(65, 33), k_lengths=(65, 129), q_heads=2, kv_heads=1, seed=42)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    out, lse = run_tnd(case, device, backend="fa3", seqused_q=seqused_q)
    compact = compact_tnd_case(case, used_q, case["k_lengths"])
    expected, expected_lse = golden(compact)
    rows = tnd_used_row_index(case, used_q)
    check(out.cpu()[rows], expected)
    check_quantized_lse(lse.cpu()[:, rows], expected_lse)


def test_native_mx_tnd_seqused_q_plain_causal_window(device):
    case = tnd_case(q_lengths=(65, 33), k_lengths=(65, 129), q_heads=2, kv_heads=1, seed=42)
    used_q = (48, 0)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    compact = compact_tnd_case(case, used_q, case["k_lengths"])
    rows = tnd_used_row_index(case, used_q)
    for options, reference_options in (
        ({}, {}),
        ({"causal": True}, {"causal": True}),
        ({"window_size": (8, 3)}, {"window_size": (8, 3)}),
    ):
        out, lse = run_tnd(case, device, backend="fa3", seqused_q=seqused_q, **options)
        expected, expected_lse = golden(compact, **reference_options)
        check(out.cpu()[rows], expected)
        check_quantized_lse(lse.cpu()[:, rows], expected_lse)


def test_native_mx_tnd_ignores_poisoned_v_scale_capacity(device):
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
    out, lse = run_tnd(case, device, backend="fa3")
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
    out, lse = run_tnd(case, device, backend="fa3")
    assert_matches_golden(case, out, lse)


def test_native_mx_tnd_matches_bf16_varlen_on_decoded_inputs(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    mx_out, mx_lse = run_tnd(case, device, backend="fa3")
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        cu_seqlens_k=case["kwargs"]["cu_seqlens_k"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        softmax_scale=default_scale(case),
        return_attn_probs=True,
    )
    _assert_mx_matches_bf16(case, mx_out, mx_lse, bf16_out, bf16_lse)


def test_native_mx_tnd_rejects_scale_shape_and_coverage_errors(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)
    common = dict(
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        softmax_scale=default_scale(case),
        return_attn_probs=True,
    )
    with pytest.raises(ValueError, match="q scale shape"):
        flash_attn_varlen_func(q, k, v, scales=BlockScales(q=qs[:-1], k=ks, v=vs), **common)
    with pytest.raises(ValueError, match="k scale shape"):
        flash_attn_varlen_func(q, k, v, scales=BlockScales(q=qs, k=ks[:-1], v=vs), **common)
    below = tnd_case(q_lengths=(65, 65), k_lengths=(65, 65), q_heads=4, kv_heads=2, seed=42)
    qb, kb, vb = (t.to(device) for t in below["qkv"])
    qsb, ksb, vsb = public_scales(below, device)
    with pytest.raises(ValueError, match="v scale shape"):
        flash_attn_varlen_func(
            qb,
            kb,
            vb,
            cu_seqlens_q=below["kwargs"]["cu_seqlens_q"].to(device),
            cu_seqlens_k=below["kwargs"]["cu_seqlens_k"].to(device),
            max_seqlen_q=below["kwargs"]["max_seqlen_q"],
            max_seqlen_k=below["kwargs"]["max_seqlen_k"],
            softmax_scale=default_scale(below),
            scales=BlockScales(q=qsb, k=ksb, v=vsb[:2]),
        )
    mixed = tnd_case(q_lengths=(1, 193), k_lengths=(1, 193), q_heads=4, kv_heads=2, seed=42)
    qm, km, vm = (t.to(device) for t in mixed["qkv"])
    qsm, ksm, vsm = public_scales(mixed, device)
    assert vsm.shape[0] == 5
    with pytest.raises(RuntimeError, match="packed sequences need 5"):
        flash_attn_varlen_func(
            qm,
            km,
            vm,
            cu_seqlens_q=mixed["kwargs"]["cu_seqlens_q"].to(device),
            cu_seqlens_k=mixed["kwargs"]["cu_seqlens_k"].to(device),
            max_seqlen_q=mixed["kwargs"]["max_seqlen_q"],
            max_seqlen_k=mixed["kwargs"]["max_seqlen_k"],
            scales=BlockScales(q=qsm, k=ksm, v=vsm[:4]),
            return_attn_probs=True,
        )


# ── kvcache: dense BSND/BNSD read-only ──────────────────────────────────────


def _dense_kvcache_call(
    case,
    device,
    *,
    cache_seqlens=None,
    bnsd_storage=False,
    return_lse=True,
    scales=None,
    **options,
):
    q, k, v = (t.to(device) for t in case["qkv"])
    if bnsd_storage:
        q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    qs, ks, vs = public_scales(case, device)
    if scales is not None:
        qs, ks, vs = scales
    options.setdefault("softmax_scale", default_scale(case))
    batch = q.shape[0]
    if cache_seqlens is None:
        cache_seqlens = torch.full((batch,), k.shape[1], dtype=torch.int32, device=device)
    return flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=cache_seqlens,
        scales=BlockScales(q=qs, k=ks, v=vs),
        return_softmax_lse=return_lse,
        **options,
    )


def test_native_mx_dense_kvcache_matches_golden(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = _dense_kvcache_call(case, device)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("cache_len", [0, 33, 129, 256])
def test_native_mx_dense_kvcache_varying_cache_seqlens(device, cache_len):
    case = native_case(q_lengths=(65,), k_lengths=(256,), q_heads=4, kv_heads=2, seed=42)
    seqlens = torch.tensor([cache_len], dtype=torch.int32, device=device)
    out, lse = _dense_kvcache_call(case, device, cache_seqlens=seqlens)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=seqlens,
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
    )
    _assert_mx_matches_bf16(case, out, lse, bf16_out, bf16_lse)


@pytest.mark.parametrize(
    "options,reference_options",
    [
        ({}, {}),
        ({"causal": True}, {"causal": True}),
        ({"window_size": (64, 0)}, {"window_size": (64, 0)}),
        ({"softcap": 2.0}, {"softcap": 2.0}),
    ],
    ids=["plain", "causal", "window", "softcap"],
)
def test_native_mx_tnd_dense_kvcache_matches_golden(device, options, reference_options):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_tnd(case, device, backend="fa3", **options)
    assert_matches_golden(case, out, lse, **reference_options)


def test_native_mx_dense_bnsd_kvcache_matches_golden_and_bf16(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    out, lse = _dense_kvcache_call(case, device, bnsd_storage=True)
    assert_matches_golden(case, out, lse)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    seq = torch.tensor([129], dtype=torch.int32, device=device)
    bf16_out, bf16_lse = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=seq,
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
    )
    _assert_mx_matches_bf16(case, out, lse, bf16_out, bf16_lse)


def test_native_mx_dense_bnsd_kvcache_poisoned_tail_and_padded_scales(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    # Poison the allocated sequence tail beyond cache_seqlens; it must be ignored.
    tail = slice(129, None)
    if k.shape[1] > 129:
        k[:, tail] = 1
        v[:, tail] = 1
    seq = torch.tensor([129], dtype=torch.int32, device=device)
    out, lse = _dense_kvcache_call(case, device, cache_seqlens=seq, bnsd_storage=True)
    assert_matches_golden(case, out, lse)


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
        options={"window_size": (4, 0)},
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


@pytest.mark.parametrize(
    "scenario", EMPTY_ROW_SCENARIOS, ids=[s["id"] for s in EMPTY_ROW_SCENARIOS]
)
def test_native_mx_empty_rows_match_bf16(device, scenario):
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
    mx_out, mx_lse = _dense_kvcache_call(
        case,
        device,
        cache_seqlens=seqused,
        scales=(qs, ks, vs),
        **scenario["options"],
    )
    bf16_q, bf16_k, bf16_v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_with_kvcache(
        bf16_q,
        bf16_k,
        bf16_v,
        cache_seqlens=seqused,
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
        **scenario["options"],
    )
    torch.npu.synchronize()
    mx_lse_cpu, bf16_lse_cpu = mx_lse.cpu().float(), bf16_lse.cpu().float()
    assert not bool(torch.isnan(mx_lse_cpu).any())
    assert not bool(torch.isneginf(mx_lse_cpu).any())
    empty = torch.isposinf(bf16_lse_cpu)
    assert int(empty.sum()) == scenario["empty_rows"]
    assert torch.equal(torch.isposinf(mx_lse_cpu), empty)
    rows = empty.transpose(1, 2).unsqueeze(-1)
    assert int(torch.count_nonzero(mx_out.cpu()[rows.expand_as(mx_out.cpu())])) == 0
    if scenario["reference_options"] is not None:
        assert_matches_golden(case, mx_out, mx_lse, **scenario["reference_options"])


# ── paged KV cache (FA3 public kvcache route) ───────────────────────────────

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


def test_native_mx_paged_adapter_is_zero_copy(device):
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device)
    k_cache, v_cache, table, _ = paged_cache(case, device, inner_layout="BNBD", page_stride=2)
    _, k_mx, v_mx = fa._prepare_forward_qkv(
        q, k_cache, v_cache, table, append_kv=False, native_mx=True
    )
    assert k_mx is k_cache and v_mx is v_cache
    assert k_mx.data_ptr() == k_cache.data_ptr() and v_mx.data_ptr() == v_cache.data_ptr()
    assert k_mx.stride() == k_cache.stride() and v_mx.stride() == v_cache.stride()


@pytest.mark.parametrize("which", ["k", "v"])
def test_native_mx_paged_overlapping_page_stride_rejected_like_bf16(device, which):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device)
    if which == "k":
        k_bad = k_cache[:1].expand_as(k_cache)
        v_bad = v_cache
        expected = "paged key cache first-axis stride must not overlap physical pages"
    else:
        k_bad = k_cache
        v_bad = v_cache[:1].expand_as(v_cache)
        expected = "paged value cache first-axis stride must not overlap physical pages"
    assert (k_bad if which == "k" else v_bad).stride(0) == 0
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_bad, v_bad, table, preserve_strides=True),
        lambda: _mx_paged_call(device, q, k_bad, v_bad, table, qs, ks, vs),
        expected,
    )
    native = fa._to_native_mx_scales(
        q,
        k_cache,
        v_cache,
        layout=fa._LAYOUT_BSND,
        page_table=table,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    raw_exc = _capture_exception(
        lambda: _raw_fwd(
            device,
            q,
            k_bad,
            v_bad,
            page_table=table,
            seqused_k=seqused,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )
    )
    assert type(raw_exc) is RuntimeError and str(raw_exc) == expected


def test_native_mx_paged_mixed_inner_layout_public_fallback_and_raw_reject(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device)
    k_bbnd, v_bbnd, table, capacity = paged_cache(case, device, inner_layout="BBND")
    _, v_bnbd, table_bnbd, capacity_bnbd = paged_cache(case, device, inner_layout="BNBD")
    assert capacity == capacity_bnbd and torch.equal(table, table_bnbd)
    qs, ks, vs = padded_scales(case, device, capacity)
    _, k_mx, v_mx = fa._prepare_forward_qkv(
        q, k_bbnd, v_bnbd, table, append_kv=False, native_mx=True
    )
    assert fa._paged_kv_inner_layout(k_mx) == "BBND"
    assert fa._paged_kv_inner_layout(v_mx) == "BBND"
    assert v_mx is not v_bnbd and v_mx.is_contiguous()
    out, lse = _mx_paged_call(device, q, k_bbnd, v_bnbd, table, qs, ks, vs)
    assert_matches_golden(case, out, lse)
    expected = (
        "paged key/value caches must use the same BBND or BNBD inner layout; "
        "only dimension 0 may otherwise be non-contiguous"
    )
    native = fa._to_native_mx_scales(
        q,
        k_bbnd,
        v_bbnd,
        layout=fa._LAYOUT_BSND,
        page_table=table,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    raw_exc = _capture_exception(
        lambda: _raw_fwd(
            device,
            q,
            k_bbnd,
            v_bnbd,
            page_table=table,
            seqused_k=seqused,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )
    )
    assert type(raw_exc) is RuntimeError and str(raw_exc) == expected


def test_native_mx_paged_unusual_inner_view_falls_back_to_contiguous(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(case, device, inner_layout="BBND")
    blocks, page_size, kv_heads, dqk = k_cache.shape
    padded = torch.zeros((blocks, page_size, kv_heads * 2, dqk), dtype=torch.uint8, device=device)
    padded[:, :, :kv_heads, :] = k_cache.view(torch.uint8)
    k_unusual = padded.view(torch.float8_e4m3fn)[:, :, :kv_heads, :]
    assert fa._paged_kv_inner_layout(k_unusual) is None
    assert k_unusual.stride(1) != kv_heads * dqk
    qs, ks, vs = padded_scales(case, device, capacity)
    _, k_mx, v_mx = fa._prepare_forward_qkv(
        q, k_unusual, v_cache, table, append_kv=False, native_mx=True
    )
    assert k_mx.is_contiguous() and k_mx.data_ptr() != k_unusual.data_ptr()
    assert k_mx.stride() == k_cache.stride()
    assert v_mx is v_cache
    out, lse = _mx_paged_call(device, q, k_unusual, v_cache, table, qs, ks, vs)
    assert_matches_golden(case, out, lse)


@pytest.mark.parametrize("inner_layout,page_size,page_stride", PAGED_CASES)
def test_native_mx_paged_noncontiguous_views(device, inner_layout, page_size, page_stride):
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    k_cache, v_cache, _, _ = paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    if inner_layout == "BNBD" or page_stride > 1:
        assert not k_cache.is_contiguous() and not v_cache.is_contiguous()
    out, lse = run_paged(
        case,
        device,
        backend="fa3",
        page_size=page_size,
        inner_layout=inner_layout,
        page_stride=page_stride,
    )
    assert_matches_golden(case, out, lse)

    bf16_q, bf16_k, bf16_v, bf16_table = _decoded_paged_bf16(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    seqused = torch.full((1,), 257, dtype=torch.int32, device=device)
    bf16_out, bf16_lse = flash_attn_with_kvcache(
        bf16_q,
        bf16_k,
        bf16_v,
        cache_seqlens=seqused,
        page_table=bf16_table,
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
    )
    _assert_mx_matches_bf16(case, out, lse, bf16_out, bf16_lse)


TND_PAGED_CASES = [
    ("BBND", 128, 1),
    ("BNBD", 256, 2),
    ("BBND", 512, 1),
    ("BNBD", 1024, 1),
    ("BBND", 256, 2),
    ("BNBD", 512, 2),
]


@pytest.mark.parametrize("inner_layout,page_size,page_stride", TND_PAGED_CASES)
def test_native_mx_tnd_paged_noncontiguous_views(device, inner_layout, page_size, page_stride):
    case = tnd_case(q_lengths=(17, 0, 33), k_lengths=(130, 0, 260), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_tnd_paged(
        case,
        device,
        backend="fa3",
        page_size=page_size,
        inner_layout=inner_layout,
        page_stride=page_stride,
    )
    assert out.shape == (50, 4, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (4, 50) and lse.dtype == torch.float32
    assert_matches_golden(case, out, lse)

    bf16_q, bf16_k, bf16_v, bf16_table = _decoded_tnd_paged_bf16(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    bf16_out, bf16_lse = flash_attn_with_kvcache(
        bf16_q,
        bf16_k,
        bf16_v,
        cache_seqlens=seqused,
        page_table=bf16_table,
        cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
    )
    _assert_mx_matches_bf16(case, out, lse, bf16_out, bf16_lse)


@pytest.mark.parametrize(
    "options,reference_options",
    [
        ({"causal": True}, {"causal": True}),
        ({"window_size": (64, 0)}, {"window_size": (64, 0)}),
    ],
    ids=["causal", "window"],
)
def test_native_mx_tnd_paged_masks(device, options, reference_options):
    case = tnd_case(q_lengths=(17, 0, 33), k_lengths=(130, 0, 260), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_tnd_paged(case, device, backend="fa3", **options)
    assert_matches_golden(case, out, lse, **reference_options)


@pytest.mark.parametrize("return_lse", [True, False], ids=["lse", "no-lse"])
def test_native_mx_empty_tnd_paged_matches_bf16(device, return_lse):
    case = tnd_case(q_lengths=(0,), k_lengths=(0,), q_heads=4, kv_heads=2, seed=42)
    result = run_tnd_paged(case, device, backend="fa3", return_lse=return_lse)
    if return_lse:
        out, lse = result
        assert lse.shape == (4, 0) and lse.dtype == torch.float32
        out = out
    else:
        out = result
    assert out.shape == (0, 4, 128) and out.dtype == torch.bfloat16

    q = torch.zeros((0, 4, 128), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros_like(k_cache)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 0], dtype=torch.int32, device=device)
    seqused_k = torch.zeros((1,), dtype=torch.int32, device=device)
    bf_result = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=seqused_k,
        page_table=table,
        cu_seqlens_q=cu_q,
        max_seqlen_q=0,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        bf_out, bf_lse = bf_result
        assert bf_lse.shape == lse.shape and bf_lse.dtype == lse.dtype
    else:
        bf_out = bf_result
    assert bf_out.shape == out.shape and bf_out.dtype == out.dtype


def test_native_mx_paged_poisoned_trailing_page_table_columns(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k_cache, v_cache, table, capacity = (
        case["qkv"][0].to(device),
        *paged_cache(case, device, page_size=128),
    )
    qs, ks, vs = padded_scales(case, device, capacity)
    poisoned = torch.full((1, table.shape[1] + 3), 1_000_000, dtype=torch.int32, device=device)
    poisoned[:, : table.shape[1]] = table
    out, lse = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=torch.tensor([129], dtype=torch.int32, device=device),
        page_table=poisoned,
        softmax_scale=default_scale(case),
        scales=BlockScales(q=qs, k=ks, v=vs),
        return_softmax_lse=True,
    )
    assert_matches_golden(case, out, lse)


# ── empty query / all-masked rows ───────────────────────────────────────────


def _empty_dense_operands(device, *, q_heads=4, kv_heads=2, kv_len=129):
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


@pytest.mark.parametrize("return_lse", [True, False], ids=["lse", "no-lse"])
def test_native_mx_empty_dense_query(device, return_lse):
    q, k, v, qs, ks, vs = _empty_dense_operands(device)
    out, lse = _fa3_forward(
        q,
        k,
        v,
        seqused_k=torch.full((1,), 129, dtype=torch.int32, device=device),
        max_seqlen_k=129,
        return_softmax_lse=return_lse,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    if return_lse:
        assert lse.shape == (1, 4, 0) and lse.dtype == torch.float32 and lse.numel() == 0
    else:
        assert lse.numel() == 0 and lse.dtype == torch.float32
    assert out.shape == (1, 0, 4, 128) and out.dtype == torch.bfloat16 and out.numel() == 0


def test_native_mx_empty_dense_query_public_bnsd(device):
    q, k, v, qs, ks, vs = _empty_dense_operands(device)
    q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    out, lse = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(q=qs, k=ks, v=vs),
        return_attn_probs=True,
    )
    assert out.shape == (1, 0, 4, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (1, 4, 0) and lse.dtype == torch.float32


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 2), (4, 1), (2, 2)], ids=["gqa", "mqa", "mha"])
def test_native_mx_empty_query_head_layouts(device, q_heads, kv_heads):
    q, k, v, qs, ks, vs = _empty_dense_operands(
        device, q_heads=q_heads, kv_heads=kv_heads, kv_len=129
    )
    out, lse = _fa3_forward(
        q,
        k,
        v,
        seqused_k=torch.full((1,), 129, dtype=torch.int32, device=device),
        max_seqlen_k=129,
        return_softmax_lse=True,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    assert out.shape == (1, 0, q_heads, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (1, q_heads, 0) and lse.dtype == torch.float32


def test_native_mx_empty_tnd_query(device):
    case = tnd_case(q_lengths=(0,), k_lengths=(0,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_tnd(case, device, backend="fa3")
    assert out.shape == (0, 4, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (4, 0) and lse.dtype == torch.float32


def test_native_mx_all_masked_rows_zero_and_posinf_lse(device):
    case = native_case(q_lengths=(65,), k_lengths=(33,), q_heads=2, kv_heads=1, seed=42)
    out, lse = run_dense(case, device, backend="fa3", causal=True)
    expected, expected_lse = golden(case, causal=True)
    masked = torch.isposinf(expected_lse)
    assert bool(masked.any())
    assert_matches_golden(case, out, lse, causal=True)
    rows = masked.transpose(1, 2).unsqueeze(-1).expand_as(out.cpu())
    assert int(torch.count_nonzero(out.cpu()[rows])) == 0
    assert bool(torch.isposinf(lse.cpu()[masked]).all())
    assert not bool(torch.isneginf(lse.cpu()).any())


# ── validation: scales, API, rejected options ──────────────────────────────


def _forward_inputs(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    return case, q, k, v, qs, ks, vs


def test_scale_types_are_shared_between_fa3_fa4_and_common():
    from flash_attn_npu_3 import BlockScales as Fa3BlockScales
    from flash_attn_npu_3 import TensorwiseScales as Fa3TensorwiseScales
    from flash_attn_npu_4 import BlockScales as Fa4BlockScales
    from flash_attn_npu_4 import TensorwiseScales as Fa4TensorwiseScales
    from flash_attn_npu_common.scales import BlockScales as SharedBlockScales
    from flash_attn_npu_common.scales import TensorwiseScales as SharedTensorwiseScales

    assert Fa3BlockScales is Fa4BlockScales is SharedBlockScales
    assert Fa3TensorwiseScales is Fa4TensorwiseScales is SharedTensorwiseScales
    assert not hasattr(fa, "build_scheduler_metadata")
    import flash_attn_npu_3

    assert not hasattr(flash_attn_npu_3, "build_scheduler_metadata")
    assert callable(get_scheduler_metadata)


def test_resolve_scales_rejections(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    with pytest.raises(
        NotImplementedError,
        match="TensorwiseScales is not accepted by scales= on Ascend 950 backend \\(v3\\)",
    ):
        flash_attn_func(q, k, v, scales=TensorwiseScales(q=None, k=None, v=None))
    with pytest.raises(TypeError, match="scales must be a BlockScales or TensorwiseScales"):
        flash_attn_func(q, k, v, scales=(qs, ks, vs))
    with pytest.raises(
        ValueError, match="cannot be combined with non-empty q_descale/k_descale/v_descale"
    ):
        flash_attn_func(
            q,
            k,
            v,
            scales=BlockScales(q=qs, k=ks, v=vs),
            q_descale=torch.ones((1, 2), dtype=torch.float32, device=device),
        )
    with pytest.raises(ValueError) as excinfo:
        flash_attn_func(q, k, v, scales=BlockScales(q=None, k=None, v=None))
    assert type(excinfo.value) is ValueError
    assert (
        str(excinfo.value) == "MXFP8 requires all three tensors in scales.q, scales.k and scales.v"
    )


@pytest.mark.parametrize("missing", ["q", "k", "v", "all"])
def test_missing_scale_rejected(device, missing):
    _, q, k, v, qs, ks, vs = _forward_inputs(device)
    members = {"q": qs, "k": ks, "v": vs}
    if missing == "all":
        members = {"q": None, "k": None, "v": None}
    else:
        members[missing] = None
    with pytest.raises(
        ValueError, match=r"MXFP8 requires all three tensors in scales\.q, scales\.k and scales\.v"
    ):
        flash_attn_func(q, k, v, scales=BlockScales(**members), return_attn_probs=True)


def test_wrong_scale_dtype_shape_device_rejected(device):
    _, q, k, v, qs, ks, vs = _forward_inputs(device)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        flash_attn_func(
            q, k, v, scales=BlockScales(q=qs.float(), k=ks, v=vs), return_attn_probs=True
        )
    with pytest.raises(ValueError, match="native MXFP8 q scale shape must be"):
        flash_attn_func(
            q, k, v, scales=BlockScales(q=qs[:, :-1], k=ks, v=vs), return_attn_probs=True
        )
    with pytest.raises(ValueError, match="native MXFP8 k scale shape must be"):
        flash_attn_func(
            q, k, v, scales=BlockScales(q=qs, k=ks[:, :-1], v=vs), return_attn_probs=True
        )
    with pytest.raises(ValueError, match="native MXFP8 v scale shape must be"):
        flash_attn_func(
            q, k, v, scales=BlockScales(q=qs, k=ks, v=vs[:, :-1]), return_attn_probs=True
        )
    with pytest.raises(ValueError, match="must be on the query device"):
        flash_attn_func(q, k, v, scales=BlockScales(q=qs.cpu(), k=ks, v=vs), return_attn_probs=True)


@pytest.mark.parametrize("grad_tensor", ["q", "k", "v"])
def test_requires_grad_rejected(device, grad_tensor):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    tensors = {"q": q, "k": k, "v": v}
    tensors[grad_tensor].requires_grad_(True)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        flash_attn_func(q, k, v, scales=BlockScales(q=qs, k=ks, v=vs), return_attn_probs=True)
    tnd = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    tq, tk, tv = (t.to(device) for t in tnd["qkv"])
    tqs, tks, tvs = public_scales(tnd, device)
    tdict = {"q": tq, "k": tk, "v": tv}
    tdict[grad_tensor].requires_grad_(True)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        flash_attn_varlen_func(
            tdict["q"],
            tdict["k"],
            tdict["v"],
            cu_seqlens_q=tnd["kwargs"]["cu_seqlens_q"].to(device),
            cu_seqlens_k=tnd["kwargs"]["cu_seqlens_k"].to(device),
            max_seqlen_q=tnd["kwargs"]["max_seqlen_q"],
            max_seqlen_k=tnd["kwargs"]["max_seqlen_k"],
            scales=BlockScales(q=tqs, k=tks, v=tvs),
            return_attn_probs=True,
        )
    with pytest.raises(NotImplementedError, match="inference forward only"):
        flash_attn_with_kvcache(
            tdict["q"],
            tdict["k"],
            tdict["v"],
            cache_seqlens=torch.tensor(tnd["k_lengths"], dtype=torch.int32, device=device),
            cu_seqlens_q=tnd["kwargs"]["cu_seqlens_q"].to(device),
            max_seqlen_q=tnd["kwargs"]["max_seqlen_q"],
            scales=BlockScales(q=tqs, k=tks, v=tvs),
            return_softmax_lse=True,
        )
    # The raw pybind entry bypasses the Python adapter; the C++ MX host must
    # reject autograd-tracked operands itself.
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
        _raw_fwd(
            device,
            q,
            k,
            v,
            seqused_k=torch.full((1,), 129, dtype=torch.int32, device=device),
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )


def test_kvcache_mx_readonly_and_rotary_rejections(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    common = dict(cache_seqlens=torch.tensor([129], dtype=torch.int32, device=device))
    scales = BlockScales(q=qs, k=ks, v=vs)
    with pytest.raises(NotImplementedError, match="read-only KV caches only"):
        flash_attn_with_kvcache(q, k, v, k=k, v=v, scales=scales, **common)
    with pytest.raises(NotImplementedError, match="read-only KV caches only"):
        flash_attn_with_kvcache(
            q,
            k,
            v,
            cu_seqlens_k_new=torch.tensor([0, 1], dtype=torch.int32, device=device),
            scales=scales,
            **common,
        )
    with pytest.raises(NotImplementedError, match="does not support rotary embedding"):
        flash_attn_with_kvcache(
            q,
            k,
            v,
            rotary_cos=torch.zeros((129, 64), dtype=torch.float32, device=device),
            rotary_sin=torch.zeros((129, 64), dtype=torch.float32, device=device),
            scales=scales,
            **common,
        )


def test_public_forward_num_splits_behavior_non_mx_unchanged(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    bq, bk, bv = (t.to(device).to(torch.bfloat16) for t in case["qkv"])
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_func(bq, bk, bv, num_splits=2, return_attn_probs=True)
    q, k, v = (t.to(device) for t in case["qkv"])
    descale = torch.ones((1, 2), dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_func(
            q,
            k,
            v,
            q_descale=descale,
            k_descale=descale,
            v_descale=descale,
            num_splits=2,
            return_attn_probs=True,
        )
    tnd = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    tbq, tbk, tbv = (t.to(device).to(torch.bfloat16) for t in tnd["qkv"])
    tq, tk, tv = (t.to(device) for t in tnd["qkv"])
    cu_q = tnd["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = tnd["kwargs"]["cu_seqlens_k"].to(device)
    common = dict(
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=tnd["kwargs"]["max_seqlen_q"],
        max_seqlen_k=tnd["kwargs"]["max_seqlen_k"],
        num_splits=2,
        return_attn_probs=True,
    )
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_varlen_func(tbq, tbk, tbv, **common)
    tdescale = torch.ones((2, 2), dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_varlen_func(
            tq,
            tk,
            tv,
            q_descale=tdescale,
            k_descale=tdescale,
            v_descale=tdescale,
            **common,
        )


def test_internal_mx_custom_mask_requires_tnd(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    seqused = torch.tensor([129], dtype=torch.int32, device=device)
    scales = dict(mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs)
    with pytest.raises(RuntimeError, match="only supported with the TND"):
        _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            attn_mask=torch.zeros((65, 129), dtype=torch.int8, device=device),
            **scales,
        )


def test_kvcache_custom_mask_mx_all_keep(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    mask = torch.zeros((50, 129), dtype=torch.int8, device=device)
    with fa3_custom_mask(mask):
        out, lse = flash_attn_with_kvcache(
            q,
            k,
            v,
            cache_seqlens=seqused,
            cu_seqlens_q=cu_q,
            max_seqlen_q=case["kwargs"]["max_seqlen_q"],
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=True,
        )
    assert_matches_golden(case, out, lse, mask_mod=None)


def test_unsupported_head_dim_rejected(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=300, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(RuntimeError) as excinfo:
        flash_attn_func(q, k, v, scales=BlockScales(q=qs, k=ks, v=vs), return_attn_probs=True)
    assert type(excinfo.value) is RuntimeError
    assert str(excinfo.value) == BF16_QK_HEAD_DIM_ERROR


@pytest.mark.parametrize(
    "dim,dim_v,expected",
    [
        (64, 512, BF16_V_HEAD_DIM_ERROR),
        (256, 512, BF16_V_HEAD_DIM_ERROR),
        (64, 300, BF16_V_HEAD_DIM_ERROR),
        (512, 64, BF16_QK_HEAD_DIM_ERROR),
        (512, 256, BF16_QK_HEAD_DIM_ERROR),
        (512, 300, BF16_QK_HEAD_DIM_ERROR),
        (257, 257, BF16_QK_HEAD_DIM_ERROR),
        (300, 300, BF16_QK_HEAD_DIM_ERROR),
        (257, 512, BF16_QK_HEAD_DIM_ERROR),
    ],
)
def test_native_mx_rejects_asymmetric_and_midrange_d512_like_bf16(device, dim, dim_v, expected):
    case = native_case(
        q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=dim, dim_v=dim_v, seed=42
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    bf16_q, bf16_k, bf16_v = (t.to(torch.bfloat16) for t in (q, k, v))
    bf16_exc = _capture_exception(
        lambda: flash_attn_func(
            bf16_q, bf16_k, bf16_v, softmax_scale=default_scale(case), return_attn_probs=True
        )
    )
    assert type(bf16_exc) is RuntimeError and str(bf16_exc) == expected
    mx_exc = _capture_exception(
        lambda: flash_attn_func(
            q, k, v, scales=BlockScales(q=qs, k=ks, v=vs), return_attn_probs=True
        )
    )
    assert type(mx_exc) is RuntimeError and str(mx_exc) == expected
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    raw_exc = _capture_exception(lambda: _raw_fwd(device, q, k, v, seqused_k=seqused))
    assert type(raw_exc) is RuntimeError and str(raw_exc) == expected


def test_zero_batch_rejected(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    q, k, v = q[:0], k[:0], v[:0]
    qs, ks, vs = qs[:0], ks[:0], vs[:0]
    with pytest.raises(RuntimeError, match="positive batch"):
        _fa3_forward(
            q,
            k,
            v,
            seqused_k=torch.zeros((0,), dtype=torch.int32, device=device),
            max_seqlen_k=129,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )


def test_scales_none_bf16_regression(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    out_plain, lse_plain = flash_attn_func(
        q, k, v, softmax_scale=default_scale(case), return_attn_probs=True
    )
    out_none, lse_none = flash_attn_func(
        q, k, v, softmax_scale=default_scale(case), return_attn_probs=True, scales=None
    )
    torch.npu.synchronize()
    assert torch.equal(out_plain, out_none)
    assert torch.equal(lse_plain, lse_none)
    assert out_none.dtype == torch.bfloat16 and lse_none.dtype == torch.float32


# ── fake / torch.compile ────────────────────────────────────────────────────


def test_native_mx_fake_tensor_shapes_and_dtypes():
    with FakeTensorMode():
        q = torch.empty((1, 65, 4, 128), dtype=torch.float8_e4m3fn, device="npu")
        k = torch.empty((1, 129, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        v = torch.empty((1, 129, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        qs = torch.empty((1, 65, 4, 2, 2), dtype=torch.uint8, device="npu")
        ks = torch.empty((1, 129, 2, 2, 2), dtype=torch.uint8, device="npu")
        vs = torch.empty((1, 3, 2, 128, 2), dtype=torch.uint8, device="npu")
        seqused = torch.empty((1,), dtype=torch.int32, device="npu")
        out, lse = _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            return_softmax_lse=True,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )
        assert out.shape == (1, 65, 4, 128) and out.dtype == torch.bfloat16
        assert lse.shape == (1, 4, 65) and lse.dtype == torch.float32
        out2, lse2 = flash_attn_func(
            q,
            k,
            v,
            softmax_scale=default_scale({"qkv": (q, k, v)}),
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=True,
        )
        assert out2.shape == (1, 65, 4, 128) and out2.dtype == torch.bfloat16
        assert lse2.shape == (1, 4, 65) and lse2.dtype == torch.float32


def test_native_mx_torch_compile_dense(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)

    def fn(q, k, v, qs, ks, vs):
        return fa.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=default_scale(case),
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=True,
        )

    out_eager, lse_eager = fn(q, k, v, qs, ks, vs)
    torch.npu.synchronize()
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_compiled, lse_compiled = compiled(q, k, v, qs, ks, vs)
    torch.npu.synchronize()
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(lse_compiled, lse_eager)
    assert_matches_golden(case, out_compiled, lse_compiled)


def test_native_mx_torch_compile_tnd(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)

    def fn(q, k, v, qs, ks, vs, cu_q, cu_k):
        return fa.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=33,
            max_seqlen_k=129,
            softmax_scale=default_scale(case),
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=True,
        )

    out_eager, lse_eager = fn(q, k, v, qs, ks, vs, cu_q, cu_k)
    torch.npu.synchronize()
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_compiled, lse_compiled = compiled(q, k, v, qs, ks, vs, cu_q, cu_k)
    torch.npu.synchronize()
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(lse_compiled, lse_eager)
    assert_matches_golden(case, out_compiled, lse_compiled)


# ── paged validation and host backstops ─────────────────────────────────────

PAGE_SIZE_ERROR = "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024"


def _paged_inputs(device, *, batch=1, q_len=65, kv_len=129, page_size=128):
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


def _mx_paged_call(device, q, k_cache, v_cache, table, qs, ks, vs, *, batch=None, kv_len=129):
    if batch is None:
        batch = q.shape[0]
    return flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=torch.full((batch,), kv_len, dtype=torch.int32, device=device),
        page_table=table,
        scales=BlockScales(q=qs, k=ks, v=vs),
        return_softmax_lse=True,
    )


def _bf16_paged_call(
    device, q, k_cache, v_cache, table, *, batch=None, kv_len=129, preserve_strides=False
):
    if batch is None:
        batch = q.shape[0]
    if preserve_strides:
        k_bf16 = torch.empty_strided(
            k_cache.shape, k_cache.stride(), dtype=torch.bfloat16, device=device
        )
        v_bf16 = torch.empty_strided(
            v_cache.shape, v_cache.stride(), dtype=torch.bfloat16, device=device
        )
    else:
        k_bf16 = torch.zeros_like(k_cache, dtype=torch.bfloat16)
        v_bf16 = torch.zeros_like(v_cache, dtype=torch.bfloat16)
    return flash_attn_with_kvcache(
        torch.zeros_like(q, dtype=torch.bfloat16),
        k_bf16,
        v_bf16,
        cache_seqlens=torch.full((batch,), kv_len, dtype=torch.int32, device=device),
        page_table=table,
        return_softmax_lse=True,
    )


def _capture_exception(fn):
    with pytest.raises(Exception) as excinfo:
        fn()
    return excinfo.value


def _assert_same_runtime_error(bf16_fn, mx_fn, expected):
    bf16_exc = _capture_exception(bf16_fn)
    mx_exc = _capture_exception(mx_fn)
    assert type(bf16_exc) is RuntimeError
    assert type(mx_exc) is RuntimeError
    assert str(bf16_exc) == expected
    assert str(mx_exc) == expected
    return mx_exc


@pytest.mark.parametrize("page_size", [1, 2, 3, 64])
def test_native_mx_rejects_invalid_page_size(device, page_size):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device, page_size=page_size)
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, table),
        lambda: _mx_paged_call(device, q, k_cache, v_cache, table, qs, ks, vs),
        PAGE_SIZE_ERROR,
    )


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.int8, torch.float32], ids=["int64", "int8", "float32"]
)
def test_native_mx_rejects_invalid_page_table_dtype(device, dtype):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device)
    bad = table.to(dtype)
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, bad),
        lambda: _mx_paged_call(device, q, k_cache, v_cache, bad, qs, ks, vs),
        "page_table must have dtype int32",
    )


def test_native_mx_rejects_device_rank_batch_and_empty_page_table(device):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device)
    cpu_table = table.cpu()
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, cpu_table),
        lambda: _mx_paged_call(device, q, k_cache, v_cache, cpu_table, qs, ks, vs),
        "page_table must be on the same NPU device as query",
    )
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, k_cache, v_cache, table.unsqueeze(0)),
        lambda: _mx_paged_call(device, q, k_cache, v_cache, table.unsqueeze(0), qs, ks, vs),
        "page_table must be rank 2",
    )
    q2, k2, v2, table2, qs2, ks2, vs2 = _paged_inputs(device, batch=2)
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q2, k2, v2, table2[:1], batch=2),
        lambda: _mx_paged_call(device, q2, k2, v2, table2[:1], qs2, ks2, vs2, batch=2),
        "page_table batch dimension must match query batch size",
    )
    empty_k, empty_v, empty_table = k_cache[:0], v_cache[:0], table[:, :0]
    _assert_same_runtime_error(
        lambda: _bf16_paged_call(device, q, empty_k, empty_v, empty_table),
        lambda: _mx_paged_call(device, q, empty_k, empty_v, empty_table, qs, ks, vs),
        "paged KV cache and page_table must contain at least one block",
    )


def test_native_mx_rejects_noncontiguous_page_table_without_canonicalizing(device):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device, batch=2)
    base = torch.zeros((4, table.shape[1]), dtype=torch.int32, device=device)
    base[::2].copy_(table)
    dim0_strided = base[::2]
    assert dim0_strided.stride(-1) == 1 and not dim0_strided.is_contiguous()
    row_strided = table.t().contiguous().t()
    assert row_strided.stride(-1) != 1 and not row_strided.is_contiguous()
    for bad in (dim0_strided, row_strided):
        exc = _capture_exception(
            lambda bad=bad: _mx_paged_call(device, q, k_cache, v_cache, bad, qs, ks, vs, batch=2)
        )
        assert type(exc) is RuntimeError and str(exc) == "page_table must be contiguous"


@pytest.mark.parametrize("page_size", [128, 256, 512, 1024])
def test_native_mx_empty_query_paged_shapes(device, page_size):
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device, page_size=page_size)
    out, lse = _mx_paged_call(device, q[:, :0], k_cache, v_cache, table, qs[:, :0], ks, vs)
    assert out.shape == (1, 0, 4, 128) and out.dtype == torch.bfloat16 and out.numel() == 0
    assert lse.shape == (1, 4, 0) and lse.dtype == torch.float32 and lse.numel() == 0


@pytest.mark.parametrize(
    "variant, match",
    [
        ("page-size-64", PAGE_SIZE_ERROR),
        ("dtype-int64", "page_table must have dtype int32"),
        ("cpu-table", "page_table must be on the same NPU device as query"),
        ("rank-3", "page_table must be rank 2"),
        ("dim0-strided", "page_table must be contiguous"),
        ("non-contiguous", "page_table must be contiguous"),
        ("batch-mismatch", "page_table batch dimension must match query batch size"),
        ("empty-blocks", "paged KV cache and page_table must contain at least one block"),
    ],
)
def test_native_mx_empty_query_still_validates_paged_inputs(device, variant, match):
    batch = 2 if variant in {"dim0-strided", "non-contiguous", "batch-mismatch"} else 1
    page_size = int(variant.split("-")[-1]) if variant.startswith("page-size-") else 128
    q, k_cache, v_cache, table, qs, ks, vs = _paged_inputs(device, batch=batch, page_size=page_size)
    empty_k, empty_v = k_cache, v_cache
    if variant == "cpu-table":
        table = table.cpu()
    elif variant == "dtype-int64":
        table = table.to(torch.int64)
    elif variant == "rank-3":
        table = table.unsqueeze(0)
    elif variant == "dim0-strided":
        base = torch.zeros((2 * batch, table.shape[1]), dtype=torch.int32, device=device)
        base[::2].copy_(table)
        table = base[::2]
    elif variant == "non-contiguous":
        table = table.t().contiguous().t()
    elif variant == "batch-mismatch":
        table = table[:1]
    elif variant == "empty-blocks":
        empty_k, empty_v = k_cache[:0], v_cache[:0]
        table = table[:, :0]
    exc = _capture_exception(
        lambda: _mx_paged_call(
            device, q[:, :0], empty_k, empty_v, table, qs[:, :0], ks, vs, batch=batch
        )
    )
    assert type(exc) is RuntimeError and str(exc) == match


def _raw_fwd(
    device,
    q,
    k,
    v,
    *,
    page_table=None,
    seqused_k=None,
    scheduler_metadata=None,
    num_splits=0,
    layout=None,
    mx_scale_q=None,
    mx_scale_k=None,
    mx_scale_v=None,
    build_scheduler_metadata=False,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    mx_placeholder=True,
):
    import flash_attn_npu_3_950 as ext

    if layout is None:
        layout = fa._LAYOUT_BSND
    placeholder = torch.zeros(1, dtype=torch.uint8, device=device) if mx_placeholder else None
    return ext.fwd(
        q=q,
        k=k,
        v=v,
        k_new=None,
        v_new=None,
        q_v=None,
        out=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cu_seqlens_k_new=None,
        seqused_q=None,
        seqused_k=seqused_k,
        max_seqlen_q=None,
        max_seqlen_k=129,
        page_table=page_table,
        kv_batch_idx=None,
        leftpad_k=None,
        rotary_cos=None,
        rotary_sin=None,
        seqlens_rotary=None,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        softmax_scale=softmax_scale,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        attention_chunk=0,
        softcap=0.0,
        is_rotary_interleaved=False,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        pack_gqa=None,
        sm_margin=0,
        return_softmax_lse=True,
        layout=layout,
        build_scheduler_metadata=build_scheduler_metadata,
        mx_scale_q=mx_scale_q if mx_scale_q is not None else placeholder,
        mx_scale_k=mx_scale_k if mx_scale_k is not None else placeholder,
        mx_scale_v=mx_scale_v if mx_scale_v is not None else placeholder,
    )


@pytest.mark.parametrize("page_table", [None, "table"], ids=["no-table", "paged"])
def test_native_mx_rejects_paged_bnsd_internal_and_raw(device, page_table):
    expected = (
        "950 backend (v3) BNSD layout requires rank-4, non-paged key/value tensors with "
        "the same (B, H, S, D) layout as the query"
    )
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device).transpose(1, 2).contiguous()
    k = case["qkv"][1].to(device).transpose(1, 2).contiguous()
    v = case["qkv"][2].to(device).transpose(1, 2).contiguous()
    table = (
        None
        if page_table is None
        else torch.arange(2, dtype=torch.int32, device=device).reshape(1, 2)
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    bf16_q = torch.zeros_like(q, dtype=torch.bfloat16)
    bf16_k = torch.zeros_like(k, dtype=torch.bfloat16)
    bf16_v = torch.zeros_like(v, dtype=torch.bfloat16)
    if page_table is None:
        # Non-paged BNSD is supported; just confirm the internal MX path runs.
        qs, ks, vs = (s.transpose(1, 2).contiguous() for s in public_scales(case, device))
        out, lse = _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            layout=fa._LAYOUT_BNSD,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )
        assert out.shape == (1, 65, 4, 128)
    else:
        qs, ks, vs = public_scales(case, device)
        _assert_same_runtime_error(
            lambda: _fa3_forward(
                bf16_q,
                bf16_k,
                bf16_v,
                seqused_k=seqused,
                max_seqlen_k=129,
                page_table=table,
                layout=fa._LAYOUT_BNSD,
            ),
            lambda: _fa3_forward(
                q,
                k,
                v,
                seqused_k=seqused,
                max_seqlen_k=129,
                page_table=table,
                layout=fa._LAYOUT_BNSD,
                mx_scale_q=qs,
                mx_scale_k=ks,
                mx_scale_v=vs,
            ),
            expected,
        )
        raw_exc = _capture_exception(
            lambda: _raw_fwd(
                device,
                q,
                k,
                v,
                page_table=table,
                seqused_k=seqused,
                layout=fa._LAYOUT_BNSD,
            )
        )
        assert type(raw_exc) is RuntimeError and str(raw_exc) == expected


def test_public_paged_bnsd_layout_detects_as_bsnd(device):
    # The public API's _detect_layout treats any paged input as BSND, so the
    # exact paged+BNSD rejection is reachable through the internal op and raw host.
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q = case["qkv"][0].to(device).transpose(1, 2).contiguous()
    k_cache, v_cache, table, capacity = paged_cache(case, device, page_size=128)
    qs, ks, vs = public_scales(case, device)
    bnsd_k = k_cache.transpose(1, 2).contiguous().transpose(1, 2)
    bnsd_v = v_cache.transpose(1, 2).contiguous().transpose(1, 2)
    assert fa._detect_layout(q, bnsd_k, bnsd_v, table, None)[0] == fa._LAYOUT_BSND


def test_raw_host_mx_build_flag_and_supplied_metadata(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    # Convert to native head-major scales for the raw pybind entry.
    native = fa._to_native_mx_scales(
        q,
        k,
        v,
        layout=fa._LAYOUT_BSND,
        page_table=None,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    metadata = get_scheduler_metadata(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        quant_mode=2,
    )
    out, lse = _raw_fwd(
        device,
        q,
        k,
        v,
        seqused_k=seqused,
        num_splits=2,
        mx_scale_q=native[0],
        mx_scale_k=native[1],
        mx_scale_v=native[2],
    )
    assert_matches_golden(case, out, lse)
    out_meta, lse_meta = _raw_fwd(
        device,
        q,
        k,
        v,
        seqused_k=seqused,
        scheduler_metadata=metadata,
        mx_scale_q=native[0],
        mx_scale_k=native[1],
        mx_scale_v=native[2],
    )
    assert torch.equal(out_meta, out) and torch.equal(lse_meta, lse)
    out_build, lse_build = _raw_fwd(
        device,
        q,
        k,
        v,
        seqused_k=seqused,
        build_scheduler_metadata=True,
        mx_scale_q=native[0],
        mx_scale_k=native[1],
        mx_scale_v=native[2],
    )
    assert torch.equal(out_build, out) and torch.equal(lse_build, lse)
    with pytest.raises(
        RuntimeError, match="cannot request both automatic and supplied scheduler metadata"
    ):
        _raw_fwd(
            device,
            q,
            k,
            v,
            seqused_k=seqused,
            scheduler_metadata=metadata,
            build_scheduler_metadata=True,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )
    with pytest.raises(
        RuntimeError, match="build_scheduler_metadata is only supported for native MXFP8"
    ):
        _fa3_forward(
            q.to(torch.bfloat16),
            k.to(torch.bfloat16),
            v.to(torch.bfloat16),
            seqused_k=seqused,
            max_seqlen_k=129,
            build_scheduler_metadata=True,
        )


# ── Phase B1: native MX FlashDecode and combine ─────────────────────────────


def _mx_cube_core_num():
    return torch_npu.npu.get_device_properties(torch_npu.npu.current_device()).cube_core_num


def test_native_mx_flashdecode_auto_explicit_and_determinism(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    out_auto, lse_auto = run_dense(case, device, backend="fa3", num_splits=0)
    out_auto2, lse_auto2 = run_dense(case, device, backend="fa3", num_splits=0)
    out_e1, lse_e1 = run_dense(case, device, backend="fa3", num_splits=1)
    out_e2, lse_e2 = run_dense(case, device, backend="fa3", num_splits=2)
    out_e2b, lse_e2b = run_dense(case, device, backend="fa3", num_splits=2)
    out_e3, lse_e3 = run_dense(case, device, backend="fa3", num_splits=3)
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
        scales=BlockScales(q=qs, k=ks, v=vs),
        softmax_scale=default_scale(case),
        return_attn_probs=False,
        num_splits=2,
    )
    torch.npu.synchronize()
    assert isinstance(out_nl, torch.Tensor)
    assert torch.equal(out_nl, out_e2)


def test_native_mx_flashdecode_eligibility_and_explicit_splits(device):
    # q > 16 is outside the FlashDecode shape gate: auto stays non-FD and an
    # explicit split falls back to the same non-FD result.
    case = native_case(q_lengths=(65,), k_lengths=(513,), q_heads=8, kv_heads=2, seed=42)
    out_auto, lse_auto = run_dense(case, device, backend="fa3", num_splits=0)
    out_e1, lse_e1 = run_dense(case, device, backend="fa3", num_splits=1)
    out_e2, lse_e2 = run_dense(case, device, backend="fa3", num_splits=2)
    torch.npu.synchronize()
    assert torch.equal(out_auto, out_e1) and torch.equal(lse_auto, lse_e1)
    assert torch.equal(out_auto, out_e2) and torch.equal(lse_auto, lse_e2)
    assert_matches_golden(case, out_auto, lse_auto)

    # 13 KV tiles is below the auto-FD minimum of 16 tiles, so auto stays at 1
    # while an explicit split still runs the FlashDecode path.
    case2 = native_case(q_lengths=(16,), k_lengths=(1537,), q_heads=8, kv_heads=2, seed=42)
    out_a, lse_a = run_dense(case2, device, backend="fa3", num_splits=0)
    out_1, lse_1 = run_dense(case2, device, backend="fa3", num_splits=1)
    out_2, lse_2 = run_dense(case2, device, backend="fa3", num_splits=2)
    torch.npu.synchronize()
    assert torch.equal(out_a, out_1) and torch.equal(lse_a, lse_1)
    assert_matches_golden(case2, out_a, lse_a)
    assert_matches_golden(case2, out_2, lse_2)


def test_native_mx_flashdecode_matches_bf16_on_decoded_inputs(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    mx_out, mx_lse = run_dense(case, device, backend="fa3", num_splits=0)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    bf16_out, bf16_lse = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=default_scale(case),
        return_attn_probs=True,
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
    out4, lse4 = run_dense(case, device, backend="fa3", num_splits=4)
    torch.npu.synchronize()
    assert_matches_golden(case, out4, lse4)
    if core_num >= 32:
        # baseNum = 8, so partialCap = 128 // 8 = 16; an explicit 32-split
        # request is accepted (<= blockDim) and clamped to partialCap.
        out16, lse16 = run_dense(case, device, backend="fa3", num_splits=16)
        out32, lse32 = run_dense(case, device, backend="fa3", num_splits=32)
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
            scales=BlockScales(q=qs, k=ks, v=vs),
            softmax_scale=default_scale(case),
            return_attn_probs=True,
            num_splits=core_num + 1,
        )


def test_native_mx_flashdecode_all_masked_batch(device):
    case = native_case(q_lengths=(4, 4), k_lengths=(2048, 2048), q_heads=2, kv_heads=1, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.tensor([0, 2048], dtype=torch.int32, device=device)
    expected, expected_lse = golden(case)
    for num_splits in (0, 2):
        out, lse = _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=2048,
            num_splits=num_splits,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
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
            out, lse = run_paged(
                case,
                device,
                page_size=page_size,
                num_splits=num_splits,
                backend="fa3",
            )
            torch.npu.synchronize()
            check(out.cpu(), expected)
            check_quantized_lse(lse.cpu(), expected_lse)


def test_native_mx_flashdecode_tnd_matches_golden(device):
    core_num = _mx_cube_core_num()
    case = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    out_auto, lse_auto = run_tnd(case, device, backend="fa3", num_splits=0)
    out_e1, lse_e1 = run_tnd(case, device, backend="fa3", num_splits=1)
    out_e2, lse_e2 = run_tnd(case, device, backend="fa3", num_splits=2)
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
        out, lse = run_tnd_paged(case, device, page_size=256, num_splits=num_splits, backend="fa3")
        torch.npu.synchronize()
        assert_matches_golden(case, out, lse)


def test_native_mx_flashdecode_tnd_restores_unused_token_rows(device):
    case = tnd_case(q_lengths=(8, 8), k_lengths=(2048, 2048), q_heads=4, kv_heads=2, seed=42)
    used_q = (4, 4)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    cu_k = case["kwargs"]["cu_seqlens_k"].to(device)
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)
    total_q = sum(case["q_lengths"])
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
    out_pre = torch.full((total_q, 4, 128), 7.0, dtype=torch.bfloat16, device=device)
    import flash_attn_npu_3_950 as ext

    out, lse = ext.fwd(
        q=q,
        k=k,
        v=v,
        k_new=None,
        v_new=None,
        q_v=None,
        out=out_pre,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        cu_seqlens_k_new=None,
        seqused_q=seqused_q,
        seqused_k=None,
        max_seqlen_q=8,
        max_seqlen_k=2048,
        page_table=None,
        kv_batch_idx=None,
        leftpad_k=None,
        rotary_cos=None,
        rotary_sin=None,
        seqlens_rotary=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        softmax_scale=None,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        attention_chunk=0,
        softcap=0.0,
        is_rotary_interleaved=False,
        scheduler_metadata=None,
        num_splits=0,
        pack_gqa=None,
        sm_margin=0,
        return_softmax_lse=True,
        layout=fa._LAYOUT_TND,
        build_scheduler_metadata=False,
        mx_scale_q=native[0],
        mx_scale_k=native[1],
        mx_scale_v=native[2],
    )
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

    cu = torch.tensor([0, seqlen], dtype=torch.int32, device=device)
    seqused = torch.tensor([seqlen], dtype=torch.int32, device=device)
    out_cu, lse_cu = flash_attn_combine(
        out_tnd_partial, lse_tnd_partial, cu_seqlens=cu, seqused=seqused
    )
    torch.npu.synchronize()
    assert torch.equal(out_cu, out_tnd)
    assert torch.equal(lse_cu, lse_tnd)
    out_tnd_nl, lse_tnd_nl = flash_attn_combine(
        out_tnd_partial, lse_tnd_partial, cu_seqlens=cu, seqused=seqused, return_lse=False
    )
    torch.npu.synchronize()
    assert lse_tnd_nl is None
    assert torch.equal(out_tnd_nl, out_tnd)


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
    ref3 = (weights3.unsqueeze(-1) * out_cpu[:, :, 3]).sum(dim=0)
    torch.testing.assert_close(out.cpu()[:, 3], ref3, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        lse.cpu()[:, 3], torch.logsumexp(lse_cpu[:, :, 3, :], dim=0), atol=2e-5, rtol=2e-5
    )


# ── Phase B2/B3: metadata API, provenance, capture and compile ──────────────


def _fa3_metadata(
    *,
    batch_size,
    max_seqlen_q,
    max_seqlen_k,
    num_heads_q,
    num_heads_kv,
    headdim,
    cache_seqlens,
    cu_seqlens_q=None,
    page_size=None,
    causal=False,
    window_size=(-1, -1),
    num_splits=0,
    quant_mode=None,
    qkv_dtype=torch.float8_e4m3fn,
):
    return get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        headdim=headdim,
        cache_seqlens=cache_seqlens,
        qkv_dtype=qkv_dtype,
        cu_seqlens_q=cu_seqlens_q,
        page_size=page_size,
        causal=causal,
        window_size=window_size,
        has_softcap=False,
        num_splits=num_splits,
        quant_mode=quant_mode,
    )


def _mx_dense_metadata_operands(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    metadata = _fa3_metadata(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        num_splits=0,
        quant_mode=2,
    )
    common = dict(
        seqused_k=seqused,
        max_seqlen_k=129,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    return case, q, k, v, qs, ks, vs, seqused, metadata, common


def test_native_mx_scheduler_metadata_mode2_layout_and_validation(device):
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    common = dict(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
    )
    mx = _fa3_metadata(**common, num_splits=0, quant_mode=2)
    bf16 = _fa3_metadata(**common, num_splits=0, quant_mode=0, qkv_dtype=torch.bfloat16)
    torch.npu.synchronize()
    assert mx.dtype == torch.uint8
    # FAInferTilingData is 5240 bytes plus (batch+1) int32 KV lengths.
    assert mx.numel() == 5248 and bf16.numel() == 5248
    assert mx[3568:3572].view(torch.int32).item() == 2
    assert bf16[3568:3572].view(torch.int32).item() == 0
    # Mode 2 and mode 0 metadata differ only at the quantMode field.
    assert torch.equal(mx[:3568], bf16[:3568])
    assert torch.equal(mx[3572:], bf16[3572:])

    fp8 = _fa3_metadata(**common, num_splits=0, qkv_dtype=torch.float8_e4m3fn)
    fp8_explicit = _fa3_metadata(
        **common,
        num_splits=0,
        qkv_dtype=torch.float8_e4m3fn,
        quant_mode=1,
    )
    torch.npu.synchronize()
    assert fp8[3568:3572].view(torch.int32).item() == 1
    assert torch.equal(fp8, fp8_explicit)

    core_num = _mx_cube_core_num()
    _fa3_metadata(**common, num_splits=2, quant_mode=2)
    with pytest.raises(RuntimeError, match=r"requires num_splits in \[0, "):
        _fa3_metadata(**common, num_splits=core_num + 1, quant_mode=2)
    for mode, dtype in ((0, torch.bfloat16), (1, torch.float8_e4m3fn)):
        with pytest.raises(RuntimeError, match="only supports num_splits=0 or 1"):
            _fa3_metadata(**common, num_splits=2, quant_mode=mode, qkv_dtype=dtype)
    with pytest.raises(RuntimeError, match="unsupported quantization mode"):
        _fa3_metadata(**common, num_splits=0, quant_mode=3)


def test_native_mx_supplied_and_auto_scheduler_metadata_match_golden(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    out_meta, lse_meta = _fa3_forward(q, k, v, scheduler_metadata=metadata, num_splits=0, **common)
    out_dis, lse_dis = _fa3_forward(q, k, v, num_splits=0, **common)
    out_build, lse_build = _fa3_forward(
        q, k, v, build_scheduler_metadata=True, num_splits=0, **common
    )
    out_pub, lse_pub = flash_attn_func(
        q,
        k,
        v,
        scales=BlockScales(q=qs, k=ks, v=vs),
        softmax_scale=default_scale(case),
        return_attn_probs=True,
        num_splits=0,
    )
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_dis) and torch.equal(lse_meta, lse_dis)
    assert torch.equal(out_build, out_dis) and torch.equal(lse_build, lse_dis)
    assert torch.equal(out_pub, out_dis) and torch.equal(lse_pub, lse_dis)
    assert_matches_golden(case, out_meta, lse_meta)


def test_native_mx_tnd_and_paged_supplied_scheduler_metadata_match(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    used_k = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    metadata = _fa3_metadata(
        batch_size=2,
        max_seqlen_q=33,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=used_k,
        cu_seqlens_q=cu_q,
        num_splits=0,
        quant_mode=2,
    )
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_k=used_k,
        max_seqlen_q=33,
        max_seqlen_k=129,
        layout=fa._LAYOUT_TND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    out_meta, lse_meta = _fa3_forward(q, k, v, scheduler_metadata=metadata, num_splits=0, **common)
    out_dis, lse_dis = _fa3_forward(q, k, v, num_splits=0, **common)
    out_auto, lse_auto = run_tnd(case, device, backend="fa3", num_splits=0)
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_dis) and torch.equal(lse_meta, lse_dis)
    assert torch.equal(out_meta, out_auto) and torch.equal(lse_meta, lse_auto)
    assert_matches_golden(case, out_meta, lse_meta)

    paged_case = native_case(q_lengths=(16,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    paged_q = paged_case["qkv"][0].to(device)
    k_cache, v_cache, table, capacity = paged_cache(paged_case, device, page_size=128)
    qs, ks, vs = padded_scales(paged_case, device, capacity)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    paged_meta = _fa3_metadata(
        batch_size=1,
        max_seqlen_q=16,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        page_size=128,
        num_splits=0,
        quant_mode=2,
    )
    paged_common = dict(
        page_table=table,
        seqused_k=seqused,
        max_seqlen_q=16,
        max_seqlen_k=129,
        layout=fa._LAYOUT_BSND,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    out_pm, lse_pm = _fa3_forward(
        paged_q,
        k_cache,
        v_cache,
        scheduler_metadata=paged_meta,
        num_splits=0,
        **paged_common,
    )
    out_pd, lse_pd = _fa3_forward(paged_q, k_cache, v_cache, num_splits=0, **paged_common)
    torch.npu.synchronize()
    assert torch.equal(out_pm, out_pd) and torch.equal(lse_pm, lse_pd)
    assert_matches_golden(paged_case, out_pm, lse_pm)


def test_native_mx_scheduler_metadata_validation_and_cross_mode(device):
    case, q, k, v, qs, ks, vs, seqused, metadata, common = _mx_dense_metadata_operands(device)
    bf16_meta = _fa3_metadata(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        num_splits=0,
        quant_mode=0,
        qkv_dtype=torch.bfloat16,
    )
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        _fa3_forward(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(5248, dtype=torch.uint8),
            **common,
        )
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        _fa3_forward(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(5248, dtype=torch.int8, device=device),
            **common,
        )
    strided = torch.zeros(5248 * 2, dtype=torch.uint8, device=device)[::2]
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        _fa3_forward(q, k, v, scheduler_metadata=strided, **common)
    with pytest.raises(RuntimeError, match="incompatible mask/layout size"):
        _fa3_forward(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(10, dtype=torch.uint8, device=device),
            **common,
        )
    with pytest.raises(RuntimeError, match="quantMode=0"):
        _fa3_forward(q, k, v, scheduler_metadata=bf16_meta, **common)
    with pytest.raises(RuntimeError, match="quantMode=0"):
        _fa3_forward(q, k, v, scheduler_metadata=bf16_meta.clone(), **common)
    # Tamper only the quantMode field of an MX metadata: provenance says mode 2
    # on the host, but the C++ device read at replay time sees mode 0 eagerly.
    tampered_mode = metadata.clone()
    tampered_mode[3568:3572].view(torch.int32).fill_(0)
    with pytest.raises(RuntimeError, match="quantMode=0"):
        _fa3_forward(q, k, v, scheduler_metadata=tampered_mode, **common)
    out_clone, lse_clone = _fa3_forward(q, k, v, scheduler_metadata=metadata.clone(), **common)
    out_dis, lse_dis = _fa3_forward(q, k, v, **common)
    torch.npu.synchronize()
    assert torch.equal(out_clone, out_dis) and torch.equal(lse_clone, lse_dis)
    # Design doc 10.9 exemption: MX self-schedules from MxFwdArgs and does not
    # consume metadata scheduling fields, so forged non-quantMode bytes keep
    # quantMode=2 and produce output identical to the metadata-disabled path.
    forged = metadata.clone()
    forged[:64] = 0xFF
    out_forged, lse_forged = _fa3_forward(q, k, v, scheduler_metadata=forged, **common)
    torch.npu.synchronize()
    assert torch.equal(out_forged, out_dis) and torch.equal(lse_forged, lse_dis)
    with pytest.raises(
        RuntimeError, match="cannot request both automatic and supplied scheduler metadata"
    ):
        _fa3_forward(q, k, v, scheduler_metadata=metadata, build_scheduler_metadata=True, **common)


def _mx_kvcache_metadata_operands(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    metadata = _fa3_metadata(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        num_splits=0,
        quant_mode=2,
    )
    bf16_meta = _fa3_metadata(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        num_splits=0,
        quant_mode=0,
        qkv_dtype=torch.bfloat16,
    )
    scales = BlockScales(q=qs, k=ks, v=vs)
    common = dict(
        cache_seqlens=seqused,
        scales=scales,
        softmax_scale=default_scale(case),
        return_softmax_lse=True,
        num_splits=0,
    )
    return case, q, k, v, seqused, metadata, bf16_meta, common


def test_native_mx_kvcache_accepts_metadata_and_explicit_splits(device):
    case, q, k, v, seqused, metadata, bf16_meta, common = _mx_kvcache_metadata_operands(device)
    out_meta, lse_meta = flash_attn_with_kvcache(q, k, v, scheduler_metadata=metadata, **common)
    out_auto, lse_auto = flash_attn_with_kvcache(q, k, v, **common)
    out_split, lse_split = flash_attn_with_kvcache(
        q,
        k,
        v,
        scheduler_metadata=metadata,
        **{**common, "num_splits": 2},
    )
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_auto) and torch.equal(lse_meta, lse_auto)
    assert torch.equal(out_meta, out_split) and torch.equal(lse_meta, lse_split)
    assert_matches_golden(case, out_meta, lse_meta)


def test_native_mx_capture_scheduler_metadata_provenance(device):
    case, q, k, v, seqused, metadata, bf16_meta, common = _mx_kvcache_metadata_operands(device)

    def run(meta):
        return flash_attn_with_kvcache(q, k, v, scheduler_metadata=meta, **common)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="was not produced by get_scheduler_metadata"):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run(metadata.clone())
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="quantMode=0"):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run(bf16_meta)
    torch.npu.synchronize()
    out_eager, lse_eager = run(metadata)
    torch.npu.synchronize()
    graph_ok = torch.npu.NPUGraph()
    with torch.npu.graph(graph_ok):
        out_graph, lse_graph = run(metadata)
    graph_ok.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)
    assert_matches_golden(case, out_graph, lse_graph)


def test_native_mx_capture_auto_metadata_dense_matches_eager_and_golden(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    scales = BlockScales(q=qs, k=ks, v=vs)

    def run():
        return flash_attn_func(
            q,
            k,
            v,
            softmax_scale=default_scale(case),
            scales=scales,
            return_attn_probs=True,
            num_splits=0,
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
    scales = BlockScales(q=qs, k=ks, v=vs)

    def run():
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=33,
            max_seqlen_k=129,
            softmax_scale=default_scale(case),
            scales=scales,
            return_attn_probs=True,
            num_splits=0,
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
    scales = BlockScales(q=qs, k=ks, v=vs)

    def run():
        return flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=seqused,
            page_table=table,
            softmax_scale=default_scale(case),
            scales=scales,
            return_softmax_lse=True,
            num_splits=0,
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


def test_native_mx_capture_local_window_kvcache_skips_length_read(device):
    case = native_case(q_lengths=(16,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    scales = BlockScales(q=qs, k=ks, v=vs)

    def run():
        return flash_attn_with_kvcache(
            q,
            k,
            v,
            cache_seqlens=seqused,
            window_size=(64, 0),
            softmax_scale=default_scale(case),
            scales=scales,
            return_softmax_lse=True,
            num_splits=0,
        )

    out_eager, lse_eager = run()
    torch.npu.synchronize()
    assert_matches_golden(case, out_eager, lse_eager, window_size=(64, 0))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph, lse_graph = run()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(lse_graph, lse_eager)


def test_native_mx_capture_build_scheduler_metadata_flag(device):
    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 2048, dtype=torch.int32, device=device)
    common = dict(
        seqused_k=seqused,
        max_seqlen_k=2048,
        num_splits=0,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )

    def run():
        return _fa3_forward(q, k, v, build_scheduler_metadata=True, **common)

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


def test_native_mx_phase_b_fake_and_compile_fd_combine(device):
    with FakeTensorMode():
        q = torch.empty((1, 16, 4, 128), dtype=torch.float8_e4m3fn, device="npu")
        k = torch.empty((1, 2048, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        v = torch.empty((1, 2048, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        qs = torch.empty((1, 16, 4, 2, 2), dtype=torch.uint8, device="npu")
        ks = torch.empty((1, 2048, 2, 2, 2), dtype=torch.uint8, device="npu")
        vs = torch.empty((1, 32, 2, 128, 2), dtype=torch.uint8, device="npu")
        seqused = torch.empty((1,), dtype=torch.int32, device="npu")
        out, lse = _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=2048,
            num_splits=0,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            build_scheduler_metadata=True,
        )
        assert out.shape == (1, 16, 4, 128) and out.dtype == torch.bfloat16
        assert lse.shape == (1, 4, 16) and lse.dtype == torch.float32
        out_partial = torch.empty((3, 1, 5, 2, 128), dtype=torch.float32, device="npu")
        lse_partial = torch.empty((3, 1, 5, 2), dtype=torch.float32, device="npu")
        cu = torch.empty((2,), dtype=torch.int32, device="npu")
        seqused_c = torch.empty((1,), dtype=torch.int32, device="npu")
        out_c, lse_c = flash_attn_combine(
            out_partial, lse_partial, out_dtype=torch.bfloat16, cu_seqlens=cu, seqused=seqused_c
        )
        assert out_c.shape == (1, 5, 2, 128) and out_c.dtype == torch.bfloat16
        assert lse_c.shape == (1, 5, 2) and lse_c.dtype == torch.float32
        out_nl, lse_nl = flash_attn_combine(
            out_partial, lse_partial, cu_seqlens=cu, seqused=seqused_c, return_lse=False
        )
        assert lse_nl is None
        assert out_nl.shape == (1, 5, 2, 128)

    case = native_case(q_lengths=(16,), k_lengths=(2048,), q_heads=8, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)

    def fn(q, k, v, qs, ks, vs):
        return fa.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=default_scale(case),
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_attn_probs=True,
            num_splits=2,
        )

    out_eager, lse_eager = fn(q, k, v, qs, ks, vs)
    torch.npu.synchronize()
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_compiled, lse_compiled = compiled(q, k, v, qs, ks, vs)
    torch.npu.synchronize()
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(lse_compiled, lse_eager)
    assert_matches_golden(case, out_compiled, lse_compiled)

    torch.manual_seed(0)
    out_partial = torch.randn(3, 1, 5, 2, 128, dtype=torch.float32, device=device)
    lse_partial = torch.randn(3, 1, 5, 2, dtype=torch.float32, device=device)
    cu = torch.tensor([0, 5], dtype=torch.int32, device=device)
    seqused_c = torch.tensor([5], dtype=torch.int32, device=device)

    def combine_fn(out_partial, lse_partial, cu, seqused):
        return fa.flash_attn_combine(
            out_partial,
            lse_partial,
            out_dtype=torch.bfloat16,
            cu_seqlens=cu,
            seqused=seqused,
        )

    out_c_e, lse_c_e = combine_fn(out_partial, lse_partial, cu, seqused_c)
    torch.npu.synchronize()
    combine_compiled = torch.compile(combine_fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_c_c, lse_c_c = combine_compiled(out_partial, lse_partial, cu, seqused_c)
    torch.npu.synchronize()
    assert torch.equal(out_c_c, out_c_e)
    assert torch.equal(lse_c_c, lse_c_e)


# ── B-1/B-2 fix regressions: all-mode provenance, capture fail-closed ────────


_METADATA_UNREGISTERED_ERROR = (
    "scheduler_metadata was not produced by get_scheduler_metadata, so its recorded "
    "quantMode cannot be verified while the current stream is capturing "
    "(design doc 10.5 decision 6)"
)


def _metadata_cross_mode_error(recorded, quant_mode):
    return (
        f"scheduler_metadata was built for quantMode={recorded} but this forward runs "
        f"quantMode={quant_mode}: the two schedules are not interchangeable "
        "(design doc 10.5 decision 6)"
    )


def _all_mode_metadata_operands(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    q_mx, k_mx, v_mx = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    q_bf_cpu, k_bf_cpu, v_bf_cpu = decoded_inputs(case, dtype=torch.bfloat16)
    q_fp_cpu, k_fp_cpu, v_fp_cpu = (
        t.float().to(torch.float8_e4m3fn) for t in (q_bf_cpu, k_bf_cpu, v_bf_cpu)
    )
    q_bf, k_bf, v_bf = (t.to(device) for t in (q_bf_cpu, k_bf_cpu, v_bf_cpu))
    q_fp, k_fp, v_fp = (t.to(device) for t in (q_fp_cpu, k_fp_cpu, v_fp_cpu))
    descale = torch.ones((1, 2), dtype=torch.float32, device=device)
    native = fa._to_native_mx_scales(
        q_mx,
        k_mx,
        v_mx,
        layout=fa._LAYOUT_BSND,
        page_table=None,
        mx_scale_q=qs,
        mx_scale_k=ks,
        mx_scale_v=vs,
    )
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    scale = 128**-0.5
    metadata_common = dict(
        batch_size=1,
        max_seqlen_q=65,
        max_seqlen_k=129,
        num_heads_q=4,
        num_heads_kv=2,
        headdim=128,
        cache_seqlens=seqused,
        num_splits=0,
    )
    metas = {
        "bf16": _fa3_metadata(**metadata_common, quant_mode=0, qkv_dtype=torch.bfloat16),
        "fp8": _fa3_metadata(**metadata_common, quant_mode=1, qkv_dtype=torch.float8_e4m3fn),
        "mx": _fa3_metadata(**metadata_common, quant_mode=2, qkv_dtype=torch.float8_e4m3fn),
    }
    operands = dict(
        q_bf=q_bf,
        k_bf=k_bf,
        v_bf=v_bf,
        q_fp=q_fp,
        k_fp=k_fp,
        v_fp=v_fp,
        q_mx=q_mx,
        k_mx=k_mx,
        v_mx=v_mx,
        qs=qs,
        ks=ks,
        vs=vs,
        descale=descale,
        native=native,
    )

    def public_call(mode, meta):
        common = dict(
            cache_seqlens=seqused,
            softmax_scale=scale,
            return_softmax_lse=True,
            num_splits=0,
            scheduler_metadata=meta,
        )
        if mode == "bf16":
            return flash_attn_with_kvcache(q_bf, k_bf, v_bf, **common)
        if mode == "fp8":
            return flash_attn_with_kvcache(
                q_fp,
                k_fp,
                v_fp,
                q_descale=descale,
                k_descale=descale,
                v_descale=descale,
                **common,
            )
        return flash_attn_with_kvcache(
            q_mx, k_mx, v_mx, scales=BlockScales(q=qs, k=ks, v=vs), **common
        )

    def raw_call(mode, meta):
        common = dict(
            seqused_k=seqused,
            scheduler_metadata=meta,
            softmax_scale=scale,
            mx_placeholder=False,
        )
        if mode == "bf16":
            return _raw_fwd(device, q_bf, k_bf, v_bf, **common)
        if mode == "fp8":
            return _raw_fwd(
                device,
                q_fp,
                k_fp,
                v_fp,
                q_descale=descale,
                k_descale=descale,
                v_descale=descale,
                **common,
            )
        return _raw_fwd(
            device,
            q_mx,
            k_mx,
            v_mx,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
            **common,
        )

    return metas, operands, public_call, raw_call


_QUANT_MODES = {"bf16": 0, "fp8": 1, "mx": 2}


@pytest.mark.parametrize(
    "forward_mode,meta_mode",
    [
        ("bf16", "fp8"),
        ("bf16", "mx"),
        ("fp8", "bf16"),
        ("fp8", "mx"),
        ("mx", "bf16"),
        ("mx", "fp8"),
    ],
)
def test_cross_mode_scheduler_metadata_rejected_public_and_raw(device, forward_mode, meta_mode):
    metas, _, public_call, raw_call = _all_mode_metadata_operands(device)
    expected = _metadata_cross_mode_error(_QUANT_MODES[meta_mode], _QUANT_MODES[forward_mode])
    for label, call in (("public", public_call), ("raw", raw_call)):
        exc = _capture_exception(lambda call=call: call(forward_mode, metas[meta_mode]))
        assert type(exc) is RuntimeError, f"{label}: {type(exc)}"
        assert str(exc) == expected, f"{label}: {str(exc)!r}"


def test_bf16_rejects_fp8_metadata_schedule_regression(device):
    # Blind-review regression: BF16 reusing FP8 metadata used to be accepted
    # silently and produced a wrong output (max abs error 0.08057). The schedules
    # differ beyond the quantMode byte, and both public and raw eager paths must
    # reject with the decision-6 message.
    metas, _, public_call, raw_call = _all_mode_metadata_operands(device)
    meta_bf, meta_fp = metas["bf16"], metas["fp8"]
    torch.npu.synchronize()
    assert meta_bf[3568:3572].view(torch.int32).item() == 0
    assert meta_fp[3568:3572].view(torch.int32).item() == 1
    normalized_bf = meta_bf.cpu().clone()
    normalized_fp = meta_fp.cpu().clone()
    normalized_bf[3568:3572] = 0
    normalized_fp[3568:3572] = 0
    assert not torch.equal(normalized_bf, normalized_fp)
    expected = _metadata_cross_mode_error(1, 0)
    for label, call in (("public", public_call), ("raw", raw_call)):
        exc = _capture_exception(lambda call=call: call("bf16", meta_fp))
        assert type(exc) is RuntimeError, f"{label}: {type(exc)}"
        assert str(exc) == expected, f"{label}: {str(exc)!r}"


def test_eager_device_quant_mode_is_authoritative_all_modes(device):
    metas, _, public_call, raw_call = _all_mode_metadata_operands(device)
    tamper_to = {"bf16": 1, "fp8": 0, "mx": 0}
    for mode in ("bf16", "fp8", "mx"):
        meta = metas[mode]
        recorded = tamper_to[mode]
        meta[3568:3572].view(torch.int32).fill_(recorded)
        torch.npu.synchronize()
        expected = _metadata_cross_mode_error(recorded, _QUANT_MODES[mode])
        for label, call in (("public", public_call), ("raw", raw_call)):
            exc = _capture_exception(lambda call=call, meta=meta: call(mode, meta))
            assert type(exc) is RuntimeError, f"{label}/{mode}: {type(exc)}"
            assert str(exc) == expected, f"{label}/{mode}: {str(exc)!r}"


@pytest.mark.parametrize("forward_mode", ["bf16", "fp8", "mx"])
def test_capture_rejects_cross_mode_and_unregistered_metadata_all_modes(device, forward_mode):
    metas, _, public_call, raw_call = _all_mode_metadata_operands(device)
    unregistered = torch.zeros_like(metas[forward_mode])
    clone = metas[forward_mode].clone()
    for label, call in (("public", public_call), ("raw", raw_call)):
        for name, meta in (("zeros", unregistered), ("clone", clone)):
            torch.npu.synchronize()
            with pytest.raises(RuntimeError) as excinfo:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    call(forward_mode, meta)
            torch.npu.synchronize()
            assert type(excinfo.value) is RuntimeError, f"{label}/{name}: {type(excinfo.value)}"
            assert str(excinfo.value) == _METADATA_UNREGISTERED_ERROR, (
                f"{label}/{name}: {str(excinfo.value)!r}"
            )
        for meta_mode, meta in metas.items():
            if meta_mode == forward_mode:
                continue
            expected = _metadata_cross_mode_error(
                _QUANT_MODES[meta_mode], _QUANT_MODES[forward_mode]
            )
            torch.npu.synchronize()
            with pytest.raises(RuntimeError) as excinfo:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    call(forward_mode, meta)
            torch.npu.synchronize()
            assert type(excinfo.value) is RuntimeError, (
                f"{label}/{meta_mode}: {type(excinfo.value)}"
            )
            assert str(excinfo.value) == expected, f"{label}/{meta_mode}: {str(excinfo.value)!r}"


def test_raw_mx_capture_rejects_cloned_bf16_and_tampered_clone(device):
    metas, operands, _, raw_call = _all_mode_metadata_operands(device)
    meta_mx, meta_bf = metas["mx"], metas["bf16"]
    clone = meta_mx.clone()
    tampered_clone = meta_mx.clone()
    tampered_clone[3568:3572].view(torch.int32).fill_(0)
    cases = (
        (clone, _METADATA_UNREGISTERED_ERROR),
        (tampered_clone, _METADATA_UNREGISTERED_ERROR),
        (meta_bf, _metadata_cross_mode_error(0, 2)),
    )
    for meta, expected in cases:
        torch.npu.synchronize()
        with pytest.raises(RuntimeError) as excinfo:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                raw_call("mx", meta)
        torch.npu.synchronize()
        assert type(excinfo.value) is RuntimeError
        assert str(excinfo.value) == expected
    # Eager cloned metadata is accepted by device quantMode read; a device-tampered
    # clone (quantMode=0) is rejected even though its host record came from MX.
    eager_ok, eager_lse = raw_call("mx", clone)
    auto_out, auto_lse = raw_call("mx", None)
    torch.npu.synchronize()
    assert torch.equal(eager_ok, auto_out) and torch.equal(eager_lse, auto_lse)
    exc = _capture_exception(lambda: raw_call("mx", tampered_clone))
    assert type(exc) is RuntimeError
    assert str(exc) == _metadata_cross_mode_error(0, 2)


def test_capture_registered_metadata_matches_eager_all_modes(device):
    metas, operands, public_call, raw_call = _all_mode_metadata_operands(device)
    for mode in ("bf16", "fp8", "mx"):
        meta = metas[mode]
        for label, call in (("public", public_call), ("raw", raw_call)):
            eager_out, eager_lse = call(mode, meta)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                cap_out, cap_lse = call(mode, meta)
            graph.replay()
            torch.npu.synchronize()
            assert torch.equal(cap_out, eager_out), f"{label}/{mode} out"
            assert torch.equal(cap_lse, eager_lse), f"{label}/{mode} lse"

    # Raw MX build_scheduler_metadata=True path stays capture-safe == eager.
    seqused_build = torch.full((1,), 129, dtype=torch.int32, device=device)

    def build_call():
        return _raw_fwd(
            device,
            operands["q_mx"],
            operands["k_mx"],
            operands["v_mx"],
            seqused_k=seqused_build,
            mx_scale_q=operands["native"][0],
            mx_scale_k=operands["native"][1],
            mx_scale_v=operands["native"][2],
            softmax_scale=128**-0.5,
            build_scheduler_metadata=True,
            mx_placeholder=False,
        )

    eager_build_out, eager_build_lse = build_call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        cap_build_out, cap_build_lse = build_call()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(cap_build_out, eager_build_out)
    assert torch.equal(cap_build_lse, eager_build_lse)
