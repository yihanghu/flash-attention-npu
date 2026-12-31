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


def test_kvcache_mx_phase_a_rejections(device):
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
    with pytest.raises(NotImplementedError, match="does not support scheduler_metadata"):
        flash_attn_with_kvcache(
            q,
            k,
            v,
            scheduler_metadata=torch.zeros(8, dtype=torch.uint8, device=device),
            scales=scales,
            **common,
        )
    with pytest.raises(NotImplementedError, match="does not support num_splits > 1"):
        flash_attn_with_kvcache(q, k, v, num_splits=2, scales=scales, **common)


def test_public_forward_num_splits_behavior_unchanged(device):
    _, q, k, v, qs, ks, vs = _forward_inputs(device)
    scales = BlockScales(q=qs, k=ks, v=vs)
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_func(q, k, v, num_splits=2, scales=scales, return_attn_probs=True)
    tnd = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    tq, tk, tv = (t.to(device) for t in tnd["qkv"])
    tqs, tks, tvs = public_scales(tnd, device)
    with pytest.raises(NotImplementedError, match="split/pack/sm tuning"):
        flash_attn_varlen_func(
            tq,
            tk,
            tv,
            cu_seqlens_q=tnd["kwargs"]["cu_seqlens_q"].to(device),
            cu_seqlens_k=tnd["kwargs"]["cu_seqlens_k"].to(device),
            max_seqlen_q=tnd["kwargs"]["max_seqlen_q"],
            max_seqlen_k=tnd["kwargs"]["max_seqlen_k"],
            num_splits=2,
            scales=BlockScales(q=tqs, k=tks, v=tvs),
            return_attn_probs=True,
        )


def test_internal_mx_phase_a_rejections(device):
    case, q, k, v, qs, ks, vs = _forward_inputs(device)
    seqused = torch.tensor([129], dtype=torch.int32, device=device)
    scales = dict(mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs)
    with pytest.raises(NotImplementedError, match="does not support custom masks"):
        _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            attn_mask=torch.zeros((65, 129), dtype=torch.int8, device=device),
            **scales,
        )
    with pytest.raises(NotImplementedError, match="does not support scheduler_metadata"):
        _fa3_forward(
            q,
            k,
            v,
            seqused_k=seqused,
            max_seqlen_k=129,
            scheduler_metadata=torch.zeros(8, dtype=torch.uint8, device=device),
            **scales,
        )
    with pytest.raises(NotImplementedError, match="does not support num_splits > 1"):
        _fa3_forward(q, k, v, seqused_k=seqused, max_seqlen_k=129, num_splits=2, **scales)


def test_kvcache_custom_mask_reaches_mx_rejection(device):
    case = tnd_case(q_lengths=(17, 33), k_lengths=(65, 129), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    mask = torch.zeros((50, 129), dtype=torch.int8, device=device)
    with fa3_custom_mask(mask):
        with pytest.raises(NotImplementedError, match="does not support custom masks"):
            flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=seqused,
                cu_seqlens_q=cu_q,
                max_seqlen_q=case["kwargs"]["max_seqlen_q"],
                scales=BlockScales(q=qs, k=ks, v=vs),
                return_softmax_lse=True,
            )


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
):
    import flash_attn_npu_3_950 as ext

    if layout is None:
        layout = fa._LAYOUT_BSND
    placeholder = torch.zeros(1, dtype=torch.uint8, device=device)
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
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        pack_gqa=None,
        sm_margin=0,
        return_softmax_lse=True,
        layout=layout,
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


def test_raw_host_mx_phase_a_backstops(device):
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
    sched_expected = "native MXFP8 on 950 backend (v3) Phase A does not support scheduler_metadata"
    exc = _capture_exception(
        lambda: _raw_fwd(
            device,
            q,
            k,
            v,
            seqused_k=seqused,
            scheduler_metadata=torch.zeros(8, dtype=torch.uint8, device=device),
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )
    )
    assert type(exc) is RuntimeError and str(exc) == sched_expected
    splits_expected = "native MXFP8 on 950 backend (v3) Phase A does not support num_splits > 1"
    exc = _capture_exception(
        lambda: _raw_fwd(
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
    )
    assert type(exc) is RuntimeError and str(exc) == splits_expected
    out, lse = _raw_fwd(
        device,
        q,
        k,
        v,
        seqused_k=seqused,
        num_splits=1,
        mx_scale_q=native[0],
        mx_scale_k=native[1],
        mx_scale_v=native[2],
    )
    assert_matches_golden(case, out, lse)
