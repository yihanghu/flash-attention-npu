# Copyright (c) 2026, Minghua Shen.

"""Native C++ MXFP8 forward (Ascend950 FA4, quantMode=2) gate tests.

Run from the repository root:
    python -m pytest tests/test_flash_attn_npu_v4_mxfp8.py -v

The independent CPU golden stays in ``tests/catlass_dsl/mxfp8_reference.py``;
launch and comparison helpers live in ``tests/common/mxfp8_native_utils.py``.
"""

import os

import pytest
import torch
import torch_npu

if not torch_npu.npu.is_available() or "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("native MXFP8 forward tests require Ascend950", allow_module_level=True)

from flash_attn_npu_4 import (  # noqa: E402
    BlockScales,
    flash_attn_func,
    flash_attn_varlen_func,
    get_scheduler_metadata,
)
from flash_attn_npu_4 import flash_attn_npu_interface_950 as fa  # noqa: E402
from tests.catlass_dsl.mxfp8_reference import check_quantized_lse  # noqa: E402
from tests.catlass_dsl.test_utils import check  # noqa: E402
from tests.common.mxfp8_native_utils import (  # noqa: E402
    assert_matches_golden,
    crafted_case,
    golden,
    native_case,
    paged_cache,
    padded_scales,
    public_scales,
    run_dense,
    run_dsl,
    run_paged,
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


@pytest.mark.parametrize("num_splits", [0, 1, 2, 3])
def test_native_mx_flashdecode_and_combine(device, num_splits):
    """Short Q over a long KV: split partials must combine to the same result."""
    case = native_case(q_lengths=(16,), k_lengths=(1025,), q_heads=4, kv_heads=2, seed=2026)
    out, lse = run_dense(case, device, num_splits=num_splits)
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
    (31, 31),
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


PAGED_CASES = [
    ("BBND", 128, 1),
    ("BNBD", 128, 1),
    ("BBND", 256, 1),
    ("BNBD", 64, 1),
    ("BBND", 128, 2),
]


@pytest.mark.parametrize("inner_layout,page_size,page_stride", PAGED_CASES)
def test_native_mx_paged_noncontiguous_views(device, inner_layout, page_size, page_stride):
    """Paged K/V stay zero-copy for MX, including a strided page axis."""
    case = native_case(q_lengths=(65,), k_lengths=(257,), q_heads=4, kv_heads=2, seed=42)
    out, lse = run_paged(
        case,
        device,
        page_size=page_size,
        inner_layout=inner_layout,
        page_stride=page_stride,
    )
    assert_matches_golden(case, out, lse)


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
]


@pytest.mark.parametrize("shape", METADATA_SHAPES)
def test_native_mx_metadata_keeps_the_unquantized_schedule(device, shape):
    """quantMode is recorded in the tiling, so MX differs from mode 0 only there."""
    real_tw_diffs = shape.get("real_tw_diffs", False)
    args = {name: value for name, value in shape.items() if name != "real_tw_diffs"}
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

    with pytest.raises(RuntimeError):
        get_scheduler_metadata(**args, quant_mode=3)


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


# ── Phase-A gaps ────────────────────────────────────────────────────────────


def test_native_mx_rejects_scheduler_metadata(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    query, key, value = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    seqused = torch.full((1,), 129, dtype=torch.int32, device=device)
    # Built for quantMode=2 so the cross-mode guard passes and the MX host's own
    # Phase-B rejection is the one under test.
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
    with pytest.raises(RuntimeError, match="Phase B"):
        flash_attn_varlen_func(
            query,
            key,
            value,
            seqused_k=seqused,
            scheduler_metadata=metadata,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )


def test_native_mx_rejects_packed_tnd_query(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    query, key, value = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    offsets = torch.tensor([0, 65], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="BSND"):
        flash_attn_varlen_func(
            query.reshape(-1, 4, 128),
            key,
            value,
            cu_seqlens_q=offsets,
            max_seqlen_q=65,
            seqused_k=torch.full((1,), 129, dtype=torch.int32, device=device),
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
            return_lse=True,
        )


def test_native_mx_rejects_unsupported_head_dim(device):
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=2, kv_heads=1, dim=300, seed=42)
    query, key, value = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    with pytest.raises(ValueError, match="head dimension"):
        flash_attn_func(
            query, key, value, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, return_lse=True
        )


def test_native_mx_rejects_paged_bnsd(device):
    """Paged KV is BSND-only for MX; the BNSD view must be rejected, not reinterpreted."""
    case = native_case(q_lengths=(65,), k_lengths=(129,), q_heads=4, kv_heads=2, seed=42)
    query = case["qkv"][0].to(device).transpose(1, 2).contiguous()
    key = case["qkv"][1].to(device).transpose(1, 2).contiguous()
    value = case["qkv"][2].to(device).transpose(1, 2).contiguous()
    qs, ks, vs = (s.transpose(1, 2).contiguous() for s in public_scales(case, device))
    table = torch.arange(2, dtype=torch.int32, device=device).reshape(1, 2)
    with pytest.raises((ValueError, RuntimeError), match="BNSD"):
        fa._flash_attn_forward(
            query,
            key,
            value,
            seqused_k=torch.full((1,), 129, dtype=torch.int32, device=device),
            max_seqlen_k=129,
            page_table=table,
            return_lse=True,
            layout=fa._LAYOUT_BNSD,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )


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


# ── design doc 10.7: the empty-row contract, reconciled against BF16 ─────────
#
# Every row that sees no key at all must write out = 0 and LSE = +inf, exactly
# where BF16 FA4 950 writes them. The scenarios below are the four the contract
# names: an empty KV, causal sq > skv, a sliding window that is empty for the
# top rows, and a batch whose KV length is 0 while its neighbour is live.
#
# TND zero-length sequences stay out of scope: design doc 10.6 assigns the packed
# zero-length query to Phase B / M3.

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


def test_native_mx_empty_query_paged_kv(device):
    """Paged KV with a zero-length query takes the same early return."""
    case = native_case(
        q_lengths=(64,), k_lengths=(129,), q_heads=4, kv_heads=2, dim=128, dim_v=128, seed=42
    )
    q = case["qkv"][0].to(device)[:, :0]
    k_cache, v_cache, table, capacity = paged_cache(case, device, page_size=128)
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
