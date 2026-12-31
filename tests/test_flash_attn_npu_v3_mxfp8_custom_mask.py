# Copyright (c) 2026, Minghua Shen.

"""Native MXFP8 (quantMode=2) custom-mask forward tests for Ascend950 FA3 (v3)."""

import pytest
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode

if not torch_npu.npu.is_available() or "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("native MXFP8 custom-mask tests require Ascend950", allow_module_level=True)

from flash_attn_npu_3 import (  # noqa: E402
    BlockScales,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from flash_attn_npu_3 import flash_attn_npu_interface_950 as fa  # noqa: E402
from flash_attn_npu_3.custom_mask import fa3_custom_mask  # noqa: E402
from tests.catlass_dsl.mxfp8_reference import (  # noqa: E402
    decoded_inputs,
    quantize_qk,
    quantize_v,
)
from tests.common.mxfp8_native_utils import (  # noqa: E402
    assert_matches_golden,
    default_scale,
    golden,
    public_scales,
    tnd_case,
    tnd_paged_cache,
)

pytestmark = pytest.mark.usefixtures("fp8_cpu_threads")

# tests/conftest.py wraps the public entry point with a Python timing shim that
# calls time.perf_counter(), which Dynamo cannot trace. Compile the unwrapped
# public entry so fullgraph captures the production route itself.
_PUBLIC_KVCACHE = flash_attn_with_kvcache

PAGE_SIZE_ERROR = "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024"


@pytest.fixture(scope="module")
def device():
    return torch.device("npu:0")


# ── helpers ─────────────────────────────────────────────────────────────────


def _blocked_mod(mask):
    def mask_mod(b, h, rows, keys, info, aux, scalars):
        qoff = info[2]
        return mask[qoff + rows, keys] == 0

    return mask_mod


def _packed_mod(bits):
    def mask_mod(b, h, rows, keys, info, aux, scalars):
        qoff = info[2]
        return bits[qoff + rows, keys] != 0

    return mask_mod


def _pack_bits(bits):
    """Pack a [rows, cols] bool tensor LSB-first into uint8 [rows, ceil(cols/8)]."""
    rows, cols = bits.shape
    width = (cols + 7) // 8
    out = torch.zeros((rows, width), dtype=torch.uint8)
    for c in range(cols):
        if bits[:, c].any():
            out[:, c // 8] |= bits[:, c].to(torch.uint8) << (c % 8)
    return out


def _make_keep(rows, cols, seed=7, density=0.65):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand((rows, cols), generator=gen) < density


def _blocked_from_keep(keep):
    return torch.where(
        keep, torch.zeros_like(keep, dtype=torch.int8), torch.ones_like(keep, dtype=torch.int8)
    )


def _mask_variants(keep, *, seed=7):
    blocked = _blocked_from_keep(keep)
    packed = _pack_bits(keep)
    return (
        ("blocked", blocked, _blocked_mod(blocked)),
        ("packed", packed, _packed_mod(keep)),
    )


def _run_dense_tnd(case, device, mask_t, **options):
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    with fa3_custom_mask(mask_t.to(device)):
        return flash_attn_with_kvcache(
            q,
            k,
            v,
            cache_seqlens=seqused,
            cu_seqlens_q=cu_q,
            max_seqlen_q=case["kwargs"]["max_seqlen_q"],
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=True,
            softmax_scale=default_scale(case),
            **options,
        )


def _run_tnd_paged_masked(
    case, device, mask_t, *, page_size=128, inner_layout="BBND", page_stride=1, **options
):
    q, k_cache, v_cache, table, qs, ks, vs, seqused = tnd_paged_cache(
        case, device, page_size=page_size, inner_layout=inner_layout, page_stride=page_stride
    )
    mask_dev = mask_t.to(device)
    with fa3_custom_mask(mask_dev):
        return flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=seqused,
            page_table=table,
            cu_seqlens_q=case["kwargs"]["cu_seqlens_q"].to(device),
            max_seqlen_q=case["kwargs"]["max_seqlen_q"],
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=True,
            softmax_scale=default_scale(case),
            **options,
        )


def _internal_forward(
    q,
    k,
    v,
    *,
    k_new=None,
    v_new=None,
    out=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    page_table=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    causal=False,
    window_size_left=-1,
    window_size_right=-1,
    softcap=0.0,
    scheduler_metadata=None,
    num_splits=0,
    return_softmax_lse=True,
    layout=None,
    attn_mask=None,
    attn_mask_packed_keep=None,
    auto_kv_metadata=False,
    mx_scale_q=None,
    mx_scale_k=None,
    mx_scale_v=None,
    build_scheduler_metadata=False,
):
    if layout is None:
        layout = fa._LAYOUT_TND if cu_seqlens_q is not None else fa._LAYOUT_BSND
    return fa._flash_attn_forward(
        q,
        k,
        v,
        k_new,
        v_new,
        None,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        None,
        None,
        None,
        None,
        None,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        0,
        softcap,
        False,
        scheduler_metadata,
        num_splits,
        None,
        0,
        return_softmax_lse,
        layout,
        attn_mask=attn_mask,
        attn_mask_packed_keep=attn_mask_packed_keep,
        use_mask_context=False,
        auto_kv_metadata=auto_kv_metadata,
        mx_scale_q=mx_scale_q,
        mx_scale_k=mx_scale_k,
        mx_scale_v=mx_scale_v,
        build_scheduler_metadata=build_scheduler_metadata,
    )


def _tnd_metadata(case, device, *, page_size=None, quant_mode=2, qkv_dtype=torch.float8_e4m3fn):
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    return get_scheduler_metadata(
        batch_size=len(case["k_lengths"]),
        max_seqlen_q=case["kwargs"]["max_seqlen_q"],
        max_seqlen_k=case["kwargs"]["max_seqlen_k"],
        num_heads_q=case["qkv"][0].shape[1],
        num_heads_kv=case["qkv"][1].shape[1],
        headdim=case["qkv"][0].shape[-1],
        cache_seqlens=seqused,
        cu_seqlens_q=cu_q,
        page_size=page_size,
        num_splits=0,
        quant_mode=quant_mode,
        qkv_dtype=qkv_dtype,
    )


def _crafted_tnd_case(q_values, k_values, v_values):
    q8, qs = quantize_qk(q_values)
    k8, ks = quantize_qk(k_values)
    v8, vs = quantize_v(v_values)
    sq, sk = q_values.shape[0], k_values.shape[0]
    kwargs = {
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "cu_seqlens_q": torch.tensor([0, sq], dtype=torch.int32),
        "cu_seqlens_k": torch.tensor([0, sk], dtype=torch.int32),
        "max_seqlen_q": sq,
        "max_seqlen_k": sk,
    }
    return dict(
        qkv=(q8, k8, v8),
        kwargs=kwargs,
        q_lengths=(sq,),
        k_lengths=(sk,),
        layout="TND",
    )


def _special_tnd_case(special, *, sq=8, sk=10, dim=64):
    gen = torch.Generator().manual_seed(5)
    qv = torch.randn((sq, 4, dim), generator=gen) * 0.2
    kv = torch.randn((sk, 2, dim), generator=gen) * 0.2
    vv = torch.randn((sk, 2, dim), generator=gen) * 0.2
    if special == "tie":
        qv = qv[:1].repeat(sq, 1, 1)
        kv = kv[:1].repeat(sk, 1, 1)
    elif special == "spike":
        qv = qv[:1].repeat(sq, 1, 1)
        kv = kv.clone()
        for kvh in range(2):
            kv[0, kvh] = qv[0, kvh * 2] * 1024.0
    elif special == "constv":
        vv = torch.full_like(vv, 0.5)
    else:
        raise ValueError(f"unknown special {special!r}")
    return _crafted_tnd_case(qv, kv, vv)


# ── dense TND KV ────────────────────────────────────────────────────────────


def test_mx_tree_dense_tnd_blocked_and_packed(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]))
    for name, mask_t, mod in _mask_variants(keep):
        out, lse = _run_dense_tnd(case, device, mask_t)
        assert out.dtype == torch.bfloat16, name
        assert lse.dtype == torch.float32, name
        assert_matches_golden(case, out, lse, mask_mod=mod)


def test_mx_tree_dense_tnd_multi_tile_blocked_and_packed(device):
    case = tnd_case(q_lengths=(9, 5), k_lengths=(130, 260), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=13)
    for name, mask_t, mod in _mask_variants(keep):
        out, lse = _run_dense_tnd(case, device, mask_t)
        assert_matches_golden(case, out, lse, mask_mod=mod)


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 2), (4, 1), (2, 2)], ids=["gqa", "mqa", "mha"])
def test_mx_tree_dense_tnd_head_layouts(device, q_heads, kv_heads):
    case = tnd_case(
        q_lengths=(5, 7), k_lengths=(9, 15), q_heads=q_heads, kv_heads=kv_heads, seed=42
    )
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=17)
    blocked = _blocked_from_keep(keep)
    out, lse = _run_dense_tnd(case, device, blocked)
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked))


HEAD_DIM_CASES = [
    (32, 32),
    (59, 59),
    (64, 64),
    (80, 80),
    (128, 128),
    (192, 192),
    (256, 256),
    (128, 59),
    (64, 128),
    (192, 80),
]


@pytest.mark.parametrize("dim,dim_v", HEAD_DIM_CASES)
def test_mx_tree_dense_tnd_head_dims(device, dim, dim_v):
    case = tnd_case(
        q_lengths=(2,), k_lengths=(3,), q_heads=2, kv_heads=1, dim=dim, dim_v=dim_v, seed=42
    )
    keep = _make_keep(2, 3, seed=19)
    blocked = _blocked_from_keep(keep)
    out, lse = _run_dense_tnd(case, device, blocked)
    assert out.shape[-1] == dim_v
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked))


def test_mx_tree_dense_tnd_softcap(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=23)
    blocked = _blocked_from_keep(keep)
    out, lse = _run_dense_tnd(case, device, blocked, softcap=2.0)
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked), softcap=2.0)


def test_mx_tree_dense_tnd_all_masked_and_empty_kv(device):
    case = tnd_case(q_lengths=(3, 2, 4), k_lengths=(5, 0, 9), q_heads=4, kv_heads=2, seed=42)
    total_q, max_k = sum(case["q_lengths"]), max(case["k_lengths"])
    keep = _make_keep(total_q, max_k, seed=29)
    keep[:3, :] = False
    keep[7:, 6:] = False
    for name, mask_t, mod in _mask_variants(keep):
        out, lse = _run_dense_tnd(case, device, mask_t)
        expected, expected_lse = golden(case, mask_mod=mod)
        assert_matches_golden(case, out, lse, mask_mod=mod)
        empty = torch.isposinf(expected_lse)
        assert bool(empty.any())
        rows = empty.t().unsqueeze(-1).expand_as(out.cpu())
        assert int(torch.count_nonzero(out.cpu()[rows])) == 0
        assert bool(torch.isposinf(lse.cpu()[empty]).all())


@pytest.mark.parametrize("special", ["tie", "spike", "constv"])
def test_mx_tree_dense_tnd_special_values(device, special):
    case = _special_tnd_case(special)
    keep = _make_keep(8, 10, seed=31)
    blocked = _blocked_from_keep(keep)
    out, lse = _run_dense_tnd(case, device, blocked)
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked))


def test_mx_tree_dense_tnd_mask_row_width_coverage(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    total_q = sum(case["q_lengths"])
    wide = 40
    keep_all = _make_keep(total_q, wide, seed=37)
    for name, mask_t, mod in _mask_variants(keep_all):
        out, lse = _run_dense_tnd(case, device, mask_t)
        assert_matches_golden(case, out, lse, mask_mod=mod)


def test_mx_tree_dense_tnd_accepts_e8m0_on_descale_slots(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    keep = _make_keep(12, 15, seed=41)
    blocked = _blocked_from_keep(keep).to(device)
    out, lse = _internal_forward(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        seqused_k=seqused,
        max_seqlen_q=7,
        max_seqlen_k=15,
        return_softmax_lse=True,
        attn_mask=blocked,
        auto_kv_metadata=True,
        q_descale=qs,
        k_descale=ks,
        v_descale=vs,
    )
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked.cpu()))


# ── paged KV ────────────────────────────────────────────────────────────────

PAGED_CASES = [
    ("BBND", 128, 1),
    ("BNBD", 128, 2),
    ("BBND", 256, 1),
    ("BNBD", 256, 1),
    ("BBND", 512, 1),
    ("BNBD", 512, 2),
    ("BBND", 1024, 1),
    ("BNBD", 1024, 1),
]


@pytest.mark.parametrize("inner_layout,page_size,page_stride", PAGED_CASES)
def test_mx_tree_paged_tnd_page_sizes_and_layouts(device, inner_layout, page_size, page_stride):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(130, 140), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=43)
    blocked = _blocked_from_keep(keep)
    out, lse = _run_tnd_paged_masked(
        case,
        device,
        blocked,
        page_size=page_size,
        inner_layout=inner_layout,
        page_stride=page_stride,
    )
    assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked))


def test_mx_tree_paged_tnd_packed_and_noncontiguous_views(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(130, 140), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=47)
    for name, mask_t, mod in _mask_variants(keep):
        out, lse = _run_tnd_paged_masked(
            case,
            device,
            mask_t,
            page_size=256,
            inner_layout="BNBD",
            page_stride=2,
        )
        assert_matches_golden(case, out, lse, mask_mod=mod)


def test_mx_tree_paged_tnd_all_masked_and_empty_kv(device):
    case = tnd_case(q_lengths=(3, 4), k_lengths=(0, 130), q_heads=4, kv_heads=2, seed=42)
    total_q, max_k = sum(case["q_lengths"]), max(case["k_lengths"])
    keep = _make_keep(total_q, max_k, seed=53)
    keep[:3, :] = False
    keep[6, :] = False
    for name, mask_t, mod in _mask_variants(keep):
        out, lse = _run_tnd_paged_masked(case, device, mask_t, page_size=128)
        assert_matches_golden(case, out, lse, mask_mod=mod)
        expected, expected_lse = golden(case, mask_mod=mod)
        empty = torch.isposinf(expected_lse)
        assert bool(empty.any())
        rows = empty.t().unsqueeze(-1).expand_as(out.cpu())
        assert int(torch.count_nonzero(out.cpu()[rows])) == 0
        assert bool(torch.isposinf(lse.cpu()[empty]).all())


def test_mx_tree_paged_invalid_page_size_rejected(device):
    case = tnd_case(q_lengths=(1,), k_lengths=(2,), q_heads=2, kv_heads=1, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, _, _ = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    for page_size in (1, 64, 2048):
        k_cache = torch.zeros((1, page_size, 1, 128), dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
        v_cache = k_cache.clone()
        table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        k_scale = torch.full((1, page_size, 1, 2, 2), 127, dtype=torch.uint8, device=device)
        v_scale = torch.full(
            (1, (page_size + 63) // 64, 1, 128, 2), 127, dtype=torch.uint8, device=device
        )
        mask = torch.ones((1, page_size), dtype=torch.int8, device=device)
        with pytest.raises(RuntimeError, match=PAGE_SIZE_ERROR):
            _internal_forward(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q=cu_q,
                seqused_k=seqused,
                max_seqlen_q=1,
                max_seqlen_k=page_size,
                page_table=table,
                return_softmax_lse=True,
                attn_mask=mask,
                mx_scale_q=qs,
                mx_scale_k=k_scale,
                mx_scale_v=v_scale,
            )


# ── FlashDecode (paged + TND only) ──────────────────────────────────────────


def test_mx_tree_flashdecode_paged_tnd_matches_golden(device):
    case = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=59)
    blocked = _blocked_from_keep(keep)
    for num_splits in (0, 2):
        out, lse = _run_tnd_paged_masked(
            case, device, blocked, page_size=256, num_splits=num_splits
        )
        assert_matches_golden(case, out, lse, mask_mod=_blocked_mod(blocked))
    out_a, lse_a = _run_tnd_paged_masked(case, device, blocked, page_size=256, num_splits=2)
    out_b, lse_b = _run_tnd_paged_masked(case, device, blocked, page_size=256, num_splits=2)
    assert torch.equal(out_a, out_b) and torch.equal(lse_a, lse_b)


def test_mx_tree_flashdecode_all_masked_and_empty_splits(device):
    case = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    total_q, max_k = sum(case["q_lengths"]), max(case["k_lengths"])
    keep = _make_keep(total_q, max_k, seed=61)
    keep[:4, :] = False

    def mod(b, h, rows, keys, info, aux, scalars):
        if b == 0:
            return torch.zeros_like(keys, dtype=torch.bool)
        return keep[info[2] + rows, keys]

    blocked = _blocked_from_keep(keep)
    expected, expected_lse = golden(case, mask_mod=mod)
    for num_splits in (0, 2, 16):
        out, lse = _run_tnd_paged_masked(
            case, device, blocked, page_size=256, num_splits=num_splits
        )
        torch.npu.synchronize()
        assert_matches_golden(case, out, lse, mask_mod=mod)
        assert bool(torch.isposinf(lse.cpu()[:, :4]).all())
        assert int(torch.count_nonzero(out.cpu()[:4])) == 0
        assert not bool(torch.isnan(lse.cpu()).any())
        assert not bool(torch.isnan(out.cpu()).any())


def test_mx_tree_flashdecode_dense_tnd_rejected(device):
    case = tnd_case(q_lengths=(4, 4), k_lengths=(129, 129), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=67)
    blocked = _blocked_from_keep(keep)
    with pytest.raises(RuntimeError, match="num_splits>1 requires paged KV cache"):
        _run_dense_tnd(case, device, blocked, num_splits=2)


# ── scheduler metadata ──────────────────────────────────────────────────────


def test_mx_tree_metadata_paged_tnd_matches_golden(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(130, 140), q_heads=4, kv_heads=2, seed=42)
    keep = _make_keep(sum(case["q_lengths"]), max(case["k_lengths"]), seed=71)
    blocked = _blocked_from_keep(keep)
    metadata = _tnd_metadata(case, device, page_size=128)
    out_meta, lse_meta = _run_tnd_paged_masked(
        case, device, blocked, page_size=128, scheduler_metadata=metadata
    )
    out_dis, lse_dis = _run_tnd_paged_masked(case, device, blocked, page_size=128)
    torch.npu.synchronize()
    assert torch.equal(out_meta, out_dis) and torch.equal(lse_meta, lse_dis)
    assert_matches_golden(case, out_meta, lse_meta, mask_mod=_blocked_mod(blocked))


def test_mx_tree_metadata_validation(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(130, 140), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    dense_mask = torch.zeros((12, 15), dtype=torch.int8, device=device)
    scales = dict(mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs)
    metadata = _tnd_metadata(case, device, page_size=128)
    # Non-paged KV with scheduler_metadata is still rejected by the tree contract.
    with pytest.raises(RuntimeError, match="non-paged KV cache"):
        _internal_forward(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            seqused_k=seqused,
            max_seqlen_q=7,
            max_seqlen_k=15,
            return_softmax_lse=True,
            attn_mask=dense_mask,
            auto_kv_metadata=False,
            scheduler_metadata=metadata,
            **scales,
        )

    qp, k_cache, v_cache, table, pqs, pks, pvs, pseq = tnd_paged_cache(case, device, page_size=128)
    mask = torch.zeros((12, 256), dtype=torch.int8, device=device)
    pcommon = dict(
        cu_seqlens_q=cu_q,
        seqused_k=pseq,
        max_seqlen_q=7,
        max_seqlen_k=140,
        page_table=table,
        return_softmax_lse=True,
        attn_mask=mask,
        auto_kv_metadata=False,
        mx_scale_q=pqs,
        mx_scale_k=pks,
        mx_scale_v=pvs,
    )
    bf16_meta = _tnd_metadata(case, device, page_size=128, quant_mode=0, qkv_dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="quantMode=0"):
        _internal_forward(qp, k_cache, v_cache, scheduler_metadata=bf16_meta, **pcommon)
    tampered = metadata.clone()
    tampered[3568:3572].view(torch.int32).fill_(0)
    with pytest.raises(RuntimeError, match="quantMode=0"):
        _internal_forward(qp, k_cache, v_cache, scheduler_metadata=tampered, **pcommon)
    with pytest.raises(RuntimeError, match="incompatible mask/layout size"):
        _internal_forward(
            qp,
            k_cache,
            v_cache,
            scheduler_metadata=torch.zeros(10, dtype=torch.uint8, device=device),
            **pcommon,
        )
    with pytest.raises(RuntimeError, match="contiguous NPU byte tensor"):
        _internal_forward(
            qp,
            k_cache,
            v_cache,
            scheduler_metadata=torch.zeros(5248 * 2, dtype=torch.uint8, device=device)[::2],
            **pcommon,
        )


# ── negative contracts / validation ─────────────────────────────────────────


def test_mx_tree_tensorwise_fp8_custom_mask_still_rejected(device):
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    mask = torch.zeros((12, 15), dtype=torch.int8, device=device)
    with pytest.raises(
        RuntimeError, match="950 backend custom mask does not support FP8 inputs yet"
    ):
        _internal_forward(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            seqused_k=seqused,
            max_seqlen_q=7,
            max_seqlen_k=15,
            return_softmax_lse=True,
            attn_mask=mask,
            auto_kv_metadata=True,
        )


def test_mx_tree_d512_custom_mask_rejected(device):
    case = tnd_case(
        q_lengths=(1,), k_lengths=(2,), q_heads=2, kv_heads=1, dim=512, dim_v=512, seed=42
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    mask = torch.zeros((1, 2), dtype=torch.int8, device=device)
    with pytest.raises(
        RuntimeError, match="950 backend custom mask does not support head_dim=512 yet"
    ):
        _internal_forward(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            seqused_k=seqused,
            max_seqlen_q=1,
            max_seqlen_k=2,
            return_softmax_lse=True,
            attn_mask=mask,
            mx_scale_q=qs,
            mx_scale_k=ks,
            mx_scale_v=vs,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_tree_bf16_fp16_custom_mask_regression(device, dtype):
    case = tnd_case(q_lengths=(4,), k_lengths=(6,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=dtype))
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    common = dict(
        cache_seqlens=seqused,
        cu_seqlens_q=cu_q,
        max_seqlen_q=4,
        return_softmax_lse=True,
        softmax_scale=default_scale(case),
    )
    out_plain, lse_plain = flash_attn_with_kvcache(q, k, v, **common)
    keep = torch.ones((4, 6), dtype=torch.bool)
    for name, mask_t, mod in _mask_variants(keep):
        with fa3_custom_mask(mask_t.to(device)):
            out, lse = flash_attn_with_kvcache(q, k, v, **common)
        torch.npu.synchronize()
        assert torch.equal(out, out_plain), name
        torch.testing.assert_close(lse.cpu(), lse_plain.cpu(), atol=1e-5, rtol=1e-5)
        assert_matches_golden(case, out, lse, mask_mod=mod, quantize_p=False)


def test_tree_bf16_all_masked_rows_keep_mean_v_semantics(device):
    case = tnd_case(q_lengths=(4,), k_lengths=(6,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in decoded_inputs(case, dtype=torch.bfloat16))
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    mask = torch.ones((4, 6), dtype=torch.int8, device=device)
    with fa3_custom_mask(mask):
        out, lse = flash_attn_with_kvcache(
            q,
            k,
            v,
            cache_seqlens=seqused,
            cu_seqlens_q=cu_q,
            max_seqlen_q=4,
            return_softmax_lse=True,
            softmax_scale=default_scale(case),
        )
    mean_v = v.float().mean(0).repeat_interleave(2, 0)
    torch.npu.synchronize()
    torch.testing.assert_close(
        out.float(), mean_v.unsqueeze(0).expand_as(out.float()), atol=1e-2, rtol=1e-2
    )
    assert not bool(torch.isposinf(lse.cpu()).any())


def test_mx_tree_scale_and_requires_grad_validation(device):
    case = tnd_case(q_lengths=(3,), k_lengths=(5,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    mask = torch.zeros((3, 5), dtype=torch.int8, device=device)
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_k=seqused,
        max_seqlen_q=3,
        max_seqlen_k=5,
        return_softmax_lse=True,
        attn_mask=mask,
        auto_kv_metadata=True,
    )
    fp32 = torch.ones((1, 2), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        _internal_forward(
            q, k, v, q_descale=fp32, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, **common
        )
    with pytest.raises(RuntimeError, match="either on mx_scale_q/k/v or on the descale slots"):
        _internal_forward(
            q, k, v, q_descale=qs, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, **common
        )
    with pytest.raises(ValueError, match="all three tensors"):
        _internal_forward(q, k, v, mx_scale_q=qs, mx_scale_k=ks, **common)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        _internal_forward(
            q,
            k,
            v,
            mx_scale_q=torch.ones((3, 4, 2, 2), dtype=torch.float32, device=device),
            mx_scale_k=ks,
            mx_scale_v=vs,
            **common,
        )
    with pytest.raises(ValueError, match="q scale shape"):
        _internal_forward(q, k, v, mx_scale_q=qs[..., :1], mx_scale_k=ks, mx_scale_v=vs, **common)
    qg = q.clone().requires_grad_(True)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        _internal_forward(qg, k, v, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, **common)
    # Raw pybind tree_fwd bypasses the Python adapter and must enforce the same
    # inference-only contract in the C++ host.
    import flash_attn_npu_3_950 as ext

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
    with pytest.raises(NotImplementedError, match="inference forward only"):
        ext.tree_fwd(
            q=qg,
            k=k,
            v=v,
            k_new=None,
            v_new=None,
            q_v=None,
            out=None,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=None,
            cu_seqlens_k_new=None,
            seqused_q=None,
            seqused_k=seqused,
            max_seqlen_q=3,
            max_seqlen_k=5,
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
            attn_mask=mask,
            attn_mask_packed_keep=None,
            auto_kv_metadata=True,
            mx_scale_q=native[0],
            mx_scale_k=native[1],
            mx_scale_v=native[2],
        )


def test_mx_tree_mask_and_layout_validation(device):
    case = tnd_case(q_lengths=(3,), k_lengths=(5,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    good = torch.zeros((3, 5), dtype=torch.int8, device=device)
    scales = dict(mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs)
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_k=seqused,
        max_seqlen_q=3,
        max_seqlen_k=5,
        return_softmax_lse=True,
        auto_kv_metadata=True,
        **scales,
    )
    with pytest.raises(RuntimeError, match="cannot be combined with causal or window_size"):
        _internal_forward(q, k, v, attn_mask=good, causal=True, **common)
    with pytest.raises(RuntimeError, match="cannot be combined with causal or window_size"):
        _internal_forward(
            q, k, v, attn_mask=good, window_size_left=2, window_size_right=0, **common
        )
    with pytest.raises(RuntimeError, match="does not support append-KV"):
        _internal_forward(q, k, v, attn_mask=good, k_new=k, **common)
    with pytest.raises(RuntimeError, match="cannot be combined with causal or window_size"):
        _run_dense_tnd(case, device, good.to("cpu"), causal=True)

    # Public API mask validation through flash_attn_with_kvcache.
    def public(mask, **kwargs):
        with fa3_custom_mask(mask):
            return flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=seqused,
                cu_seqlens_q=cu_q,
                max_seqlen_q=3,
                scales=BlockScales(q=qs, k=ks, v=vs),
                return_softmax_lse=True,
                **kwargs,
            )

    with pytest.raises(RuntimeError, match="must cover KV length"):
        public(torch.zeros((3, 4), dtype=torch.int8, device=device))
    with pytest.raises(RuntimeError, match="attn_mask must have dtype torch.int8"):
        _internal_forward(
            q, k, v, attn_mask=torch.zeros((3, 5), dtype=torch.uint8, device=device), **common
        )
    with pytest.raises(RuntimeError, match="attn_mask must be contiguous"):
        _internal_forward(
            q,
            k,
            v,
            attn_mask=torch.zeros((3, 10), dtype=torch.int8, device=device)[:, ::2],
            **common,
        )
    with pytest.raises(RuntimeError, match="attn_mask must have total_q = 3 rows"):
        _internal_forward(
            q, k, v, attn_mask=torch.zeros((2, 5), dtype=torch.int8, device=device), **common
        )
    with pytest.raises(RuntimeError, match="attn_mask must be 2-dimensional"):
        _internal_forward(
            q, k, v, attn_mask=torch.zeros(5, dtype=torch.int8, device=device), **common
        )
    with pytest.raises(RuntimeError, match="attn_mask_packed_keep must have dtype torch.uint8"):
        _internal_forward(
            q,
            k,
            v,
            attn_mask_packed_keep=torch.zeros((3, 1), dtype=torch.int8, device=device),
            **common,
        )
    case9 = tnd_case(q_lengths=(3,), k_lengths=(9,), q_heads=4, kv_heads=2, seed=42)
    q9, k9, v9 = (t.to(device) for t in case9["qkv"])
    qs9, ks9, vs9 = public_scales(case9, device)
    cu9 = case9["kwargs"]["cu_seqlens_q"].to(device)
    seq9 = torch.tensor([9], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="must cover"):
        _internal_forward(
            q9,
            k9,
            v9,
            cu_seqlens_q=cu9,
            seqused_k=seq9,
            max_seqlen_q=3,
            max_seqlen_k=9,
            return_softmax_lse=True,
            auto_kv_metadata=True,
            attn_mask_packed_keep=torch.zeros((3, 1), dtype=torch.uint8, device=device),
            mx_scale_q=qs9,
            mx_scale_k=ks9,
            mx_scale_v=vs9,
        )
    with pytest.raises(RuntimeError, match="only supported with the TND layout"):
        with fa3_custom_mask(good):
            flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=seqused,
                scales=BlockScales(q=qs, k=ks, v=vs),
                return_softmax_lse=True,
            )


# ── fake / torch.compile / capture ──────────────────────────────────────────


def test_mx_tree_fake_tensor_shapes_with_masks():
    with FakeTensorMode():
        q = torch.empty((12, 4, 128), dtype=torch.float8_e4m3fn, device="npu")
        k = torch.empty((24, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        v = torch.empty((24, 2, 128), dtype=torch.float8_e4m3fn, device="npu")
        qs = torch.empty((12, 4, 2, 2), dtype=torch.uint8, device="npu")
        ks = torch.empty((24, 2, 2, 2), dtype=torch.uint8, device="npu")
        vs = torch.empty((1, 2, 128, 2), dtype=torch.uint8, device="npu")
        cu_q = torch.empty((3,), dtype=torch.int32, device="npu")
        seqused = torch.empty((2,), dtype=torch.int32, device="npu")
        for mask_kwargs in (
            {"attn_mask": torch.empty((12, 32), dtype=torch.int8, device="npu")},
            {"attn_mask_packed_keep": torch.empty((12, 4), dtype=torch.uint8, device="npu")},
        ):
            out, lse = _internal_forward(
                q,
                k,
                v,
                cu_seqlens_q=cu_q,
                seqused_k=seqused,
                max_seqlen_q=7,
                max_seqlen_k=32,
                return_softmax_lse=True,
                auto_kv_metadata=True,
                mx_scale_q=qs,
                mx_scale_k=ks,
                mx_scale_v=vs,
                **mask_kwargs,
            )
            assert out.shape == (12, 4, 128) and out.dtype == torch.bfloat16
            assert lse.shape == (4, 12) and lse.dtype == torch.float32


def _assert_compiled_public(fn, args, case, *, mask_mod):
    out_eager, lse_eager = fn(*args)
    torch.npu.synchronize()
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)
    out_compiled, lse_compiled = compiled(*args)
    torch.npu.synchronize()
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(lse_compiled, lse_eager)
    assert_matches_golden(case, out_compiled, lse_compiled, mask_mod=mask_mod)


def test_mx_tree_torch_compile_dense_paged_fd(device):
    # Dense TND custom mask.
    case = tnd_case(q_lengths=(5, 7), k_lengths=(9, 15), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    keep = _make_keep(12, 15, seed=73)
    blocked = _blocked_from_keep(keep).to(device)

    def dense_fn(q, k, v, qs, ks, vs, cu_q, seqused):
        return _PUBLIC_KVCACHE(
            q,
            k,
            v,
            cache_seqlens=seqused,
            cu_seqlens_q=cu_q,
            max_seqlen_q=7,
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=True,
            softmax_scale=default_scale(case),
        )

    with fa3_custom_mask(blocked):
        _assert_compiled_public(
            dense_fn,
            (q, k, v, qs, ks, vs, cu_q, seqused),
            case,
            mask_mod=_blocked_mod(blocked.cpu()),
        )
    # Paged TND custom mask (non-FD and FD explicit splits).
    casep = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    q, k_cache, v_cache, table, qs, ks, vs, seqused = tnd_paged_cache(casep, device, page_size=256)
    cu_q = casep["kwargs"]["cu_seqlens_q"].to(device)
    keep = _make_keep(20, 2049, seed=79)
    blocked = _blocked_from_keep(keep).to(device)

    def paged_fn(q, k_cache, v_cache, qs, ks, vs, table, seqused, cu_q, num_splits):
        return _PUBLIC_KVCACHE(
            q,
            k_cache,
            v_cache,
            cache_seqlens=seqused,
            page_table=table,
            cu_seqlens_q=cu_q,
            max_seqlen_q=16,
            scales=BlockScales(q=qs, k=ks, v=vs),
            return_softmax_lse=True,
            softmax_scale=default_scale(casep),
            num_splits=num_splits,
        )

    with fa3_custom_mask(blocked):
        for num_splits in (0, 2):
            _assert_compiled_public(
                paged_fn,
                (q, k_cache, v_cache, qs, ks, vs, table, seqused, cu_q, num_splits),
                casep,
                mask_mod=_blocked_mod(blocked.cpu()),
            )


def test_mx_tree_capture_dense_and_paged(device):
    # Dense TND with mask width = total KV capacity.
    case = tnd_case(q_lengths=(6,), k_lengths=(9,), q_heads=4, kv_heads=2, seed=42)
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
    cu_q = case["kwargs"]["cu_seqlens_q"].to(device)
    seqused = torch.tensor(case["k_lengths"], dtype=torch.int32, device=device)
    keep = _make_keep(6, 9, seed=83)
    blocked_cpu = _blocked_from_keep(keep)
    blocked = blocked_cpu.to(device)
    scales = BlockScales(q=qs, k=ks, v=vs)

    def dense_run():
        with fa3_custom_mask(blocked):
            return flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=seqused,
                cu_seqlens_q=cu_q,
                max_seqlen_q=6,
                scales=scales,
                return_softmax_lse=True,
                softmax_scale=default_scale(case),
            )

    out_eager, lse_eager = dense_run()
    torch.npu.synchronize()
    assert_matches_golden(case, out_eager, lse_eager, mask_mod=_blocked_mod(blocked_cpu))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph, lse_graph = dense_run()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager) and torch.equal(lse_graph, lse_eager)

    # Paged + FD metadata capture and provenance fail-closed on clones.
    casep = tnd_case(q_lengths=(4, 16), k_lengths=(1025, 2049), q_heads=4, kv_heads=2, seed=42)
    q, k_cache, v_cache, table, qs, ks, vs, seqused = tnd_paged_cache(casep, device, page_size=256)
    cu_q = casep["kwargs"]["cu_seqlens_q"].to(device)
    keep = _make_keep(20, 2049, seed=89)
    capacity = max((n + 255) // 256 for n in casep["k_lengths"]) * 256
    blocked_wide_cpu = torch.ones((20, capacity), dtype=torch.int8)
    blocked_wide_cpu[:, :2049] = _blocked_from_keep(keep)
    blocked_wide = blocked_wide_cpu.to(device)
    metadata = _tnd_metadata(casep, device, page_size=256)
    bf16_meta = _tnd_metadata(casep, device, page_size=256, quant_mode=0, qkv_dtype=torch.bfloat16)

    def paged_run(meta):
        with fa3_custom_mask(blocked_wide):
            return flash_attn_with_kvcache(
                q,
                k_cache,
                v_cache,
                cache_seqlens=seqused,
                page_table=table,
                cu_seqlens_q=cu_q,
                max_seqlen_q=16,
                scales=BlockScales(q=qs, k=ks, v=vs),
                return_softmax_lse=True,
                softmax_scale=default_scale(casep),
                scheduler_metadata=meta,
            )

    out_eager, lse_eager = paged_run(metadata)
    out_no_meta, lse_no_meta = paged_run(None)
    torch.npu.synchronize()
    assert torch.equal(out_eager, out_no_meta) and torch.equal(lse_eager, lse_no_meta)
    assert_matches_golden(casep, out_eager, lse_eager, mask_mod=_blocked_mod(blocked_wide_cpu))
    with pytest.raises(RuntimeError, match="was not produced by get_scheduler_metadata"):
        graph_bad = torch.npu.NPUGraph()
        with torch.npu.graph(graph_bad):
            paged_run(metadata.clone())
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="quantMode=0"):
        graph_bad = torch.npu.NPUGraph()
        with torch.npu.graph(graph_bad):
            paged_run(bf16_meta)
    torch.npu.synchronize()
    graph_ok = torch.npu.NPUGraph()
    with torch.npu.graph(graph_ok):
        out_graph, lse_graph = paged_run(metadata)
    graph_ok.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph, out_eager) and torch.equal(lse_graph, lse_eager)
