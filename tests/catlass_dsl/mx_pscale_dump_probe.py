# Copyright (c) 2026, Minghua Shen.

"""Byte-level P-scale DFX probe for the PRODUCTION MX kernel (design doc 10.5).

Deliberately *not* a pytest module: run it directly, one case per process, on a
device that is free, wrapped in ``timeout -k 5 60s``::

    export ASCEND_RT_VISIBLE_DEVICES=7
    timeout -k 5 60s python tests/catlass_dsl/mx_pscale_dump_probe.py --dim 128 --sq 64 --skv 256
    timeout -k 5 60s python tests/catlass_dsl/mx_pscale_dump_probe.py --dim 128 --sq 64 --skv 256 --causal
    timeout -k 5 60s python tests/catlass_dsl/mx_pscale_dump_probe.py --dim 128 --sq 32 --skv 256
    timeout -k 5 60s python tests/catlass_dsl/mx_pscale_dump_probe.py --dim 80 --sq 64 --skv 192 --softcap 30
    timeout -k 5 60s python tests/catlass_dsl/mx_pscale_dump_probe.py --dim 512 --sq 32 --skv 128

It needs a DEBUG build, which production never ships::

    unset ASCEND_RT_VISIBLE_DEVICES
    FLASH_ATTN_MX_PSCALE_DUMP=1 FLASH_ATTN_FORCE_REBUILD=TRUE \
        FLASH_ATTN_BUILD_VERSION=v4 FLASH_ATTN_BUILD_NPU=950 \
        python setup.py build_ext --inplace

and the production ``.so`` has to be rebuilt afterwards without that variable.

What it proves (design doc 10.5 decision 5, evidence layer 2):

  * the AIC consumed exactly the dynamic per-32 E8M0 P-scale bytes the AIV wrote
    into L1P, compared BYTE FOR BYTE against the independent CPU oracle
    (``gate_reference``), with no GM transit in between and no all-ones seeding;
  * every fully masked (row, group) pair - padded Q rows, padded KV columns and
    causally masked groups - carries E8M0 byte 127 in both the oracle and the
    device read-back;
  * the dump instance computes the same output / LSE as production, so the
    read-back belongs to the production pipeline and not to a variant.

The comparison is NOT relaxed. A differing group exponent is reported with its
group amax and how far ``amax / 448`` is from the nearest power of two, so a
genuine bug can be told apart from a device/CPU ``exp`` last-bit difference at a
rounding boundary before anything is loosened.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch_npu  # noqa: E402,F401  (registers the npu device / loads the extension deps)

from tests.catlass_dsl.mxfp8_reference import (  # noqa: E402
    GATE_MASK_VALUE,
    GATE_ROW_MAX_INIT,
    check_quantized_lse,
    decode_scale,
    error_metrics,
    gate_reference,
    l1_scale_offset_a,
    pack_l1_scale_a,
    quantize_group32,
)
from tests.catlass_dsl.mx_verify_probe import describe_scale_mismatches  # noqa: E402
from tests.catlass_dsl.test_utils import check  # noqa: E402
from tests.common.mxfp8_native_utils import native_case, public_scales  # noqa: E402

import flash_attn_npu_4_950 as fa4  # noqa: E402
from flash_attn_npu_4 import flash_attn_npu_interface_950 as fa  # noqa: E402

KV_TILE = 128  # csrc/ascend950/common/mxfp8/mx_l1_plan.hpp: kProdKvTile (default)
KV_TILE_256 = 256
GROUP = 32
E8M0_ONE = 127
UB_CAPACITY = 248 * 1024
L1_CAPACITY = 512 * 1024
L0A_CAPACITY = 64 * 1024
L0B_CAPACITY = 64 * 1024
L0C_CAPACITY = 256 * 1024
SLOT_ALIGN = 512
UB_SLICE_ALIGN = 32
S_STAGES = 2
OTMP_STAGES = 2
KV_STAGES = 2
P_STAGES = 3
RED_TMP_BYTES = 11008


def round_up(value, align):
    return (value + align - 1) // align * align


def ceil_div(value, align):
    return (value + align - 1) // align


def align_slot(value):
    return round_up(value, SLOT_ALIGN)


def align_ub(value):
    return round_up(value, UB_SLICE_ALIGN)


def zn_bytes(rows, cols):
    return round_up(rows, 16) * round_up(cols, 32)


def nz_bytes(rows, cols):
    return round_up(rows, 32) * round_up(cols, 16)


def scale_tile_bytes_a(rows, groups):
    return ceil_div(rows, 16) * round_up(groups, 2) * 16


def scale_tile_bytes_b(groups, cols):
    return ceil_div(cols, 16) * round_up(groups, 2) * 16


def pscale_half_bytes(q_rows, kv_tile):
    return scale_tile_bytes_a(q_rows // 2, kv_tile // GROUP)


def ub_transposed_bytes(q_rows, kv_tile, dv_pad):
    sub_rows = q_rows // 2
    row_bytes = align_ub(sub_rows * 4)
    s_bytes = align_ub(sub_rows * kv_tile * 4)
    o_tmp_bytes = align_ub(sub_rows * dv_pad * 4)
    kv_groups = kv_tile // GROUP
    total = 0
    total += s_bytes * S_STAGES
    total += o_tmp_bytes * OTMP_STAGES
    total += align_ub(sub_rows * dv_pad * 4)
    total += align_ub(sub_rows * kv_tile)
    total += align_ub(scale_tile_bytes_a(sub_rows, kv_groups))
    total += align_ub(sub_rows * 32)
    total += row_bytes  # chunk (LSE)
    total += row_bytes  # rowMax
    total += row_bytes  # rowSum
    total += row_bytes * 2  # alpha 2 stages
    total += align_ub(RED_TMP_BYTES)
    return total


def l1_plan_bytes(q_rows, kv_tile, dqk_pad, dv_pad):
    k_groups = dqk_pad // GROUP
    kv_groups = kv_tile // GROUP
    q_data = align_slot(zn_bytes(q_rows, dqk_pad))
    q_scale = align_slot(scale_tile_bytes_a(q_rows, k_groups))
    k_data = align_slot(nz_bytes(dqk_pad, kv_tile))
    k_scale = align_slot(scale_tile_bytes_b(k_groups, kv_tile))
    v_data = align_slot(zn_bytes(kv_tile, dv_pad))
    v_scale = align_slot(scale_tile_bytes_b(kv_groups, dv_pad))
    p_data = align_slot(zn_bytes(q_rows, kv_tile))
    p_scale = align_slot(scale_tile_bytes_a(q_rows, kv_groups))
    return (
        q_data
        + q_scale
        + k_data * KV_STAGES
        + k_scale * KV_STAGES
        + v_data * KV_STAGES
        + v_scale * KV_STAGES
        + p_data * P_STAGES
        + p_scale * P_STAGES
    )


def geometry_fits(q_rows, kv_tile, dqk_pad, dv_pad):
    if ub_transposed_bytes(q_rows, kv_tile, dv_pad) > UB_CAPACITY:
        return False
    if l1_plan_bytes(q_rows, kv_tile, dqk_pad, dv_pad) > L1_CAPACITY:
        return False
    if zn_bytes(kv_tile, dqk_pad) > L0A_CAPACITY or nz_bytes(dqk_pad, q_rows) > L0B_CAPACITY:
        return False
    if zn_bytes(q_rows, kv_tile) > L0A_CAPACITY or nz_bytes(kv_tile, dv_pad) > L0B_CAPACITY:
        return False
    if q_rows * kv_tile * 4 > L0C_CAPACITY or q_rows * dv_pad * 4 > L0C_CAPACITY:
        return False
    kv_groups = kv_tile // GROUP
    p_scale_slot = align_slot(scale_tile_bytes_a(q_rows, kv_groups))
    if 2 * pscale_half_bytes(q_rows, kv_tile) > p_scale_slot:
        return False
    return True


def production_geometry(*, sq, dqk, dv, kv_tile_override=None):
    """Mirror ``mx_fwd_host.hpp`` geometry selection (design doc 10.11)."""
    dqk_pad = round_up(dqk, 64)
    dv_pad = round_up(dv, 16)
    kv_tile = KV_TILE
    forced = kv_tile_override if kv_tile_override is not None else os.environ.get(
        "FLASH_ATTN_MX_TEST_KV_TILE"
    )
    if (
        sq > 64
        and dqk == dv
        and dqk in (128, 192, 256)
        and forced == "256"
    ):
        for cand in (128, 96, 64, 32):
            if geometry_fits(cand, KV_TILE_256, dqk_pad, dv_pad):
                kv_tile = KV_TILE_256
                break
    if sq <= 32:
        cands = (32, 64, 128)
    elif sq <= 64:
        cands = (64, 32)
    else:
        cands = (128, 96, 64, 32)
    for cand in cands:
        if geometry_fits(cand, kv_tile, dqk_pad, dv_pad):
            return cand, kv_tile
    raise AssertionError(f"no production geometry fits dqk={dqk} dv={dv} kv_tile={kv_tile}")


def production_q_rows(readback_numel, *, sq, skv, dqk, dv, override=None, kv_tile_override=None):
    """The production Q/KV tile, checked against the read-back size.

    ``mx_fwd_host.hpp::chooseQGeometry`` picks the first fitting candidate of
    ``{128,96,64,32}`` for prefill (``{64,32}`` / ``{32,64,128}`` for small Q);
    host and device share ``MakeUbPlanTransposed`` / ``MakeL1Plan``. The
    read-back is ``totalTasks * kvTilesPerSplit * readbackBytes`` with
    ``readbackBytes = 2 * PScaleHalfBytes(qRows, kvTile)`` and
    ``totalTasks = ceil(sq / qRows)`` for one batch / one head / one split, so
    the size is verified against the assumed tile instead of being inferred
    from it. A geometry change therefore fails loudly here.
    """
    q_rows, kv_tile = production_geometry(
        sq=sq, dqk=dqk, dv=dv, kv_tile_override=kv_tile_override
    )
    if override is not None:
        q_rows = override
    kv_tiles = (skv + kv_tile - 1) // kv_tile
    tasks = (sq + q_rows - 1) // q_rows
    readback_bytes = 2 * pscale_half_bytes(q_rows, kv_tile)
    expected = tasks * kv_tiles * readback_bytes
    if readback_numel != expected:
        raise AssertionError(
            f"read-back of {readback_numel} bytes does not match qRows={q_rows} "
            f"kvTile={kv_tile} (expected {expected} for sq={sq}, skv={skv}); the "
            "production geometry changed or this head dim needs an explicit --q-rows"
        )
    return q_rows, kv_tile, kv_tiles


def padded(data, rows, cols, fill):
    out = torch.full((rows, cols), fill, dtype=data.dtype)
    out[: data.shape[0], : data.shape[1]] = data
    return out


def gate_operands(case, *, q_rows, kv_tiles, kv_tile, dqk_pad, dv_pad, q_offset=0):
    """The padded gate-ABI operands of the oracle, built from the same case.

    The production host owns the canonical row / column padding, so the oracle
    is fed exactly what the kernel walks: zero data padding and E8M0 ``1.0`` in
    every padding-only scale slot. ``q_offset`` selects the global Q rows of
    one Q task (``qRows`` rows) when ``sq > qRows``.
    """
    q, k, v = case["qkv"]
    q8 = q[0, :, 0].view(torch.uint8)
    k8 = k[0, :, 0].view(torch.uint8)
    v8 = v[0, :, 0].view(torch.uint8)
    q_scale = case["kwargs"]["q_descale"][0, :, 0].reshape(q8.shape[0], -1)
    k_scale = case["kwargs"]["k_descale"][0, :, 0].reshape(k8.shape[0], -1)
    q8 = q8[q_offset : q_offset + q_rows]
    q_scale = q_scale[q_offset : q_offset + q_rows]
    v_scale = case["kwargs"]["v_descale"][0, :, 0]
    kv_rows = kv_tiles * kv_tile
    k_groups = dqk_pad // GROUP
    assert q_scale.shape[1] == k_groups, (q_scale.shape, k_groups)
    assert k_scale.shape[1] == k_groups, (k_scale.shape, k_groups)

    v_scale_pad = torch.full((kv_rows // 64, dv_pad, 2), E8M0_ONE, dtype=torch.uint8)
    v_scale_pad[: v_scale.shape[0], : v_scale.shape[1]] = v_scale
    return dict(
        q=padded(q8, q_rows, dqk_pad, 0),
        q_scale=padded(q_scale, q_rows, k_groups, E8M0_ONE),
        k=padded(k8, kv_rows, dqk_pad, 0),
        k_scale=padded(k_scale, kv_rows, k_groups, E8M0_ONE),
        v=padded(v8, kv_rows, dv_pad, 0),
        v_scale=v_scale_pad,
    )


kMX_ENABLE_TWO_PASS = False  # mirror kMxEnableTwoPass in mx_fwd_kernel.hpp


def normalize_window(causal, window_left, window_right, max_q, max_k):
    """Mirror ``fa_window::NormalizeAttentionWindow`` (attention_window.h)."""
    left, right = window_left, window_right
    if left < 0 or (max_k > 0 and left >= max_k - 1):
        left = -1
    if right < 0 or (max_q > 0 and right >= max_q - 1):
        right = -1
    if causal:
        right = 0
    return left, right


def keep_mask(*, q_rows, kv_tiles, kv_tile, sq, skv, causal, q_offset=0, window_left=-1, window_right=-1):
    """The production keep range, restated independently of the kernel.

    Bottom-right alignment: keep iff ``row < qLen`` and ``key < kvLen`` and the
    normalized window bounds (``fa_window::NormalizeAttentionWindow`` turns
    ``causal`` into ``right = 0`` with an unlimited left side).
    ``q_offset`` is the global position of the task's first Q row.
    """
    left, right = normalize_window(causal, window_left, window_right, sq, skv)
    rows = torch.arange(q_rows)[:, None] + q_offset
    mask = torch.full((kv_tiles, q_rows, kv_tile), GATE_MASK_VALUE, dtype=torch.float32)
    center = skv - sq
    for tile in range(kv_tiles):
        cols = torch.arange(kv_tile)[None, :] + tile * kv_tile
        keep = (rows < sq) & (cols < skv)
        if left >= 0:
            keep &= cols >= rows + center - left
        if right >= 0:
            keep &= cols <= rows + center + right
        mask[tile] = torch.where(keep, 0.0, GATE_MASK_VALUE)
    return mask


def tile_visible(*, q_rows, kv_tile, sq, skv, tile, q_offset, window_left, window_right):
    """Restate ``MxTileHasVisible`` (mx_fwd_kernel.hpp)."""
    if q_offset >= sq or skv == 0:
        return False
    r_last = min(q_offset + q_rows, sq) - 1
    center_first = q_offset + skv - sq
    center_last = r_last + skv - sq
    lo_min, hi_max = 0, skv - 1
    if window_left >= 0:
        lo_min = max(0, center_first - window_left)
    if window_right >= 0:
        hi_max = min(skv - 1, center_last + window_right)
    if lo_min > hi_max:
        return False
    tile_first, tile_last = tile * kv_tile, (tile + 1) * kv_tile - 1
    return tile_first <= hi_max and tile_last >= lo_min


def two_pass_task(*, q_rows, kv_tile, dqk, dv, sq, skv, softcap, task, kv_tiles, window_left, window_right):
    """Restate ``MxTwoPassBaseEligible`` + visible-tile count >= 2.

    Production has ``kMxEnableTwoPass = false`` after the Round 8 benchmark
    showed 1.26x-1.55x prefill regression, so every task takes the online path.
    """
    if not kMX_ENABLE_TWO_PASS:
        return False
    dqk_pad = round_up(dqk, 64)
    dv_pad = round_up(dv, 16)
    if softcap > 0.0 or sq <= 64:
        return False
    if q_rows * kv_tile * 4 + q_rows * dv_pad * 4 > L0C_CAPACITY:
        return False
    # normalize_window expects (max_q, max_k); probe window args are already
    # normalized in main before use.
    count = 0
    for tile in range(kv_tiles):
        if tile_visible(q_rows=q_rows, kv_tile=kv_tile, sq=sq, skv=skv, tile=tile,
                        q_offset=task * q_rows, window_left=window_left,
                        window_right=window_right):
            count += 1
            if count >= 2:
                return True
    return False


def gate_reference_fixed(
    q,
    q_scale,
    k,
    k_scale,
    v,
    v_scale,
    mask,
    *,
    softmax_scale,
    sq,
    skv,
    dqk,
    dv,
    q_rows=128,
    kv_tile=256,
    zero_denominator_lse=torch.inf,
):
    """Fixed-max (two-pass) CPU golden, matching the task-wide row max path.

    The task-wide max is reduced first over every tile (starting from the
    production ``GATE_ROW_MAX_INIT`` sentinel); every tile then computes
    ``p = exp(score - fixed_max)`` with no online rescale and quantizes its own
    per-32 P scale. Shared operand decoding / zZ packing come from
    ``mxfp8_reference``; the algorithm here mirrors the two-pass kernel.
    """
    assert q.shape[0] == q_rows
    dqk_pad = q.shape[1]
    kv_rows = k.shape[0]
    dv_pad = v.shape[1]
    assert kv_rows % kv_tile == 0
    assert dqk_pad % 64 == 0
    kv_tiles = kv_rows // kv_tile
    kv_groups = kv_tile // 32

    def decode_rows(data, scale):
        values = data.view(torch.float8_e4m3fn).float()
        factors = decode_scale(scale).repeat_interleave(32, -1)[:, : data.shape[1]]
        return values * factors

    qv = decode_rows(q, q_scale)
    kv_all = decode_rows(k, k_scale)
    row_pair = torch.arange(kv_rows) // 64
    row_sub = (torch.arange(kv_rows) // 32) % 2
    vv_all = v.view(torch.float8_e4m3fn).float() * decode_scale(v_scale)[row_pair, :, row_sub]

    tile_scores = []
    fixed_max = torch.full((q_rows,), GATE_ROW_MAX_INIT, dtype=torch.float32)
    for tile in range(kv_tiles):
        lo, hi = tile * kv_tile, (tile + 1) * kv_tile
        scores = (qv @ kv_all[lo:hi].T) * softmax_scale
        scores = scores + mask[tile]
        tile_scores.append(scores)
        fixed_max = torch.maximum(fixed_max, scores.amax(-1))

    denominator = torch.zeros(q_rows, dtype=torch.float32)
    accum = torch.zeros((q_rows, dv_pad), dtype=torch.float32)
    dense_scales, packed_scales, amaxes, probabilities_all = [], [], [], []
    for tile in range(kv_tiles):
        lo, hi = tile * kv_tile, (tile + 1) * kv_tile
        probabilities = torch.exp(tile_scores[tile] - fixed_max[:, None])
        denominator = denominator + probabilities.sum(-1)
        encoded, p_scale = quantize_group32(probabilities, flush_denormal_amax=True)
        decoded = encoded.float() * decode_scale(p_scale).repeat_interleave(32, -1)
        accum = accum + decoded @ vv_all[lo:hi]
        dense_scales.append(p_scale)
        packed_scales.append(pack_l1_scale_a(p_scale))
        amaxes.append(probabilities.abs().reshape(q_rows, kv_groups, 32).amax(-1))
        probabilities_all.append(probabilities)

    safe_denominator = torch.clamp(denominator, min=1.0)
    out = accum / safe_denominator[:, None]
    lse = torch.where(
        denominator > 0, fixed_max + torch.log(safe_denominator), zero_denominator_lse
    )
    return dict(
        out=out,
        lse=lse,
        denominator=denominator,
        running_max=fixed_max,
        p_scale_dense=torch.stack(dense_scales),
        p_scale_l1=torch.stack(packed_scales),
        p_amax=torch.stack(amaxes),
        p_prob=torch.stack(probabilities_all),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=128, help="Q/K head_dim")
    parser.add_argument("--dim-v", type=int, default=None, help="V head_dim (default: --dim)")
    parser.add_argument("--sq", type=int, default=64)
    parser.add_argument("--skv", type=int, default=256)
    parser.add_argument("--softcap", type=float, default=0.0)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--window-left", type=int, default=-1, help="sliding window left (-1 unlimited)")
    parser.add_argument("--window-right", type=int, default=-1, help="sliding window right (-1 unlimited)")
    parser.add_argument(
        "--scale", type=float, default=None, help="softmax scale (default dim ** -0.5)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--q-rows",
        type=int,
        default=None,
        help="production Q tile override (default: mirror chooseQGeometry)",
    )
    parser.add_argument(
        "--kv-tile",
        type=int,
        choices=(128, 256),
        default=None,
        help="production KV tile override for verification (256 sets FLASH_ATTN_MX_TEST_KV_TILE)",
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dump", default=None, help="write the tensors to this .pt file")
    args = parser.parse_args()

    if not hasattr(fa4, "mx_fwd_pscale_dump"):
        print(
            "MX_PSCALE_DUMP status=BLOCKED this .so has no mx_fwd_pscale_dump entry: "
            "rebuild with FLASH_ATTN_MX_PSCALE_DUMP=1"
        )
        return 2

    dqk = args.dim
    dv = args.dim if args.dim_v is None else args.dim_v
    sq, skv = args.sq, args.skv
    scale = dqk**-0.5 if args.scale is None else args.scale
    device = torch.device(args.device)
    dqk_pad = round_up(dqk, 64)
    dv_pad = round_up(dv, 16)
    kv_tile_override = None
    if args.kv_tile is not None:
        if args.kv_tile == 256:
            os.environ["FLASH_ATTN_MX_TEST_KV_TILE"] = "256"
            kv_tile_override = "256"
        else:
            os.environ.pop("FLASH_ATTN_MX_TEST_KV_TILE", None)
            kv_tile_override = None

    case = native_case(
        q_lengths=(sq,),
        k_lengths=(skv,),
        q_heads=1,
        kv_heads=1,
        dim=dqk,
        dim_v=dv,
        seed=args.seed,
    )
    q, k, v = (t.to(device) for t in case["qkv"])
    qs, ks, vs = public_scales(case, device)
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
    seqused_k = torch.full((1,), skv, dtype=torch.int32, device=device)
    out, lse, readback = fa4.mx_fwd_pscale_dump(
        q,
        k,
        v,
        None,
        None,
        seqused_k,
        scale,
        args.causal,
        args.window_left,
        args.window_right,
        args.softcap,
        1,
        True,
        fa._LAYOUT_BSND,
        native_q,
        native_k,
        native_v,
    )
    out, lse, readback = out.cpu(), lse.cpu(), readback.cpu()

    q_rows, kv_tile, kv_tiles = production_q_rows(
        readback.numel(),
        sq=sq,
        skv=skv,
        dqk=dqk,
        dv=dv,
        override=args.q_rows,
        kv_tile_override=kv_tile_override,
    )
    kv_groups = kv_tile // GROUP
    tasks = (sq + q_rows - 1) // q_rows
    readback_bytes = 2 * pscale_half_bytes(q_rows, kv_tile)
    actual = readback.reshape(tasks, kv_tiles, readback_bytes)
    print(
        f"[dump] dqk={dqk} dv={dv} sq={sq} skv={skv} causal={int(args.causal)} "
        f"softcap={args.softcap} seed={args.seed} scale={scale!r} "
        f"padded=({q_rows},{kv_tiles * kv_tile},{dqk_pad},{dv_pad}) "
        f"q_rows={q_rows} kv_tile={kv_tile} kv_tiles={kv_tiles} tasks={tasks} "
        f"readback_bytes={readback_bytes} readback_numel={readback.numel()}"
    )

    win_left, win_right = normalize_window(args.causal, args.window_left, args.window_right, sq, skv)
    task_goldens = []
    task_masks = []
    task_modes = []
    task_visible = []
    for task in range(tasks):
        q_offset = task * q_rows
        operands = gate_operands(
            case,
            q_rows=q_rows,
            kv_tiles=kv_tiles,
            kv_tile=kv_tile,
            dqk_pad=dqk_pad,
            dv_pad=dv_pad,
            q_offset=q_offset,
        )
        mask = keep_mask(
            q_rows=q_rows,
            kv_tiles=kv_tiles,
            kv_tile=kv_tile,
            sq=sq,
            skv=skv,
            causal=args.causal,
            q_offset=q_offset,
            window_left=args.window_left,
            window_right=args.window_right,
        )
        two_pass = two_pass_task(
            q_rows=q_rows,
            kv_tile=kv_tile,
            dqk=dqk,
            dv=dv,
            sq=sq,
            skv=skv,
            softcap=args.softcap,
            task=task,
            kv_tiles=kv_tiles,
            window_left=win_left,
            window_right=win_right,
        )
        if two_pass:
            golden = gate_reference_fixed(
                operands["q"],
                operands["q_scale"],
                operands["k"],
                operands["k_scale"],
                operands["v"],
                operands["v_scale"],
                mask,
                softmax_scale=scale,
                sq=min(q_rows, sq - q_offset),
                skv=skv,
                dqk=dqk,
                dv=dv,
                q_rows=q_rows,
                kv_tile=kv_tile,
                zero_denominator_lse=torch.inf,
            )
        else:
            golden = gate_reference(
                operands["q"],
                operands["q_scale"],
                operands["k"],
                operands["k_scale"],
                operands["v"],
                operands["v_scale"],
                mask,
                softmax_scale=scale,
                softcap=args.softcap,
                sq=min(q_rows, sq - q_offset),
                skv=skv,
                dqk=dqk,
                dv=dv,
                q_rows=q_rows,
                kv_tile=kv_tile,
                # The production kernel writes +inf for a row with no visible key
                # (design doc 10.7); the golden's default sentinel is the DSL Flex -inf.
                zero_denominator_lse=torch.inf,
            )
        task_goldens.append(golden)
        task_modes.append("two_pass" if two_pass else "online")
        task_visible.append([
            tile_visible(q_rows=q_rows, kv_tile=kv_tile, sq=sq, skv=skv, tile=tile,
                         q_offset=q_offset, window_left=win_left, window_right=win_right)
            for tile in range(kv_tiles)
        ])
        expected_tiles = task_goldens[-1]["p_scale_l1"]
        assert tuple(expected_tiles.shape) == (kv_tiles, readback_bytes), expected_tiles.shape
        task_masks.append(mask)
    print(f"[dump] path per task: {task_modes}")

    failures = []

    # ── the central claim: the L1P P-scale bytes the AIC consumed ────────────
    scale_mismatch = 0
    masked_checked = 0
    masked_bad = 0
    for task in range(tasks):
        golden = task_goldens[task]
        mask = task_masks[task]
        expected_tiles = golden["p_scale_l1"]
        for tile in range(kv_tiles):
            if not task_visible[task][tile]:
                continue
            count, lines = describe_scale_mismatches(
                actual[task, tile],
                expected_tiles[tile],
                golden["p_amax"][tile],
                kv_groups,
            )
            scale_mismatch += count
            for line in lines:
                print(f"[dump] p scale task={task} tile={tile}:{line}")
            # Every fully masked (row, group) pair must carry E8M0_ONE on both
            # sides: padded Q rows, padded KV columns and causally masked groups.
            for row in range(q_rows):
                for group in range(kv_groups):
                    cols = mask[tile][row, group * GROUP : (group + 1) * GROUP]
                    if not bool((cols == GATE_MASK_VALUE).all()):
                        continue
                    masked_checked += 1
                    offset = l1_scale_offset_a(row, group, kv_groups)
                    device_byte = int(actual[task, tile][offset])
                    golden_byte = int(expected_tiles[tile][offset])
                    if device_byte != E8M0_ONE or golden_byte != E8M0_ONE:
                        masked_bad += 1
                        if masked_bad <= 8:
                            print(
                                f"[dump] masked group task={task} tile={tile} row={row} "
                                f"group={group} offset={offset} "
                                f"golden={golden_byte} device={device_byte}"
                            )
    first = actual[0, 0]
    distinct = sorted({int(value) for value in first})
    dynamic = int((first != E8M0_ONE).count_nonzero())
    print(
        f"[dump] p scale: tasks={tasks} tiles={kv_tiles} bytes_per_tile={readback_bytes} "
        f"mismatch={scale_mismatch} masked_groups_checked={masked_checked} "
        f"masked_groups_bad={masked_bad}"
    )
    print(
        f"[dump] p scale tile 0: non_127_bytes={dynamic} distinct_bytes={distinct} "
        f"first16={bytes(first[:16].tolist()).hex()}"
    )
    if scale_mismatch:
        failures.append(f"p scale: {scale_mismatch} byte mismatch")
    if masked_bad:
        failures.append(f"p scale: {masked_bad} masked group(s) are not E8M0_ONE")
    if dynamic == 0:
        failures.append("p scale: every byte of tile 0 is E8M0_ONE (all-ones seeding?)")

    # ── the dump instance must compute the production result ────────────────
    expected_out = torch.cat(
        [
            golden["out"][: min(q_rows, sq - task * q_rows), :dv]
            for task, golden in enumerate(task_goldens)
        ],
        dim=0,
    )
    expected_lse = torch.cat(
        [
            golden["lse"][: min(q_rows, sq - task * q_rows)]
            for task, golden in enumerate(task_goldens)
        ],
        dim=0,
    )
    actual_out = out.reshape(-1, dv)[:sq]
    actual_lse = lse.reshape(-1)[:sq]
    metrics = error_metrics(actual_out, expected_out)
    print(f"[dump] output error metrics: {metrics}")
    try:
        check(actual_out, expected_out)
        print("[dump] output: mixed-tolerance check PASSED")
    except AssertionError as error:
        failures.append(f"output: {error}")
    lse_metrics = error_metrics(actual_lse, expected_lse)
    print(f"[dump] lse error metrics: {lse_metrics}")
    try:
        # assert_close pins the infinity sign, so this also covers the empty-row
        # contract: production writes +inf (design doc 10.7).
        check_quantized_lse(actual_lse, expected_lse)
        print("[dump] lse: check_quantized_lse PASSED")
    except AssertionError as error:
        failures.append(f"lse: {error}")

    if args.dump:
        torch.save(
            dict(
                out=out,
                lse=lse,
                readback=readback,
                expected=expected_out,
                expected_lse=expected_lse,
                p_scale_dense=[golden["p_scale_dense"] for golden in task_goldens],
                p_scale_l1=[golden["p_scale_l1"] for golden in task_goldens],
                p_amax=[golden["p_amax"] for golden in task_goldens],
                p_prob=[golden["p_prob"] for golden in task_goldens],
                mask=torch.stack(task_masks),
            ),
            args.dump,
        )
        print(f"[dump] dumped to {args.dump}")

    status = "OK" if not failures else "FAILED"
    print(
        f"MX_PSCALE_DUMP status={status} dqk={dqk} dv={dv} sq={sq} skv={skv} "
        f"causal={int(args.causal)} softcap={args.softcap} seed={args.seed} scale={scale!r} "
        f"paths={','.join(task_modes)} q_rows={q_rows} kv_tile={kv_tile} kv_tiles={kv_tiles} tasks={tasks} "
        f"readback_bytes={readback_bytes} mismatch={scale_mismatch} "
        f"masked_groups={masked_checked} masked_bad={masked_bad} "
        f"out_max={metrics['max_abs']:.3e} lse_max={lse_metrics['max_abs']:.3e}"
    )
    for failure in failures:
        print(f"[dump] FAILURE {failure}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
