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
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch_npu  # noqa: E402,F401  (registers the npu device / loads the extension deps)

from tests.catlass_dsl.mxfp8_reference import (  # noqa: E402
    GATE_MASK_VALUE,
    check_quantized_lse,
    error_metrics,
    gate_reference,
    l1_scale_offset_a,
)
from tests.catlass_dsl.mx_verify_probe import describe_scale_mismatches  # noqa: E402
from tests.catlass_dsl.test_utils import check  # noqa: E402
from tests.common.mxfp8_native_utils import native_case, public_scales  # noqa: E402

import flash_attn_npu_4_950 as fa4  # noqa: E402
from flash_attn_npu_4 import flash_attn_npu_interface_950 as fa  # noqa: E402

KV_TILE = 128  # csrc/ascend950/common/mxfp8/mx_l1_plan.hpp: kProdKvTile
GROUP = 32
E8M0_ONE = 127


def round_up(value, align):
    return (value + align - 1) // align * align


def production_q_rows(readback_numel, *, sq, skv, dqk, dv, override=None):
    """The production Q tile, checked against the read-back size.

    ``mx_fwd_host.hpp::PickGeometry`` tries the 64-row Q tile and falls back to
    the 32-row D512 tile when the L1 / UB / L0 budget does not fit, which in
    Phase A happens exactly for a 512-wide Q/K or V head dim. The read-back is
    ``totalTasks * kvTilesPerSplit * readbackBytes`` with
    ``readbackBytes = 2 * PScaleHalfBytes(qRows, KV_TILE) = 4 * qRows`` and
    ``totalTasks = ceil(sq / qRows)`` for one batch / one head / one split, so the
    size is verified against the assumed tile instead of being inferred from it
    (``sq = 64`` would make both tiles the same size, so inference cannot be
    trusted). A geometry change therefore fails loudly here.
    """
    kv_tiles = (skv + KV_TILE - 1) // KV_TILE
    q_rows = override if override is not None else (32 if (dqk == 512 or dv == 512) else 64)
    tasks = (sq + q_rows - 1) // q_rows
    expected = tasks * kv_tiles * 4 * q_rows
    if readback_numel != expected:
        raise AssertionError(
            f"read-back of {readback_numel} bytes does not match qRows={q_rows} "
            f"(expected {expected} for sq={sq}, skv={skv}); the production geometry "
            "changed or this head dim needs an explicit --q-rows"
        )
    return q_rows, kv_tiles


def padded(data, rows, cols, fill):
    out = torch.full((rows, cols), fill, dtype=data.dtype)
    out[: data.shape[0], : data.shape[1]] = data
    return out


def gate_operands(case, *, q_rows, kv_tiles, dqk_pad, dv_pad):
    """The padded gate-ABI operands of the oracle, built from the same case.

    The production host owns the canonical row / column padding, so the oracle
    is fed exactly what the kernel walks: zero data padding and E8M0 ``1.0`` in
    every padding-only scale slot.
    """
    q, k, v = case["qkv"]
    q8 = q[0, :, 0].view(torch.uint8)
    k8 = k[0, :, 0].view(torch.uint8)
    v8 = v[0, :, 0].view(torch.uint8)
    q_scale = case["kwargs"]["q_descale"][0, :, 0].reshape(q8.shape[0], -1)
    k_scale = case["kwargs"]["k_descale"][0, :, 0].reshape(k8.shape[0], -1)
    v_scale = case["kwargs"]["v_descale"][0, :, 0]
    kv_rows = kv_tiles * KV_TILE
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


def keep_mask(*, q_rows, kv_tiles, sq, skv, causal):
    """The production keep range, restated independently of the kernel.

    Bottom-right alignment: keep iff ``row < qLen`` and ``key < kvLen`` and, for
    causal, ``key <= row + kvLen - qLen`` (``fa_window::NormalizeAttentionWindow``
    turns ``causal`` into ``right = 0`` with an unlimited left side).
    """
    rows = torch.arange(q_rows)[:, None]
    mask = torch.full((kv_tiles, q_rows, KV_TILE), GATE_MASK_VALUE, dtype=torch.float32)
    for tile in range(kv_tiles):
        cols = torch.arange(KV_TILE)[None, :] + tile * KV_TILE
        keep = (rows < sq) & (cols < skv)
        if causal:
            keep &= cols <= rows + (skv - sq)
        mask[tile] = torch.where(keep, 0.0, GATE_MASK_VALUE)
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=128, help="Q/K head_dim")
    parser.add_argument("--dim-v", type=int, default=None, help="V head_dim (default: --dim)")
    parser.add_argument("--sq", type=int, default=64)
    parser.add_argument("--skv", type=int, default=256)
    parser.add_argument("--softcap", type=float, default=0.0)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument(
        "--scale", type=float, default=None, help="softmax scale (default dim ** -0.5)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--q-rows",
        type=int,
        default=None,
        help="production Q tile override (default: 32 for a 512-wide Q/K or V dim, else 64)",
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
    kv_groups = KV_TILE // GROUP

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
        -1,
        -1,
        args.softcap,
        1,
        True,
        fa._LAYOUT_BSND,
        native_q,
        native_k,
        native_v,
    )
    out, lse, readback = out.cpu(), lse.cpu(), readback.cpu()

    q_rows, kv_tiles = production_q_rows(
        readback.numel(), sq=sq, skv=skv, dqk=dqk, dv=dv, override=args.q_rows
    )
    tasks = (sq + q_rows - 1) // q_rows
    readback_bytes = 4 * q_rows
    actual = readback.reshape(tasks, kv_tiles, readback_bytes)
    print(
        f"[dump] dqk={dqk} dv={dv} sq={sq} skv={skv} causal={int(args.causal)} "
        f"softcap={args.softcap} seed={args.seed} scale={scale!r} "
        f"padded=({q_rows},{kv_tiles * KV_TILE},{dqk_pad},{dv_pad}) "
        f"q_rows={q_rows} kv_tiles={kv_tiles} tasks={tasks} "
        f"readback_bytes={readback_bytes} readback_numel={readback.numel()}"
    )

    operands = gate_operands(case, q_rows=q_rows, kv_tiles=kv_tiles, dqk_pad=dqk_pad, dv_pad=dv_pad)
    mask = keep_mask(q_rows=q_rows, kv_tiles=kv_tiles, sq=sq, skv=skv, causal=args.causal)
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
        sq=sq,
        skv=skv,
        dqk=dqk,
        dv=dv,
        q_rows=q_rows,
        kv_tile=KV_TILE,
        # The production kernel writes +inf for a row with no visible key
        # (design doc 10.7); the golden's default sentinel is the DSL Flex -inf.
        zero_denominator_lse=torch.inf,
    )
    expected_tiles = golden["p_scale_l1"]
    assert tuple(expected_tiles.shape) == (kv_tiles, readback_bytes), expected_tiles.shape

    failures = []

    # ── the central claim: the L1P P-scale bytes the AIC consumed ────────────
    scale_mismatch = 0
    masked_checked = 0
    masked_bad = 0
    for task in range(tasks):
        for tile in range(kv_tiles):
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
    expected_out = golden["out"][:sq, :dv]
    expected_lse = golden["lse"][:sq]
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
                p_scale_dense=golden["p_scale_dense"],
                p_scale_l1=golden["p_scale_l1"],
                p_amax=golden["p_amax"],
                p_prob=golden["p_prob"],
                mask=mask,
            ),
            args.dump,
        )
        print(f"[dump] dumped to {args.dump}")

    status = "OK" if not failures else "FAILED"
    print(
        f"MX_PSCALE_DUMP status={status} dqk={dqk} dv={dv} sq={sq} skv={skv} "
        f"causal={int(args.causal)} softcap={args.softcap} seed={args.seed} scale={scale!r} "
        f"q_rows={q_rows} kv_tiles={kv_tiles} tasks={tasks} "
        f"readback_bytes={readback_bytes} mismatch={scale_mismatch} "
        f"masked_groups={masked_checked} masked_bad={masked_bad} "
        f"out_max={metrics['max_abs']:.3e} lse_max={lse_metrics['max_abs']:.3e}"
    )
    for failure in failures:
        print(f"[dump] FAILURE {failure}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
