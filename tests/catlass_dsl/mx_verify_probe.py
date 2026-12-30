# Copyright (c) 2026, Minghua Shen.

"""M2-0 gate kernel probe (design doc 10.3).

Deliberately *not* a pytest module: run it directly, one case per process, on a
device that is free, wrapped in ``timeout -k 5 60s``::

    export ASCEND_RT_VISIBLE_DEVICES=7
    timeout -k 5 60s python tests/catlass_dsl/mx_verify_probe.py --dim 128 --skv 256
    timeout -k 5 60s python tests/catlass_dsl/mx_verify_probe.py --dim 80 --skv 512 --causal
    timeout -k 5 60s python tests/catlass_dsl/mx_verify_probe.py --dim 128 --skv 512 --softcap 30

It builds one single-head CPU case, pads the operands to the tile-aligned shapes
the gate kernel walks, runs ``flash_attn_npu_4_950.mx_verify_fwd`` and checks:

  * the FP32 output against the independent CPU golden (``gate_reference``) at
    the CANN mixed tolerance for the output dtype;
  * the FP32 LSE against the golden's unquantized log-sum-exp
    (``check_quantized_lse``, atol 2e-5 / rtol 2e-6);
  * the device-read-back L1P P-scale tiles byte for byte against the golden's
    zZ-ordered bytes. This is the gate's central claim: the AIC consumed exactly
    the dynamic per-32 E8M0 bytes the AIV wrote into L1P, with no GM transit and
    no all-ones seeding;
  * that every fully masked (row, group) pair - padded Q rows, padded KV columns
    and causally masked groups - carries E8M0 byte 127 in both the golden and
    the device read-back.

``--special`` selects a named input pattern from the M2 test review (tie /
spike / constv / outlier) and ``--mask-row`` forces an all-mask Q row, whose
expected result is out = 0 and LSE = +inf (design doc 10.7: the gate kernel
aligned with BF16 FA4 950 / tensorwise FP8).

The P scale is compared byte exactly and the comparison is NOT relaxed: if a
group exponent differs, the probe prints the group amax and how far
``amax / 448`` is from the nearest power of two, so a genuine bug can be told
apart from a device/CPU ``exp`` last-bit difference at a rounding boundary
before anything is loosened.

The output check is the CANN mixed tolerance, strict first. Only if that strict
check fails does the probe quantify the oracle's own uncertainty for this case
(analytic E4M3 round-to-nearest-even boundary ambiguity plus the difference
between an FP32-BLAS and a float64-accumulated score order) and re-check with
that data-derived allowance added to the per-element budget. The strict result
stays in the status line (``strict_out=0``) so the widened pass is auditable.
"""

import argparse
import math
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
    quantize_qk,
    quantize_v,
)
from tests.catlass_dsl.test_utils import _MIXED_TOLERANCES, check  # noqa: E402

import flash_attn_npu_4_950 as fa4  # noqa: E402

GROUP = 32
Q_ROWS = 128
KV_TILE = 256
E8M0_ONE = 127


def round_up(value, align):
    return (value + align - 1) // align * align


def random_values(rng, rows, width, *, extreme=False):
    groups = (width + 31) // 32
    if extreme:
        # Exercise the E8M0 exponent range: neighbouring groups differ by many
        # binades, so the P-scale exponents and the Q/K/V group scales span the
        # whole E8M0 window instead of clustering around 1.0. Values stay inside
        # the E4M3 finite range so the input quantizer keeps them finite.
        data = torch.randn((rows, width), generator=rng)
        powers = torch.randint(-12, 13, (rows, groups), generator=rng)
        values = torch.ldexp(data, powers.repeat_interleave(32, -1)[..., :width])
        return values.clamp(-448.0, 448.0)
    data = torch.randn((rows, width), generator=rng) * 0.2
    # Unequal adjacent group scales expose accidental per-row / per-group mixups.
    powers = torch.randint(-2, 3, (rows, groups), generator=rng)
    return torch.ldexp(data, powers.repeat_interleave(32, -1)[..., :width])


def apply_special(special, rng, q_values, k_values, v_values):
    """Named input patterns from the M2 test review (design doc 10.3).

    ``tie``      every score identical, so P is exactly 1.0 in every live entry
                 and both the P data and the P scale must come out exact (no
                 rounding anywhere).
    ``spike``    K row 0 is aligned with Q and 1024x larger, so its score wins by
                 ~1e2 and P collapses to a hard one-hot: every other group
                 underflows to exactly 0, which is the all-zero E8M0 group.
    ``peak``     the same alignment at 256x, so P is only *near* one-hot and the
                 losing groups keep a tiny non-zero amax, which pushes the P
                 scale to the extreme low end of the E8M0 window.
    ``constv``   V is a single constant, so out must be that constant times
                 sum(p) / l, which isolates the accumulator and the normalize.
    ``outlier``  one Q row spans the whole E8M0 window while the others stay
                 narrow, so the per-row P scale exponents must stay independent.
    """
    if special in (None, "none"):
        return q_values, k_values, v_values
    if special == "tie":
        return (
            q_values[:1].repeat(q_values.shape[0], 1),
            k_values[:1].repeat(k_values.shape[0], 1),
            v_values,
        )
    if special in ("spike", "peak"):
        factor = 1024.0 if special == "spike" else 256.0
        q_values = q_values[:1].repeat(q_values.shape[0], 1)
        k_values = k_values.clone()
        k_values[0] = q_values[0] * factor
        return q_values, k_values, v_values
    if special == "constv":
        return q_values, k_values, torch.full_like(v_values, 0.5)
    if special == "outlier":
        q_values = q_values.clone()
        q_values[0] = random_values(rng, 1, q_values.shape[1], extreme=True)[0]
        return q_values, k_values, v_values
    raise ValueError(f"unknown --special {special!r}")


def padded_operands(*, sq, skv, dqk, dv, seed, causal, extreme=False, special=None, mask_rows=()):
    """Return the padded uint8 / fp32 operands plus the padded shapes."""
    sq_pad = Q_ROWS
    skv_pad = round_up(skv, KV_TILE)
    dqk_pad = round_up(dqk, 64)
    dv_pad = round_up(dv, 16)
    kv_tiles = skv_pad // KV_TILE
    k_groups = dqk_pad // GROUP

    rng = torch.Generator().manual_seed(seed)
    q_values = random_values(rng, sq, dqk, extreme=extreme)
    k_values = random_values(rng, skv, dqk, extreme=extreme)
    v_values = random_values(rng, skv, dv, extreme=extreme)
    q_values, k_values, v_values = apply_special(special, rng, q_values, k_values, v_values)

    q8, qs = quantize_qk(q_values)
    k8, ks = quantize_qk(k_values)
    v8, vs = quantize_v(v_values[:, None, :])
    v8, vs = v8[:, 0], vs[:, 0]
    assert qs.reshape(sq, -1).shape[1] == k_groups, (qs.shape, k_groups)

    def pad_data(data, rows, cols, row_pad, col_pad):
        out = torch.zeros((row_pad, col_pad), dtype=torch.uint8)
        out[:rows, :cols] = data.view(torch.uint8)
        return out

    def pad_qk_scale(scale, rows, row_pad):
        out = torch.full((row_pad, k_groups), E8M0_ONE, dtype=torch.uint8)
        out[:rows] = scale.reshape(rows, -1)
        return out

    q_pad = pad_data(q8, sq, dqk, sq_pad, dqk_pad)
    k_pad = pad_data(k8, skv, dqk, skv_pad, dqk_pad)
    v_pad = pad_data(v8, skv, dv, skv_pad, dv_pad)
    qs_pad = pad_qk_scale(qs, sq, sq_pad)
    ks_pad = pad_qk_scale(ks, skv, skv_pad)

    # V scale is [..., ceil(S / 64), Dv, 2]; the kernel wants the padded pair
    # and column extents, so the padding is E8M0_ONE over zero data.
    vs_pad = torch.full((skv_pad // 64, dv_pad, 2), E8M0_ONE, dtype=torch.uint8)
    vs_pad[: vs.shape[0], : vs.shape[1]] = vs

    # [kvTiles][qRows][kvTile]: 0 keeps the entry, GATE_MASK_VALUE kills it.
    rows = torch.arange(sq_pad)[:, None]
    mask = torch.full((kv_tiles, sq_pad, KV_TILE), GATE_MASK_VALUE, dtype=torch.float32)
    for tile in range(kv_tiles):
        cols = torch.arange(KV_TILE)[None, :] + tile * KV_TILE
        keep = (rows < sq) & (cols < skv)
        if causal:
            # Bottom-right aligned causal, the production convention
            # (centre = row + skv - sq).
            keep &= cols <= rows + (skv - sq)
        mask[tile] = torch.where(keep, 0.0, GATE_MASK_VALUE)

    for row in mask_rows:
        if not 0 <= row < sq:
            raise ValueError(f"--mask-row {row} must be inside [0, sq)")
        mask[:, row, :] = GATE_MASK_VALUE

    return dict(
        q=q_pad,
        q_scale=qs_pad,
        k=k_pad,
        k_scale=ks_pad,
        v=v_pad,
        v_scale=vs_pad,
        mask=mask,
        shapes=(sq_pad, skv_pad, dqk_pad, dv_pad, kv_tiles),
    )


def describe_scale_mismatches(actual, expected, amax, kv_groups, limit=8):
    """Report the mismatching (row, group) pairs with their amax context.

    ``math.log2`` on the double-precision ratio is deliberate: ``torch.log2`` of a
    float32 tensor underflows a denormal ``amax / 448`` to 0 and then raises on
    ``round(-inf)``, which would hide the very mismatches this diagnostic exists
    to explain. ``zero_group`` marks a group whose P data is entirely zero, where
    the exponent byte is numerically inert but still part of the byte-exact
    contract.
    """
    lines = []
    total = 0
    for offset in range(actual.numel()):
        if int(actual[offset]) == int(expected[offset]):
            continue
        total += 1
        if len(lines) >= limit:
            continue
        # Invert the zZ offset for the diagnostics only.
        row, found = -1, None
        for candidate_row in range(amax.shape[0]):
            for group in range(kv_groups):
                if l1_scale_offset_a(candidate_row, group, kv_groups) == offset:
                    row, found = candidate_row, group
                    break
            if found is not None:
                break
        value = float(amax[row, found]) if found is not None else float("nan")
        ratio = value / 448.0
        if math.isfinite(ratio) and ratio > 0.0:
            nearest = 2.0 ** round(math.log2(ratio))
            rel_gap = abs(ratio - nearest) / nearest
        else:
            nearest = float("nan")
            rel_gap = float("nan")
        lines.append(
            f"    offset={offset} row={row} group={found} "
            f"golden={int(expected[offset])} device={int(actual[offset])} "
            f"amax={value!r} amax/448={ratio!r} nearest_pow2={nearest!r} "
            f"rel_gap={rel_gap:.3e} zero_group={value == 0.0} "
            f"denormal_group={0.0 < abs(value) < 1.1754943508222875e-38}"
        )
    return total, lines


def check_with_allowance(actual, expected, allowance):
    """``check`` widened by a data-derived per-element allowance.

    Identical to :func:`tests.catlass_dsl.test_utils.check` (same CANN mixed
    tolerance, same 99% ratio, same dynamic maximum-error bound) except that the
    per-element budget becomes ``tolerance + tolerance * |golden| + allowance``
    and the maximum-error bound is raised by ``allowance`` at the worst element.

    The allowance is never a constant: it is the oracle's own uncertainty for
    this very case, so a real kernel bug still fails.
    """
    dtype = actual.dtype
    tolerance, fixed_limit = _MIXED_TOLERANCES[dtype]
    actual = actual.detach().cpu().double()
    expected = expected.detach().cpu().double()
    allowance = allowance.detach().cpu().double()
    assert actual.shape == expected.shape == allowance.shape, (
        actual.shape,
        expected.shape,
        allowance.shape,
    )
    assert not torch.isnan(actual).any() and not torch.isnan(expected).any()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    matching_inf = torch.isinf(actual) & (actual == expected.to(dtype).double())
    assert (finite | matching_inf).all(), (
        "nonfinite values must match after narrowing the golden to the output dtype"
    )
    if actual.numel() == 0:
        return dict(matched_ratio=1.0, max_abs_error=0.0, limit=fixed_limit, allowance_at_max=0.0)
    golden = expected[finite]
    error = (actual[finite] - golden).abs()
    slack = allowance[finite]
    matched = int((error <= tolerance + tolerance * golden.abs() + slack).count_nonzero()) + int(
        matching_inf.count_nonzero()
    )
    ratio = matched / actual.numel()
    assert ratio >= 0.99, {
        "dtype": dtype,
        "matched_ratio": ratio,
        "atol": tolerance,
        "rtol": tolerance,
    }
    index = error.argmax()
    anchor = abs(float(golden[index].to(dtype)))
    limit = fixed_limit
    if math.isfinite(anchor):
        info = torch.finfo(dtype)
        exponent = math.frexp(max(anchor, info.tiny))[1] - 1
        limit = max(limit, 32 * math.ldexp(info.eps, exponent))
    maximum = float(error[index])
    assert maximum <= limit + float(slack[index]), {
        "dtype": dtype,
        "max_abs_error": maximum,
        "max_abs_error_limit": limit,
        "allowance_at_max": float(slack[index]),
    }
    return dict(
        matched_ratio=ratio,
        max_abs_error=maximum,
        limit=limit,
        allowance_at_max=float(slack[index]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=128, help="Q/K head_dim")
    parser.add_argument("--dim-v", type=int, default=None, help="V head_dim (default: --dim)")
    parser.add_argument("--sq", type=int, default=128)
    parser.add_argument("--skv", type=int, default=256)
    parser.add_argument("--softcap", type=float, default=0.0)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument(
        "--scale", type=float, default=None, help="softmax scale (default dim ** -0.5)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extreme", action="store_true", help="wide E8M0 exponent range inputs")
    parser.add_argument(
        "--special",
        choices=("none", "tie", "spike", "peak", "constv", "outlier"),
        default="none",
        help="named input pattern from the M2 test review",
    )
    parser.add_argument(
        "--mask-row",
        type=int,
        action="append",
        default=[],
        help="force this Q row fully masked (repeatable; expected out 0 / LSE +inf)",
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dump", default=None, help="write the tensors to this .pt file")
    args = parser.parse_args()

    dqk = args.dim
    dv = args.dim if args.dim_v is None else args.dim_v
    sq, skv = args.sq, args.skv
    scale = dqk**-0.5 if args.scale is None else args.scale
    device = torch.device(args.device)

    operands = padded_operands(
        sq=sq,
        skv=skv,
        dqk=dqk,
        dv=dv,
        seed=args.seed,
        causal=args.causal,
        extreme=args.extreme,
        special=args.special,
        mask_rows=args.mask_row,
    )
    sq_pad, skv_pad, dqk_pad, dv_pad, kv_tiles = operands["shapes"]
    print(
        f"[probe] dqk={dqk} dv={dv} sq={sq} skv={skv} causal={args.causal} "
        f"softcap={args.softcap} extreme={args.extreme} seed={args.seed} "
        f"special={args.special} mask_rows={args.mask_row} "
        f"padded=({sq_pad},{skv_pad},{dqk_pad},{dv_pad}) kv_tiles={kv_tiles} scale={scale!r}"
    )

    golden_kwargs = dict(
        softmax_scale=scale,
        softcap=args.softcap,
        sq=sq,
        skv=skv,
        dqk=dqk,
        dv=dv,
        q_rows=Q_ROWS,
        kv_tile=KV_TILE,
        # The gate kernel writes +inf for a row with no visible key (design doc
        # 10.7); the golden's default sentinel is the DSL Flex -inf.
        zero_denominator_lse=torch.inf,
    )
    golden = gate_reference(
        operands["q"],
        operands["q_scale"],
        operands["k"],
        operands["k_scale"],
        operands["v"],
        operands["v_scale"],
        operands["mask"],
        **golden_kwargs,
    )
    expected = golden["out"][:sq, :dv]
    expected_lse = golden["lse"][:sq]

    on_device = {
        name: operands[name].to(device).contiguous()
        for name in ("q", "q_scale", "k", "k_scale", "v", "v_scale", "mask")
    }
    out, lse, readback = fa4.mx_verify_fwd(
        on_device["q"],
        on_device["q_scale"],
        on_device["k"],
        on_device["k_scale"],
        on_device["v"],
        on_device["v_scale"],
        on_device["mask"],
        scale,
        args.softcap,
        sq,
        skv,
        dqk,
        dv,
    )
    out, lse, readback = out.cpu(), lse.cpu(), readback.cpu()

    failures = []
    strict_output_ok = True
    allowance_stats = None

    metrics = error_metrics(out, expected)
    print(f"[probe] output error metrics: {metrics}")
    try:
        check(out, expected)
        print("[probe] output: fp32 mixed-tolerance check PASSED")
    except AssertionError as strict_error:
        # The strict CANN mixed tolerance failed. Before touching any assertion,
        # quantify the oracle's own uncertainty for this very case:
        #   boundary  analytic E4M3 RNE boundary ambiguity of the P quantization
        #   envelope  |out(FP32 BLAS scores) - out(float64-accumulated scores)|
        # Both are derived from the data, so a genuine kernel bug still fails.
        strict_output_ok = False
        print(f"[probe] output: strict fp32 mixed-tolerance check FAILED: {strict_error}")
        alternate = gate_reference(
            operands["q"],
            operands["q_scale"],
            operands["k"],
            operands["k_scale"],
            operands["v"],
            operands["v_scale"],
            operands["mask"],
            scores_in_float64=True,
            **golden_kwargs,
        )
        alternate_out = alternate["out"][:sq, :dv]
        boundary = golden["out_ambiguity"][:sq, :dv]
        envelope = (alternate_out - expected).abs()
        allowance = boundary + envelope
        allowance_stats = dict(
            boundary_max=float(boundary.max()),
            boundary_elements=int((boundary > 0).count_nonzero()),
            envelope_max=float(envelope.max()),
            allowance_max=float(allowance.max()),
            allowance_mean=float(allowance.mean()),
            device_vs_expected_max=float((out - expected).abs().max()),
            device_vs_alternate_max=float((out - alternate_out).abs().max()),
        )
        print(f"[probe] output: reference uncertainty allowance {allowance_stats}")
        try:
            widened = check_with_allowance(out, expected, allowance)
            print(f"[probe] output: allowance-widened check PASSED {widened}")
        except AssertionError as error:
            failures.append(f"output: {error}")

    lse_metrics = error_metrics(lse, expected_lse)
    print(f"[probe] lse error metrics: {lse_metrics}")
    try:
        check_quantized_lse(lse, expected_lse)
        print("[probe] lse: check_quantized_lse PASSED")
    except AssertionError as error:
        failures.append(f"lse: {error}")

    # An explicitly forced all-mask row states the empty-row contract on its own
    # (design doc 10.7): out == 0 and LSE == +inf, not the DSL Flex -inf.
    for row in args.mask_row:
        row_out = out[row]
        row_lse = lse[row]
        row_ok = bool((row_out == 0).all()) and bool(torch.isposinf(row_lse).all())
        print(
            f"[probe] mask_row={row}: out_all_zero={bool((row_out == 0).all())} "
            f"lse_posinf={int(torch.isposinf(row_lse).sum())}/{row_lse.numel()} "
            f"lse_neginf={int(torch.isneginf(row_lse).sum())}"
        )
        if not row_ok:
            failures.append(
                f"mask_row {row}: expected out 0 and LSE +inf, got out={row_out.tolist()} "
                f"lse={row_lse.tolist()}"
            )

    # The central gate claim: the L1P P-scale bytes the AIC consumed.
    kv_groups = KV_TILE // GROUP
    expected_tiles = golden["p_scale_l1"]
    masked_checked = 0
    masked_bad = 0
    if tuple(readback.shape) != tuple(expected_tiles.shape):
        failures.append(f"readback shape {tuple(readback.shape)} != {tuple(expected_tiles.shape)}")
    else:
        scale_mismatch = 0
        for tile in range(kv_tiles):
            count, lines = describe_scale_mismatches(
                readback[tile], expected_tiles[tile], golden["p_amax"][tile], kv_groups
            )
            scale_mismatch += count
            for line in lines:
                print(f"[probe] p scale tile {tile}:{line}")
        live_groups = (min(skv, KV_TILE) + GROUP - 1) // GROUP
        print(
            f"[probe] p scale: tiles={kv_tiles} bytes_per_tile={readback.shape[1]} "
            f"mismatch={scale_mismatch} live_groups_first_tile={live_groups}"
        )
        if scale_mismatch:
            failures.append(f"p scale: {scale_mismatch} byte mismatch")

        # A (row, group) whose 32 mask entries are all masked has P == 0, so its
        # E8M0 byte must be exactly E8M0_ONE in the golden AND on the device.
        # The byte-exact comparison above already implies it, but the M1 review
        # flagged that an explicit padded-group assertion was missing (it was
        # vacuous whenever skv >= 97), so state it on its own. This covers the
        # padded Q rows, the padded KV columns and the causally masked groups.
        mask_cpu = operands["mask"]
        for tile in range(kv_tiles):
            for row in range(Q_ROWS):
                for group in range(kv_groups):
                    cols = mask_cpu[tile][row, group * GROUP : (group + 1) * GROUP]
                    if not bool((cols == GATE_MASK_VALUE).all()):
                        continue
                    offset = l1_scale_offset_a(row, group, kv_groups)
                    masked_checked += 1
                    device_byte = int(readback[tile][offset])
                    golden_byte = int(expected_tiles[tile][offset])
                    if device_byte != E8M0_ONE or golden_byte != E8M0_ONE:
                        masked_bad += 1
                        if masked_bad <= 8:
                            print(
                                f"[probe] masked group tile={tile} row={row} group={group} "
                                f"offset={offset} golden={golden_byte} device={device_byte}"
                            )
        print(
            f"[probe] p scale: masked_groups_checked={masked_checked} masked_groups_bad={masked_bad}"
        )
        if masked_bad:
            failures.append(f"p scale: {masked_bad} masked group(s) are not E8M0_ONE")

    if args.dump:
        torch.save(
            dict(
                out=out,
                lse=lse,
                readback=readback,
                expected=expected,
                expected_lse=expected_lse,
                p_scale_dense=golden["p_scale_dense"],
                p_scale_l1=golden["p_scale_l1"],
                p_amax=golden["p_amax"],
                p_prob=golden["p_prob"],
                out_ambiguity=golden["out_ambiguity"],
                allowance_stats=allowance_stats,
                mask=operands["mask"],
            ),
            args.dump,
        )
        print(f"[probe] dumped to {args.dump}")

    status = "OK" if not failures else "FAILED"
    allowance_field = ""
    if allowance_stats is not None:
        allowance_field = (
            f" allowance=1 boundary_max={allowance_stats['boundary_max']:.3e}"
            f" envelope_max={allowance_stats['envelope_max']:.3e}"
        )
    print(
        f"MX_VERIFY_PROBE status={status} dqk={dqk} dv={dv} sq={sq} skv={skv} "
        f"causal={int(args.causal)} softcap={args.softcap} extreme={int(args.extreme)} "
        f"special={args.special} mask_rows={len(args.mask_row)} scale={scale!r} "
        f"seed={args.seed} kv_tiles={kv_tiles} "
        f"out_rms={metrics['rms']:.3e} out_max={metrics['max_abs']:.3e} "
        f"lse_max={lse_metrics['max_abs']:.3e} strict_out={int(strict_output_ok)}"
        f" masked_groups={masked_checked} masked_bad={masked_bad}"
        f"{allowance_field}"
    )
    for failure in failures:
        print(f"[probe] FAILURE {failure}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
