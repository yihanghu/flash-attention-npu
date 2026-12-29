# Copyright (c) 2026, Minghua Shen.

"""M1 native-MXFP8 spike probe (design doc 7.2).

Deliberately *not* a pytest module: run it directly, one case per process, on a
device that is free, wrapped in ``timeout -k 5 60s``::

    export ASCEND_RT_VISIBLE_DEVICES=7
    timeout -k 5 60s python tests/catlass_dsl/mx_spike_probe.py --dim 128

It builds one single-head CPU case with the independent golden
(``mxfp8_reference.make_case``), pads the operands to the tile-aligned shapes the
spike expects, runs ``flash_attn_npu_4_950.mx_spike_fwd`` and checks:

  * the FP32 output against the CPU golden at bfloat16 tolerance (the P
    quantization error is far above the FP32 tolerance, so the device result is
    narrowed first);
  * the FP32 LSE against the golden's independent log-sum-exp;
  * the device-written P scale bytes against a locally recomputed
    ``quantize_group32`` of the golden probabilities, which is what proves the
    dynamic per-32 E8M0 path (design doc 3.4) instead of the CATLASS all-ones
    ``pScale`` path;
  * the device-written P bytes, informationally.

Only the valid ``[sq, dv]`` region is compared; padded rows/columns must not
leak into it. Skv is kept <= 128 so the golden takes a single 128-wide KV block
and the comparison stays bit-for-bit meaningful.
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
    SCALE_NAMES,
    decode_sequences,
    error_metrics,
    make_case,
    quantize_group32,
    reference,
)
from tests.catlass_dsl.test_utils import check  # noqa: E402

import flash_attn_npu_4_950 as fa4  # noqa: E402

GROUP = 32
TILE_M = 128
TILE_N = 128
TILE_K = 64
MASK_VALUE = -3.0e38
E8M0_ONE = 127


def round_up(value, align):
    return (value + align - 1) // align * align


def padded_operands(case, sq, skv, dqk, dv):
    """Return the padded uint8/fp32 device operands plus the padded shapes."""
    sq_pad, skv_pad = round_up(sq, TILE_M), round_up(skv, TILE_N)
    dqk_pad, dv_pad = round_up(dqk, TILE_K), round_up(dv, TILE_N)

    q, k, v = (t.detach().cpu() for t in case["qkv"])
    qs, ks, vs = (case["kwargs"][name].detach().cpu() for name in SCALE_NAMES)
    # Single batch, single head, BSND.
    q, k, v = q[0, :, 0], k[0, :, 0], v[0, :, 0]
    qs, ks, vs = qs[0, :, 0], ks[0, :, 0], vs[0, :, 0]

    def pad_data(data, rows, cols, row_pad, col_pad):
        out = torch.zeros((row_pad, col_pad), dtype=torch.uint8)
        out[:rows, :cols] = data.view(torch.uint8)
        return out

    def pad_qk_scale(scale, rows, row_pad, groups):
        flat = scale.reshape(rows, -1)
        assert flat.shape[1] == groups, f"scale groups {flat.shape[1]} != {groups}"
        out = torch.full((row_pad, groups), E8M0_ONE, dtype=torch.uint8)
        out[:rows] = flat
        return out

    q_pad = pad_data(q, sq, dqk, sq_pad, dqk_pad)
    k_pad = pad_data(k, skv, dqk, skv_pad, dqk_pad)
    v_pad = pad_data(v, skv, dv, skv_pad, dv_pad)
    qs_pad = pad_qk_scale(qs, sq, sq_pad, dqk_pad // GROUP)
    ks_pad = pad_qk_scale(ks, skv, skv_pad, dqk_pad // GROUP)

    # V scale is [..., ceil(S / 64), Dv, 2]; the device wants the padded pair
    # and column extents, so the probe fills the padding with E8M0_ONE.
    vs_pad = torch.full((skv_pad // 64, dv_pad, 2), E8M0_ONE, dtype=torch.uint8)
    vs_pad[: vs.shape[0], : vs.shape[1]] = vs

    mask = torch.zeros((skv_pad,), dtype=torch.float32)
    mask[skv:] = MASK_VALUE

    return dict(
        q=q_pad,
        q_scale=qs_pad,
        k=k_pad,
        k_scale=ks_pad,
        v=v_pad,
        v_scale=vs_pad,
        mask=mask,
        shapes=(sq_pad, skv_pad, dqk_pad, dv_pad),
    )


def golden_probabilities(case, scale):
    """Recompute the golden P (and its E8M0 scales) exactly as ``_reference``."""
    ((qdec, kdec, _),) = decode_sequences(case)
    scores = (qdec[:, 0] @ kdec[:, 0].T) * scale
    rowmax = scores.amax(-1, keepdim=True)
    probabilities = torch.exp(scores - rowmax)
    encoded, pscale = quantize_group32(probabilities)
    return probabilities, encoded, pscale, rowmax.squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=128, help="Q/K head_dim")
    parser.add_argument("--dim-v", type=int, default=None, help="V head_dim (default: --dim)")
    parser.add_argument("--sq", type=int, default=128)
    parser.add_argument("--skv", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dump", default=None, help="write the tensors to this .pt file")
    args = parser.parse_args()

    dim, dim_v = args.dim, args.dim if args.dim_v is None else args.dim_v
    sq, skv = args.sq, args.skv
    assert skv <= 128, "the golden takes a single 128-wide KV block"
    scale = 128**-0.5
    device = torch.device(args.device)

    case = make_case(
        q_lengths=(sq,),
        k_lengths=(skv,),
        q_heads=1,
        kv_heads=1,
        dim=dim,
        dim_v=dim_v,
        seed=args.seed,
    )
    operands = padded_operands(case, sq, skv, dim, dim_v)
    sq_pad, skv_pad, dqk_pad, dv_pad = operands["shapes"]
    print(
        f"[probe] dim={dim} dim_v={dim_v} sq={sq} skv={skv} "
        f"padded=({sq_pad},{skv_pad},{dqk_pad},{dv_pad}) scale={scale!r}"
    )

    expected, expected_lse = reference(case, scale=scale)
    expected = expected.reshape(sq, dim_v)
    expected_lse = expected_lse.reshape(sq)
    probabilities, encoded, pscale, rowmax = golden_probabilities(case, scale)

    on_device = {
        name: operands[name].to(device).contiguous()
        for name in ("q", "q_scale", "k", "k_scale", "v", "v_scale", "mask")
    }
    out, lse, p, p_scale = fa4.mx_spike_fwd(
        on_device["q"],
        on_device["q_scale"],
        on_device["k"],
        on_device["k_scale"],
        on_device["v"],
        on_device["v_scale"],
        on_device["mask"],
        scale,
        sq,
        skv,
        dim,
        dim_v,
    )
    out, lse = out.cpu(), lse.cpu()
    p, p_scale = p.cpu(), p_scale.cpu()

    failures = []

    metrics = error_metrics(out, expected)
    print(f"[probe] output error metrics: {metrics}")
    try:
        check(out.to(torch.bfloat16), expected)
        print("[probe] output: bf16 mixed-tolerance check PASSED")
    except AssertionError as error:
        failures.append(f"output: {error}")

    lse_metrics = error_metrics(lse, expected_lse)
    print(f"[probe] lse error metrics: {lse_metrics}")
    lse_error = (lse.float() - expected_lse.float()).abs().max().item()
    if not (lse_error < 2e-4):
        failures.append(f"lse: max abs error {lse_error:.3e}")

    # Dynamic per-32 E8M0 P scale: the device bytes must equal the golden bytes
    # on the live groups, and every group that only covers masked-out KV columns
    # must be E8M0_ONE (that is the padding contract of mx_layout.hpp). Padded
    # rows are never read back, so their scale bytes are only reported.
    live_groups = (skv + GROUP - 1) // GROUP
    device_scale = p_scale[:sq, :live_groups]
    scale_mismatch = int((device_scale != pscale).sum())
    padded_groups_ok = bool((p_scale[:sq, live_groups:] == E8M0_ONE).all())
    print(
        f"[probe] p scale: live_groups={live_groups} mismatch={scale_mismatch} "
        f"padded_groups_all_127={padded_groups_ok} shape={tuple(p_scale.shape)}"
    )
    if scale_mismatch or not padded_groups_ok:
        failures.append(
            f"p scale: mismatch={scale_mismatch} padded_groups_all_127={padded_groups_ok}"
        )

    device_p = p[:sq, :skv]
    p_mismatch = int((device_p != encoded.view(torch.uint8)).sum())
    p_max_abs = float((device_p.view(torch.float8_e4m3fn).float() - encoded.float()).abs().max())
    print(f"[probe] p bytes: mismatch={p_mismatch}/{device_p.numel()} max_abs={p_max_abs:.3e}")

    if args.dump:
        torch.save(
            dict(
                out=out,
                lse=lse,
                expected=expected,
                expected_lse=expected_lse,
                p=p,
                p_scale=p_scale,
                golden_p=encoded,
                golden_p_scale=pscale,
                probabilities=probabilities,
                rowmax=rowmax,
            ),
            args.dump,
        )
        print(f"[probe] dumped to {args.dump}")

    status = "OK" if not failures else "FAILED"
    print(
        f"MX_SPIKE_PROBE status={status} dim={dim} dim_v={dim_v} sq={sq} skv={skv} "
        f"out_rms={metrics['rms']:.3e} out_max={metrics['max_abs']:.3e} lse_max={lse_error:.3e} "
        f"p_scale_mismatch={scale_mismatch} p_bytes_mismatch={p_mismatch}"
    )
    for failure in failures:
        print(f"[probe] FAILURE {failure}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
