# Copyright (c) 2026, Minghua Shen.

"""Independent CPU MXFP8 inputs and online-attention oracle (tests only).

No production quantizer, layout adapter, or kernel helper is imported here.
The probability oracle uses float64 exponent selection and PyTorch's CPU RNE
FP8 conversion, independently of the device bit-manipulation implementation.
"""

from functools import wraps
import torch

from flash_attn_npu_4.catlass_dsl import BlockScales
from .golden import cached_golden

SCALE_NAMES = ("q_descale", "k_descale", "v_descale")


def _e4m3_positive_grid():
    """Sorted positive E4M3FN magnitudes, zero included.

    Subnormals are ``2**-9 * k`` for k = 1..7 and normals ``2**e * (1 + m / 8)``
    for e in -6..8 and m in 0..7, capped at the largest finite value 448.
    """
    values = {0.0}
    for mantissa in range(1, 8):
        values.add(2.0**-9 * mantissa)
    for exponent in range(-6, 9):
        for mantissa in range(8):
            value = 2.0**exponent * (1 + mantissa / 8)
            if value <= 448.0:
                values.add(value)
    return torch.tensor(sorted(values), dtype=torch.float64)


_E4M3_GRID = _e4m3_positive_grid()
# RNE tie points between neighbouring representable magnitudes, and the distance
# a value moves when it rounds to the other neighbour.
_E4M3_TIES = (_E4M3_GRID[1:] + _E4M3_GRID[:-1]) / 2
_E4M3_STEPS = _E4M3_GRID[1:] - _E4M3_GRID[:-1]


def fp8_rounding_ambiguity(x, boundary_rel=1e-6):
    """Per-element E4M3FN round-to-nearest-even boundary ambiguity of ``x``.

    ``x`` is the already scaled value the FP8 narrowing consumes. An input that
    sits within ``boundary_rel`` (relative to the tie point) of a rounding
    boundary may legitimately round to either neighbour, because the device
    computes its own FP32 probabilities and may differ from this oracle in the
    last bits. The returned tensor holds the distance between the two
    neighbouring representable magnitudes for such an element and 0 otherwise,
    so it is a property of the data, never a blanket tolerance.

    ``boundary_rel = 1e-6`` is about 8 FP32 ulps (2**-23 = 1.19e-7), which
    covers a different cube accumulation order plus a one-ulp ``exp``.
    """
    values = x.detach().cpu().double().abs().reshape(-1)
    position = torch.searchsorted(_E4M3_TIES, values)
    low = (position - 1).clamp(min=0)
    high = position.clamp(max=_E4M3_TIES.numel() - 1)
    distance_low = (values - _E4M3_TIES[low]).abs()
    distance_high = (values - _E4M3_TIES[high]).abs()
    use_low = distance_low <= distance_high
    nearest = torch.where(use_low, low, high)
    distance = torch.where(use_low, distance_low, distance_high)
    tie = _E4M3_TIES[nearest]
    step = _E4M3_STEPS[nearest]
    flagged = distance <= boundary_rel * tie
    return torch.where(flagged, step, torch.zeros_like(step)).reshape(x.shape)


def quantize_group32(
    values,
    axis=-1,
    *,
    flush_denormal_amax=False,
    return_ambiguity=False,
    boundary_rel=1e-6,
):
    """Return E4M3FN values and one E8M0 byte per last-axis group32.

    Values retain their original shape; scales have the moved-axis shape with
    the last extent replaced by ceil(length / 32). Input must be finite.

    ``flush_denormal_amax`` models the device AIV ``ReduceMax``, which flushes
    FP32 denormals to zero: a group whose largest magnitude is denormal then
    measures amax == 0 and gets exponent 0 (byte 127) instead of the clamped
    -127 (byte 0). Both bytes are numerically inert, because the FP8 data of
    such a group rounds to zero either way; only the byte differs. Pass it only
    for the device-side P quantization, never for the host Q/K/V quantizer,
    which has no device reduction in its path.

    ``return_ambiguity`` additionally returns, per element and in the decoded
    (already multiplied) domain, ``fp8_rounding_ambiguity`` of the value fed to
    the FP8 narrowing.
    """
    values = values.detach().cpu().float().movedim(axis, -1)
    if not torch.isfinite(values).all():
        raise ValueError("the test input quantizer requires finite values")
    length = values.shape[-1]
    groups = (length + 31) // 32
    padded = torch.zeros((*values.shape[:-1], groups * 32), dtype=torch.float32)
    padded[..., :length] = values
    grouped = padded.reshape(*values.shape[:-1], groups, 32)
    amax = grouped.abs().amax(-1)
    if flush_denormal_amax:
        tiny = torch.finfo(torch.float32).tiny
        amax = torch.where(amax < tiny, torch.zeros_like(amax), amax)
    # float64 avoids underflow in amax/448 and erroneous log2 threshold rounding.
    exponent = torch.ceil(torch.log2(amax.double() / 448.0)).clamp(-127, 127)
    exponent = torch.where(amax == 0, 0, exponent).to(torch.int32)
    multiplier = torch.ldexp(torch.ones_like(amax, dtype=torch.float64), exponent)
    rounded = (grouped.double() / multiplier[..., None]).clamp(-448, 448).float()
    encoded = rounded.to(torch.float8_e4m3fn).reshape(*values.shape[:-1], groups * 32)
    encoded = encoded[..., :length].movedim(-1, axis).contiguous()
    scale = (exponent + 127).byte()
    if not return_ambiguity:
        return encoded, scale
    delta = fp8_rounding_ambiguity(rounded, boundary_rel) * multiplier[..., None]
    delta = delta.reshape(*values.shape[:-1], groups * 32)[..., :length]
    return encoded, scale, delta.movedim(-1, axis).contiguous()


def decode_scale(scale):
    raw = scale.detach().cpu().view(torch.uint8)
    if (raw == 255).any():
        raise ValueError("E8M0 255 is invalid input")
    return torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw.int() - 127)


def quantize_qk(values):
    """Quantize Q/K and return native head-major scales ``[..., ceil(D/64), 2]``.

    The group axis is padded to an even length with E8M0_ONE so a head_dim that
    is not 64-aligned still yields whole scale group pairs, matching the padded
    zero data and the ``127`` bytes the kernels write for all-zero groups.
    """
    q8, scale = quantize_group32(values)
    groups = scale.shape[-1]
    pairs = (groups + 1) // 2
    if pairs * 2 != groups:
        pad = torch.full((*scale.shape[:-1], pairs * 2 - groups), 127, dtype=scale.dtype)
        scale = torch.cat([scale, pad], dim=-1)
    return q8, scale.reshape(*scale.shape[:-1], pairs, 2)


def quantize_v(sequence):
    """Quantize one [S,H,Dv] sequence; V scale groups restart at S=0."""
    length, heads, dim = sequence.shape
    extent = (length + 63) // 64
    padded = torch.zeros((extent * 64, heads, dim), dtype=torch.float32)
    padded[:length] = sequence
    encoded, scales = quantize_group32(padded, axis=0)
    scales = scales.reshape(heads, dim, extent, 2).permute(2, 0, 1, 3).contiguous()
    return encoded[:length].contiguous(), scales


def make_case(
    *,
    q_lengths=(17, 17),
    k_lengths=(23, 23),
    q_heads=4,
    kv_heads=2,
    q_packed=False,
    k_packed=False,
    layout="BSND",
    seed=42,
    v_scale_capacity=None,
    native_scales=False,
    dim=128,
    dim_v=None,
):
    """Build CPU inputs; fixed sides require equal lengths across the batch.

    ``dim`` is the Q/K head_dim and ``dim_v`` the value head_dim (defaults to
    ``dim``). Both may be any positive size: the quantizers pad to whole scale
    groups, and ``quantize_qk`` pads the group axis to whole group pairs.
    """
    if len(q_lengths) != len(k_lengths):
        raise ValueError("Q/K lengths describe different batches")
    if not q_packed and len(set(q_lengths)) > 1:
        raise ValueError("fixed Q requires uniform lengths")
    if not k_packed and len(set(k_lengths)) > 1:
        raise ValueError("fixed KV requires uniform lengths")
    if dim < 1 or (dim_v is not None and dim_v < 1):
        raise ValueError("head dimensions must be positive")
    dim_v = dim if dim_v is None else dim_v
    rng = torch.Generator().manual_seed(seed)

    def random_values(length, heads, width):
        groups = (width + 31) // 32
        data = torch.randn((length, heads, width), generator=rng) * 0.2
        # Unequal adjacent group scales expose accidental per-head scaling.
        powers = torch.randint(-2, 3, (length, heads, groups), generator=rng)
        return torch.ldexp(data, powers.repeat_interleave(32, -1)[..., :width])

    q_parts, k_parts, v_parts, qs_parts, ks_parts, vs_parts = [], [], [], [], [], []
    for qn, kn in zip(q_lengths, k_lengths):
        q, qs = quantize_qk(random_values(qn, q_heads, dim))
        k, ks = quantize_qk(random_values(kn, kv_heads, dim))
        v, vs = quantize_v(random_values(kn, kv_heads, dim_v))
        for parts, value in zip(
            (q_parts, k_parts, v_parts, qs_parts, ks_parts, vs_parts), (q, k, v, qs, ks, vs)
        ):
            parts.append(value)

    def combine(parts, packed, trailing, dtype):
        if parts:
            # CPU cat/stack do not implement every float8 operation.
            raw = [p.view(torch.uint8) if p.dtype == torch.float8_e4m3fn else p for p in parts]
            result = torch.cat(raw) if packed else torch.stack(raw)
            result = result.view(dtype)
        else:
            result = torch.empty(((0,) if packed else (0, 0)) + trailing, dtype=dtype)
        if not packed and layout == "BNSD":
            result = result.transpose(1, 2).contiguous()
        return result

    pairs = (((dim + 31) // 32) + 1) // 2
    q = combine(q_parts, q_packed, (q_heads, dim), torch.float8_e4m3fn)
    k = combine(k_parts, k_packed, (kv_heads, dim), torch.float8_e4m3fn)
    v = combine(v_parts, k_packed, (kv_heads, dim_v), torch.float8_e4m3fn)
    qs = combine(qs_parts, q_packed, (q_heads, pairs, 2), torch.uint8)
    ks = combine(ks_parts, k_packed, (kv_heads, pairs, 2), torch.uint8)
    vs = combine(vs_parts, k_packed, (kv_heads, dim_v, 2), torch.uint8)
    if k_packed and v_scale_capacity is not None:
        if v_scale_capacity < vs.shape[0]:
            raise ValueError("requested V scale capacity is too small")
        capacity = torch.full((v_scale_capacity, kv_heads, dim_v, 2), 255, dtype=torch.uint8)
        capacity[: vs.shape[0]] = vs
        vs = capacity  # Poison unused capacity; it must never be read.
    kwargs = dict(zip(SCALE_NAMES, (qs, ks, vs)))
    if native_scales:
        kwargs = {name: value.view(torch.float8_e8m0fnu) for name, value in kwargs.items()}
    for name, lengths, packed in (
        ("cu_seqlens_q", q_lengths, q_packed),
        ("cu_seqlens_k", k_lengths, k_packed),
    ):
        if packed:
            kwargs[name] = torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32
            )
    kwargs.update(max_seqlen_q=max(q_lengths, default=0), max_seqlen_k=max(k_lengths, default=0))
    return dict(
        qkv=(q, k, v),
        kwargs=kwargs,
        q_lengths=tuple(q_lengths),
        k_lengths=tuple(k_lengths),
        layout=layout,
    )


def to_device(case, device):
    options = {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in case["kwargs"].items()
        if name not in SCALE_NAMES
    }
    options["scales"] = BlockScales(*(case["kwargs"][name].to(device) for name in SCALE_NAMES))
    return tuple(t.to(device) for t in case["qkv"]), options


def decode_sequences(case):
    q, k, v = (t.detach().cpu() for t in case["qkv"])
    qs, ks, vs = (case["kwargs"][name].detach().cpu() for name in SCALE_NAMES)
    qoff = koff = soff = 0
    decoded = []
    for b, (qn, kn) in enumerate(zip(case["q_lengths"], case["k_lengths"])):
        # Scale and input ranks differ, so use the corresponding Q/K layout.
        qpart = q[qoff : qoff + qn] if q.ndim == 3 else q[b]
        kpart = k[koff : koff + kn] if k.ndim == 3 else k[b]
        vpart = v[koff : koff + kn] if v.ndim == 3 else v[b]
        qsp = qs[qoff : qoff + qn] if q.ndim == 3 else qs[b]
        ksp = ks[koff : koff + kn] if k.ndim == 3 else ks[b]
        vsp = vs[soff : soff + (kn + 63) // 64] if k.ndim == 3 else vs[b]
        if case["layout"] == "BNSD":
            if q.ndim == 4:
                qpart, qsp = qpart.transpose(0, 1), qsp.transpose(0, 1)
            if k.ndim == 4:
                kpart, vpart, ksp, vsp = (t.transpose(0, 1) for t in (kpart, vpart, ksp, vsp))
        qdecoded = (
            qpart.float()
            * decode_scale(qsp).flatten(-2).repeat_interleave(32, -1)[..., : qpart.shape[-1]]
        )
        kdecoded = (
            kpart.float()
            * decode_scale(ksp).flatten(-2).repeat_interleave(32, -1)[..., : kpart.shape[-1]]
        )
        vscale = decode_scale(vsp).permute(0, 3, 1, 2).flatten(0, 1).repeat_interleave(32, 0)[:kn]
        decoded.append((qdecoded, kdecoded, vpart.float() * vscale))
        qoff += qn
        koff += kn
        soff += (kn + 63) // 64
    return decoded


def decoded_inputs(case, dtype=torch.bfloat16):
    sequences = decode_sequences(case)
    values = []
    for i, original in enumerate(case["qkv"]):
        parts = [s[i] for s in sequences]
        if not parts:
            values.append(torch.empty_like(original, dtype=dtype))
            continue
        value = torch.cat(parts) if original.ndim == 3 else torch.stack(parts)
        if original.ndim == 4 and case["layout"] == "BNSD":
            value = value.transpose(1, 2)
        values.append(value.to(dtype).contiguous())
    return tuple(values)


def _reference(
    case,
    *,
    scale=None,
    score_mod=None,
    mask_mod=None,
    causal=False,
    window_size=(None, None),
    softcap=0.0,
    sparse=None,
    aux=(),
    scalars=(),
    quantize_p=True,
    query_rows=None,
    normalize_quantized=False,
    q_tile=128,
    kv_tile=128,
    zero_denominator_lse=-torch.inf,
):
    """CPU online golden; sparse lists use the existing partial-then-full order.

    Optional query_rows is a list of local row-index lists, one per sequence.
    Unchecked rows remain NaN, allowing large benchmark cases to sample rows.
    normalize_quantized also accumulates the decoded P8 row sum for output
    normalization. LSE stays an independent, unquantized score reference.

    ``q_tile`` / ``kv_tile`` are the online-softmax block shapes. They default to
    the 128-wide production shape, so every existing caller is unaffected; the
    M2-0 gate kernel walks 256-wide KV tiles and passes ``kv_tile=256``.

    ``zero_denominator_lse`` is the LSE written for a row whose softmax
    denominator is exactly 0, i.e. a row with no visible key. It defaults to
    ``-inf``, which is what the DSL Flex MX reference emits; the native C++ MX
    kernel writes ``+inf`` instead (design doc 10.7), so the native-MX target
    passes ``zero_denominator_lse=torch.inf``.
    """
    original_q = case["qkv"][0]
    original_v = case["qkv"][2]
    # The output keeps Q's leading axes but the value head_dim, which may differ
    # from the Q/K head_dim.
    result = torch.full(
        (*original_q.shape[:-1], original_v.shape[-1]), float("nan"), dtype=torch.float32
    )
    hq = (
        original_q.shape[-2]
        if original_q.ndim == 3 or case["layout"] == "BSND"
        else original_q.shape[1]
    )
    lshape = (
        (hq, original_q.shape[0])
        if original_q.ndim == 3
        else (original_q.shape[0], hq, original_q.shape[1 if case["layout"] == "BSND" else 2])
    )
    lse = torch.full(lshape, float("nan"), dtype=torch.float32)
    scale = 128**-0.5 if scale is None else scale
    qoff = koff = 0
    for b, (q, k, v) in enumerate(decode_sequences(case)):
        qn, kn, kh = q.shape[0], k.shape[0], k.shape[1]
        info = (
            qn,
            kn,
            qoff if original_q.ndim == 3 else 0,
            koff if case["qkv"][1].ndim == 3 else 0,
        )
        selected = list(range(qn)) if query_rows is None else list(query_rows[b])
        for qb in sorted({row // q_tile for row in selected}):
            rows = torch.tensor([row for row in selected if row // q_tile == qb], dtype=torch.long)
            for h in range(hq):
                kvh = h // (hq // kh)
                m = torch.full((len(rows),), -torch.inf)
                denominator = torch.zeros(len(rows))
                quantized_denominator = torch.zeros(len(rows))
                accum = torch.zeros((len(rows), v.shape[-1]))
                blocks = [
                    (kb, mask_mod is None and not causal and window_size == (None, None))
                    for kb in range((kn + kv_tile - 1) // kv_tile)
                ]
                if sparse is not None:
                    blocks = []
                    for full, counts, indices in (
                        (False, sparse.mask_block_cnt, sparse.mask_block_idx),
                        (True, sparse.full_block_cnt, sparse.full_block_idx),
                    ):
                        if counts is None:
                            continue
                        bi, hi = b % counts.shape[0], h % counts.shape[1]
                        blocks += [
                            (int(kb), full) for kb in indices[bi, hi, qb, : int(counts[bi, hi, qb])]
                        ]
                for kb, full in blocks:
                    start, end = kb * kv_tile, min(kn, (kb + 1) * kv_tile)
                    keys = torch.arange(start, end)
                    scores = (q[rows, h] @ k[start:end, kvh].T) * scale
                    if softcap:
                        scores = softcap * torch.tanh(scores / softcap)
                    if score_mod is not None:
                        scores = score_mod(
                            scores, b, h, rows[:, None], keys[None, :], info, aux, scalars
                        )
                    if not full:
                        center = rows[:, None] + kn - qn
                        if mask_mod is not None:
                            visible = mask_mod(
                                b, h, rows[:, None], keys[None, :], info, aux, scalars
                            )
                        else:
                            left, right = window_size
                            if left is not None and right is not None and left < 0 and right < 0:
                                left = right = None
                            if causal:
                                right = 0
                            visible = torch.ones_like(scores, dtype=torch.bool)
                            if left is not None:
                                visible &= keys[None, :] >= center - left
                            if right is not None:
                                visible &= keys[None, :] <= center + right
                        scores = torch.where(visible, scores, -torch.inf)
                    updated_m = torch.maximum(m, scores.amax(-1))
                    empty = torch.isneginf(updated_m)
                    alpha = torch.exp(torch.where(empty, 0.0, m - updated_m))
                    p = torch.exp(
                        torch.where(empty[:, None], -torch.inf, scores - updated_m[:, None])
                    )
                    denominator = alpha * denominator + p.sum(-1)
                    pv = p
                    if quantize_p:
                        invalid_row = ~torch.isfinite(p).all(-1, keepdim=True)
                        encoded, pscale = quantize_group32(torch.where(torch.isfinite(p), p, 0.0))
                        pv = (
                            encoded.float()
                            * decode_scale(pscale).repeat_interleave(32, -1)[..., : p.shape[-1]]
                        )
                        pv = torch.where(invalid_row, torch.nan, pv)
                    accum = alpha[:, None] * accum + pv @ v[start:end, kvh]
                    quantized_denominator = alpha * quantized_denominator + pv.sum(-1)
                    m = updated_m
                empty = denominator == 0
                output_denominator = quantized_denominator if normalize_quantized else denominator
                out = torch.where(empty[:, None], 0.0, accum / output_denominator[:, None])
                logsum = torch.where(empty, zero_denominator_lse, m + denominator.log())
                if original_q.ndim == 3:
                    result[qoff + rows, h] = out
                    lse[h, qoff + rows] = logsum
                elif case["layout"] == "BNSD":
                    result[b, h, rows] = out
                    lse[b, h, rows] = logsum
                else:
                    result[b, rows, h] = out
                    lse[b, h, rows] = logsum
        qoff += qn
        koff += kn
    return result, lse


@wraps(_reference)
def reference(case, **kwargs):
    callbacks = {kind: kwargs.get(kind + "_mod") for kind in ("score", "mask")}
    options = {
        name: value for name, value in kwargs.items() if name not in ("score_mod", "mask_mod")
    }
    return cached_golden(
        "catlass_dsl.mxfp8",
        ("out", "lse"),
        lambda: _reference(case, **kwargs),
        inputs=(case, options),
        callbacks=callbacks,
        source_files=(__file__,),
    )


def check_quantized_lse(actual, expected):
    """Compare the FP32 log-sum-exp independently of P quantization."""
    torch.testing.assert_close(
        actual.float(), expected.float(), atol=2e-5, rtol=2e-6, equal_nan=False
    )


# ─── M2-0 gate kernel oracle (design doc 10.3) ──────────────────────────────
#
# Independent of the device implementation: the group exponent is selected in
# float64 from the FP32 probabilities and the FP8 narrowing goes through
# PyTorch's CPU RNE conversion, exactly like quantize_group32 above. Nothing
# here imports a production quantizer, layout adapter or kernel helper.

GATE_MASK_VALUE = -3.0e38
# The gate kernel's initial running row max (FaMx::kRowMaxInit). It is far below
# any live score and far above GATE_MASK_VALUE, so a row that never sees a live
# KV column keeps p == 0 and a row that becomes live later rescales by exactly 0.
GATE_ROW_MAX_INIT = -1.0e30


def l1_scale_offset_a(row, group, groups):
    """Byte offset of (row, group) inside an A-side L1 zZ scale tile.

    Same formula as ``FaMx::L1ScaleOffsetA`` in mx_layout.hpp, restated here so
    the oracle does not depend on a production header.
    """
    return (
        (row % 16) * 2
        + (group % 2)
        + (row // 16) * (((groups + 1) // 2) * 2) * 16
        + (group // 2) * 32
    )


def pack_l1_scale_a(values):
    """Scatter a dense [rows, groups] E8M0 tile into L1 zZ byte order."""
    rows, groups = values.shape
    total = rows * groups
    tile = torch.zeros(total, dtype=torch.uint8)
    seen = torch.zeros(total, dtype=torch.bool)
    for row in range(rows):
        for group in range(groups):
            offset = l1_scale_offset_a(row, group, groups)
            if not (0 <= offset < total) or seen[offset]:
                raise AssertionError(f"zZ scale tile is not injective at row={row} group={group}")
            seen[offset] = True
            tile[offset] = values[row, group]
    if not bool(seen.all()):
        raise AssertionError("zZ scale tile must be dense when both axes are block aligned")
    return tile


def gate_reference(
    q,
    q_scale,
    k,
    k_scale,
    v,
    v_scale,
    mask,
    *,
    softmax_scale,
    softcap=0.0,
    sq,
    skv,
    dqk,
    dv,
    q_rows=128,
    kv_tile=256,
    scores_in_float64=False,
    boundary_rel=1e-6,
    zero_denominator_lse=-torch.inf,
):
    """CPU golden of the M2-0 gate kernel, including the per-tile L1P P scale.

    Inputs are the already padded operands the kernel walks:

      q       [q_rows, dqkPad]              fp8 bits (uint8)
      q_scale [q_rows, RoundUp(kGroups,2)]  E8M0
      k       [kvTiles * kv_tile, dqkPad]   fp8 bits
      k_scale [kvTiles * kv_tile, RoundUp(kGroups,2)] E8M0
      v       [kvTiles * kv_tile, dvPad]    fp8 bits
      v_scale [kvTiles * kv_tile // 64, dvPad, 2]     E8M0
      mask    [kvTiles, q_rows, kv_tile]    fp32, 0 keep / GATE_MASK_VALUE masked

    Returns the FP32 output / LSE over the padded tile plus, per KV tile, the
    expected P-scale bytes both densely and in L1 zZ order.

    ``scores_in_float64`` accumulates the QK products in float64 and rounds once
    instead of using the FP32 BLAS order. The device cube accumulates in FP32 in
    its own order, so both are equally valid references and their difference is
    the score-ordering envelope of the oracle itself.

    ``boundary_rel`` selects the FP8 rounding-boundary ambiguity accumulated into
    ``out_ambiguity`` (see :func:`fp8_rounding_ambiguity`).

    ``zero_denominator_lse`` is the LSE written for a row whose denominator is
    exactly 0 (no visible key). It defaults to ``-inf``; the M2-0 gate kernel now
    writes ``+inf`` (design doc 10.7), so its callers pass
    ``zero_denominator_lse=torch.inf``.
    """
    assert q.shape[0] == q_rows, "the gate kernel pads Q to q_rows"
    dqk_pad = q.shape[1]
    kv_rows = k.shape[0]
    dv_pad = v.shape[1]
    assert kv_rows % kv_tile == 0, "the gate kernel only walks full KV tiles"
    assert dqk_pad % 64 == 0, "the MX K axis is 64-aligned"
    kv_tiles = kv_rows // kv_tile
    kv_groups = kv_tile // 32
    assert mask.shape == (kv_tiles, q_rows, kv_tile), mask.shape
    assert 1 <= sq <= q_rows and 1 <= skv <= kv_rows
    assert 1 <= dqk <= dqk_pad and 1 <= dv <= dv_pad

    def decode_rows(data, scale):
        values = data.view(torch.float8_e4m3fn).float()
        factors = decode_scale(scale).repeat_interleave(32, -1)[:, : data.shape[1]]
        return values * factors

    qv = decode_rows(q, q_scale)
    kv_all = decode_rows(k, k_scale)
    row_pair = torch.arange(kv_rows) // 64
    row_sub = (torch.arange(kv_rows) // 32) % 2
    vv_all = v.view(torch.float8_e4m3fn).float() * decode_scale(v_scale)[row_pair, :, row_sub]

    # The device's order: scale -> softcap -> additive mask, then rowmax.
    running_max = torch.full((q_rows,), GATE_ROW_MAX_INIT, dtype=torch.float32)
    denominator = torch.zeros(q_rows, dtype=torch.float32)
    accum = torch.zeros((q_rows, dv_pad), dtype=torch.float32)
    ambiguity = torch.zeros((q_rows, dv_pad), dtype=torch.float64)
    dense_scales, packed_scales, amaxes, probabilities_all = [], [], [], []

    for tile in range(kv_tiles):
        lo, hi = tile * kv_tile, (tile + 1) * kv_tile
        if scores_in_float64:
            scores = ((qv.double() @ kv_all[lo:hi].double().T) * softmax_scale).float()
        else:
            scores = (qv @ kv_all[lo:hi].T) * softmax_scale
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        scores = scores + mask[tile]

        tile_max = scores.amax(-1)
        updated = torch.maximum(running_max, tile_max)
        alpha = torch.exp(running_max - updated)
        probabilities = torch.exp(scores - updated[:, None])
        denominator = alpha * denominator + probabilities.sum(-1)

        encoded, p_scale, p_delta = quantize_group32(
            probabilities,
            flush_denormal_amax=True,
            return_ambiguity=True,
            boundary_rel=boundary_rel,
        )
        decoded = encoded.float() * decode_scale(p_scale).repeat_interleave(32, -1)
        accum = alpha[:, None] * accum + decoded @ vv_all[lo:hi]
        # The reference's own uncertainty, accumulated exactly like the output.
        ambiguity = alpha[:, None] * ambiguity + p_delta @ vv_all[lo:hi].abs().double()
        running_max = updated

        dense_scales.append(p_scale)
        packed_scales.append(pack_l1_scale_a(p_scale))
        amaxes.append(probabilities.abs().reshape(q_rows, kv_groups, 32).amax(-1))
        probabilities_all.append(probabilities)

    # safeL = max(l, 1): a row that never saw a live column divides by 1 and
    # keeps out = 0. A live row always has l >= 1, because the tile holding the
    # global row max contributes exp(0) = 1 and no later tile rescales it.
    safe_denominator = torch.clamp(denominator, min=1.0)
    out = accum / safe_denominator[:, None]
    lse = torch.where(
        denominator > 0, running_max + torch.log(safe_denominator), zero_denominator_lse
    )
    return dict(
        out=out,
        lse=lse,
        denominator=denominator,
        running_max=running_max,
        p_scale_dense=torch.stack(dense_scales),
        p_scale_l1=torch.stack(packed_scales),
        p_amax=torch.stack(amaxes),
        p_prob=torch.stack(probabilities_all),
        out_ambiguity=ambiguity / safe_denominator.double()[:, None],
    )


def error_metrics(actual, expected):
    actual, expected = actual.detach().cpu().float(), expected.detach().cpu().float()
    finite = torch.isfinite(expected)
    error = (actual[finite] - expected[finite]).abs()
    return dict(
        elements=int(error.numel()),
        rms=float(error.square().mean().sqrt()) if error.numel() else 0.0,
        max_abs=float(error.max()) if error.numel() else 0.0,
        p50_abs=float(error.quantile(0.5)) if error.numel() else 0.0,
        p99_abs=float(error.quantile(0.99)) if error.numel() else 0.0,
    )
