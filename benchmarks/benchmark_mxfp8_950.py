#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Native MXFP8 forward benchmark on Ascend 950 (FA3/FA4).

Compares, on identical shapes and data generation:

* ``bf16``  - C++ native BF16 forward (main baseline)
* ``mx``    - C++ native MXFP8 forward (E4M3FN Q/K/V + E8M0 group32 scales)
* ``fp8``   - C++ native tensorwise FP8 forward (E4M3FN Q/K/V + FP32 descales,
  head_dim=128 only where the tensorwise path supports the shape)
* ``dsl``   - FA4 DSL Flex MXFP8 forward (reference only; dense BSND/TND,
  head_dim=128, no paged KV cache)

Each call is measured with warmup iterations followed by repeated single-call
samples. ``wall_ms`` is the end-to-end latency including Python dispatch,
launch and synchronisation; ``device_ms`` is ``torch.npu.Event`` elapsed time
around the call (device kernel work). Medians and minima are reported.

Attention FLOPs follow the usual formula
``4 * B * Hq * Sq * Sk * D`` (QK^T and PV, Dq = Dv = D), halved when causal
is set (triangular visible region). Throughput is reported both from wall and
event latency. This is an end-to-end shape grid, not a kernel-only profile.

Suites:
  prefill      dense BSND prefill grid (D=128/192/256/512, causal/non-causal)
  decode       paged-KV decode grid (Sk=4096/16384, page 128/256, splits auto/1,
               plus D=192/256/512)
  fd           FlashDecode shapes (FA3 paged+TND q<=16 kv>=1024; FA4 FD)
  gqa          GQA/MQA, TND, BNSD representative shapes
  memory       peak memory accounting (theoretical vs measured)
  startup      fresh-process import/first-call latency, metadata overhead

Usage (from the repository root, on an idle Ascend 950):
  python benchmarks/benchmark_mxfp8_950.py --suite prefill \\
      --out-dir /home/hyh/reports/fa-m4/perf
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch_npu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flash_attn_npu_3 as fa3  # noqa: E402
import flash_attn_npu_4 as fa4  # noqa: E402
from flash_attn_npu_common import BlockScales, TensorwiseScales  # noqa: E402

MX_SCALE_ONE = 127


@dataclass
class Case:
    case_id: str
    suite: str
    kind: str  # dense | paged | tnd | tnd_paged
    B: int
    Sq: int
    Sk: int
    Hq: int
    Hkv: int
    D: int
    causal: bool = False
    layout: str = "BSND"
    page_size: int = 0
    num_splits: int = 0
    q_lens: tuple = field(default_factory=tuple)
    k_lens: tuple = field(default_factory=tuple)
    metadata: bool = False
    note: str = ""

    def shape_desc(self) -> str:
        parts = [
            f"B={self.B}",
            f"Sq={self.Sq}",
            f"Sk={self.Sk}",
            f"Hq={self.Hq}",
            f"Hkv={self.Hkv}",
            f"D={self.D}",
            f"causal={int(self.causal)}",
        ]
        if self.kind in ("paged", "tnd_paged"):
            parts.append(f"page={self.page_size}")
            parts.append(f"splits={self.num_splits}")
        if self.kind in ("tnd", "tnd_paged"):
            parts.append(f"q_lens={list(self.q_lens)}")
            parts.append(f"k_lens={list(self.k_lens)}")
        if self.layout != "BSND":
            parts.append(f"layout={self.layout}")
        if self.metadata:
            parts.append("metadata=1")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Suites / shape definitions
# ---------------------------------------------------------------------------


def prefill_cases() -> list[Case]:
    out = []
    for B in (1, 4):
        for causal in (False, True):
            out.append(
                Case(
                    case_id=f"prefill_b{B}_s4096_d128_{'causal' if causal else 'noncausal'}",
                    suite="prefill",
                    kind="dense",
                    B=B,
                    Sq=4096,
                    Sk=4096,
                    Hq=32,
                    Hkv=8,
                    D=128,
                    causal=causal,
                )
            )
    for D in (192, 256, 512):
        out.append(
            Case(
                case_id=f"prefill_b1_s4096_d{D}_causal",
                suite="prefill",
                kind="dense",
                B=1,
                Sq=4096,
                Sk=4096,
                Hq=32,
                Hkv=8,
                D=D,
                causal=True,
            )
        )
    return out


def decode_cases() -> list[Case]:
    out = []
    for Sk in (4096, 16384):
        for page in (128, 256):
            for ns in (0, 1):
                out.append(
                    Case(
                        case_id=f"decode_paged_sk{Sk}_pg{page}_ns{ns}",
                        suite="decode",
                        kind="paged",
                        B=1,
                        Sq=1,
                        Sk=Sk,
                        Hq=32,
                        Hkv=8,
                        D=128,
                        page_size=page,
                        num_splits=ns,
                    )
                )
    for D in (192, 256, 512):
        out.append(
            Case(
                case_id=f"decode_paged_sk4096_d{D}_pg128_ns0",
                suite="decode",
                kind="paged",
                B=1,
                Sq=1,
                Sk=4096,
                Hq=32,
                Hkv=8,
                D=D,
                page_size=128,
                num_splits=0,
            )
        )
    return out


def fd_cases() -> list[Case]:
    out = []
    # FA3 FlashDecode eligibility: paged KV + packed TND Q, q_len <= 16, kv >= 1024.
    for ns in (0, 4):
        out.append(
            Case(
                case_id=f"fd_tnd_paged_q16_sk4096_ns{ns}",
                suite="fd",
                kind="tnd_paged",
                B=1,
                Sq=16,
                Sk=4096,
                Hq=32,
                Hkv=8,
                D=128,
                page_size=128,
                num_splits=ns,
                q_lens=(16,),
                k_lens=(4096,),
            )
        )
    # FA4 dense FlashDecode (Sq=16, Sk=4096, explicit split 4 / auto).
    for ns in (0, 4):
        out.append(
            Case(
                case_id=f"fd_dense_q16_sk4096_ns{ns}",
                suite="fd",
                kind="dense",
                B=1,
                Sq=16,
                Sk=4096,
                Hq=32,
                Hkv=8,
                D=128,
                num_splits=ns,
            )
        )
    return out


def gqa_cases() -> list[Case]:
    out = []
    for name, Hq, Hkv in (("mqa", 32, 1), ("gqa16x2", 16, 2), ("gqa32x8", 32, 8)):
        out.append(
            Case(
                case_id=f"prefill_{name}_b1_s4096_causal",
                suite="gqa",
                kind="dense",
                B=1,
                Sq=4096,
                Sk=4096,
                Hq=Hq,
                Hkv=Hkv,
                D=128,
                causal=True,
            )
        )
    out.append(
        Case(
            case_id="decode_paged_mqa_sk4096_pg128_ns0",
            suite="gqa",
            kind="paged",
            B=1,
            Sq=1,
            Sk=4096,
            Hq=32,
            Hkv=1,
            D=128,
            page_size=128,
            num_splits=0,
        )
    )
    out.append(
        Case(
            case_id="varlen_tnd_b2_causal",
            suite="gqa",
            kind="tnd",
            B=2,
            Sq=1024,
            Sk=2048,
            Hq=32,
            Hkv=8,
            D=128,
            causal=True,
            q_lens=(1024, 1024),
            k_lens=(2048, 2048),
        )
    )
    out.append(
        Case(
            case_id="prefill_bnsd_b1_s4096_causal",
            suite="gqa",
            kind="dense",
            B=1,
            Sq=4096,
            Sk=4096,
            Hq=32,
            Hkv=8,
            D=128,
            causal=True,
            layout="BNSD",
        )
    )
    return out


# ---------------------------------------------------------------------------
# Input construction
# ---------------------------------------------------------------------------


def _fp8_from_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn)


def _qk_scale_tensor(shape_prefix, H, D, device):
    pairs = (D + 63) // 64
    return torch.full((*shape_prefix, H, pairs, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device)


def _v_scale_tensor(shape_prefix, Sk_capacity, Hkv, D, device):
    groups = (Sk_capacity + 63) // 64
    return torch.full(
        (*shape_prefix, groups, Hkv, D, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device
    )


def _mk_bf16(shape, device, gen_seed=1234):
    g = torch.Generator(device="cpu").manual_seed(gen_seed)
    # Generate on device with fixed seed through CPU bf16 for reproducibility
    # without relying on NPU RNG state.
    x = torch.randn(shape, generator=g, dtype=torch.float32) * 0.2
    return x.to(torch.bfloat16).to(device)


def build_case_tensors(case: Case, quantized: bool, device):
    """Return a dict with Q/K/V (or caches) in BF16 or FP8.

    MX and tensorwise-FP8 share the same FP8 operands; MX additionally gets
    E8M0 scale tensors (all 127 = 2**0), tensorwise-FP8 gets unit FP32 descales.
    """
    dtype = torch.float8_e4m3fn if quantized else torch.bfloat16

    def cast(x):
        return _fp8_from_bf16(x) if quantized else x

    if case.kind == "dense":
        q = _mk_bf16((case.B, case.Sq, case.Hq, case.D), device)
        k = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device)
        v = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
        if case.layout == "BNSD":
            q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
        return {"kind": "dense", "q": q, "k": k, "v": v}

    if case.kind == "paged":
        q = _mk_bf16((case.B, case.Sq, case.Hq, case.D), device).to(dtype)
        k = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device).to(dtype)
        v = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device).to(dtype)
        page = case.page_size
        bps = (case.Sk + page - 1) // page
        capacity = bps * page
        if capacity != case.Sk:
            raise ValueError("decode benchmark expects Sk divisible by page_size")
        blocks = case.B * bps
        k_cache = k.reshape(blocks, page, case.Hkv, case.D).contiguous()
        v_cache = v.reshape(blocks, page, case.Hkv, case.D).contiguous()
        table = torch.arange(blocks, dtype=torch.int32, device=device).reshape(case.B, bps)
        seqused = torch.full((case.B,), case.Sk, dtype=torch.int32, device=device)
        return {
            "kind": "paged",
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "page_table": table,
            "seqused_k": seqused,
            "capacity": capacity,
        }

    if case.kind == "tnd":
        Tq = sum(case.q_lens)
        Tk = sum(case.k_lens)
        q = _mk_bf16((Tq, case.Hq, case.D), device).to(dtype)
        k = _mk_bf16((Tk, case.Hkv, case.D), device).to(dtype)
        v = _mk_bf16((Tk, case.Hkv, case.D), device).to(dtype)
        cu_q = torch.tensor(
            [0, *torch.tensor(case.q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        cu_k = torch.tensor(
            [0, *torch.tensor(case.k_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        return {
            "kind": "tnd",
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu_q,
            "cu_seqlens_k": cu_k,
            "max_seqlen_q": max(case.q_lens),
            "max_seqlen_k": max(case.k_lens),
            "v_scale_capacity": sum((n + 63) // 64 for n in case.k_lens),
        }

    if case.kind == "tnd_paged":
        Tq = sum(case.q_lens)
        q = _mk_bf16((Tq, case.Hq, case.D), device).to(dtype)
        k = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device).to(dtype)
        v = _mk_bf16((case.B, case.Sk, case.Hkv, case.D), device).to(dtype)
        page = case.page_size
        bps = (case.Sk + page - 1) // page
        capacity = bps * page
        blocks = case.B * bps
        k_cache = k.reshape(blocks, page, case.Hkv, case.D).contiguous()
        v_cache = v.reshape(blocks, page, case.Hkv, case.D).contiguous()
        table = torch.arange(blocks, dtype=torch.int32, device=device).reshape(case.B, bps)
        seqused = torch.full((case.B,), case.Sk, dtype=torch.int32, device=device)
        cu_q = torch.tensor(
            [0, *torch.tensor(case.q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        return {
            "kind": "tnd_paged",
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "page_table": table,
            "seqused_k": seqused,
            "cu_seqlens_q": cu_q,
            "max_seqlen_q": max(case.q_lens),
            "capacity": capacity,
        }

    raise ValueError(case.kind)


def build_mx_scales(case: Case, t: dict, device):
    D = case.D
    if case.kind == "dense":
        qs = _qk_scale_tensor((case.B, case.Sq), case.Hq, D, device)
        ks = _qk_scale_tensor((case.B, case.Sk), case.Hkv, D, device)
        vs = _v_scale_tensor((case.B,), case.Sk, case.Hkv, D, device)
        return {"q": qs, "k": ks, "v": vs}
    if case.kind == "paged":
        qs = _qk_scale_tensor((case.B, case.Sq), case.Hq, D, device)
        ks = _qk_scale_tensor((case.B, t["capacity"]), case.Hkv, D, device)
        vs = _v_scale_tensor((case.B,), t["capacity"], case.Hkv, D, device)
        return {"q": qs, "k": ks, "v": vs}
    if case.kind == "tnd":
        Tq = sum(case.q_lens)
        Tk = sum(case.k_lens)
        qs = _qk_scale_tensor((Tq,), case.Hq, D, device)
        ks = _qk_scale_tensor((Tk,), case.Hkv, D, device)
        groups = t["v_scale_capacity"]
        pairs = (D + 63) // 64
        qs = torch.full((Tq, case.Hq, pairs, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device)
        ks = torch.full((Tk, case.Hkv, pairs, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device)
        vs = torch.full((groups, case.Hkv, D, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device)
        return {"q": qs, "k": ks, "v": vs}
    if case.kind == "tnd_paged":
        Tq = sum(case.q_lens)
        pairs = (D + 63) // 64
        qs = torch.full((Tq, case.Hq, pairs, 2), MX_SCALE_ONE, dtype=torch.uint8, device=device)
        ks = _qk_scale_tensor((case.B, t["capacity"]), case.Hkv, D, device)
        vs = _v_scale_tensor((case.B,), t["capacity"], case.Hkv, D, device)
        return {"q": qs, "k": ks, "v": vs}
    raise ValueError(case.kind)


def build_descs(case: Case, t: dict, device):
    shape = (case.B, case.Hkv)
    qd = torch.ones(shape, dtype=torch.float32, device=device)
    return {"q": qd, "k": qd.clone(), "v": qd.clone()}


def make_callable(case: Case, backend: str, device):
    """Build the forward callable for ``backend``.

    Returns ``(fn, tensors, extra_info)``.
    """
    quantized = not backend.endswith("bf16")
    t = build_case_tensors(case, quantized, device)
    scales = build_mx_scales(case, t, device) if "mx" in backend else None
    descs = build_descs(case, t, device) if backend.endswith("_fp8") else None
    causal = case.causal
    ns = case.num_splits

    if backend.endswith("dsl") or backend == "fa4_dsl_mx":
        if case.D != 128:
            raise NotImplementedError("DSL Flex MXFP8 supports head_dim=128 only")
        if case.layout != "BSND" or case.kind != "dense":
            raise NotImplementedError("DSL Flex MXFP8 reference benchmark covers dense BSND only")
        from flash_attn_npu_4.catlass_dsl import (
            BlockScales as DslBlockScales,
            flash_attn_func as dsl_func,
        )

        qs = DslBlockScales(scales["q"], scales["k"], scales["v"])

        def fn():
            return dsl_func(
                t["q"],
                t["k"],
                t["v"],
                causal=causal,
                return_lse=True,
                scales=qs,
                num_splits=ns if ns > 1 else 1,
            )

        return fn, t, scales

    if backend.startswith("fa3"):
        if case.kind == "dense":
            if backend == "fa3_bf16":
                fn = lambda: fa3.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    return_attn_probs=True,
                    num_splits=ns,
                )
            elif backend == "fa3_mx":
                bs = BlockScales(scales["q"], scales["k"], scales["v"])
                fn = lambda: fa3.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    return_attn_probs=True,
                    scales=bs,
                    num_splits=ns,
                )
            elif backend == "fa3_fp8":
                fn = lambda: fa3.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    return_attn_probs=True,
                    num_splits=ns,
                    q_descale=descs["q"],
                    k_descale=descs["k"],
                    v_descale=descs["v"],
                )
            else:
                raise ValueError(backend)
            return fn, t, scales
        if case.kind == "paged":
            if backend == "fa3_bf16":
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"],
                    t["k_cache"],
                    t["v_cache"],
                    cache_seqlens=t["seqused_k"],
                    page_table=t["page_table"],
                    causal=causal,
                    num_splits=ns,
                    return_softmax_lse=True,
                )
            elif backend == "fa3_mx":
                bs = BlockScales(scales["q"], scales["k"], scales["v"])
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"],
                    t["k_cache"],
                    t["v_cache"],
                    cache_seqlens=t["seqused_k"],
                    page_table=t["page_table"],
                    causal=causal,
                    num_splits=ns,
                    scales=bs,
                    return_softmax_lse=True,
                )
            elif backend == "fa3_fp8":
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"],
                    t["k_cache"],
                    t["v_cache"],
                    cache_seqlens=t["seqused_k"],
                    page_table=t["page_table"],
                    causal=causal,
                    num_splits=ns,
                    return_softmax_lse=True,
                    q_descale=descs["q"],
                    k_descale=descs["k"],
                    v_descale=descs["v"],
                )
            else:
                raise ValueError(backend)
            return fn, t, scales
        if case.kind == "tnd":
            if backend == "fa3_bf16":
                fn = lambda: fa3.flash_attn_varlen_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    cu_seqlens_q=t["cu_seqlens_q"],
                    cu_seqlens_k=t["cu_seqlens_k"],
                    max_seqlen_q=t["max_seqlen_q"],
                    max_seqlen_k=t["max_seqlen_k"],
                    causal=causal,
                    return_attn_probs=True,
                )
            elif backend == "fa3_mx":
                bs = BlockScales(scales["q"], scales["k"], scales["v"])
                fn = lambda: fa3.flash_attn_varlen_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    cu_seqlens_q=t["cu_seqlens_q"],
                    cu_seqlens_k=t["cu_seqlens_k"],
                    max_seqlen_q=t["max_seqlen_q"],
                    max_seqlen_k=t["max_seqlen_k"],
                    causal=causal,
                    scales=bs,
                    return_attn_probs=True,
                )
            else:
                raise NotImplementedError("tensorwise FP8 TND benchmark not covered")
            return fn, t, scales
        if case.kind == "tnd_paged":
            kwargs = dict(
                cache_seqlens=t["seqused_k"],
                page_table=t["page_table"],
                cu_seqlens_q=t["cu_seqlens_q"],
                max_seqlen_q=t["max_seqlen_q"],
                causal=causal,
                num_splits=ns,
                return_softmax_lse=True,
            )
            if backend == "fa3_bf16":
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"], t["k_cache"], t["v_cache"], **kwargs
                )
            elif backend == "fa3_mx":
                bs = BlockScales(scales["q"], scales["k"], scales["v"])
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"], t["k_cache"], t["v_cache"], scales=bs, **kwargs
                )
            elif backend == "fa3_fp8":
                fn = lambda: fa3.flash_attn_with_kvcache(  # noqa: E731
                    t["q"],
                    t["k_cache"],
                    t["v_cache"],
                    **kwargs,
                    q_descale=descs["q"],
                    k_descale=descs["k"],
                    v_descale=descs["v"],
                )
            else:
                raise ValueError(backend)
            return fn, t, scales
        raise ValueError(case.kind)

    if backend.startswith("fa4"):
        if case.kind == "dense":
            if backend == "fa4_bf16":
                fn = lambda: fa4.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    num_splits=ns,
                    return_lse=True,
                )
            elif backend == "fa4_mx":
                s = scales
                fn = lambda: fa4.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    num_splits=ns,
                    return_lse=True,
                    mx_scale_q=s["q"],
                    mx_scale_k=s["k"],
                    mx_scale_v=s["v"],
                )
            elif backend == "fa4_fp8":
                tw = TensorwiseScales(descs["q"], descs["k"], descs["v"])
                fn = lambda: fa4.flash_attn_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    causal=causal,
                    num_splits=ns,
                    return_lse=True,
                    scales=tw,
                )
            else:
                raise ValueError(backend)
            return fn, t, scales
        if case.kind in ("paged", "tnd_paged"):
            base_kwargs = dict(
                page_table=t["page_table"],
                seqused_k=t["seqused_k"],
                max_seqlen_k=case.Sk,
                causal=causal,
                num_splits=ns,
                return_lse=True,
            )
            if case.kind == "tnd_paged":
                base_kwargs.update(
                    cu_seqlens_q=t["cu_seqlens_q"],
                    max_seqlen_q=t["max_seqlen_q"],
                )
            if backend == "fa4_bf16":
                fn = lambda: fa4.flash_attn_varlen_func(  # noqa: E731
                    t["q"], t["k_cache"], t["v_cache"], **base_kwargs
                )
            elif backend == "fa4_mx":
                s = scales
                fn = lambda: fa4.flash_attn_varlen_func(  # noqa: E731
                    t["q"],
                    t["k_cache"],
                    t["v_cache"],
                    **base_kwargs,
                    mx_scale_q=s["q"],
                    mx_scale_k=s["k"],
                    mx_scale_v=s["v"],
                )
            elif backend == "fa4_fp8":
                tw = TensorwiseScales(descs["q"], descs["k"], descs["v"])
                fn = lambda: fa4.flash_attn_varlen_func(  # noqa: E731
                    t["q"], t["k_cache"], t["v_cache"], **base_kwargs, scales=tw
                )
            else:
                raise ValueError(backend)
            return fn, t, scales
        if case.kind == "tnd":
            base_kwargs = dict(
                cu_seqlens_q=t["cu_seqlens_q"],
                cu_seqlens_k=t["cu_seqlens_k"],
                max_seqlen_q=t["max_seqlen_q"],
                max_seqlen_k=t["max_seqlen_k"],
                causal=causal,
                return_lse=True,
            )
            if backend == "fa4_bf16":
                fn = lambda: fa4.flash_attn_varlen_func(t["q"], t["k"], t["v"], **base_kwargs)  # noqa: E731
            elif backend == "fa4_mx":
                s = scales
                fn = lambda: fa4.flash_attn_varlen_func(  # noqa: E731
                    t["q"],
                    t["k"],
                    t["v"],
                    **base_kwargs,
                    mx_scale_q=s["q"],
                    mx_scale_k=s["k"],
                    mx_scale_v=s["v"],
                )
            else:
                raise NotImplementedError("tensorwise FP8 TND benchmark not covered")
            return fn, t, scales
        raise ValueError(case.kind)

    raise ValueError(backend)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def bench_callable(fn, *, warmup: int, repeat: int):
    first_call_ms = None
    t0 = time.perf_counter()
    fn()
    torch.npu.synchronize()
    first_call_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(max(0, warmup - 1)):
        fn()
    torch.npu.synchronize()
    walls, devs = [], []
    for _ in range(repeat):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        torch.npu.synchronize()
        w0 = time.perf_counter()
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        w1 = time.perf_counter()
        walls.append((w1 - w0) * 1e3)
        devs.append(start.elapsed_time(end))
    return {
        "first_call_ms": first_call_ms,
        "wall_ms_median": statistics.median(walls),
        "wall_ms_min": min(walls),
        "device_ms_median": statistics.median(devs),
        "device_ms_min": min(devs),
        "wall_samples": walls,
        "device_samples": devs,
    }


def attention_flops(case: Case) -> float:
    if case.kind in ("tnd", "tnd_paged"):
        q_total = sum(case.q_lens)
        # B packed sequences; each query token attends its sequence's KV.
        if case.kind == "tnd":
            flops = (
                4.0 * case.Hq * case.D * sum(qn * kn for qn, kn in zip(case.q_lens, case.k_lens))
            )
        else:
            flops = 4.0 * case.Hq * case.D * q_total * case.Sk
        return flops * (0.5 if case.causal else 1.0)
    return 4.0 * case.B * case.Hq * case.Sq * case.Sk * case.D * (0.5 if case.causal else 1.0)


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


def default_backends(case: Case) -> list[str]:
    backends = []
    for fa in ("fa3", "fa4"):
        backends.append(f"{fa}_bf16")
        backends.append(f"{fa}_mx")
        if case.D == 128:
            backends.append(f"{fa}_fp8")
    if case.kind == "dense" and case.layout == "BSND":
        backends.append("fa4_dsl_mx")
    return backends


def run_suite(cases: list[Case], args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"npu:{args.device}")
    rows = []
    for case in cases:
        if args.case_filter and not re.search(args.case_filter, case.case_id):
            continue
        flops = attention_flops(case)
        for backend in args.backends or default_backends(case):
            if args.backends and backend not in args.backends:
                continue
            row = {
                "case_id": case.case_id,
                "suite": case.suite,
                "backend": backend,
                "fa": backend.split("_")[0],
                "quant": backend.split("_")[1] if backend != "fa4_dsl_mx" else "dsl_mx",
                "shape": case.shape_desc(),
                "kind": case.kind,
                "B": case.B,
                "Sq": case.Sq,
                "Sk": case.Sk,
                "Hq": case.Hq,
                "Hkv": case.Hkv,
                "D": case.D,
                "causal": int(case.causal),
                "layout": case.layout,
                "page_size": case.page_size,
                "num_splits": case.num_splits,
                "status": "",
                "note": "",
            }
            try:
                fn, _t, _s = make_callable(case, backend, device)
                repeat = args.repeat
                if case.Sq <= 16:
                    repeat = max(repeat, args.decode_repeat)
                stats = bench_callable(fn, warmup=args.warmup, repeat=repeat)
                wall_ms = stats["wall_ms_median"]
                dev_ms = stats["device_ms_median"]
                row.update(
                    status="ok",
                    iters=repeat,
                    first_call_ms=round(stats["first_call_ms"], 4),
                    wall_ms_median=round(wall_ms, 4),
                    wall_ms_min=round(stats["wall_ms_min"], 4),
                    device_ms_median=round(dev_ms, 4),
                    device_ms_min=round(stats["device_ms_min"], 4),
                    tflops_wall=round(flops / (wall_ms * 1e-3) / 1e12, 4),
                    tflops_device=round(flops / (dev_ms * 1e-3) / 1e12, 4),
                    flops=flops,
                )
                print(
                    f"{case.case_id:45s} {backend:12s} ok  wall={wall_ms:8.4f}ms "
                    f"dev={dev_ms:8.4f}ms TFLOPS(wall)={row['tflops_wall']:.3f}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - record unsupported/failed shapes
                msg = f"{type(exc).__name__}: {exc}"
                status = "unsupported" if isinstance(exc, NotImplementedError) else "error"
                row.update(status=status, note=msg[:400])
                print(f"{case.case_id:45s} {backend:12s} {status}: {msg[:160]}", flush=True)
            rows.append(row)
            fn = None
            gc.collect()
            torch.npu.empty_cache()

    tag = args.tag or (cases[0].suite if cases else "all")
    csv_path = out_dir / f"perf_{tag}.csv"
    json_path = out_dir / f"perf_{tag}.json"
    fields = [
        "case_id",
        "suite",
        "backend",
        "fa",
        "quant",
        "shape",
        "kind",
        "B",
        "Sq",
        "Sk",
        "Hq",
        "Hkv",
        "D",
        "causal",
        "layout",
        "page_size",
        "num_splits",
        "status",
        "iters",
        "first_call_ms",
        "wall_ms_median",
        "wall_ms_min",
        "device_ms_median",
        "device_ms_min",
        "tflops_wall",
        "tflops_device",
        "flops",
        "note",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"wrote {csv_path} ({len(rows)} rows) and {json_path}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Memory suite
# ---------------------------------------------------------------------------


def _input_bytes(case: Case, quant: str, t: dict, scales: dict | None, descs: dict | None) -> int:
    total = 0
    for key in (
        "q",
        "k",
        "v",
        "k_cache",
        "v_cache",
        "page_table",
        "seqused_k",
        "cu_seqlens_q",
        "cu_seqlens_k",
    ):
        if key in t and isinstance(t[key], torch.Tensor):
            total += t[key].numel() * t[key].element_size()
    if scales:
        for s in scales.values():
            total += s.numel() * s.element_size()
    if descs:
        for s in descs.values():
            total += s.numel() * s.element_size()
    return total


def run_memory(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"npu:{args.device}")
    cases = [
        Case(
            case_id="mem_prefill_b1_s4096_d128_causal",
            suite="memory",
            kind="dense",
            B=1,
            Sq=4096,
            Sk=4096,
            Hq=32,
            Hkv=8,
            D=128,
            causal=True,
        ),
        Case(
            case_id="mem_decode_paged_sk16384_pg128",
            suite="memory",
            kind="paged",
            B=1,
            Sq=1,
            Sk=16384,
            Hq=32,
            Hkv=8,
            D=128,
            page_size=128,
            num_splits=0,
        ),
    ]
    rows = []
    for case in cases:
        for fa in ("fa3", "fa4"):
            for quant in ("bf16", "mx", "fp8"):
                if quant == "fp8" and case.D != 128:
                    continue
                backend = f"{fa}_{quant}"
                row = {
                    "case_id": case.case_id,
                    "backend": backend,
                    "status": "ok",
                    "theoretical_input_bytes": "",
                    "measured_input_alloc_bytes": "",
                    "measured_peak_alloc_bytes": "",
                    "measured_peak_delta_bytes": "",
                    "peak_vs_bf16": "",
                    "input_vs_bf16": "",
                    "mem_get_info_used_delta_bytes": "",
                    "note": "",
                }
                try:
                    gc.collect()
                    torch.npu.empty_cache()
                    torch.npu.synchronize()
                    base_alloc = torch.npu.memory_allocated()
                    free_before, total_mem = torch.npu.mem_get_info()
                    fn, t, scales = make_callable(case, backend, device)
                    descs = build_descs(case, t, device) if quant == "fp8" else None
                    torch.npu.synchronize()
                    input_alloc = torch.npu.memory_allocated() - base_alloc
                    theoretical = _input_bytes(case, quant, t, scales, descs)
                    torch.npu.reset_peak_memory_stats()
                    fn()
                    torch.npu.synchronize()
                    peak_alloc = torch.npu.max_memory_allocated() - base_alloc
                    free_after, _ = torch.npu.mem_get_info()
                    row.update(
                        theoretical_input_bytes=theoretical,
                        measured_input_alloc_bytes=input_alloc,
                        measured_peak_alloc_bytes=peak_alloc,
                        measured_peak_delta_bytes=peak_alloc - input_alloc,
                        mem_get_info_used_delta_bytes=free_before - free_after,
                    )
                    print(
                        f"{case.case_id} {backend}: theoretical={theoretical} "
                        f"input={input_alloc} peak={peak_alloc} "
                        f"delta={peak_alloc - input_alloc}",
                        flush=True,
                    )
                    del fn, t, scales, descs
                except Exception as exc:  # noqa: BLE001
                    row.update(status="error", note=f"{type(exc).__name__}: {exc}"[:400])
                    print(f"{case.case_id} {backend} error: {exc}", flush=True)
                rows.append(row)
                gc.collect()
                torch.npu.empty_cache()

    # Ratios relative to BF16 for the same (case, fa).
    for case in cases:
        for fa in ("fa3", "fa4"):
            base = next(
                (
                    r
                    for r in rows
                    if r["case_id"] == case.case_id
                    and r["backend"] == f"{fa}_bf16"
                    and r["status"] == "ok"
                ),
                None,
            )
            if base is None:
                continue
            for r in rows:
                if (
                    r["case_id"] == case.case_id
                    and r["backend"].startswith(fa + "_")
                    and r["status"] == "ok"
                ):
                    r["theoretical_input_vs_bf16"] = round(
                        r["theoretical_input_bytes"] / base["theoretical_input_bytes"], 6
                    )
                    r["measured_input_vs_bf16"] = round(
                        r["measured_input_alloc_bytes"] / base["measured_input_alloc_bytes"], 6
                    )
                    r["measured_peak_vs_bf16"] = round(
                        r["measured_peak_alloc_bytes"] / base["measured_peak_alloc_bytes"], 6
                    )
                    r["peak_vs_bf16"] = r["measured_peak_vs_bf16"]
                    r["input_vs_bf16"] = r["measured_input_vs_bf16"]

    csv_path = out_dir / "memory.csv"
    fields = [
        "case_id",
        "backend",
        "status",
        "theoretical_input_bytes",
        "measured_input_alloc_bytes",
        "measured_peak_alloc_bytes",
        "measured_peak_delta_bytes",
        "theoretical_input_vs_bf16",
        "measured_input_vs_bf16",
        "measured_peak_vs_bf16",
        "mem_get_info_used_delta_bytes",
        "note",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (out_dir / "memory.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {csv_path}", flush=True)


# ---------------------------------------------------------------------------
# Startup / metadata suite
# ---------------------------------------------------------------------------

_STARTUP_SNIPPET = r"""
import json, sys, time, torch, torch_npu
sys.path.insert(0, sys.argv[1])
kind = sys.argv[2]
t0 = time.perf_counter()
if kind.startswith('fa3'):
    import flash_attn_npu_3 as pkg
    from flash_attn_npu_common import BlockScales, TensorwiseScales
elif kind.startswith('fa4') and not kind.startswith('fa4_dsl'):
    import flash_attn_npu_4 as pkg
    from flash_attn_npu_common import BlockScales, TensorwiseScales
else:
    from flash_attn_npu_4.catlass_dsl import flash_attn_func as dsl_func, BlockScales as DslBlockScales
import_ms = (time.perf_counter() - t0) * 1e3
dev = torch.device('npu:0')
B, Sq, Sk, Hq, Hkv, D = 1, 1, 4096, 32, 8, 128
base_q = (torch.randn(B, Sq, Hq, D) * 0.2).to(torch.bfloat16).to(dev)
base_k = (torch.randn(B, Sk, Hkv, D) * 0.2).to(torch.bfloat16).to(dev)
base_v = (torch.randn(B, Sk, Hkv, D) * 0.2).to(torch.bfloat16).to(dev)
q8, k8, v8 = (x.to(torch.float8_e4m3fn) for x in (base_q, base_k, base_v))
P = (D + 63) // 64
qs = torch.full((B, Sq, Hq, P, 2), 127, dtype=torch.uint8, device=dev)
ks = torch.full((B, Sk, Hkv, P, 2), 127, dtype=torch.uint8, device=dev)
vs = torch.full((B, (Sk + 63) // 64, Hkv, D, 2), 127, dtype=torch.uint8, device=dev)
dq = torch.ones(B, Hkv, device=dev)
if kind == 'fa3_bf16':
    fn = lambda: pkg.flash_attn_func(base_q, base_k, base_v, return_attn_probs=True)
elif kind == 'fa3_mx':
    fn = lambda: pkg.flash_attn_func(q8, k8, v8, scales=BlockScales(qs, ks, vs), return_attn_probs=True)
elif kind == 'fa3_fp8':
    fn = lambda: pkg.flash_attn_func(q8, k8, v8, q_descale=dq, k_descale=dq, v_descale=dq, return_attn_probs=True)
elif kind == 'fa4_bf16':
    fn = lambda: pkg.flash_attn_func(base_q, base_k, base_v, return_lse=True)
elif kind == 'fa4_mx':
    fn = lambda: pkg.flash_attn_func(q8, k8, v8, mx_scale_q=qs, mx_scale_k=ks, mx_scale_v=vs, return_lse=True)
elif kind == 'fa4_fp8':
    fn = lambda: pkg.flash_attn_func(q8, k8, v8, scales=TensorwiseScales(dq, dq, dq), return_lse=True)
elif kind == 'fa4_dsl_mx':
    def fn():
        return dsl_func(q8, k8, v8, return_lse=True, scales=DslBlockScales(qs, ks, vs))
torch.npu.synchronize()
t0 = time.perf_counter(); fn(); torch.npu.synchronize()
first_ms = (time.perf_counter() - t0) * 1e3
t0 = time.perf_counter(); fn(); torch.npu.synchronize()
second_ms = (time.perf_counter() - t0) * 1e3
print('STARTUP_JSON=' + json.dumps({'kind': kind, 'import_ms': import_ms, 'first_call_ms': first_ms, 'second_call_ms': second_ms}))
"""


def run_startup(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    results = []
    for kind in ("fa3_bf16", "fa3_mx", "fa3_fp8", "fa4_bf16", "fa4_mx", "fa4_fp8", "fa4_dsl_mx"):
        cmd = [sys.executable, "-c", _STARTUP_SNIPPET, str(REPO_ROOT), kind]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        wall = time.perf_counter() - t0
        rec = {"kind": kind, "rc": proc.returncode, "process_wall_s": round(wall, 3)}
        for line in proc.stdout.splitlines():
            if line.startswith("STARTUP_JSON="):
                rec.update(json.loads(line[len("STARTUP_JSON=") :]))
        if proc.returncode != 0:
            rec["error"] = (proc.stderr or proc.stdout)[-800:]
        results.append(rec)
        print(json.dumps(rec), flush=True)

    # Metadata overhead on a dense decode shape (B=1, Sq=1, Sk=4096, D=128).
    device = torch.device(f"npu:{args.device}")
    meta_rows = []
    B, Sq, Sk, Hq, Hkv, D = 1, 1, 4096, 32, 8, 128
    for fa in ("fa3", "fa4"):
        for quant in ("bf16", "mx"):
            case = Case(
                case_id=f"meta_dense_decode_sk4096_{fa}_{quant}",
                suite="startup",
                kind="dense",
                B=B,
                Sq=Sq,
                Sk=Sk,
                Hq=Hq,
                Hkv=Hkv,
                D=D,
                metadata=True,
            )
            row = {"case_id": case.case_id, "fa": fa, "quant": quant, "status": "ok"}
            try:
                fn, t, scales = make_callable(case, f"{fa}_{quant}", device)
                seqused = torch.full((B,), Sk, dtype=torch.int32, device=device)
                if fa == "fa3":
                    # get_scheduler_metadata signature is shared with upstream FA3.
                    cache_seqlens = torch.full((B,), Sk, dtype=torch.int32, device=device)
                    meta_args = dict(
                        batch_size=B,
                        max_seqlen_q=Sq,
                        max_seqlen_k=Sk,
                        num_heads_q=Hq,
                        num_heads_kv=Hkv,
                        headdim=D,
                        cache_seqlens=cache_seqlens,
                        qkv_dtype=torch.bfloat16 if quant == "bf16" else torch.float8_e4m3fn,
                        page_size=None,
                        causal=False,
                        num_splits=0,
                    )
                    if quant == "mx":
                        meta_args["quant_mode"] = 2
                    get_meta = lambda: fa3.get_scheduler_metadata(**meta_args)  # noqa: E731
                else:
                    meta_args = dict(
                        max_seqlen_q=Sq,
                        max_seqlen_k=Sk,
                        nheads=Hq,
                        nheads_kv=Hkv,
                        headdim=D,
                        num_splits=0,
                        seqused_k=seqused,
                        causal=False,
                        qkv_dtype=torch.bfloat16 if quant == "bf16" else torch.float8_e4m3fn,
                    )
                    if quant == "mx":
                        meta_args["quant_mode"] = 2
                    get_meta = lambda: fa4.get_scheduler_metadata(**meta_args)  # noqa: E731
                t0 = time.perf_counter()
                metadata = get_meta()
                torch.npu.synchronize()
                meta_create_ms = (time.perf_counter() - t0) * 1e3
                # Time forward without and with scheduler_metadata.
                if fa == "fa3":
                    if quant == "bf16":

                        def fn_plain():
                            return fa3.flash_attn_with_kvcache(
                                t["q"],
                                t["k"],
                                t["v"],
                                cache_seqlens=seqused,
                                return_softmax_lse=True,
                            )
                    else:
                        bs = BlockScales(scales["q"], scales["k"], scales["v"])

                        def fn_plain():
                            return fa3.flash_attn_with_kvcache(
                                t["q"],
                                t["k"],
                                t["v"],
                                cache_seqlens=seqused,
                                scales=bs,
                                return_softmax_lse=True,
                            )

                    def fn_meta():
                        return fa3.flash_attn_with_kvcache(
                            t["q"],
                            t["k"],
                            t["v"],
                            cache_seqlens=seqused,
                            **(
                                {"scales": BlockScales(scales["q"], scales["k"], scales["v"])}
                                if quant == "mx"
                                else {}
                            ),
                            scheduler_metadata=metadata,
                            return_softmax_lse=True,
                        )
                else:
                    if quant == "bf16":

                        def fn_plain():
                            return fa4.flash_attn_varlen_func(
                                t["q"],
                                t["k"],
                                t["v"],
                                seqused_k=seqused,
                                max_seqlen_k=Sk,
                                return_lse=True,
                            )

                        def fn_meta():
                            return fa4.flash_attn_varlen_func(
                                t["q"],
                                t["k"],
                                t["v"],
                                seqused_k=seqused,
                                max_seqlen_k=Sk,
                                scheduler_metadata=metadata,
                                return_lse=True,
                            )
                    else:

                        def fn_plain():
                            return fa4.flash_attn_varlen_func(
                                t["q"],
                                t["k"],
                                t["v"],
                                seqused_k=seqused,
                                max_seqlen_k=Sk,
                                return_lse=True,
                                mx_scale_q=scales["q"],
                                mx_scale_k=scales["k"],
                                mx_scale_v=scales["v"],
                            )

                        def fn_meta():
                            return fa4.flash_attn_varlen_func(
                                t["q"],
                                t["k"],
                                t["v"],
                                seqused_k=seqused,
                                max_seqlen_k=Sk,
                                scheduler_metadata=metadata,
                                return_lse=True,
                                mx_scale_q=scales["q"],
                                mx_scale_k=scales["k"],
                                mx_scale_v=scales["v"],
                            )

                plain = bench_callable(
                    fn_plain, warmup=args.warmup, repeat=max(args.decode_repeat, 20)
                )
                meta = bench_callable(
                    fn_meta, warmup=args.warmup, repeat=max(args.decode_repeat, 20)
                )
                row.update(
                    meta_create_ms=round(meta_create_ms, 4),
                    meta_bytes=int(metadata.numel()),
                    meta_wall_ms=round(meta["wall_ms_median"], 4),
                    meta_device_ms=round(meta["device_ms_median"], 4),
                    plain_wall_ms=round(plain["wall_ms_median"], 4),
                    plain_device_ms=round(plain["device_ms_median"], 4),
                    overhead_wall_ms=round(meta["wall_ms_median"] - plain["wall_ms_median"], 4),
                )
                print(json.dumps(row), flush=True)
            except Exception as exc:  # noqa: BLE001
                row.update(status="error", note=f"{type(exc).__name__}: {exc}"[:400])
                print(json.dumps(row), flush=True)
            meta_rows.append(row)
            gc.collect()
            torch.npu.empty_cache()

    (out_dir / "startup.json").write_text(
        json.dumps({"startup": results, "metadata": meta_rows}, indent=2)
    )
    print(f"wrote {out_dir / 'startup.json'}", flush=True)


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------


def record_env(out_dir: Path, device_index: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    try:
        info["npu_smi"] = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=30
        ).stdout
    except Exception as exc:  # noqa: BLE001
        info["npu_smi"] = f"error: {exc}"
    info["device_name"] = torch_npu.npu.get_device_name(device_index)
    info["device_count"] = torch_npu.npu.device_count()
    info["torch"] = torch.__version__
    info["torch_npu"] = torch_npu.__version__
    info["python"] = sys.version
    info["platform"] = platform.platform()
    info["ASCEND_RT_VISIBLE_DEVICES"] = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "")
    info["conda_env"] = os.getenv("CONDA_DEFAULT_ENV", "")
    for name in ("flash_attn_npu_3_950", "flash_attn_npu_4_950"):
        path = REPO_ROOT / f"{name}.cpython-312-aarch64-linux-gnu.so"
        info[name] = str(path)
        if path.exists():
            import hashlib

            info[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        info["git_head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        info["catlass_submodule"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT / "csrc" / "catlass",
            capture_output=True,
            text=True,
        ).stdout.strip()
        info["git_status"] = subprocess.run(
            ["git", "status", "--short"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout
    except Exception as exc:  # noqa: BLE001
        info["git_error"] = str(exc)
    try:
        import ascend_catlass_dsl  # noqa: F401
        from importlib.metadata import version

        info["ascend_catlass_dsl"] = version("ascend-catlass-dsl")
    except Exception:
        pass
    (out_dir / "env.json").write_text(json.dumps(info, indent=2))
    (out_dir / "env.txt").write_text(
        info.get("npu_smi", "")
        + "\n"
        + json.dumps({k: v for k, v in info.items() if k != "npu_smi"}, indent=2)
    )


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--suite",
        choices=["prefill", "decode", "fd", "gqa", "memory", "startup", "env", "all"],
        default="all",
    )
    p.add_argument("--out-dir", default="/tmp/mxfp8_perf")
    p.add_argument("--tag", default="")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--decode-repeat", type=int, default=20)
    p.add_argument("--backends", nargs="*", default=None)
    p.add_argument("--case-filter", default="")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    if args.suite in ("env", "all"):
        record_env(out_dir, args.device)
    suite_map = {
        "prefill": prefill_cases,
        "decode": decode_cases,
        "fd": fd_cases,
        "gqa": gqa_cases,
    }
    if args.suite in suite_map:
        run_suite(suite_map[args.suite](), args)
    elif args.suite == "memory":
        run_memory(args)
    elif args.suite == "startup":
        run_startup(args)
    elif args.suite == "all":
        for name, fn in suite_map.items():
            args.tag = name
            run_suite(fn(), args)
        args.tag = "memory"
        run_memory(args)
        run_startup(args)


if __name__ == "__main__":
    main()
