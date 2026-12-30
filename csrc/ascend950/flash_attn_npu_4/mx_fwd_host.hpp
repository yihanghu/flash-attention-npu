// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_V4_MX_FWD_HOST_HPP
#define FA950_V4_MX_FWD_HOST_HPP

// Host side of the production native-MXFP8 forward path (design doc 10.2 /
// 10.3 / 10.5).
//
// mha_fwd delegates to mx_fwd_host() as soon as it has classified the call as
// quantMode == kQuantModeMxFp8, so MX never threads through the FA4 tiling /
// scheduler-metadata machinery (design doc 10.4.3 assigns that integration to
// Phase B). Everything below is therefore self-contained:
//
//   1. validate the call and reject the Phase-A gaps explicitly,
//   2. canonicalise Q / K / V and their E8M0 scales into the contiguous
//      head-major padded buffers the kernel walks (mx_fwd_args.hpp),
//   3. build the per-batch device metadata (lengths + result row bases),
//   4. pick the production tile geometry with the SAME constexpr budget
//      arithmetic the device asserts on (fa950_mx_plan is host-compilable),
//   5. launch through launch_fwd() -> launch_fwd_dispatch()'s MX branch, and
//      run the standalone production fwd_combine when FlashDecode split the KV.
//
// Design doc 10.5 decision 1: MX output is always BF16 and the LSE is FP32. MX
// never inherits Q's fp8 dtype, and out_ is checked against BF16 exactly like
// the tensorwise FP8 path.
//
// Design doc 10.5 decision 5: production has NO L1 -> UB -> GM P-scale readback.
// The byte-level evidence for that lives in the kDumpPScale == true instance of
// the shared implementation below, which is compiled ONLY when
// FA950_MX_PSCALE_DUMP_ENABLED is 1 (setup.py: FLASH_ATTN_MX_PSCALE_DUMP=1) and
// is reachable ONLY through the separate mx_fwd_pscale_dump operator. A
// production build therefore contains no readback allocation, no dump address
// and no dump launch at all.
//
// Design doc 10.5 decision 6: an MX call may not reuse scheduler_metadata that
// was produced for another quantization mode; Phase A simply has no MX metadata
// at all, so both the supplied and the build form are rejected with the same
// explicit message.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <torch/extension.h>

#include "../../profiling/fa_profiled_command.hpp"
#include "../attention_window.h"
#include "../common/mxfp8/mx_fwd_args.hpp"
#include "../common/mxfp8/mx_l1_plan.hpp"
#include "../common/quant_mode.hpp"
#include "combine_dispatch.hpp"
#include "fwd_dispatch.hpp"
#include "tilingdata.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#ifndef FA950_MX_PSCALE_DUMP_ENABLED
#define FA950_MX_PSCALE_DUMP_ENABLED 0
#endif

namespace FaMxFwd {

namespace mx_host {

// The production tile geometry constants the device side derives from
// FaMx::kReduceTmpBytes and BlockOnlineSoftmaxMxFwd::kChunkRows. The device TU
// static_asserts both against these names, so a drift breaks the build instead
// of silently changing the UB plan the host budgeted for.
constexpr uint32_t kChunkRows = fa950_mx_plan::kProdChunkRows;
constexpr uint32_t kRedTmpBytes = fa950_mx_plan::kProdRedTmpBytes;
constexpr uint32_t kKvTile = fa950_mx_plan::kProdKvTile;
constexpr uint32_t kE8M0One = 127U;

inline uint32_t RoundUpTo(uint64_t value, uint32_t align)
{
    return static_cast<uint32_t>(((value + align - 1U) / align) * align);
}

inline uint32_t CeilDivTo(uint64_t value, uint32_t align)
{
    return static_cast<uint32_t>((value + align - 1U) / align);
}

// Reinterpret an E8M0 / FP8 operand as raw bytes. Every canonical buffer below
// is allocated as uint8 and filled with byte views, so no copy ever crosses a
// float8 dtype boundary (a numeric float8 <-> uint8 cast is not a byte move).
inline at::Tensor AsBytes(const at::Tensor& t)
{
    if (t.scalar_type() == at::kByte) {
        return t;
    }
    if (t.element_size() == 1) {
        // FP8 / E8M0 tensors are one byte wide, so a dtype view is a pure byte
        // reinterpretation that preserves the caller's strides (paged BBND /
        // BNBD / stride(0) caches must not be materialised into a copy).
        return t.view(at::kByte);
    }
    return t.contiguous().view(at::kByte);
}

inline uint64_t AddrOf(const at::Tensor& t)
{
    return reinterpret_cast<uint64_t>(t.data_ptr());
}

// The staged UB / L1 / L0 budget of one geometry, all constexpr arithmetic
// from mx_l1_plan.hpp so the host and the device agree bit for bit.
struct Geometry {
    uint32_t dqkPad{0};
    uint32_t dvPad{0};
    uint32_t qTile{0};
    uint32_t kvTile{0};
};

inline bool L0Fits(uint32_t qTile, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad)
{
    using namespace fa950_mx_plan;
    return ZnBytes(qTile, dqkPad) <= L0A_CAPACITY && NzBytes(dqkPad, kvTile) <= L0B_CAPACITY &&
           ZnBytes(qTile, kvTile) <= L0A_CAPACITY && NzBytes(kvTile, dvPad) <= L0B_CAPACITY &&
           static_cast<uint64_t>(qTile) * kvTile * sizeof(float) <= L0C_CAPACITY &&
           static_cast<uint64_t>(qTile) * dvPad * sizeof(float) <= L0C_CAPACITY;
}

inline Geometry PickGeometry(int64_t dqk, int64_t dv)
{
    Geometry g{};
    g.dqkPad = RoundUpTo(static_cast<uint64_t>(dqk), 64U);
    g.dvPad = RoundUpTo(static_cast<uint64_t>(dv), 16U);
    g.kvTile = kKvTile;
    g.qTile = fa950_mx_plan::kProdQRows;

    const auto fitsAt = [&](uint32_t qTile) {
        const auto ub =
            fa950_mx_plan::MakeUbPlanStaged(qTile / 2U, g.kvTile, g.dvPad, kChunkRows, kRedTmpBytes,
                                            fa950_mx_plan::UB_S_BUF_STAGES, fa950_mx_plan::UB_OTMP_BUF_STAGES, 0U);
        const auto l1 = fa950_mx_plan::MakeL1Plan(qTile, g.kvTile, g.dqkPad, g.dvPad, fa950_mx_plan::KV_L1_BUF_NUM,
                                                  fa950_mx_plan::P_L1_BUF_NUM);
        return fa950_mx_plan::UbFits(ub) && fa950_mx_plan::L1Fits(l1) && L0Fits(qTile, g.kvTile, g.dqkPad, g.dvPad) &&
               fa950_mx_plan::PScaleHalvesFit(qTile, g.kvTile, fa950_mx_plan::P_L1_BUF_NUM);
    };

    if (!fitsAt(fa950_mx_plan::kProdQRows)) {
        g.qTile = fa950_mx_plan::kProdQRowsD512;
    }
    TORCH_CHECK(fitsAt(g.qTile), "native MXFP8 geometry does not fit the Ascend950 L1 / UB / L0 budget: dqk=", dqk,
                " dv=", dv, " dqkPad=", g.dqkPad, " dvPad=", g.dvPad, " qTile=", g.qTile);
    return g;
}

} // namespace mx_host

// The full MX forward host entry, shared by the production path
// (kDumpPScale == false) and the debug-only P-scale readback path
// (kDumpPScale == true, compiled only under FA950_MX_PSCALE_DUMP_ENABLED).
// Returns {out, softmax_lse} exactly like mha_fwd, with out always BF16 and
// softmax_lse always FP32; the dump instance appends the readback bytes.
template <bool kDumpPScale>
inline std::vector<at::Tensor>
mx_fwd_host_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::optional<at::Tensor>& out_,
                 const std::optional<at::Tensor>& cu_seqlens_q_, const std::optional<at::Tensor>& cu_seqlens_k_,
                 const std::optional<at::Tensor>& seqused_q_, const std::optional<at::Tensor>& seqused_k_,
                 const std::optional<int64_t>& max_seqlen_q_, const std::optional<int64_t>& max_seqlen_k_,
                 const std::optional<at::Tensor>& page_table_, const std::optional<float>& softmax_scale_,
                 bool is_causal, int64_t window_size_left, int64_t window_size_right, float softcap, int64_t num_splits,
                 bool return_lse, const std::optional<at::Tensor>& scheduler_metadata_, int64_t layout,
                 bool build_scheduler_metadata, const at::Tensor& mx_scale_q, const at::Tensor& mx_scale_k,
                 const at::Tensor& mx_scale_v)
{
    using namespace mx_host;

    const c10::OptionalDeviceGuard deviceGuard(device_of(q));
    const auto current = c10_npu::getCurrentNPUStream();
    const auto aclStream = current.stream(false);

    // ── 1. validation (mirrors BF16 v4 messages) ───────────────────────────
    TORCH_CHECK(!build_scheduler_metadata && !scheduler_metadata_.has_value(),
                "native MXFP8 (quantMode=2) has no scheduler metadata yet: design doc 10.4.3 assigns MX "
                "metadata / tiling integration to Phase B. Call mha_fwd without scheduler_metadata and without "
                "build_scheduler_metadata.");
    const bool paged = page_table_.has_value();
    const bool isVarlenQ = cu_seqlens_q_.has_value();
    const bool isVarlenK = cu_seqlens_k_.has_value();

    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "query, key and value must have the same dtype");
    TORCH_CHECK(q.scalar_type() == at::ScalarType::Float8_e4m3fn,
                "native MXFP8 (quantMode=2) requires Float8_e4m3fn query/key/value data");

    TORCH_CHECK(layout >= static_cast<int64_t>(FwdLayout::TND) && layout <= static_cast<int64_t>(FwdLayout::BNSD),
                "950 backend (v4) received an unsupported layout code (", layout, ")");
    const FwdLayout layoutEnum = static_cast<FwdLayout>(layout);
    TORCH_CHECK((layoutEnum == FwdLayout::TND) == isVarlenQ,
                "950 backend (v4) layout code conflicts with cu_seqlens_q: TND requires it, "
                "BSND and BNSD forbid it");
    const bool isTnd = layoutEnum == FwdLayout::TND;
    const bool isBnsd = layoutEnum == FwdLayout::BNSD;

    at::Tensor pageTable, cuQ, cuK;
    if (paged) {
        pageTable = page_table_.value();
        TORCH_CHECK(pageTable.dim() == 2, "page_table must be rank 2");
        TORCH_CHECK(pageTable.device() == q.device(), "page_table must be on the same NPU device as query");
        TORCH_CHECK(pageTable.dtype() == torch::kInt32, "page_table must have dtype int32");
        TORCH_CHECK(pageTable.is_contiguous(), "page_table must be contiguous");
    }
    if (isVarlenQ) {
        cuQ = cu_seqlens_q_.value();
        TORCH_CHECK(cuQ.is_contiguous(), "cu_seqlens_q must be contiguous");
        TORCH_CHECK(cuQ.device() == q.device(), "cu_seqlens_q must be on the query NPU device");
        TORCH_CHECK(cuQ.scalar_type() == at::kInt, "cu_seqlens_q must have dtype int32");
        TORCH_CHECK(cuQ.dim() == 1, "cu_seqlens_q must be rank 1");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
    }
    if (isVarlenK) {
        cuK = cu_seqlens_k_.value();
        TORCH_CHECK(cuK.is_contiguous(), "cu_seqlens_k must be contiguous");
        TORCH_CHECK(cuK.device() == q.device(), "cu_seqlens_k must be on the query NPU device");
        TORCH_CHECK(cuK.scalar_type() == at::kInt, "cu_seqlens_k must have dtype int32");
        TORCH_CHECK(cuK.dim() == 1, "cu_seqlens_k must be rank 1");
        TORCH_CHECK(!paged, "If cu_seqlens_k is passed in, paged table is not supported");
    }
    TORCH_CHECK(seqused_k_.has_value() || isVarlenK, "950 backend (v4) requires seqused_k when cu_seqlens_k is absent");
    const at::Tensor seqlensK = seqused_k_.has_value() ? seqused_k_.value() : cu_seqlens_k_.value();
    TORCH_CHECK(seqlensK.is_contiguous(), "seqlens_k must be contiguous");
    TORCH_CHECK(seqlensK.device() == q.device(), "KV lengths must be on the query NPU device");
    TORCH_CHECK(seqlensK.scalar_type() == at::kInt, "seqused_k must have dtype int32");
    TORCH_CHECK(seqlensK.dim() == 1, "seqused_k must be rank 1");
    if (seqused_q_.has_value()) {
        TORCH_CHECK(isVarlenQ, "seqused_q requires cu_seqlens_q");
        const at::Tensor& usedQ = seqused_q_.value();
        TORCH_CHECK(usedQ.scalar_type() == at::kInt, "seqused_q must have dtype int32");
        TORCH_CHECK(usedQ.dim() == 1, "seqused_q must be rank 1");
        TORCH_CHECK(usedQ.is_contiguous(), "seqused_q must be contiguous");
        TORCH_CHECK(usedQ.device() == q.device(), "seqused_q must be on the query NPU device");
    }

    // ── 2. logical extents ─────────────────────────────────────────────────
    const int64_t expectedQDim = isVarlenQ ? 3 : 4;
    const int64_t expectedKvDim = (isVarlenQ && !paged) ? 3 : 4;
    TORCH_CHECK(q.dim() == expectedQDim, "query must be rank ", expectedQDim,
                isVarlenQ ? " in TND layout" : " in BSND layout");
    TORCH_CHECK(k.dim() == expectedKvDim && v.dim() == expectedKvDim, "key and value must both be rank ",
                expectedKvDim);
    TORCH_CHECK(k.dim() == v.dim(), "key and value must have the same rank");
    if (isVarlenQ) {
        TORCH_CHECK(cuQ.dim() == 1 && cuQ.numel() >= 2,
                    "cu_seqlens_q must be a rank-1 tensor with at least two elements");
    }
    if (isBnsd) {
        TORCH_CHECK(!paged && !isVarlenK && k.dim() == 4 && v.dim() == 4,
                    "950 backend (v4) BNSD layout requires rank-4, non-paged key/value tensors with "
                    "the same (B, H, S, D) layout as the query");
    }

    int64_t batch = 0;
    int64_t numHeads = 0;
    int64_t seqlenQ = 0;
    const int64_t dqk = q.size(-1);
    const int64_t dv = v.size(-1);
    if (isTnd) {
        batch = cuQ.size(0) - 1;
        numHeads = q.size(1);
        seqlenQ = max_seqlen_q_.value();
    } else {
        batch = q.size(0);
        numHeads = isBnsd ? q.size(1) : q.size(2);
        seqlenQ = isBnsd ? q.size(2) : q.size(1);
    }
    int64_t numHeadsKv = 0;
    int64_t skvAllocated = 0;
    int64_t numBlocks = 0;
    int64_t pageBlock = 0;
    if (paged) {
        // Paged caches are always read logically as [numBlocks, pageBlock, Hkv, D];
        // the strides may be a BBND or BNBD view and dim0 may be strided.
        numBlocks = k.size(0);
        pageBlock = k.size(1);
        numHeadsKv = k.size(2);
        TORCH_CHECK(v.size(0) == numBlocks && v.size(1) == pageBlock && v.size(2) == numHeadsKv,
                    "paged key and value must share the page and head dimensions");
        TORCH_CHECK(!(pageBlock != 128 && pageBlock != 256 && pageBlock != 512 && pageBlock != 1024),
                    "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024");
        TORCH_CHECK(numBlocks > 0 && pageTable.size(1) > 0,
                    "paged KV cache and page_table must contain at least one block");
        TORCH_CHECK(pageTable.size(0) == batch, "page_table batch dimension must match query batch size");
    } else if (isTnd) {
        numHeadsKv = k.size(1);
        TORCH_CHECK(k.size(0) == v.size(0), "key and value must have the same TND token count");
        TORCH_CHECK(v.size(1) == numHeadsKv, "key and value must have the same number of heads");
    } else {
        if (isBnsd) {
            numHeadsKv = k.size(1);
            skvAllocated = k.size(2);
            TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                        "950 backend (v4) BNSD key and value must share batch, head and sequence dimensions "
                        "(the head dimension may differ)");
        } else {
            numHeadsKv = k.size(2);
            skvAllocated = k.size(1);
            TORCH_CHECK(v.size(1) == skvAllocated && v.size(2) == numHeadsKv,
                        "key and value must share batch, sequence and head dimensions");
            TORCH_CHECK(k.size(0) == batch && v.size(0) == batch,
                        "query and key/value batch sizes must match in the dense layout");
        }
    }
    TORCH_CHECK(batch > 0 && numHeads > 0 && numHeadsKv > 0,
                "native MXFP8 (quantMode=2) requires positive batch and head counts");
    TORCH_CHECK(k.size(-1) == dqk, "query and key must have the same head dimension");
    TORCH_CHECK(numHeads % numHeadsKv == 0, "Number of heads in key/value must divide number of heads in query");
    TORCH_CHECK((dqk >= 1 && dqk <= 256) || dqk == 512,
                "native MXFP8 supports q/k head dimensions in [1, 256] plus exact D512, got ", dqk);
    TORCH_CHECK((dv >= 1 && dv <= 256) || dv == 512,
                "native MXFP8 supports value head dimensions in [1, 256] plus exact D512, got ", dv);
    if (isTnd) {
        TORCH_CHECK(paged || q.size(0) > 0 || seqlenQ == 0, "total_q must be positive when max_seqlen_q is positive");
    }
    TORCH_CHECK(!isVarlenK || cuK.numel() == batch + 1, "cu_seqlens_k must contain batch_size + 1 cumulative offsets");
    TORCH_CHECK(!seqused_q_.has_value() || seqused_q_->numel() == batch,
                "seqused_q must contain one Q length per batch");
    TORCH_CHECK(!seqused_k_.has_value() || seqused_k_->numel() == batch,
                "seqused_k must contain one KV length per batch");

    // ── 2b. scales + empty query (design doc 10.6 / 10.8) ──────────────────
    const Geometry geo = PickGeometry(dqk, dv);
    const uint32_t dqkPad = geo.dqkPad;
    const uint32_t dvPad = geo.dvPad;
    const uint32_t qTile = geo.qTile;
    const uint32_t kvTile = geo.kvTile;
    const uint32_t kGroups = dqkPad / fa950_mx_plan::GROUP_SIZE;

    auto requireMxScale = [&](const at::Tensor& s, const char* name) {
        TORCH_CHECK(s.device() == q.device(), name, " must be on the query NPU device");
        TORCH_CHECK(s.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(s.scalar_type() == at::kByte || s.scalar_type() == at::ScalarType::Float8_e8m0fnu, name,
                    " must hold E8M0 bytes (torch.uint8 or torch.float8_e8m0fnu)");
    };
    requireMxScale(mx_scale_q, "mx_scale_q");
    requireMxScale(mx_scale_k, "mx_scale_k");
    requireMxScale(mx_scale_v, "mx_scale_v");

    const at::Tensor qScaleBytes = AsBytes(mx_scale_q);
    const at::Tensor kScaleBytes = AsBytes(mx_scale_k);
    const at::Tensor vScaleBytes = AsBytes(mx_scale_v);
    if (isTnd) {
        TORCH_CHECK(qScaleBytes.dim() == 4 && qScaleBytes.size(0) == q.size(0) && qScaleBytes.size(1) == numHeads &&
                        qScaleBytes.size(3) == 2,
                    "mx_scale_q must be the native packed [total_q, num_heads, ceil(dqk/64), 2] form; "
                    "convert a public BlockScales with flash_attn_npu_common.scales.to_native_block_scales");
        TORCH_CHECK(qScaleBytes.size(2) * 2 == static_cast<int64_t>(kGroups), "mx_scale_q group count ",
                    qScaleBytes.size(2), " does not match the padded head dim ", dqkPad);
    } else {
        TORCH_CHECK(qScaleBytes.dim() == 5 && qScaleBytes.size(0) == batch && qScaleBytes.size(1) == numHeads &&
                        qScaleBytes.size(2) >= seqlenQ && qScaleBytes.size(4) == 2,
                    "mx_scale_q must be the native head-major [batch, num_heads, seqlen_q, ceil(dqk/64), 2] form; "
                    "convert a public BlockScales with flash_attn_npu_common.scales.to_native_block_scales");
        TORCH_CHECK(qScaleBytes.size(3) * 2 == static_cast<int64_t>(kGroups), "mx_scale_q group count ",
                    qScaleBytes.size(3), " does not match the padded head dim ", dqkPad);
    }
    if (isTnd && !paged) {
        TORCH_CHECK(kScaleBytes.dim() == 4 && kScaleBytes.size(0) == k.size(0) && kScaleBytes.size(1) == numHeadsKv &&
                        kScaleBytes.size(3) == 2,
                    "mx_scale_k must be the native packed [total_k, num_kv_heads, ceil(dqk/64), 2] form; "
                    "convert a public BlockScales with flash_attn_npu_common.scales.to_native_block_scales");
        TORCH_CHECK(kScaleBytes.size(2) * 2 == static_cast<int64_t>(kGroups), "mx_scale_k group count ",
                    kScaleBytes.size(2), " does not match the padded head dim ", dqkPad);
        TORCH_CHECK(vScaleBytes.dim() == 4 && vScaleBytes.size(1) == numHeadsKv && vScaleBytes.size(3) == 2,
                    "mx_scale_v must be the native packed [capacity, num_kv_heads, dvPad, 2] form");
        TORCH_CHECK(vScaleBytes.size(2) == dv || vScaleBytes.size(2) == static_cast<int64_t>(dvPad),
                    "mx_scale_v column extent ", vScaleBytes.size(2), " must be dv=", dv, " or dvPad=", dvPad);
        TORCH_CHECK(vScaleBytes.size(0) * 64 >= k.size(0), "mx_scale_v capacity ", vScaleBytes.size(0),
                    " key groups does not cover the packed key tokens ", k.size(0));
    } else {
        TORCH_CHECK(kScaleBytes.dim() == 5 && kScaleBytes.size(0) == batch && kScaleBytes.size(1) == numHeadsKv &&
                        kScaleBytes.size(4) == 2,
                    "mx_scale_k must be the native head-major [batch, num_kv_heads, kv_capacity, ceil(dqk/64), 2] "
                    "form; a paged cache uses the logical sequence layout (see "
                    "flash_attn_npu_common.mxfp8_utils)");
        TORCH_CHECK(kScaleBytes.size(3) * 2 == static_cast<int64_t>(kGroups), "mx_scale_k group count ",
                    kScaleBytes.size(3), " does not match the padded head dim ", dqkPad);
        TORCH_CHECK(vScaleBytes.dim() == 5 && vScaleBytes.size(0) == batch && vScaleBytes.size(1) == numHeadsKv &&
                        vScaleBytes.size(4) == 2,
                    "mx_scale_v must be the native head-major [batch, num_kv_heads, ceil(kv_capacity/64), dvPad, 2] "
                    "form");
        TORCH_CHECK(vScaleBytes.size(3) == dv || vScaleBytes.size(3) == static_cast<int64_t>(dvPad),
                    "mx_scale_v column extent ", vScaleBytes.size(3), " must be dv=", dv, " or dvPad=", dvPad);
    }

    const std::vector<int64_t> outSizes =
        isTnd ? std::vector<int64_t>{q.size(0), numHeads, dv} : std::vector<int64_t>{batch, seqlenQ, numHeads, dv};
    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == at::kBFloat16,
                    "output dtype must be BF16 for native MXFP8 (quantMode=2) and tensorwise FP8");
        TORCH_CHECK(out.device() == q.device(), "output must be on the same device as query");
        TORCH_CHECK(out.sizes().vec() == outSizes,
                    "output shape must match query except for the last dimension, which must match value");
        TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    } else {
        out = at::empty(outSizes, q.options().dtype(at::kBFloat16));
    }
    at::Tensor softmaxlse;
    if (return_lse) {
        const std::vector<int64_t> lseSizes =
            isTnd ? std::vector<int64_t>{numHeads, q.size(0)} : std::vector<int64_t>{batch, numHeads, seqlenQ};
        softmaxlse = at::empty(lseSizes, q.options().dtype(at::kFloat));
    } else {
        softmaxlse = at::empty({0}, q.options().dtype(at::kFloat));
    }

    // A dense seqlen_q == 0 call or a fully empty packed TND call has no output
    // row at all, so it must not launch a kernel, allocate a workspace, build
    // device metadata or synchronize. All structural checks above still apply;
    // the KV-length-dependent coverage checks below are skipped on purpose
    // because no output row can depend on them and reading the lengths would
    // need a D2H copy.
    const bool emptyQuery = (!isTnd && seqlenQ == 0) || (isTnd && q.size(0) == 0 && seqlenQ == 0);
    if (emptyQuery) {
        if constexpr (kDumpPScale) {
            return {out, softmaxlse, at::empty({0}, q.options().dtype(at::kByte))};
        } else {
            return {out, softmaxlse};
        }
    }
    // ── 3. per-batch lengths / offsets (host side) ─────────────────────────
    std::vector<int64_t> kvLens(batch, 0);
    std::vector<int64_t> qLens(batch, 0);
    std::vector<int64_t> qOffsets(batch, 0);
    std::vector<int64_t> kSrcOffsets(batch, 0);
    // Packed TND V scales restart their E8M0 group count for every packed
    // sequence, and the public scale buffer is laid out from the allocated
    // sequence regions (cu_seqlens_k), not from a possibly truncated
    // seqused_k length. Keep the region lengths separately so the V scale
    // offsets stay pinned to the caller's scale layout.
    std::vector<int64_t> kRegionLens(batch, 0);
    std::vector<int64_t> vScaleGroupOffsets(batch, 0);
    int64_t maxKvLen = 0;
    int64_t maxQLenActual = 0;

    if (isTnd) {
        const at::Tensor cuQCpu = cuQ.to(at::Device(at::kCPU)).to(at::kLong);
        const int64_t* cuQPtr = cuQCpu.data_ptr<int64_t>();
        TORCH_CHECK(cuQPtr[0] >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
        for (int64_t b = 0; b < batch; ++b) {
            TORCH_CHECK(cuQPtr[b + 1] >= cuQPtr[b], "950 backend (v4) requires non-negative Q and KV lengths");
            qOffsets[b] = cuQPtr[b];
        }
        TORCH_CHECK(cuQPtr[batch] <= q.size(0), "cu_seqlens_q offsets exceed the allocated query token count ",
                    q.size(0));
        at::Tensor qUsedCpu;
        if (seqused_q_.has_value()) {
            qUsedCpu = seqused_q_->to(at::Device(at::kCPU)).to(at::kLong);
        }
        const int64_t* qUsedPtr = qUsedCpu.defined() ? qUsedCpu.data_ptr<int64_t>() : nullptr;
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t regionLen = cuQPtr[b + 1] - cuQPtr[b];
            const int64_t qLen = qUsedPtr != nullptr ? qUsedPtr[b] : regionLen;
            TORCH_CHECK(qLen >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
            if (qUsedPtr != nullptr) {
                TORCH_CHECK(qLen <= regionLen, "seqused_q must lie within the allocated sequence length");
            }
            qLens[b] = qLen;
            maxQLenActual = std::max(maxQLenActual, qLen);
        }
    } else {
        for (int64_t b = 0; b < batch; ++b) {
            qLens[b] = seqlenQ;
        }
        maxQLenActual = seqlenQ;
    }

    if (isTnd && !paged) {
        if (isVarlenK) {
            const at::Tensor cuKCpu = cuK.to(at::Device(at::kCPU)).to(at::kLong);
            const int64_t* cuKPtr = cuKCpu.data_ptr<int64_t>();
            TORCH_CHECK(cuKPtr[0] >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
            for (int64_t b = 0; b < batch; ++b) {
                TORCH_CHECK(cuKPtr[b + 1] >= cuKPtr[b], "950 backend (v4) requires non-negative Q and KV lengths");
                kSrcOffsets[b] = cuKPtr[b];
            }
            TORCH_CHECK(cuKPtr[batch] <= k.size(0), "cu_seqlens_k offsets exceed the allocated key token count ",
                        k.size(0));
            at::Tensor kvUsedCpu;
            if (seqused_k_.has_value()) {
                kvUsedCpu = seqused_k_->to(at::Device(at::kCPU)).to(at::kLong);
            }
            const int64_t* usedPtr = kvUsedCpu.defined() ? kvUsedCpu.data_ptr<int64_t>() : nullptr;
            for (int64_t b = 0; b < batch; ++b) {
                const int64_t regionLen = cuKPtr[b + 1] - cuKPtr[b];
                const int64_t len = usedPtr != nullptr ? usedPtr[b] : regionLen;
                TORCH_CHECK(len >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
                if (usedPtr != nullptr) {
                    TORCH_CHECK(len <= regionLen, "seqused_k must lie within the allocated sequence length");
                }
                kRegionLens[b] = regionLen;
                kvLens[b] = len;
                maxKvLen = std::max(maxKvLen, len);
            }
        } else {
            const at::Tensor seqlensKCpu = seqused_k_->to(at::Device(at::kCPU)).to(at::kLong);
            const int64_t* lenPtr = seqlensKCpu.data_ptr<int64_t>();
            int64_t tokOff = 0;
            for (int64_t b = 0; b < batch; ++b) {
                const int64_t len = lenPtr[b];
                TORCH_CHECK(len >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
                kRegionLens[b] = len;
                kvLens[b] = len;
                kSrcOffsets[b] = tokOff;
                tokOff += len;
                maxKvLen = std::max(maxKvLen, len);
            }
            TORCH_CHECK(tokOff <= k.size(0), "packed KV lengths exceed the allocated key token count ", k.size(0));
        }
    } else {
        at::Tensor kvLensCpu;
        if (seqused_k_.has_value()) {
            kvLensCpu = seqused_k_->to(at::Device(at::kCPU)).to(at::kLong);
        } else {
            if (isBnsd) {
                TORCH_CHECK(false, "BNSD KV requires per-batch KV lengths (size = batch), not a cumulative "
                                   "batch+1 list");
            }
            const at::Tensor cuKCpu = cuK.to(at::Device(at::kCPU)).to(at::kLong);
            const int64_t* cuKPtr = cuKCpu.data_ptr<int64_t>();
            TORCH_CHECK(cuKPtr[0] >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
            for (int64_t b = 0; b < batch; ++b) {
                TORCH_CHECK(cuKPtr[b + 1] >= cuKPtr[b], "950 backend (v4) requires non-negative Q and KV lengths");
            }
            kvLensCpu = cuKCpu.slice(0, 1, batch + 1) - cuKCpu.slice(0, 0, batch);
        }
        const int64_t* lenPtr = kvLensCpu.data_ptr<int64_t>();
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t len = lenPtr[b];
            TORCH_CHECK(len >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
            kvLens[b] = len;
            maxKvLen = std::max(maxKvLen, len);
        }
    }
    if (isTnd && !paged) {
        int64_t groups = 0;
        for (int64_t b = 0; b < batch; ++b) {
            vScaleGroupOffsets[b] = groups;
            groups += (kRegionLens[b] + 63) / 64;
        }
        TORCH_CHECK(groups <= vScaleBytes.size(0), "mx_scale_v covers ", vScaleBytes.size(0),
                    " key groups but the packed sequences need ", groups);
    } else {
        TORCH_CHECK(kScaleBytes.size(2) >= maxKvLen, "mx_scale_k covers ", kScaleBytes.size(2),
                    " keys but the KV lengths reach ", maxKvLen);
        const int64_t usedGroups = (maxKvLen + 63) / 64;
        TORCH_CHECK(vScaleBytes.size(2) >= usedGroups, "mx_scale_v covers ", vScaleBytes.size(2),
                    " key groups but the KV lengths need ", usedGroups);
    }
    if (!paged && !isTnd) {
        TORCH_CHECK(maxKvLen <= skvAllocated, "seqused_k / cu_seqlens_k exceed the allocated key/value length ",
                    skvAllocated);
    }

    // ── 4. geometry ────────────────────────────────────────────────────────
    const uint32_t qSeqPad = RoundUpTo(static_cast<uint64_t>(maxQLenActual), qTile);
    // kvSeqPad is never 0 so the canonical K / V / V-scale buffers always own a
    // real allocation; the tile count below still follows maxKvSeqlen, so a
    // zero-length KV never makes the kernel walk a tile.
    const uint32_t kvSeqPad = RoundUpTo(static_cast<uint64_t>(std::max<int64_t>(maxKvLen, 1)), kvTile);
    const uint32_t kvGroupsPerPlane = kvSeqPad / 64U;

    // ── 5. canonical operands ──────────────────────────────────────────────
    const auto byteOpts = q.options().dtype(at::kByte);
    const at::Tensor qCanon = at::zeros({batch, numHeads, qSeqPad, dqkPad}, byteOpts);
    const at::Tensor kCanon = at::zeros({batch, numHeadsKv, kvSeqPad, dqkPad}, byteOpts);
    const at::Tensor vCanon = at::zeros({batch, numHeadsKv, kvSeqPad, dvPad}, byteOpts);
    const at::Tensor qScaleCanon = at::full({batch, numHeads, qSeqPad, kGroups}, kE8M0One, byteOpts);
    const at::Tensor kScaleCanon = at::full({batch, numHeadsKv, kvSeqPad, kGroups}, kE8M0One, byteOpts);
    const at::Tensor vScaleCanon = at::full({batch, numHeadsKv, kvGroupsPerPlane, dvPad, 2}, kE8M0One, byteOpts);

    if (isTnd) {
        const at::Tensor qFlat = AsBytes(q);
        const at::Tensor qScaleFlat = qScaleBytes.reshape({q.size(0), numHeads, static_cast<int64_t>(kGroups)});
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t qLen = qLens[b];
            if (qLen == 0) {
                continue;
            }
            const int64_t qOff = qOffsets[b];
            const at::Tensor qRows = qFlat.narrow(0, qOff, qLen).transpose(0, 1);
            qCanon.select(0, b).narrow(1, 0, qLen).narrow(2, 0, dqk).copy_(qRows);
            const at::Tensor qScaleRows = qScaleFlat.narrow(0, qOff, qLen).transpose(0, 1);
            qScaleCanon.select(0, b).narrow(1, 0, qLen).copy_(qScaleRows);
        }
    } else {
        const at::Tensor qBytes = AsBytes(q);
        const at::Tensor src = isBnsd ? qBytes : qBytes.transpose(1, 2); // [B, Hq, Sq, dqk]
        qCanon.narrow(2, 0, seqlenQ).narrow(3, 0, dqk).copy_(src);
        const at::Tensor qScaleFlat =
            qScaleBytes.reshape({batch, numHeads, qScaleBytes.size(2), static_cast<int64_t>(kGroups)});
        qScaleCanon.narrow(2, 0, seqlenQ).copy_(qScaleFlat.narrow(2, 0, seqlenQ));
    }

    // K / V data and scales, copied per batch with that batch's exact used
    // extents (dense BSND/BNSD, paged gather, or packed TND rows/token slices).
    const at::Tensor kDenseBytes = paged ? at::Tensor() : AsBytes(k);
    const at::Tensor vDenseBytes = paged ? at::Tensor() : AsBytes(v);
    const at::Tensor kPagedBytes = paged ? AsBytes(k) : at::Tensor();
    const at::Tensor vPagedBytes = paged ? AsBytes(v) : at::Tensor();
    const at::Tensor kScaleFlat =
        (isTnd && !paged)
            ? kScaleBytes.reshape({k.size(0), numHeadsKv, static_cast<int64_t>(kGroups)})
            : kScaleBytes.reshape({batch, numHeadsKv, kScaleBytes.size(2), static_cast<int64_t>(kGroups)});
    const int64_t vScaleCols = (isTnd && !paged) ? vScaleBytes.size(2) : vScaleBytes.size(3);
    const int64_t maxBlocksPerSeq = paged ? pageTable.size(1) : 0;
    for (int64_t b = 0; b < batch; ++b) {
        const int64_t len = kvLens[b];
        if (len == 0) {
            continue;
        }
        at::Tensor kSrc;
        at::Tensor vSrc;
        if (paged) {
            const int64_t nPages = (len + pageBlock - 1) / pageBlock;
            TORCH_CHECK(nPages <= maxBlocksPerSeq, "page_table has ", maxBlocksPerSeq,
                        " page columns but the KV lengths need ", nPages);
            // Design doc 10.8: no host-side page-id range check. Valid entries
            // must be in [0, numBlocks) like the shared BF16 path; out-of-range
            // ids are undefined behaviour instead of being silently clamped.
            const at::Tensor pageIdx = pageTable.select(0, b).narrow(0, 0, nPages).to(at::kLong);
            const at::Tensor kPages =
                kPagedBytes.index_select(0, pageIdx).reshape({nPages * pageBlock, numHeadsKv, dqk});
            const at::Tensor vPages =
                vPagedBytes.index_select(0, pageIdx).reshape({nPages * pageBlock, numHeadsKv, dv});
            kSrc = kPages.narrow(0, 0, len).transpose(0, 1);
            vSrc = vPages.narrow(0, 0, len).transpose(0, 1);
        } else if (isTnd) {
            const int64_t srcTok = kSrcOffsets[b];
            kSrc = kDenseBytes.narrow(0, srcTok, len).transpose(0, 1);
            vSrc = vDenseBytes.narrow(0, srcTok, len).transpose(0, 1);
        } else if (isBnsd) {
            kSrc = kDenseBytes.select(0, b).narrow(1, 0, len);
            vSrc = vDenseBytes.select(0, b).narrow(1, 0, len);
        } else {
            kSrc = kDenseBytes.select(0, b).narrow(0, 0, len).transpose(0, 1);
            vSrc = vDenseBytes.select(0, b).narrow(0, 0, len).transpose(0, 1);
        }
        kCanon.select(0, b).narrow(1, 0, len).narrow(2, 0, dqk).copy_(kSrc);
        vCanon.select(0, b).narrow(1, 0, len).narrow(2, 0, dv).copy_(vSrc);
        if (isTnd && !paged) {
            const at::Tensor kScaleRows = kScaleFlat.narrow(0, kSrcOffsets[b], len).transpose(0, 1);
            kScaleCanon.select(0, b).narrow(1, 0, len).copy_(kScaleRows);
        } else {
            const at::Tensor kScaleRows = kScaleFlat.select(0, b).narrow(1, 0, len);
            kScaleCanon.select(0, b).narrow(1, 0, len).copy_(kScaleRows);
        }
        const int64_t usedGroupsB = (len + 63) / 64;
        if (isTnd && !paged) {
            const at::Tensor vScaleRows = vScaleBytes.narrow(0, vScaleGroupOffsets[b], usedGroupsB)
                                              .narrow(2, 0, vScaleCols)
                                              .permute({1, 0, 2, 3});
            vScaleCanon.select(0, b).narrow(1, 0, usedGroupsB).narrow(2, 0, vScaleCols).copy_(vScaleRows);
        } else {
            const at::Tensor vScaleRows = vScaleBytes.select(0, b).narrow(1, 0, usedGroupsB).narrow(2, 0, vScaleCols);
            vScaleCanon.select(0, b).narrow(1, 0, usedGroupsB).narrow(2, 0, vScaleCols).copy_(vScaleRows);
        }
    }

    // ── 7. per-batch device metadata ───────────────────────────────────────
    const at::Tensor seqlenMetaCpu = at::empty({batch, 2}, at::device(at::kCPU).dtype(at::kInt));
    const at::Tensor tokenBaseCpu = at::empty({batch, 2}, at::device(at::kCPU).dtype(at::kLong));
    {
        int32_t* meta = seqlenMetaCpu.data_ptr<int32_t>();
        int64_t* tok = tokenBaseCpu.data_ptr<int64_t>();
        for (int64_t b = 0; b < batch; ++b) {
            meta[b * 2 + 0] = static_cast<int32_t>(qLens[b]);
            meta[b * 2 + 1] = static_cast<int32_t>(kvLens[b]);
            if (isTnd) {
                // out is packed [total_q, Hq, dv] and LSE is [Hq, total_q];
                // batch b's row 0 starts at token cu_seqlens_q[b].
                tok[b * 2 + 0] = qOffsets[b] * numHeads * dv;
                tok[b * 2 + 1] = qOffsets[b];
            } else {
                // out is a contiguous BSND block [B, S, H, Dv]; LSE is [B, H, S].
                tok[b * 2 + 0] = b * seqlenQ * numHeads * dv;
                tok[b * 2 + 1] = b * numHeads * seqlenQ;
            }
        }
    }
    const at::Tensor seqlenMeta = seqlenMetaCpu.to(q.device());
    const at::Tensor tokenBase = tokenBaseCpu.to(q.device());

    // ── 8. FlashDecode split ───────────────────────────────────────────────
    const uint32_t totalKvTiles = CeilDivTo(static_cast<uint64_t>(maxKvLen), kvTile);
    TORCH_CHECK(!(isTnd && num_splits > 1 && totalKvTiles >= 2U),
                "native MXFP8 (quantMode=2) does not support TND FlashDecode yet (assigned to Phase B4)");
    uint32_t numSplits = 1U;
    uint32_t kvTilesPerSplit = std::max<uint32_t>(totalKvTiles, 1U);
    bool flashDecode = false;
    if (num_splits > 1 && totalKvTiles >= 2U) {
        numSplits = static_cast<uint32_t>(std::min<int64_t>(num_splits, totalKvTiles));
        kvTilesPerSplit = (totalKvTiles + numSplits - 1U) / numSplits;
        // Shrink to the splits that actually own a tile: the kernel asserts that
        // the last split is not empty.
        numSplits = (totalKvTiles + kvTilesPerSplit - 1U) / kvTilesPerSplit;
        flashDecode = numSplits > 1U;
    }
    if (!flashDecode) {
        numSplits = 1U;
        kvTilesPerSplit = std::max<uint32_t>(totalKvTiles, 1U);
    }
    // fwd_combine caps the split count at 256 (see mha_combine).
    TORCH_CHECK(numSplits <= 256U, "FlashAttention combine only supports num_splits at most 256");
    at::Tensor partialO;
    at::Tensor partialLse;
    if (flashDecode) {
        partialO = at::empty({numSplits, batch, numHeads, seqlenQ, dv}, q.options().dtype(at::kFloat));
        partialLse = at::empty({numSplits, batch, numHeads, seqlenQ}, q.options().dtype(at::kFloat));
    }

    // ── 9. schedule ────────────────────────────────────────────────────────
    const uint32_t qTilesPerBatch = CeilDivTo(static_cast<uint64_t>(maxQLenActual), qTile);
    const uint64_t totalTasks = static_cast<uint64_t>(batch) * numHeads * qTilesPerBatch * numSplits;
    const uint32_t aicCores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const uint32_t launchBlockDim =
        static_cast<uint32_t>(std::max<uint64_t>(1U, std::min<uint64_t>(aicCores, totalTasks)));

    int64_t windowLeft = window_size_left;
    int64_t windowRight = window_size_right;
    bool windowIsCausal = false;
    bool windowIsLocal = false;
    const int64_t declaredQ = seqlenQ;
    const int64_t declaredK =
        max_seqlen_k_.value_or(paged ? static_cast<int64_t>(pageTable.size(1)) * pageBlock
                                     : (isBnsd ? k.size(2) : (k.dim() == 4 ? k.size(1) : k.size(0))));
    fa_window::NormalizeAttentionWindow(is_causal, declaredQ, declaredK, windowLeft, windowRight, windowIsCausal,
                                        windowIsLocal);

    const float scale = softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(dqk)));

    // ── 10. launch ABI ─────────────────────────────────────────────────────
    MxFwdArgs args{};
    args.qAddr = AddrOf(qCanon);
    args.qScaleAddr = AddrOf(qScaleCanon);
    args.kAddr = AddrOf(kCanon);
    args.kScaleAddr = AddrOf(kScaleCanon);
    args.vAddr = AddrOf(vCanon);
    args.vScaleAddr = AddrOf(vScaleCanon);
    args.outAddr = AddrOf(out);
    args.lseAddr = return_lse ? AddrOf(softmaxlse) : 0U;
    args.partialOAddr = flashDecode ? AddrOf(partialO) : 0U;
    args.partialLseAddr = flashDecode ? AddrOf(partialLse) : 0U;
    args.pScaleDumpAddr = 0U; // production never reads the consumed L1P P scale back
    args.seqlenMetaAddr = AddrOf(seqlenMeta);
    args.tokenBaseAddr = AddrOf(tokenBase);
    args.reservedAddr = 0U;

    args.batch = static_cast<uint32_t>(batch);
    args.numHeads = static_cast<uint32_t>(numHeads);
    args.numHeadsKv = static_cast<uint32_t>(numHeadsKv);
    args.dqk = static_cast<uint32_t>(dqk);
    args.dv = static_cast<uint32_t>(dv);
    args.dqkPad = dqkPad;
    args.dvPad = dvPad;
    args.qTile = qTile;
    args.kvTile = kvTile;
    args.qSeqPad = qSeqPad;
    args.kvSeqPad = kvSeqPad;
    args.numSplits = numSplits;
    args.maxQSeqlen = static_cast<uint32_t>(maxQLenActual);
    args.maxKvSeqlen = static_cast<uint32_t>(maxKvLen);
    args.windowLeft = static_cast<int32_t>(windowLeft);
    args.windowRight = static_cast<int32_t>(windowRight);
    args.blockDim = launchBlockDim;
    args.returnLse = return_lse ? 1U : 0U;
    args.flashDecode = flashDecode ? 1U : 0U;
    args.softmaxScale = scale;
    args.softcap = softcap;

    // out is contiguous BSND / packed TND and LSE is [B, H, S] / [H, total_q].
    args.outHeadStride = static_cast<uint32_t>(dv);
    args.outSeqStride = static_cast<uint32_t>(numHeads * dv);
    args.lseHeadStride = isTnd ? static_cast<uint32_t>(q.size(0)) : static_cast<uint32_t>(seqlenQ);
    args.partialOHeadStride = static_cast<uint32_t>(seqlenQ * dv);
    args.partialOSeqStride = static_cast<uint32_t>(dv);
    args.partialLseHeadStride = static_cast<uint32_t>(seqlenQ);
    args.kvTilesPerSplit = kvTilesPerSplit;

    // Debug-only sink of the consumed L1P P-scale tile. The production instance
    // (kDumpPScale == false) compiles none of this, so a production build has no
    // readback buffer, no dump address and no dump launch.
    at::Tensor pScaleDump;
    if constexpr (kDumpPScale) {
        const uint32_t readbackBytes = 2U * fa950_mx_plan::PScaleHalfBytes(qTile, kvTile);
        pScaleDump = at::empty({static_cast<int64_t>(totalTasks) * kvTilesPerSplit * readbackBytes},
                               q.options().dtype(at::kByte));
        args.pScaleDumpAddr = AddrOf(pScaleDump);
    }

    const auto forwardAttrs =
        FA_DFX_ATTRS({"causal", is_causal}, {"window_size", fa_profile::WindowSize{windowLeft, windowRight}},
                     {"softmax_scale", scale}, {"softcap", softcap}, {"num_splits", num_splits},
                     {"mx_num_splits", numSplits}, {"mx_q_tile", qTile}, {"mx_kv_tile", kvTile}, {"mx_dqk_pad", dqkPad},
                     {"mx_dv_pad", dvPad}, {"mx_flash_decode", flashDecode});

    if constexpr (kDumpPScale) {
        fa_profile::RunAiCore(
            "ascendc_fa_infer_mx_pscale_dump", aclStream, launchBlockDim,
            {"950/FA4/FAInferMxPscaleDump",
             FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, {"page_table", page_table_}, {"seqused_k", seqused_k_},
                       {"cu_seqlens_k", cu_seqlens_k_}, {"mx_scale_q", mx_scale_q}, {"mx_scale_k", mx_scale_k},
                       {"mx_scale_v", mx_scale_v}),
             FA_DFX_OUT(out, return_lse ? &softmaxlse : nullptr, &pScaleDump),
             fa_profile::ConcatAttrs(forwardAttrs, FA_DFX_ATTRS({"return_lse", return_lse}))},
            [args, aclStream] { mx_fwd_dump_launch(args, reinterpret_cast<void*>(aclStream)); });
    } else {
        FwdLaunchArgs fwdArgs{};
        fwdArgs.quant_mode = kQuantModeMxFp8;
        fwdArgs.stream = aclStream;
        fwdArgs.block_dim = launchBlockDim;
        fwdArgs.layout = Format::BSND;
        fwdArgs.lse_mode = return_lse;
        fwdArgs.has_softcap = softcap > 0.0f;
        fwdArgs.paged_kv = paged;
        fwdArgs.q_device = reinterpret_cast<uint8_t*>(qCanon.data_ptr());
        fwdArgs.k_device = reinterpret_cast<uint8_t*>(kCanon.data_ptr());
        fwdArgs.v_device = reinterpret_cast<uint8_t*>(vCanon.data_ptr());
        fwdArgs.o_device = reinterpret_cast<uint8_t*>(out.data_ptr());
        fwdArgs.lse_device = return_lse ? reinterpret_cast<uint8_t*>(softmaxlse.data_ptr()) : nullptr;
        fwdArgs.q_mx_scale_device = reinterpret_cast<uint8_t*>(qScaleCanon.data_ptr());
        fwdArgs.k_mx_scale_device = reinterpret_cast<uint8_t*>(kScaleCanon.data_ptr());
        fwdArgs.v_mx_scale_device = reinterpret_cast<uint8_t*>(vScaleCanon.data_ptr());
        fwdArgs.mx_args = args;

        fa_profile::RunAiCore(
            "ascendc_fa_infer_mx", fwdArgs.stream, fwdArgs.block_dim,
            {"950/FA4/FAInferMx",
             FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, {"page_table", page_table_}, {"seqused_k", seqused_k_},
                       {"cu_seqlens_k", cu_seqlens_k_}, {"mx_scale_q", mx_scale_q}, {"mx_scale_k", mx_scale_k},
                       {"mx_scale_v", mx_scale_v}),
             FA_DFX_OUT(out, return_lse ? &softmaxlse : nullptr),
             fa_profile::ConcatAttrs(forwardAttrs, FA_DFX_ATTRS({"return_lse", return_lse}))},
            [fwdArgs] { launch_fwd(fwdArgs); });
    }

    // ── 11. FlashDecode combine ────────────────────────────────────────────
    if (flashDecode) {
        const uint32_t nsAlign = (numSplits + 7U) / 8U * 8U;
        const uint32_t dAlign = (static_cast<uint32_t>(dv) + 15U) / 16U * 16U;
        // mha_combine's 150 KiB tile heuristic for a BF16 output.
        const uint64_t perRow = static_cast<uint64_t>(nsAlign) * 16U + static_cast<uint64_t>(16U + 2U + 4U) * dAlign;
        uint32_t tileRows = 8U;
        for (uint32_t candidate : {32U, 24U, 16U, 8U}) {
            if (static_cast<uint64_t>(candidate) * perRow <= 150U * 1024U) {
                tileRows = candidate;
                break;
            }
        }
        TORCH_CHECK(static_cast<uint64_t>(tileRows) * perRow <= 150U * 1024U,
                    "combine tile exceeds 150 KiB UB budget for head_dim=", dv);
        const uint64_t rowBlocks = (static_cast<uint64_t>(seqlenQ) + tileRows - 1U) / tileRows;
        const uint64_t combineTasks = static_cast<uint64_t>(batch) * numHeads * rowBlocks;

        CombineLaunchArgs combine{};
        combine.aclStream = aclStream;
        combine.launchBlockDim = static_cast<uint32_t>(
            std::max<uint64_t>(1U, std::min<uint64_t>(std::max<uint32_t>(aicCores, 1U), combineTasks)));
        combine.isDense = 1U;
        combine.writeLse = return_lse ? 1U : 0U;
        combine.numSplits = numSplits;
        combine.batch = static_cast<uint32_t>(batch);
        combine.seqlen = static_cast<uint32_t>(seqlenQ);
        combine.numHeads = static_cast<uint32_t>(numHeads);
        combine.headDim = static_cast<uint32_t>(dv);
        combine.tileRows = tileRows;
        combine.outPartial = reinterpret_cast<uint8_t*>(partialO.data_ptr());
        combine.lsePartial = reinterpret_cast<uint8_t*>(partialLse.data_ptr());
        combine.out = reinterpret_cast<uint8_t*>(out.data_ptr());
        combine.lseOut = return_lse ? reinterpret_cast<uint8_t*>(softmaxlse.data_ptr()) : nullptr;
        combine.virtualBatchIdx = nullptr;
        // The kernel indexes a partial as bIdx * oBatch + hIdx * oHead + row * oSeq,
        // so these are the strides of the partials' own [numSplits, B, H, S, dv]
        // / [numSplits, B, H, S] layout (NOT mha_combine's [numSplits, B, S, H, dv]).
        combine.oSplit = static_cast<int64_t>(batch) * numHeads * seqlenQ * dv;
        combine.oBatch = numHeads * seqlenQ * dv;
        combine.oHead = seqlenQ * dv;
        combine.oSeq = dv;
        combine.lSplit = static_cast<int64_t>(batch) * numHeads * seqlenQ;
        combine.lBatch = numHeads * seqlenQ;
        combine.lHead = seqlenQ;
        combine.lSeq = 1;
        // out is a contiguous BSND block [B, S, H, dv]; LSE is [B, H, S].
        combine.outBatch = seqlenQ * numHeads * dv;
        combine.outSeq = numHeads * dv;
        combine.outHead = dv;
        combine.lseOutBatch = numHeads * seqlenQ;
        combine.lseOutHead = seqlenQ;

        fa_profile::RunAiCore("ascendc_fa_mx_combine", combine.aclStream, combine.launchBlockDim,
                              {"950/FA4/FAInferMxCombine",
                               FA_DFX_IN({"out_partial", partialO}, {"lse_partial", partialLse}),
                               FA_DFX_OUT(out, return_lse ? &softmaxlse : nullptr), forwardAttrs},
                              [combine] { launch_combine_bf16(combine); });
    }

    for (const auto& tensor : {qCanon, qScaleCanon, kCanon, kScaleCanon, vCanon, vScaleCanon, seqlenMeta, tokenBase,
                               out, softmaxlse, partialO, partialLse, pScaleDump}) {
        if (tensor.defined()) {
            c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), current);
        }
    }

    if constexpr (kDumpPScale) {
        return {out, softmaxlse, pScaleDump};
    } else {
        return {out, softmaxlse};
    }
}

// Production entry used by mha_fwd: the kDumpPScale == false instance, i.e. no
// P-scale readback anywhere in the call.
inline std::vector<at::Tensor>
mx_fwd_host(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::optional<at::Tensor>& out_,
            const std::optional<at::Tensor>& cu_seqlens_q_, const std::optional<at::Tensor>& cu_seqlens_k_,
            const std::optional<at::Tensor>& seqused_q_, const std::optional<at::Tensor>& seqused_k_,
            const std::optional<int64_t>& max_seqlen_q_, const std::optional<int64_t>& max_seqlen_k_,
            const std::optional<at::Tensor>& page_table_, const std::optional<float>& softmax_scale_, bool is_causal,
            int64_t window_size_left, int64_t window_size_right, float softcap, int64_t num_splits, bool return_lse,
            const std::optional<at::Tensor>& scheduler_metadata_, int64_t layout, bool build_scheduler_metadata,
            const at::Tensor& mx_scale_q, const at::Tensor& mx_scale_k, const at::Tensor& mx_scale_v)
{
    return mx_fwd_host_impl<false>(q, k, v, out_, cu_seqlens_q_, cu_seqlens_k_, seqused_q_, seqused_k_, max_seqlen_q_,
                                   max_seqlen_k_, page_table_, softmax_scale_, is_causal, window_size_left,
                                   window_size_right, softcap, num_splits, return_lse, scheduler_metadata_, layout,
                                   build_scheduler_metadata, mx_scale_q, mx_scale_k, mx_scale_v);
}

#if FA950_MX_PSCALE_DUMP_ENABLED
// Debug-only DFX entry: the identical host pipeline plus the L1 -> UB -> GM
// readback of the consumed L1P P-scale tile (flag id 7). It exists only in a
// FLASH_ATTN_MX_PSCALE_DUMP=1 build and is never reachable from mha_fwd.
inline std::vector<at::Tensor> mx_fwd_pscale_dump_host(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::optional<at::Tensor>& out_,
    const std::optional<at::Tensor>& cu_seqlens_q_, const std::optional<at::Tensor>& cu_seqlens_k_,
    const std::optional<at::Tensor>& seqused_q_, const std::optional<at::Tensor>& seqused_k_,
    const std::optional<int64_t>& max_seqlen_q_, const std::optional<int64_t>& max_seqlen_k_,
    const std::optional<at::Tensor>& page_table_, const std::optional<float>& softmax_scale_, bool is_causal,
    int64_t window_size_left, int64_t window_size_right, float softcap, int64_t num_splits, bool return_lse,
    const std::optional<at::Tensor>& scheduler_metadata_, int64_t layout, bool build_scheduler_metadata,
    const at::Tensor& mx_scale_q, const at::Tensor& mx_scale_k, const at::Tensor& mx_scale_v)
{
    return mx_fwd_host_impl<true>(q, k, v, out_, cu_seqlens_q_, cu_seqlens_k_, seqused_q_, seqused_k_, max_seqlen_q_,
                                  max_seqlen_k_, page_table_, softmax_scale_, is_causal, window_size_left,
                                  window_size_right, softcap, num_splits, return_lse, scheduler_metadata_, layout,
                                  build_scheduler_metadata, mx_scale_q, mx_scale_k, mx_scale_v);
}
#endif // FA950_MX_PSCALE_DUMP_ENABLED

} // namespace FaMxFwd

#endif // FA950_V4_MX_FWD_HOST_HPP
