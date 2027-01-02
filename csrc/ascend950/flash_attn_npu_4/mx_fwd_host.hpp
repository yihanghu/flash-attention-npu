// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_V4_MX_FWD_HOST_HPP
#define FA950_V4_MX_FWD_HOST_HPP

// Host side of the production native-MXFP8 forward path (design doc 10.2 /
// 10.3 / 10.5 / 10.8).
//
// mha_fwd delegates to mx_fwd_host() as soon as it has classified the call as
// quantMode == kQuantModeMxFp8. The MX path keeps its own self-contained
// pipeline (the kernel self-schedules from MxFwdArgs), while scheduler
// metadata is built through the shared AICPU metadata entry so get_scheduler_metadata,
// build_scheduler_metadata and supplied-metadata provenance behave exactly like
// BF16 / tensorwise FP8. Everything below:
//
//   1. validates the call,
//   2. canonicalises Q / K / V and their E8M0 scales into the contiguous
//      head-major padded buffers the kernel walks (mx_fwd_args.hpp); the eager
//      path reads the device lengths back to the host, while an aclgraph
//      capture stays device-only (no D2H/H2D sync),
//   3. builds or validates the per-batch device metadata (lengths + result
//      row bases) and the scheduler metadata,
//   4. picks the production tile geometry with the SAME constexpr budget
//      arithmetic the device asserts on (fa950_mx_plan) and the BF16-aligned
//      FlashDecode / auto-split policy (fwd_tiling_policy.h),
//   5. launches through launch_fwd() -> launch_fwd_dispatch()'s MX branch, and
//      runs the standalone production fwd_combine when FlashDecode split the KV.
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
// was produced for another quantization mode. The serialized tiling records
// quantMode = 2, and the Python adapter additionally remembers the build mode
// so the check stays enforceable inside an aclgraph capture (the C++ host skips
// the device value read while capturing).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <torch/extension.h>

#include "acl/acl.h"
#include "../../profiling/fa_profiled_command.hpp"
#include "../attention_window.h"
#include "../common/mxfp8/mx_fwd_args.hpp"
#include "../common/mxfp8/mx_fwd_direct.hpp"
#include "../common/mxfp8/mx_inference_only.hpp"
#include "../common/mxfp8/mx_l1_plan.hpp"
#include "../common/quant_mode.hpp"
#include "combine_dispatch.hpp"
#include "fa_metadata_args.h"
#include "fwd_dispatch.hpp"
#include "fwd_tiling_policy.h"
#include "tilingdata.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#ifndef FA950_MX_PSCALE_DUMP_ENABLED
#define FA950_MX_PSCALE_DUMP_ENABLED 0
#endif

namespace FaMxFwd {

// Defined in flash_api.cpp (host TU) right after GetSchedulerMetadataImpl:
// launches the shared AICPU metadata kernel for a native-MXFP8 call. The
// metadata is provenance / auto-FD policy alignment; the MX kernel itself
// self-schedules from MxFwdArgs.
at::Tensor mx_build_scheduler_metadata(FAMetadataArgs args, const at::Tensor& seqlens_k,
                                       const std::optional<at::Tensor>& cu_seqlens_q,
                                       const std::optional<at::Tensor>& seqused_q,
                                       const at::Tensor& launch_cu_seqlens_k, const char* kv_name);

namespace mx_host {

// The production tile geometry constants the device side derives from
// FaMx::kReduceTmpBytes and BlockOnlineSoftmaxMxFwd::kChunkRows. The device TU
// static_asserts both against these names, so a drift breaks the build instead
// of silently changing the UB plan the host budgeted for.
constexpr uint32_t kChunkRows = fa950_mx_plan::kProdChunkRows;
constexpr uint32_t kRedTmpBytes = fa950_mx_plan::kProdRedTmpBytes;
constexpr uint32_t kKvTile = fa950_mx_plan::kProdKvTile;
constexpr uint32_t kKvTile256 = fa950_mx_plan::kProdKvTile256;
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

inline at::Tensor ClampLong(const at::Tensor& t, int64_t lo, int64_t hi)
{
    return at::clamp(t, c10::optional<at::Scalar>(at::Scalar(lo)), c10::optional<at::Scalar>(at::Scalar(hi)));
}

// Exclusive prefix sum of a 1-D device int64 tensor, used by the capture path
// to replace the host CPU loops without a D2H copy.
inline at::Tensor ExclusivePrefix(const at::Tensor& lens)
{
    const int64_t n = lens.numel();
    at::Tensor out = at::zeros({n}, lens.options());
    at::Tensor running = at::zeros({1}, lens.options());
    for (int64_t i = 0; i < n; ++i) {
        out.narrow(0, i, 1).copy_(running);
        running = at::add(running, lens.narrow(0, i, 1));
    }
    return out;
}

// The transposed production UB / L1 / L0 budget of one geometry, all
// constexpr arithmetic from mx_l1_plan.hpp so the host and the device agree
// bit for bit. QK is transposed (A = K zN, B = Q nZ); PV keeps A = P, B = V.
struct Geometry {
    uint32_t dqkPad{0};
    uint32_t dvPad{0};
    uint32_t qTile{0};
    uint32_t kvTile{0};
};

inline bool L0Fits(uint32_t qTile, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad)
{
    using namespace fa950_mx_plan;
    return ZnBytes(kvTile, dqkPad) <= L0A_CAPACITY && NzBytes(dqkPad, qTile) <= L0B_CAPACITY &&
           ZnBytes(qTile, kvTile) <= L0A_CAPACITY && NzBytes(kvTile, dvPad) <= L0B_CAPACITY &&
           static_cast<uint64_t>(qTile) * kvTile * sizeof(float) <= L0C_CAPACITY &&
           static_cast<uint64_t>(qTile) * dvPad * sizeof(float) <= L0C_CAPACITY &&
           static_cast<uint64_t>(qTile) * kvTile * sizeof(float) +
                   static_cast<uint64_t>(qTile) * dvPad * sizeof(float) <=
               L0C_CAPACITY;
}

inline bool GeometryFits(uint32_t qTile, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad)
{
    using namespace fa950_mx_plan;
    const auto ub = MakeUbPlanTransposed(qTile / 2U, kvTile, dvPad, kProdTransposedRedTmpBytes, UB_S_BUF_STAGES,
                                         UB_OTMP_BUF_STAGES, 0U);
    const auto l1 = MakeL1Plan(qTile, kvTile, dqkPad, dvPad, KV_L1_BUF_NUM, P_L1_BUF_NUM);
    return UbFits(ub) && L1Fits(l1) && L0Fits(qTile, kvTile, dqkPad, dvPad) &&
           PScaleHalvesFit(qTile, kvTile, P_L1_BUF_NUM);
}

// Legacy staged geometry is kept for the tree-MX path, which still builds the
// row-major UbPlanStaged / non-transposed QK pipeline (design doc 10.11).
inline bool LegacyL0Fits(uint32_t qTile, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad)
{
    using namespace fa950_mx_plan;
    return ZnBytes(qTile, dqkPad) <= L0A_CAPACITY && NzBytes(dqkPad, kvTile) <= L0B_CAPACITY &&
           ZnBytes(qTile, kvTile) <= L0A_CAPACITY && NzBytes(kvTile, dvPad) <= L0B_CAPACITY &&
           static_cast<uint64_t>(qTile) * kvTile * sizeof(float) <= L0C_CAPACITY &&
           static_cast<uint64_t>(qTile) * dvPad * sizeof(float) <= L0C_CAPACITY;
}

inline bool LegacyGeometryFits(uint32_t qTile, uint32_t kvTile, uint32_t dqkPad, uint32_t dvPad)
{
    using namespace fa950_mx_plan;
    const auto ub =
        MakeUbPlanStaged(qTile / 2U, kvTile, dvPad, kChunkRows, kRedTmpBytes, UB_S_BUF_STAGES, UB_OTMP_BUF_STAGES, 0U);
    const auto l1 = MakeL1Plan(qTile, kvTile, dqkPad, dvPad, KV_L1_BUF_NUM, P_L1_BUF_NUM);
    return UbFits(ub) && L1Fits(l1) && LegacyL0Fits(qTile, kvTile, dqkPad, dvPad) &&
           PScaleHalvesFit(qTile, kvTile, P_L1_BUF_NUM);
}

inline Geometry PadGeometry(int64_t dqk, int64_t dv)
{
    Geometry g{};
    g.dqkPad = RoundUpTo(static_cast<uint64_t>(dqk), 64U);
    g.dvPad = RoundUpTo(static_cast<uint64_t>(dv), 16U);
    g.kvTile = kKvTile;
    g.qTile = 0U;
    return g;
}

inline Geometry PickGeometry(int64_t dqk, int64_t dv)
{
    Geometry g = PadGeometry(dqk, dv);
    for (uint32_t cand : {fa950_mx_plan::kProdQRowsD128, fa950_mx_plan::kProdQRowsD256, fa950_mx_plan::kProdQRows,
                          fa950_mx_plan::kProdQRowsD512}) {
        if (GeometryFits(cand, g.kvTile, g.dqkPad, g.dvPad)) {
            g.qTile = cand;
            return g;
        }
    }
    TORCH_CHECK(false, "native MXFP8 geometry does not fit the Ascend950 L1 / UB / L0 budget: dqk=", dqk, " dv=", dv,
                " dqkPad=", g.dqkPad, " dvPad=", g.dvPad, " kvTile=", g.kvTile);
    return g;
}

inline Geometry PickLegacyGeometry(int64_t dqk, int64_t dv)
{
    Geometry g = PadGeometry(dqk, dv);
    g.qTile = fa950_mx_plan::kProdQRows;
    if (LegacyGeometryFits(fa950_mx_plan::kProdQRowsD128, g.kvTile, g.dqkPad, g.dvPad)) {
        g.qTile = fa950_mx_plan::kProdQRowsD128;
    } else if (!LegacyGeometryFits(fa950_mx_plan::kProdQRows, g.kvTile, g.dqkPad, g.dvPad)) {
        g.qTile = fa950_mx_plan::kProdQRowsD512;
    }
    TORCH_CHECK(LegacyGeometryFits(g.qTile, g.kvTile, g.dqkPad, g.dvPad),
                "legacy native MXFP8 geometry does not fit the Ascend950 L1 / UB / L0 budget: dqk=", dqk, " dv=", dv,
                " dqkPad=", g.dqkPad, " dvPad=", g.dvPad, " qTile=", g.qTile);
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

    CheckMxInferenceOnly(q, k, v, mx_scale_q, mx_scale_k, mx_scale_v);
    const c10::OptionalDeviceGuard deviceGuard(device_of(q));
    const auto current = c10_npu::getCurrentNPUStream();
    const auto aclStream = current.stream(false);
    TORCH_CHECK(!build_scheduler_metadata || !scheduler_metadata_.has_value(),
                "cannot request both automatic and supplied scheduler metadata");

    // ── 1. validation (mirrors BF16 v4 messages) ───────────────────────────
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
    // Dense (non-paged, non-TND) calls may omit seqused_k: every batch uses
    // the allocated KV extent, so the host needs neither a synthetic tensor
    // nor a device readback.
    const bool denseNoSeqK = !isTnd && !paged && !isVarlenK && !seqused_k_.has_value();
    TORCH_CHECK(seqused_k_.has_value() || isVarlenK || denseNoSeqK,
                "950 backend (v4) requires seqused_k when cu_seqlens_k is absent");
    at::Tensor seqlensK;
    if (!denseNoSeqK) {
        seqlensK = seqused_k_.has_value() ? seqused_k_.value() : cu_seqlens_k_.value();
        TORCH_CHECK(seqlensK.is_contiguous(), "seqlens_k must be contiguous");
        TORCH_CHECK(seqlensK.device() == q.device(), "KV lengths must be on the query NPU device");
        TORCH_CHECK(seqlensK.scalar_type() == at::kInt, "seqused_k must have dtype int32");
        TORCH_CHECK(seqlensK.dim() == 1, "seqused_k must be rank 1");
    }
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
    // Padding is shape-only; the Q tile and GQA head fusion are chosen after
    // the per-batch Q lengths are known (section 4).
    const Geometry geo = PadGeometry(dqk, dv);
    const uint32_t dqkPad = geo.dqkPad;
    const uint32_t dvPad = geo.dvPad;
    uint32_t kvTile = geo.kvTile;
    const uint32_t kGroups = dqkPad / fa950_mx_plan::GROUP_SIZE;

    auto requireMxScale = [&](const at::Tensor& s, const char* name) {
        TORCH_CHECK(s.device() == q.device(), name, " must be on the query NPU device");
        // A byte-permuted layout whose innermost E8M0 pair axis is packed
        // (stride(-1)==1, stride(-2)==2) is accepted directly: the direct-read
        // plan walks its token/head/batch strides and the canonical path only
        // merges that packed pair axis. Anything else must be contiguous.
        const bool packedPairs = s.dim() >= 2 && s.size(-1) == 2 && s.stride(-1) == 1 && s.stride(-2) == 2;
        TORCH_CHECK(s.is_contiguous() || packedPairs, name, " must be contiguous");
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

    // ── 2c. capture detection, declared bounds, window normalize ───────────
    // A host-side read of a device value is illegal while the stream is
    // capturing (aclrtMemcpy 107030), so every capture path below stays
    // device-only: no length readback, no CPU-built metadata, no H2D.
    aclmdlRICaptureStatus captureStatus = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    const bool capturing = aclmdlRICaptureGetInfo(aclStream, &captureStatus, nullptr) == ACL_SUCCESS &&
                           captureStatus != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    const uint32_t aicCores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const int64_t declaredQ = seqlenQ;
    // P1-2 kvTile=256 selection. Benchmark comparison of the candidate
    // geometries (D128 q96, D192 q96, D256 q64) against kvTile=128 showed a
    // regression on every shape, so production keeps kvTile=128 (design doc
    // 10.11 P1-2: only enable per shape when GeometryFits passes AND benchmark
    // shows a gain). FLASH_ATTN_MX_TEST_KV_TILE=256 is a verification-only hook
    // that forces the fitting kvTile=256 geometry so the device kvGroups=8
    // path, golden and P-scale zZ DFX stay testable without changing defaults.
    if (!paged && !isTnd && declaredQ > 64 &&
        ((dqk == 128 && dv == 128) || (dqk == 192 && dv == 192) || (dqk == 256 && dv == 256))) {
        const char* testKvTile = std::getenv("FLASH_ATTN_MX_TEST_KV_TILE");
        if (testKvTile != nullptr && std::strcmp(testKvTile, "256") == 0) {
            for (uint32_t cand : {fa950_mx_plan::kProdQRowsD128, fa950_mx_plan::kProdQRowsD256,
                                  fa950_mx_plan::kProdQRows, fa950_mx_plan::kProdQRowsD512}) {
                if (GeometryFits(cand, kKvTile256, dqkPad, dvPad)) {
                    kvTile = kKvTile256;
                    break;
                }
            }
        }
    }
    const int64_t capKv = paged ? static_cast<int64_t>(pageTable.size(1)) * pageBlock
                                : (isTnd ? k.size(0) : (isBnsd ? k.size(2) : k.size(1)));
    const int64_t declaredK = max_seqlen_k_.value_or(capKv);
    int64_t windowLeft = window_size_left;
    int64_t windowRight = window_size_right;
    bool windowIsCausal = false;
    bool windowIsLocal = false;
    fa_window::NormalizeAttentionWindow(is_causal, declaredQ, declaredK, windowLeft, windowRight, windowIsCausal,
                                        windowIsLocal);

    // ── 2d. scheduler metadata (provenance / auto-FD policy alignment) ─────
    at::Tensor mxMetadata;
    const int64_t rawNumSplits = num_splits;
    if (build_scheduler_metadata) {
        if (denseNoSeqK) {
            seqlensK = at::full({batch}, at::Scalar(skvAllocated), q.options().dtype(at::kInt));
        }
        uint32_t metadataBlockDim = aicCores;
        if (declaredQ > 0 && declaredQ <= 16 && declaredK < 1024) {
            const uint64_t decodeTaskUpperBound = static_cast<uint64_t>(batch) * static_cast<uint64_t>(numHeads);
            if (decodeTaskUpperBound > 0U && decodeTaskUpperBound < metadataBlockDim) {
                metadataBlockDim = static_cast<uint32_t>(decodeTaskUpperBound);
            }
        }
        const bool isVarlenKv = !seqused_k_.has_value() && !denseNoSeqK;
        FAMetadataArgs mArgs{};
        mArgs.cuSeqlensQAddr = isTnd ? reinterpret_cast<uint64_t>(cuQ.data_ptr()) : 0;
        mArgs.seqlensQAddr = seqused_q_.has_value() ? reinterpret_cast<uint64_t>(seqused_q_->data_ptr()) : 0;
        mArgs.seqlensKAddr = reinterpret_cast<uint64_t>(seqlensK.data_ptr());
        mArgs.batch = static_cast<uint32_t>(batch);
        mArgs.numHeads = static_cast<uint32_t>(numHeads);
        mArgs.numHeadsK = static_cast<uint32_t>(numHeadsKv);
        mArgs.embeddingSize = static_cast<uint32_t>(dqk);
        mArgs.embeddingSizeV = static_cast<uint32_t>(dv);
        mArgs.maxQSeqlen = static_cast<uint32_t>(seqlenQ);
        mArgs.maskType = windowIsLocal ? 2U : (windowIsCausal ? 1U : 0U);
        mArgs.blockDim = metadataBlockDim;
        mArgs.isVarlen = isTnd ? 1U : 0U;
        mArgs.isVarlenKv = isVarlenKv ? 1U : 0U;
        mArgs.numSplits = static_cast<uint32_t>(rawNumSplits);
        mArgs.hasSequsedQ = seqused_q_.has_value() ? 1U : 0U;
        mArgs.quantMode = kQuantModeMxFp8;
        mArgs.windowSizeLeft = windowLeft;
        mArgs.windowSizeRight = windowRight;
        // Native MXFP8 self-schedules; the AICPU metadata kernel only writes
        // the static tiling (no runtime tiling buffer) for provenance / FD
        // policy alignment with the BF16 path.
        mArgs.runtimeAddr = 0;
        mArgs.cuSeqlensKAddr = 0;
        const at::Tensor launchCuK = isVarlenK ? cuK : seqlensK;
        mxMetadata = mx_build_scheduler_metadata(mArgs, seqlensK, cu_seqlens_q_, seqused_q_, launchCuK,
                                                 seqused_k_.has_value() ? "seqused_k" : "cu_seqlens_k");
    } else if (scheduler_metadata_.has_value()) {
        const auto& metadata = scheduler_metadata_.value();
        TORCH_CHECK(metadata.device() == q.device() && metadata.dtype() == at::kByte && metadata.is_contiguous(),
                    "scheduler_metadata must be a contiguous NPU byte tensor");
        TORCH_CHECK(metadata.nbytes() == fa_metadata::MetadataBytes(false),
                    "scheduler_metadata has incompatible mask/layout size");
        // Design doc 10.5 decision 6: a metadata built for another mode has a
        // different schedule and must be rejected. While capturing the device
        // read is illegal, so the Python adapter's build-mode record guards it.
        if (!capturing) {
            const int64_t modeOffset = static_cast<int64_t>(offsetof(FAInferStaticTilingData, quantMode));
            const auto recorded = metadata.narrow(0, modeOffset, static_cast<int64_t>(sizeof(uint32_t)))
                                      .to(at::Device(at::kCPU))
                                      .view(at::kInt);
            const int32_t recordedMode = recorded.item<int32_t>();
            TORCH_CHECK(recordedMode == static_cast<int32_t>(kQuantModeMxFp8),
                        "scheduler_metadata was built for quantMode=", recordedMode,
                        " but this forward runs quantMode=", static_cast<int32_t>(kQuantModeMxFp8),
                        ": the two schedules are not interchangeable (design doc 10.5 decision 6)");
        }
        mxMetadata = metadata;
    }

    // ── 2e. device-length fast path (eager decode) ─────────────────────────
    // Eager non-TND decode calls with seqused_k + max_seqlen_k would otherwise
    // pay a D2H sync for the per-batch lengths (it also decides which batches
    // are live and how many pages / KV tiles they touch). When the direct-read
    // contract already proves every read is inside the allocated cache / scale
    // capacities for the caller's declared max_seqlen_k, the kernel can read
    // seqused_k directly and the host only needs that declared bound for its
    // geometry and schedule. Any actual length <= the bound is then safe with
    // no host readback; anything outside the direct contract keeps the eager
    // D2H path unchanged.
    const uint32_t gqaGroup = static_cast<uint32_t>(numHeads / numHeadsKv);
    auto chooseQGeometry = [&](int64_t maxQ, bool fusionUniform, uint32_t& headFusionOut, uint32_t& qTileOut) {
        headFusionOut = 1U;
        qTileOut = 0U;
        if (maxQ > 0 && maxQ <= 16 && gqaGroup > 1U && static_cast<uint64_t>(maxQ) * gqaGroup <= 128U &&
            fusionUniform) {
            const uint32_t needRows = static_cast<uint32_t>(maxQ) * gqaGroup;
            for (uint32_t cand : {32U, 64U, 128U}) {
                if (cand >= needRows && GeometryFits(cand, kvTile, dqkPad, dvPad)) {
                    headFusionOut = gqaGroup;
                    qTileOut = cand;
                    return;
                }
            }
        }
        headFusionOut = 1U;
        auto firstFit = [&](std::initializer_list<uint32_t> cands) -> uint32_t {
            for (uint32_t cand : cands) {
                if (GeometryFits(cand, kvTile, dqkPad, dvPad)) {
                    return cand;
                }
            }
            return 0U;
        };
        if (maxQ <= 32) {
            qTileOut = firstFit({32U, 64U, 128U});
        } else if (maxQ <= 64) {
            qTileOut = firstFit({64U, 32U});
        } else {
            qTileOut = firstFit({128U, 96U, 64U, 32U});
        }
    };

    bool deviceKvLen = false;
    if (!capturing && !isTnd && !denseNoSeqK && !seqused_q_.has_value() && seqused_k_.has_value() &&
        max_seqlen_k_.has_value() && declaredK > 0 && declaredK <= capKv && kScaleBytes.size(2) >= declaredK &&
        vScaleBytes.size(2) >= (declaredK + 63) / 64) {
        uint32_t trialHeadFusion = 1U;
        uint32_t trialQTile = 0U;
        chooseQGeometry(seqlenQ, true, trialHeadFusion, trialQTile);
        if (trialQTile != 0U) {
            const uint64_t trialQSeqPad = RoundUpTo(static_cast<uint64_t>(seqlenQ), trialQTile);
            const bool fusedOk = trialHeadFusion == 1U || (trialQSeqPad == trialQTile &&
                                                           CeilDivTo(static_cast<uint64_t>(seqlenQ), trialQTile) == 1U);
            if (fusedOk) {
                const std::vector<int64_t> trialKvLens(static_cast<size_t>(batch), declaredK);
                mx_direct::DirectInputs trial{};
                trial.q = &q;
                trial.k = &k;
                trial.v = &v;
                trial.qScale = &qScaleBytes;
                trial.kScale = &kScaleBytes;
                trial.vScale = &vScaleBytes;
                trial.pageTable = paged ? &pageTable : nullptr;
                trial.isTnd = false;
                trial.isBnsd = isBnsd;
                trial.paged = paged;
                trial.capturing = false;
                trial.batch = batch;
                trial.numHeads = numHeads;
                trial.numHeadsKv = numHeadsKv;
                trial.seqlenQ = seqlenQ;
                trial.pageBlock = pageBlock;
                trial.pageTableCols = paged ? pageTable.size(1) : 0;
                trial.dqk = static_cast<uint32_t>(dqk);
                trial.dv = static_cast<uint32_t>(dv);
                trial.dqkPad = dqkPad;
                trial.dvPad = dvPad;
                trial.kvTile = kvTile;
                trial.kGroups = kGroups;
                trial.taskHeads = static_cast<uint32_t>(numHeads) / trialHeadFusion;
                trial.headFusion = trialHeadFusion;
                trial.effMaxQ = static_cast<uint32_t>(seqlenQ);
                trial.kvLens = &trialKvLens;
                const mx_direct::DirectPlan trialPlan = mx_direct::BuildDirectPlan(trial);
                deviceKvLen = trialPlan.available;
            }
        }
    }

    // Eager paged TND decode with batch == 1 can likewise skip the host
    // readback of cu_seqlens_q and seqused_k: the device reads qStart =
    // cu_seqlens_q[0] and qLen = cu_seqlens_q[1] - cu_seqlens_q[0] directly,
    // and the declared max_seqlen_q bounds every tile load / packing stride.
    // The direct-read contract is checked against the declared bounds first.
    bool deviceTndMeta = false;
    if (!capturing && isTnd && paged && batch == 1 && !seqused_q_.has_value() && seqused_k_.has_value() &&
        max_seqlen_q_.has_value() && max_seqlen_k_.has_value() && q.size(0) > 0 && declaredQ > 0 &&
        declaredQ <= q.size(0) && declaredK > 0 && declaredK <= capKv && kScaleBytes.size(2) >= declaredK &&
        vScaleBytes.size(2) >= (declaredK + 63) / 64) {
        uint32_t trialHeadFusion = 1U;
        uint32_t trialQTile = 0U;
        chooseQGeometry(declaredQ, true, trialHeadFusion, trialQTile);
        if (trialQTile != 0U) {
            const uint64_t trialQSeqPad = RoundUpTo(static_cast<uint64_t>(declaredQ), trialQTile);
            const bool fusedOk =
                trialHeadFusion == 1U ||
                (trialQSeqPad == trialQTile && CeilDivTo(static_cast<uint64_t>(declaredQ), trialQTile) == 1U);
            if (fusedOk) {
                const std::vector<int64_t> trialKvLens(1, declaredK);
                const std::vector<int64_t> trialQOffsets(1, 0);
                const std::vector<int64_t> trialKOff(1, 0);
                const std::vector<int64_t> trialVOff(1, 0);
                mx_direct::DirectInputs trial{};
                trial.q = &q;
                trial.k = &k;
                trial.v = &v;
                trial.qScale = &qScaleBytes;
                trial.kScale = &kScaleBytes;
                trial.vScale = &vScaleBytes;
                trial.pageTable = &pageTable;
                trial.isTnd = true;
                trial.isBnsd = false;
                trial.paged = true;
                trial.capturing = false;
                trial.batch = batch;
                trial.numHeads = numHeads;
                trial.numHeadsKv = numHeadsKv;
                trial.seqlenQ = declaredQ;
                trial.pageBlock = pageBlock;
                trial.pageTableCols = pageTable.size(1);
                trial.dqk = static_cast<uint32_t>(dqk);
                trial.dv = static_cast<uint32_t>(dv);
                trial.dqkPad = dqkPad;
                trial.dvPad = dvPad;
                trial.kvTile = kvTile;
                trial.kGroups = kGroups;
                trial.taskHeads = static_cast<uint32_t>(numHeads) / trialHeadFusion;
                trial.headFusion = trialHeadFusion;
                trial.effMaxQ = static_cast<uint32_t>(declaredQ);
                trial.kvLens = &trialKvLens;
                trial.qOffsets = &trialQOffsets;
                trial.kSrcOffsets = &trialKOff;
                trial.vScaleGroupOffsets = &trialVOff;
                const mx_direct::DirectPlan trialPlan = mx_direct::BuildDirectPlan(trial);
                deviceTndMeta = trialPlan.available;
            }
        }
    }

    // ── 3. per-batch lengths / offsets ─────────────────────────────────────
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
    int64_t minQLen = std::numeric_limits<int64_t>::max();

    // Device-side length tensors, used only by the capture path.
    const auto longOpts = q.options().dtype(at::kLong);
    at::Tensor qLensT, kvLensT, qOffsetsT, kSrcOffsetsT, vScaleGroupOffsetsT;

    if (!capturing) {
        if (deviceTndMeta) {
            qLens[0] = declaredQ;
            kvLens[0] = declaredK;
            qOffsets[0] = 0;
            maxQLenActual = declaredQ;
            minQLen = declaredQ;
            maxKvLen = declaredK;
        } else if (deviceKvLen) {
            for (int64_t b = 0; b < batch; ++b) {
                qLens[b] = seqlenQ;
                kvLens[b] = declaredK;
            }
            maxQLenActual = seqlenQ;
            minQLen = seqlenQ;
            maxKvLen = declaredK;
        } else {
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
                    minQLen = std::min(minQLen, qLen);
                }
            } else {
                for (int64_t b = 0; b < batch; ++b) {
                    qLens[b] = seqlenQ;
                }
                maxQLenActual = seqlenQ;
                minQLen = seqlenQ;
            }

            if (isTnd && !paged) {
                if (isVarlenK) {
                    const at::Tensor cuKCpu = cuK.to(at::Device(at::kCPU)).to(at::kLong);
                    const int64_t* cuKPtr = cuKCpu.data_ptr<int64_t>();
                    TORCH_CHECK(cuKPtr[0] >= 0, "950 backend (v4) requires non-negative Q and KV lengths");
                    for (int64_t b = 0; b < batch; ++b) {
                        TORCH_CHECK(cuKPtr[b + 1] >= cuKPtr[b],
                                    "950 backend (v4) requires non-negative Q and KV lengths");
                        kSrcOffsets[b] = cuKPtr[b];
                    }
                    TORCH_CHECK(cuKPtr[batch] <= k.size(0),
                                "cu_seqlens_k offsets exceed the allocated key token count ", k.size(0));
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
                    TORCH_CHECK(tokOff <= k.size(0), "packed KV lengths exceed the allocated key token count ",
                                k.size(0));
                }
            } else if (denseNoSeqK) {
                for (int64_t b = 0; b < batch; ++b) {
                    kvLens[b] = skvAllocated;
                }
                maxKvLen = skvAllocated;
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
                        TORCH_CHECK(cuKPtr[b + 1] >= cuKPtr[b],
                                    "950 backend (v4) requires non-negative Q and KV lengths");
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
        }
    } else {
        // Capture path: build the int64 length / offset tensors on device.
        if (isTnd) {
            const at::Tensor cuQLong = cuQ.to(at::kLong);
            qOffsetsT = cuQLong.narrow(0, 0, batch);
            const at::Tensor qRegionLensT = cuQLong.narrow(0, 1, batch) - cuQLong.narrow(0, 0, batch);
            qLensT = seqused_q_.has_value() ? seqused_q_->to(at::kLong) : qRegionLensT;
        } else {
            qLensT = at::full({batch}, at::Scalar(seqlenQ), longOpts);
        }
        if (isTnd && !paged) {
            at::Tensor kRegionLensT;
            if (isVarlenK) {
                const at::Tensor cuKLong = cuK.to(at::kLong);
                kSrcOffsetsT = cuKLong.narrow(0, 0, batch);
                kRegionLensT = cuKLong.narrow(0, 1, batch) - cuKLong.narrow(0, 0, batch);
                kvLensT = seqused_k_.has_value() ? seqused_k_->to(at::kLong) : kRegionLensT;
            } else {
                kvLensT = seqused_k_->to(at::kLong);
                kRegionLensT = kvLensT;
                kSrcOffsetsT = ExclusivePrefix(kvLensT);
            }
            // Each packed sequence restarts the V-scale E8M0 groups.
            const at::Tensor regionGroups =
                at::floor(at::div(at::add(kRegionLensT.to(at::kFloat), 63.0f), 64.0f)).to(at::kLong);
            vScaleGroupOffsetsT = ExclusivePrefix(regionGroups);
        } else {
            if (seqused_k_.has_value()) {
                kvLensT = seqused_k_->to(at::kLong);
            } else if (denseNoSeqK) {
                kvLensT = at::full({batch}, at::Scalar(skvAllocated), longOpts);
            } else {
                TORCH_CHECK(!isBnsd, "BNSD KV requires per-batch KV lengths (size = batch), not a cumulative "
                                     "batch+1 list");
                const at::Tensor cuKLong = cuK.to(at::kLong);
                kvLensT = cuKLong.narrow(0, 1, batch) - cuKLong.narrow(0, 0, batch);
            }
        }
    }

    // ── 4. geometry ────────────────────────────────────────────────────────
    int64_t effMaxQ = 0;
    int64_t effMaxKv = 0;
    const int64_t capQ = isTnd ? q.size(0) : seqlenQ;
    if (!capturing) {
        effMaxQ = maxQLenActual;
        effMaxKv = maxKvLen;
    } else {
        effMaxQ = std::min<int64_t>(std::max<int64_t>(seqlenQ, 0), capQ);
        effMaxKv = std::min<int64_t>(std::max<int64_t>(declaredK, 0), capKv);
    }
    // uniformQ is exact for dense (every batch uses seqlenQ) and for eager TND
    // when every packed sequence uses the same length. Capture TND lengths are
    // device-only, so head fusion is disabled there.
    const bool uniformQ = capturing ? (!isTnd) : (minQLen == maxQLenActual);
    uint32_t headFusion = 1U;
    uint32_t qTile = 0U;
    chooseQGeometry(effMaxQ, uniformQ && !(capturing && isTnd), headFusion, qTile);
    TORCH_CHECK(qTile != 0U, "native MXFP8 geometry does not fit the Ascend950 L1 / UB / L0 budget: dqk=", dqk,
                " dv=", dv, " dqkPad=", dqkPad, " dvPad=", dvPad);
    const uint32_t taskHeads = static_cast<uint32_t>(numHeads) / headFusion;
    uint32_t qSeqPad = 0;
    uint32_t kvSeqPad = 0;
    if (!capturing) {
        qSeqPad = RoundUpTo(static_cast<uint64_t>(maxQLenActual), qTile);
        // kvSeqPad is never 0 so the canonical K / V / V-scale buffers always own a
        // real allocation; the tile count below still follows maxKvSeqlen, so a
        // zero-length KV never makes the kernel walk a tile.
        kvSeqPad = RoundUpTo(static_cast<uint64_t>(std::max<int64_t>(maxKvLen, 1)), kvTile);
    } else {
        qSeqPad = RoundUpTo(static_cast<uint64_t>(std::max<int64_t>(capQ, 0)), qTile);
        kvSeqPad = RoundUpTo(static_cast<uint64_t>(std::max<int64_t>(capKv, 1)), kvTile);
    }
    if (headFusion > 1U) {
        TORCH_CHECK(qSeqPad == qTile && CeilDivTo(static_cast<uint64_t>(effMaxQ), qTile) == 1U,
                    "fused MXFP8 heads require one Q tile per batch");
    }
    const uint32_t kvGroupsPerPlane = kvSeqPad / 64U;
    const int64_t vScaleCols = (isTnd && !paged) ? vScaleBytes.size(2) : vScaleBytes.size(3);

    mx_direct::DirectInputs directInputs{};
    directInputs.q = &q;
    directInputs.k = &k;
    directInputs.v = &v;
    directInputs.qScale = &qScaleBytes;
    directInputs.kScale = &kScaleBytes;
    directInputs.vScale = &vScaleBytes;
    directInputs.pageTable = paged ? &pageTable : nullptr;
    directInputs.isTnd = isTnd;
    directInputs.isBnsd = isBnsd;
    directInputs.paged = paged;
    directInputs.capturing = capturing;
    directInputs.batch = batch;
    directInputs.numHeads = numHeads;
    directInputs.numHeadsKv = numHeadsKv;
    directInputs.seqlenQ = seqlenQ;
    directInputs.pageBlock = pageBlock;
    directInputs.pageTableCols = paged ? pageTable.size(1) : 0;
    directInputs.dqk = static_cast<uint32_t>(dqk);
    directInputs.dv = static_cast<uint32_t>(dv);
    directInputs.dqkPad = dqkPad;
    directInputs.dvPad = dvPad;
    directInputs.kvTile = kvTile;
    directInputs.kGroups = kGroups;
    directInputs.taskHeads = taskHeads;
    directInputs.headFusion = headFusion;
    directInputs.effMaxQ = static_cast<uint32_t>(effMaxQ);
    directInputs.kvLens = &kvLens;
    directInputs.qOffsets = &qOffsets;
    directInputs.kSrcOffsets = &kSrcOffsets;
    directInputs.vScaleGroupOffsets = &vScaleGroupOffsets;
    const mx_direct::DirectPlan directPlan = mx_direct::BuildDirectPlan(directInputs);
    const bool direct = directPlan.available;

    // Allocate each canonical buffer with the zero / E8M0_ONE fill only when at
    // least one padded row or column survives the copies below. Buffers whose
    // full extent is overwritten skip the device fill entirely.
    bool qRowsFull = false;
    bool qScaleFull = false;
    if (headFusion > 1U) {
        const uint64_t fusedRows = static_cast<uint64_t>(effMaxQ) * headFusion;
        const bool rowsFull = qSeqPad == fusedRows && qTile == fusedRows;
        qRowsFull = rowsFull && dqk == dqkPad;
        qScaleFull = rowsFull;
    } else if (capturing) {
        if (isTnd) {
            const bool rowsFull = qSeqPad > 0 && q.size(0) > 0;
            qRowsFull = rowsFull && dqk == dqkPad;
            qScaleFull = rowsFull;
        } else {
            const bool rowsFull = qSeqPad == static_cast<uint64_t>(seqlenQ);
            qRowsFull = rowsFull && dqk == dqkPad;
            qScaleFull = rowsFull;
        }
    } else {
        const bool rowsFull = isTnd ? (uniformQ && qSeqPad == static_cast<uint64_t>(effMaxQ))
                                    : (qSeqPad == static_cast<uint64_t>(seqlenQ));
        qRowsFull = rowsFull && dqk == dqkPad;
        qScaleFull = rowsFull;
    }
    bool kRowsFull = false;
    bool vRowsFull = false;
    bool kScaleFull = false;
    bool vScaleFull = false;
    if (!capturing) {
        bool allKvRows = true;
        for (int64_t b = 0; b < batch; ++b) {
            if (kvLens[b] != static_cast<int64_t>(kvSeqPad)) {
                allKvRows = false;
                break;
            }
        }
        kRowsFull = allKvRows && dqk == dqkPad;
        vRowsFull = allKvRows && dv == dvPad;
        kScaleFull = allKvRows;
        bool allGroups = vScaleCols == dvPad;
        if (allGroups) {
            for (int64_t b = 0; b < batch; ++b) {
                if (((kvLens[b] + 63) / 64) != static_cast<int64_t>(kvGroupsPerPlane)) {
                    allGroups = false;
                    break;
                }
            }
        }
        vScaleFull = allGroups;
    } else if (isTnd && !paged) {
        const bool hasK = k.size(0) > 0;
        kRowsFull = hasK && dqk == dqkPad;
        vRowsFull = hasK && dv == dvPad;
        kScaleFull = hasK;
        vScaleFull = vScaleBytes.size(0) > 0 && vScaleCols == dvPad;
    } else {
        const int64_t kScaleCols = kScaleBytes.size(2);
        const int64_t vSlots = vScaleBytes.size(2);
        if (paged) {
            const int64_t nPagesCap =
                std::min<int64_t>(pageTable.size(1), static_cast<int64_t>(CeilDivTo(kvSeqPad, pageBlock)));
            const bool rowsFull = nPagesCap > 0 && nPagesCap * pageBlock >= static_cast<int64_t>(kvSeqPad);
            kRowsFull = rowsFull && dqk == dqkPad;
            vRowsFull = rowsFull && dv == dvPad;
        } else {
            const int64_t copyKv = std::min<int64_t>(capKv, kvSeqPad);
            const bool rowsFull = copyKv == static_cast<int64_t>(kvSeqPad) && kvSeqPad > 0;
            kRowsFull = rowsFull && dqk == dqkPad;
            vRowsFull = rowsFull && dv == dvPad;
        }
        kScaleFull = std::min<int64_t>(kScaleCols, kvSeqPad) == static_cast<int64_t>(kvSeqPad) && kvSeqPad > 0;
        const int64_t copyG = std::min<int64_t>(vSlots, kvGroupsPerPlane);
        vScaleFull = copyG == static_cast<int64_t>(kvGroupsPerPlane) && kvSeqPad > 0 && vScaleCols == dvPad;
    }

    // ── 5. canonical operands ──────────────────────────────────────────────
    at::Tensor qCanon, kCanon, vCanon, qScaleCanon, kScaleCanon, vScaleCanon;
    if (!direct) {
        const auto byteOpts = q.options().dtype(at::kByte);
        const auto allocCanon = [&](bool full, int64_t fill, std::vector<int64_t> sizes) {
            return full ? at::empty(sizes, byteOpts) : at::full(sizes, fill, byteOpts);
        };
        qCanon = allocCanon(qRowsFull, 0, {batch, taskHeads, qSeqPad, dqkPad});
        kCanon = allocCanon(kRowsFull, 0, {batch, numHeadsKv, kvSeqPad, dqkPad});
        vCanon = allocCanon(vRowsFull, 0, {batch, numHeadsKv, kvSeqPad, dvPad});
        qScaleCanon = allocCanon(qScaleFull, kE8M0One, {batch, taskHeads, qSeqPad, kGroups});
        kScaleCanon = allocCanon(kScaleFull, kE8M0One, {batch, numHeadsKv, kvSeqPad, kGroups});
        vScaleCanon = allocCanon(vScaleFull, kE8M0One, {batch, numHeadsKv, kvGroupsPerPlane, dvPad, 2});

        if (!capturing) {
            if (isTnd) {
                const at::Tensor qFlat = AsBytes(q);
                const at::Tensor qScaleFlat = qScaleBytes.reshape({q.size(0), numHeads, static_cast<int64_t>(kGroups)});
                if (headFusion > 1U) {
                    const int64_t qs0 = qFlat.stride(0);
                    const int64_t qs1 = qFlat.stride(1);
                    const int64_t qs2 = qFlat.stride(2);
                    const int64_t ps0 = qScaleFlat.stride(0);
                    const int64_t ps1 = qScaleFlat.stride(1);
                    const int64_t ps2 = qScaleFlat.stride(2);
                    const int64_t fusedHeads = static_cast<int64_t>(headFusion);
                    const int64_t tasks = static_cast<int64_t>(taskHeads);
                    for (int64_t b = 0; b < batch; ++b) {
                        const int64_t qLen = qLens[b];
                        if (qLen == 0) {
                            continue;
                        }
                        const int64_t qOff = qOffsets[b];
                        const at::Tensor qSrc =
                            qFlat.narrow(0, qOff, qLen)
                                .as_strided({tasks, fusedHeads, qLen, dqk}, {qs1 * fusedHeads, qs1, qs0, qs2});
                        const at::Tensor qDst = qCanon.select(0, b).as_strided(
                            {tasks, fusedHeads, qLen, dqk},
                            {static_cast<int64_t>(qTile) * dqkPad, qLen * dqkPad, dqkPad, 1});
                        qDst.copy_(qSrc);
                        const at::Tensor sSrc =
                            qScaleFlat.narrow(0, qOff, qLen)
                                .as_strided({tasks, fusedHeads, qLen, static_cast<int64_t>(kGroups)},
                                            {ps1 * fusedHeads, ps1, ps0, ps2});
                        const at::Tensor sDst = qScaleCanon.select(0, b).as_strided(
                            {tasks, fusedHeads, qLen, static_cast<int64_t>(kGroups)},
                            {static_cast<int64_t>(qTile) * kGroups, qLen * kGroups, kGroups, 1});
                        sDst.copy_(sSrc);
                    }
                } else {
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
                }
            } else {
                const at::Tensor qBytes = AsBytes(q);
                const at::Tensor src = isBnsd ? qBytes : qBytes.transpose(1, 2); // [B, Hq, Sq, dqk]
                const at::Tensor qScaleFlat =
                    qScaleBytes.reshape({batch, numHeads, qScaleBytes.size(2), static_cast<int64_t>(kGroups)});
                if (headFusion > 1U) {
                    const int64_t fusedHeads = static_cast<int64_t>(headFusion);
                    const int64_t tasks = static_cast<int64_t>(taskHeads);
                    const at::Tensor qSrc = src.as_strided(
                        {batch, tasks, fusedHeads, seqlenQ, dqk},
                        {src.stride(0), src.stride(1) * fusedHeads, src.stride(1), src.stride(2), src.stride(3)});
                    const at::Tensor qDst =
                        qCanon.as_strided({batch, tasks, fusedHeads, seqlenQ, dqk},
                                          {tasks * static_cast<int64_t>(qTile) * dqkPad,
                                           static_cast<int64_t>(qTile) * dqkPad, seqlenQ * dqkPad, dqkPad, 1});
                    qDst.copy_(qSrc);
                    const at::Tensor sSrc =
                        qScaleFlat.as_strided({batch, tasks, fusedHeads, seqlenQ, static_cast<int64_t>(kGroups)},
                                              {qScaleFlat.stride(0), qScaleFlat.stride(1) * fusedHeads,
                                               qScaleFlat.stride(1), qScaleFlat.stride(2), qScaleFlat.stride(3)});
                    const at::Tensor sDst =
                        qScaleCanon.as_strided({batch, tasks, fusedHeads, seqlenQ, static_cast<int64_t>(kGroups)},
                                               {tasks * static_cast<int64_t>(qTile) * kGroups,
                                                static_cast<int64_t>(qTile) * kGroups, seqlenQ * kGroups, kGroups, 1});
                    sDst.copy_(sSrc);
                } else {
                    qCanon.narrow(2, 0, seqlenQ).narrow(3, 0, dqk).copy_(src);
                    qScaleCanon.narrow(2, 0, seqlenQ).copy_(qScaleFlat.narrow(2, 0, seqlenQ));
                }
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
                    const at::Tensor vScaleRows =
                        vScaleBytes.select(0, b).narrow(1, 0, usedGroupsB).narrow(2, 0, vScaleCols);
                    vScaleCanon.select(0, b).narrow(1, 0, usedGroupsB).narrow(2, 0, vScaleCols).copy_(vScaleRows);
                }
            }
        } else {
            // Capture path: aclgraph-safe canonicalisation. Every gather uses
            // device-side index tensors and masks padded / unused rows with the
            // canonical zero / E8M0_ONE fill, so no host read of device values and
            // no H2D copy is ever issued during capture.
            const at::Tensor zeroFill = at::zeros({1}, byteOpts);
            const at::Tensor oneFill = at::full({1}, kE8M0One, byteOpts);
            const int64_t lastQ = q.size(0) - 1;

            if (isTnd) {
                if (qSeqPad > 0 && q.size(0) > 0) {
                    const at::Tensor qFlat = AsBytes(q);
                    const at::Tensor qScaleFlat =
                        qScaleBytes.reshape({q.size(0), numHeads, static_cast<int64_t>(kGroups)});
                    const at::Tensor rowsQ = at::arange(static_cast<int64_t>(qSeqPad), longOpts);
                    for (int64_t b = 0; b < batch; ++b) {
                        const at::Tensor idx = ClampLong(qOffsetsT[b] + rowsQ, 0, lastQ);
                        const at::Tensor maskQ = rowsQ < qLensT[b];
                        const at::Tensor gatheredQ = qFlat.index_select(0, idx);
                        const at::Tensor maskedQ = at::where(maskQ.unsqueeze(1).unsqueeze(2), gatheredQ, zeroFill);
                        qCanon.select(0, b).narrow(1, 0, qSeqPad).narrow(2, 0, dqk).copy_(maskedQ.transpose(0, 1));
                        const at::Tensor gatheredS = qScaleFlat.index_select(0, idx);
                        const at::Tensor maskedS = at::where(maskQ.unsqueeze(1).unsqueeze(2), gatheredS, oneFill);
                        qScaleCanon.select(0, b).narrow(1, 0, qSeqPad).copy_(maskedS.transpose(0, 1));
                    }
                }
            } else {
                const at::Tensor qBytes = AsBytes(q);
                const at::Tensor src = isBnsd ? qBytes : qBytes.transpose(1, 2); // [B, Hq, Sq, dqk]
                const at::Tensor qScaleFlat =
                    qScaleBytes.reshape({batch, numHeads, qScaleBytes.size(2), static_cast<int64_t>(kGroups)});
                if (headFusion > 1U) {
                    const int64_t fusedHeads = static_cast<int64_t>(headFusion);
                    const int64_t tasks = static_cast<int64_t>(taskHeads);
                    const at::Tensor qSrc = src.as_strided(
                        {batch, tasks, fusedHeads, seqlenQ, dqk},
                        {src.stride(0), src.stride(1) * fusedHeads, src.stride(1), src.stride(2), src.stride(3)});
                    const at::Tensor qDst =
                        qCanon.as_strided({batch, tasks, fusedHeads, seqlenQ, dqk},
                                          {tasks * static_cast<int64_t>(qTile) * dqkPad,
                                           static_cast<int64_t>(qTile) * dqkPad, seqlenQ * dqkPad, dqkPad, 1});
                    qDst.copy_(qSrc);
                    const at::Tensor sSrc =
                        qScaleFlat.as_strided({batch, tasks, fusedHeads, seqlenQ, static_cast<int64_t>(kGroups)},
                                              {qScaleFlat.stride(0), qScaleFlat.stride(1) * fusedHeads,
                                               qScaleFlat.stride(1), qScaleFlat.stride(2), qScaleFlat.stride(3)});
                    const at::Tensor sDst =
                        qScaleCanon.as_strided({batch, tasks, fusedHeads, seqlenQ, static_cast<int64_t>(kGroups)},
                                               {tasks * static_cast<int64_t>(qTile) * kGroups,
                                                static_cast<int64_t>(qTile) * kGroups, seqlenQ * kGroups, kGroups, 1});
                    sDst.copy_(sSrc);
                } else {
                    qCanon.narrow(2, 0, seqlenQ).narrow(3, 0, dqk).copy_(src);
                    qScaleCanon.narrow(2, 0, seqlenQ).copy_(qScaleFlat.narrow(2, 0, seqlenQ));
                }
            }

            if (isTnd && !paged) {
                const int64_t totalK = k.size(0);
                const at::Tensor kFlat = AsBytes(k);
                const at::Tensor vFlat = AsBytes(v);
                const at::Tensor kScaleFlat = kScaleBytes.reshape({totalK, numHeadsKv, static_cast<int64_t>(kGroups)});
                const at::Tensor rowsKv = at::arange(static_cast<int64_t>(kvSeqPad), longOpts);
                if (totalK > 0) {
                    for (int64_t b = 0; b < batch; ++b) {
                        const at::Tensor idx = ClampLong(kSrcOffsetsT[b] + rowsKv, 0, totalK - 1);
                        const at::Tensor maskK = rowsKv < kvLensT[b];
                        const at::Tensor condK = maskK.unsqueeze(1).unsqueeze(2);
                        const at::Tensor gatheredK = kFlat.index_select(0, idx);
                        const at::Tensor maskedK = at::where(condK, gatheredK, zeroFill);
                        kCanon.select(0, b).narrow(1, 0, kvSeqPad).narrow(2, 0, dqk).copy_(maskedK.transpose(0, 1));
                        const at::Tensor gatheredV = vFlat.index_select(0, idx);
                        const at::Tensor maskedV = at::where(condK, gatheredV, zeroFill);
                        vCanon.select(0, b).narrow(1, 0, kvSeqPad).narrow(2, 0, dv).copy_(maskedV.transpose(0, 1));
                        const at::Tensor gatheredS = kScaleFlat.index_select(0, idx);
                        const at::Tensor maskedS = at::where(condK, gatheredS, oneFill);
                        kScaleCanon.select(0, b).narrow(1, 0, kvSeqPad).copy_(maskedS.transpose(0, 1));
                    }
                }
                const int64_t vSlots = vScaleBytes.size(0);
                if (vSlots > 0) {
                    const at::Tensor rowsG = at::arange(static_cast<int64_t>(kvGroupsPerPlane), longOpts);
                    for (int64_t b = 0; b < batch; ++b) {
                        const at::Tensor idxG = ClampLong(vScaleGroupOffsetsT[b] + rowsG, 0, vSlots - 1);
                        at::Tensor gathered =
                            vScaleBytes.index_select(0, idxG).narrow(2, 0, vScaleCols).permute({1, 0, 2, 3});
                        const at::Tensor maskG = (rowsG * 64) < kvLensT[b];
                        gathered = at::where(maskG.unsqueeze(0).unsqueeze(2).unsqueeze(3), gathered, oneFill);
                        vScaleCanon.select(0, b)
                            .narrow(1, 0, kvGroupsPerPlane)
                            .narrow(2, 0, vScaleCols)
                            .copy_(gathered);
                    }
                }
            } else {
                // Dense BSND/BNSD or paged K/V + K scale, non-TND V scale.
                const at::Tensor kScaleFlat =
                    kScaleBytes.reshape({batch, numHeadsKv, kScaleBytes.size(2), static_cast<int64_t>(kGroups)});
                const int64_t kScaleCols = kScaleBytes.size(2);
                const int64_t vSlots = vScaleBytes.size(2);
                if (paged) {
                    const at::Tensor kPagedBytes = AsBytes(k);
                    const at::Tensor vPagedBytes = AsBytes(v);
                    const int64_t nPagesCap =
                        std::min<int64_t>(pageTable.size(1), static_cast<int64_t>(CeilDivTo(kvSeqPad, pageBlock)));
                    if (nPagesCap > 0) {
                        const int64_t pageRows = nPagesCap * pageBlock;
                        const int64_t copyRows = std::min<int64_t>(pageRows, kvSeqPad);
                        const at::Tensor rowsPage = at::arange(copyRows, longOpts);
                        for (int64_t b = 0; b < batch; ++b) {
                            // Design doc 10.8: out-of-range ids are UB (no clamp).
                            const at::Tensor pageId = pageTable.select(0, b).narrow(0, 0, nPagesCap).to(at::kLong);
                            const at::Tensor kPages = kPagedBytes.index_select(0, pageId)
                                                          .reshape({pageRows, numHeadsKv, dqk})
                                                          .narrow(0, 0, copyRows);
                            const at::Tensor vPages = vPagedBytes.index_select(0, pageId)
                                                          .reshape({pageRows, numHeadsKv, dv})
                                                          .narrow(0, 0, copyRows);
                            const at::Tensor condK = (rowsPage < kvLensT[b]).unsqueeze(1).unsqueeze(2);
                            kCanon.select(0, b)
                                .narrow(1, 0, copyRows)
                                .narrow(2, 0, dqk)
                                .copy_(at::where(condK, kPages, zeroFill).transpose(0, 1));
                            vCanon.select(0, b)
                                .narrow(1, 0, copyRows)
                                .narrow(2, 0, dv)
                                .copy_(at::where(condK, vPages, zeroFill).transpose(0, 1));
                        }
                    }
                } else {
                    const at::Tensor kDenseBytes = AsBytes(k);
                    const at::Tensor vDenseBytes = AsBytes(v);
                    // Capture dense static bound; kvSeqPad covers the whole capacity,
                    // so copyKv is capKv (or its tile-rounded upper bound).
                    const int64_t copyKv = std::min<int64_t>(capKv, kvSeqPad);
                    if (copyKv > 0) {
                        const at::Tensor rowsKv = at::arange(copyKv, longOpts);
                        const at::Tensor idx = ClampLong(rowsKv, 0, capKv - 1);
                        for (int64_t b = 0; b < batch; ++b) {
                            const at::Tensor maskKv = rowsKv < kvLensT[b];
                            if (isBnsd) {
                                const at::Tensor condB = maskKv.unsqueeze(0).unsqueeze(2);
                                const at::Tensor kB = kDenseBytes.select(0, b).index_select(1, idx);
                                const at::Tensor vB = vDenseBytes.select(0, b).index_select(1, idx);
                                kCanon.select(0, b)
                                    .narrow(1, 0, copyKv)
                                    .narrow(2, 0, dqk)
                                    .copy_(at::where(condB, kB, zeroFill));
                                vCanon.select(0, b)
                                    .narrow(1, 0, copyKv)
                                    .narrow(2, 0, dv)
                                    .copy_(at::where(condB, vB, zeroFill));
                            } else {
                                const at::Tensor condS = maskKv.unsqueeze(1).unsqueeze(2);
                                const at::Tensor kB = kDenseBytes.select(0, b).index_select(0, idx);
                                const at::Tensor vB = vDenseBytes.select(0, b).index_select(0, idx);
                                kCanon.select(0, b)
                                    .narrow(1, 0, copyKv)
                                    .narrow(2, 0, dqk)
                                    .copy_(at::where(condS, kB, zeroFill).transpose(0, 1));
                                vCanon.select(0, b)
                                    .narrow(1, 0, copyKv)
                                    .narrow(2, 0, dv)
                                    .copy_(at::where(condS, vB, zeroFill).transpose(0, 1));
                            }
                        }
                    }
                }
                const int64_t copyK = std::min<int64_t>(kScaleCols, kvSeqPad);
                if (copyK > 0) {
                    const at::Tensor rowsK = at::arange(copyK, longOpts);
                    const at::Tensor idxK = ClampLong(rowsK, 0, kScaleCols - 1);
                    for (int64_t b = 0; b < batch; ++b) {
                        const at::Tensor gathered = kScaleFlat.select(0, b).index_select(1, idxK);
                        const at::Tensor cond = (rowsK < kvLensT[b]).unsqueeze(0).unsqueeze(2);
                        kScaleCanon.select(0, b).narrow(1, 0, copyK).copy_(at::where(cond, gathered, oneFill));
                    }
                }
                const int64_t copyG = std::min<int64_t>(vSlots, kvGroupsPerPlane);
                if (copyG > 0) {
                    const at::Tensor rowsG = at::arange(copyG, longOpts);
                    const at::Tensor idxG = ClampLong(rowsG, 0, vSlots - 1);
                    for (int64_t b = 0; b < batch; ++b) {
                        const at::Tensor gathered =
                            vScaleBytes.select(0, b).index_select(1, idxG).narrow(2, 0, vScaleCols);
                        const at::Tensor cond = ((rowsG * 64) < kvLensT[b]).unsqueeze(0).unsqueeze(2).unsqueeze(3);
                        vScaleCanon.select(0, b)
                            .narrow(1, 0, copyG)
                            .narrow(2, 0, vScaleCols)
                            .copy_(at::where(cond, gathered, oneFill));
                    }
                }
                (void)lastQ;
            }
        }
    }

    // ── 7. per-batch device metadata ───────────────────────────────────────
    // For eager batch == 1 the two metadata arrays collapse to (qLen, kvLen)
    // and token base 0, so they travel in reservedAddr with no H2D copy.
    const bool inlineMeta = !capturing && batch == 1 && (!isTnd || qOffsets[0] == 0);
    at::Tensor seqlenMeta;
    at::Tensor tokenBase;
    at::Tensor directMeta;
    if (!capturing && !inlineMeta) {
        at::Tensor seqlenMetaCpu;
        if (!deviceKvLen) {
            seqlenMetaCpu = at::empty({batch, 2}, at::device(at::kCPU).dtype(at::kInt));
        }
        const at::Tensor tokenBaseCpu = at::empty({batch, 2}, at::device(at::kCPU).dtype(at::kLong));
        {
            int32_t* meta = deviceKvLen ? nullptr : seqlenMetaCpu.data_ptr<int32_t>();
            int64_t* tok = tokenBaseCpu.data_ptr<int64_t>();
            for (int64_t b = 0; b < batch; ++b) {
                if (meta != nullptr) {
                    meta[b * 2 + 0] = static_cast<int32_t>(qLens[b]);
                    meta[b * 2 + 1] = static_cast<int32_t>(kvLens[b]);
                }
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
        if (!deviceKvLen) {
            seqlenMeta = seqlenMetaCpu.to(q.device());
        }
        tokenBase = tokenBaseCpu.to(q.device());
    } else if (capturing) {
        seqlenMeta = at::stack({qLensT.to(at::kInt).unsqueeze(1), kvLensT.to(at::kInt).unsqueeze(1)}, 1).contiguous();
        at::Tensor outBase;
        at::Tensor lseBase;
        if (isTnd) {
            outBase = qOffsetsT * (numHeads * dv);
            lseBase = qOffsetsT;
        } else {
            const at::Tensor idx = at::arange(batch, longOpts);
            outBase = idx * (seqlenQ * numHeads * dv);
            lseBase = idx * (numHeads * seqlenQ);
        }
        tokenBase = at::stack({outBase, lseBase}, 1).contiguous();
    }
    if (direct && directPlan.metaNeeded) {
        const at::Tensor metaCpu = at::empty({batch, 3}, at::device(at::kCPU).dtype(at::kLong));
        int64_t* metaPtr = metaCpu.data_ptr<int64_t>();
        std::copy(directPlan.meta.begin(), directPlan.meta.end(), metaPtr);
        directMeta = metaCpu.to(q.device());
    }

    // ── 8. FlashDecode split (BF16-aligned eligibility / policy) ──────────
    const uint32_t fdGroupSize = static_cast<uint32_t>(numHeads / numHeadsKv);
    const bool minQPositive = capturing ? effMaxQ > 0 : minQLen > 0;
    const bool fdShapeSupported = !windowIsLocal && minQPositive && effMaxQ > 0 && effMaxQ <= 16 && effMaxKv >= 1024 &&
                                  static_cast<uint64_t>(effMaxQ) * fdGroupSize <= 128 && rawNumSplits != 1;
    const uint32_t qTilesPerBatch = CeilDivTo(static_cast<uint64_t>(effMaxQ), qTile);
    const uint64_t baseNum =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(taskHeads) * static_cast<uint64_t>(qTilesPerBatch);
    const uint32_t repKvTiles = CeilDivTo(static_cast<uint64_t>(effMaxKv), kvTile);
    const uint32_t repRowNum = static_cast<uint32_t>(effMaxQ);
    const bool singleRowDecode = effMaxQ == 1;
    const uint32_t cfdMax = std::min<uint32_t>(aicCores, MAX_FD_ACTIVE_CORE_NUM);
    const uint64_t partialCap = baseNum > 0 ? (MAX_FD_PARTIAL_NUM / baseNum) : 0;
    const bool fdEligible = fdShapeSupported && baseNum > 0 &&
                            baseNum <= static_cast<uint64_t>(MAX_FD_COMBINE_TASK_NUM) && cfdMax >= 2 && partialCap >= 2;

    uint32_t effectiveSplit = 1U;
    if (fdEligible) {
        if (rawNumSplits == 0) {
            effectiveSplit = fa950_plan::FdAutoSplit(static_cast<uint32_t>(baseNum), cfdMax, repKvTiles, repRowNum,
                                                     singleRowDecode, static_cast<uint32_t>(partialCap));
        } else if (rawNumSplits > 1) {
            effectiveSplit = static_cast<uint32_t>(std::min<int64_t>(rawNumSplits, static_cast<int64_t>(partialCap)));
        }
    }
    const bool flashDecode = fdEligible && effectiveSplit >= 2U;
    const uint32_t numSplits = flashDecode ? effectiveSplit : 1U;
    const uint32_t kvTilesPerSplit = flashDecode ? std::max<uint32_t>(1U, (repKvTiles + numSplits - 1U) / numSplits)
                                                 : std::max<uint32_t>(repKvTiles, 1U);
    // fwd_combine caps the split count at 256 (see mha_combine).
    TORCH_CHECK(numSplits <= 256U, "FlashAttention combine only supports num_splits at most 256");

    at::Tensor partialO;
    at::Tensor partialLse;
    const int64_t totalQ = q.size(0);
    if (flashDecode) {
        if (isTnd) {
            partialO = at::zeros({numSplits, numHeads, totalQ, dv}, q.options().dtype(at::kFloat));
            partialLse = at::zeros({numSplits, numHeads, totalQ}, q.options().dtype(at::kFloat));
        } else {
            partialO = at::empty({numSplits, batch, numHeads, seqlenQ, dv}, q.options().dtype(at::kFloat));
            partialLse = at::empty({numSplits, batch, numHeads, seqlenQ}, q.options().dtype(at::kFloat));
        }
    }

    // ── 9. schedule ────────────────────────────────────────────────────────
    const uint64_t totalTasks = baseNum * numSplits;
    const uint32_t launchBlockDim =
        static_cast<uint32_t>(std::max<uint64_t>(1U, std::min<uint64_t>(aicCores, totalTasks)));

    const float scale = softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(dqk)));

    // ── 10. launch ABI ─────────────────────────────────────────────────────
    MxFwdArgs args{};
    args.qAddr = direct ? reinterpret_cast<uint64_t>(q.data_ptr()) : AddrOf(qCanon);
    args.qScaleAddr = direct ? AddrOf(qScaleBytes) : AddrOf(qScaleCanon);
    args.kAddr = direct ? reinterpret_cast<uint64_t>(k.data_ptr()) : AddrOf(kCanon);
    args.kScaleAddr = direct ? AddrOf(kScaleBytes) : AddrOf(kScaleCanon);
    args.vAddr = direct ? reinterpret_cast<uint64_t>(v.data_ptr()) : AddrOf(vCanon);
    args.vScaleAddr = direct ? AddrOf(vScaleBytes) : AddrOf(vScaleCanon);
    args.outAddr = AddrOf(out);
    args.lseAddr = return_lse ? AddrOf(softmaxlse) : 0U;
    args.partialOAddr = flashDecode ? AddrOf(partialO) : 0U;
    args.partialLseAddr = flashDecode ? AddrOf(partialLse) : 0U;
    args.pScaleDumpAddr = 0U; // production never reads the consumed L1P P scale back
    if (deviceTndMeta) {
        // Device TND metadata: qStart / qLen come from cu_seqlens_q and kvLen
        // from seqused_k, all read by the kernel; maxQSeqlen travels inline as
        // the declared Q bound. The output / partial token bases are derived
        // from qStart on the device (tokenBaseAddr stays 0).
        args.seqlenMetaAddr = 0U;
        args.tokenBaseAddr = 0U;
        args.reservedAddr = static_cast<uint64_t>(static_cast<uint32_t>(qLens[0])) << 32;
        args.sequsedKAddr = reinterpret_cast<uint64_t>(seqused_k_->data_ptr());
        args.cuSeqQAddr = reinterpret_cast<uint64_t>(cuQ.data_ptr());
    } else if (deviceKvLen) {
        // qLen travels inline (all batches share seqlenQ); kvLen is read from
        // the caller's device seqused_k tensor by the kernel itself.
        args.seqlenMetaAddr = 0U;
        args.tokenBaseAddr = inlineMeta ? 0U : AddrOf(tokenBase);
        args.reservedAddr = static_cast<uint64_t>(static_cast<uint32_t>(qLens[0])) << 32;
        args.sequsedKAddr = reinterpret_cast<uint64_t>(seqused_k_->data_ptr());
    } else if (inlineMeta) {
        args.seqlenMetaAddr = 0U;
        args.tokenBaseAddr = 0U;
        args.reservedAddr = (static_cast<uint64_t>(static_cast<uint32_t>(qLens[0])) << 32) |
                            static_cast<uint64_t>(static_cast<uint32_t>(kvLens[0]));
    } else {
        args.seqlenMetaAddr = AddrOf(seqlenMeta);
        args.tokenBaseAddr = AddrOf(tokenBase);
        args.reservedAddr = 0U;
    }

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
    args.maxQSeqlen = static_cast<uint32_t>(effMaxQ);
    args.maxKvSeqlen = static_cast<uint32_t>(effMaxKv);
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
    args.lseHeadStride = isTnd ? static_cast<uint32_t>(totalQ) : static_cast<uint32_t>(seqlenQ);
    args.partialOHeadStride = isTnd ? static_cast<uint32_t>(totalQ * dv) : static_cast<uint32_t>(seqlenQ * dv);
    args.partialOSeqStride = static_cast<uint32_t>(dv);
    args.partialLseHeadStride = isTnd ? static_cast<uint32_t>(totalQ) : static_cast<uint32_t>(seqlenQ);
    args.kvTilesPerSplit = kvTilesPerSplit;
    args.partialLayout = isTnd ? 1U : 0U;
    args.headFusion = headFusion;
    mx_direct::ApplyDirectArgs(args, directPlan,
                               (direct && directPlan.metaNeeded) ? AddrOf(directMeta) : static_cast<uint64_t>(0),
                               (direct && paged) ? AddrOf(pageTable) : static_cast<uint64_t>(0));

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
                     {"mx_dv_pad", dvPad}, {"mx_flash_decode", flashDecode}, {"mx_head_fusion", headFusion});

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
        fwdArgs.q_device = reinterpret_cast<uint8_t*>(direct ? q.data_ptr() : qCanon.data_ptr());
        fwdArgs.k_device = reinterpret_cast<uint8_t*>(direct ? k.data_ptr() : kCanon.data_ptr());
        fwdArgs.v_device = reinterpret_cast<uint8_t*>(direct ? v.data_ptr() : vCanon.data_ptr());
        fwdArgs.o_device = reinterpret_cast<uint8_t*>(out.data_ptr());
        fwdArgs.lse_device = return_lse ? reinterpret_cast<uint8_t*>(softmaxlse.data_ptr()) : nullptr;
        fwdArgs.q_mx_scale_device =
            reinterpret_cast<uint8_t*>(direct ? qScaleBytes.data_ptr() : qScaleCanon.data_ptr());
        fwdArgs.k_mx_scale_device =
            reinterpret_cast<uint8_t*>(direct ? kScaleBytes.data_ptr() : kScaleCanon.data_ptr());
        fwdArgs.v_mx_scale_device =
            reinterpret_cast<uint8_t*>(direct ? vScaleBytes.data_ptr() : vScaleCanon.data_ptr());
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

    // ── 11. TND FlashDecode unused-token backup ────────────────────────────
    // A TND FlashDecode combine writes every packed token; rows outside every
    // sequence's used qLen must keep the caller's (or uninitialised) values.
    at::Tensor outBackup;
    at::Tensor lseBackup;
    bool restoreTndUnused = false;
    if (flashDecode && isTnd && totalQ > 0) {
        if (capturing) {
            restoreTndUnused = true;
        } else if (!deviceTndMeta) {
            int64_t usedTotal = 0;
            for (int64_t b = 0; b < batch; ++b) {
                usedTotal += qLens[b];
            }
            restoreTndUnused = usedTotal < totalQ;
        }
        if (restoreTndUnused) {
            outBackup = out.clone();
            if (return_lse) {
                lseBackup = softmaxlse.clone();
            }
        }
    }

    // ── 12. FlashDecode combine ────────────────────────────────────────────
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
        const int64_t combineSeqlen = isTnd ? totalQ : seqlenQ;
        const uint64_t rowBlocks = (static_cast<uint64_t>(combineSeqlen) + tileRows - 1U) / tileRows;
        const uint64_t headBatch =
            isTnd ? static_cast<uint64_t>(numHeads) : static_cast<uint64_t>(batch) * static_cast<uint64_t>(numHeads);
        const uint64_t combineTasks = headBatch * rowBlocks;

        CombineLaunchArgs combine{};
        combine.aclStream = aclStream;
        combine.launchBlockDim = static_cast<uint32_t>(
            std::max<uint64_t>(1U, std::min<uint64_t>(std::max<uint32_t>(aicCores, 1U), combineTasks)));
        combine.isDense = isTnd ? 0U : 1U;
        combine.writeLse = return_lse ? 1U : 0U;
        combine.numSplits = numSplits;
        combine.batch = isTnd ? 1U : static_cast<uint32_t>(batch);
        combine.seqlen = static_cast<uint32_t>(combineSeqlen);
        combine.numHeads = static_cast<uint32_t>(numHeads);
        combine.headDim = static_cast<uint32_t>(dv);
        combine.tileRows = tileRows;
        combine.outPartial = reinterpret_cast<uint8_t*>(partialO.data_ptr());
        combine.lsePartial = reinterpret_cast<uint8_t*>(partialLse.data_ptr());
        combine.out = reinterpret_cast<uint8_t*>(out.data_ptr());
        combine.lseOut = return_lse ? reinterpret_cast<uint8_t*>(softmaxlse.data_ptr()) : nullptr;
        combine.virtualBatchIdx = nullptr;
        if (deviceTndMeta) {
            // The combine kernel reads [cu_seqlens_q[0], cu_seqlens_q[1]) on
            // the device and skips unused packed rows, so no backup/restore is
            // needed for this path.
            combine.tokenRange = reinterpret_cast<uint8_t*>(cuQ.data_ptr());
        }
        if (isTnd) {
            // TND partials are head-major token contiguous [S, H, T, dv] /
            // [S, H, T]; out is packed [T, H, dv] and LSE is [H, T].
            combine.oSplit = static_cast<int64_t>(numHeads) * totalQ * dv;
            combine.oBatch = 0;
            combine.oHead = static_cast<int64_t>(totalQ) * dv;
            combine.oSeq = dv;
            combine.lSplit = static_cast<int64_t>(numHeads) * totalQ;
            combine.lBatch = 0;
            combine.lHead = totalQ;
            combine.lSeq = 1;
            combine.outBatch = 0;
            combine.outSeq = static_cast<int64_t>(numHeads) * dv;
            combine.outHead = dv;
            combine.lseOutBatch = 0;
            combine.lseOutHead = totalQ;
        } else {
            // The kernel indexes a partial as bIdx * oBatch + hIdx * oHead + row * oSeq,
            // so these are the strides of the partials' own [numSplits, B, H, S, dv]
            // / [numSplits, B, H, S] layout (NOT mha_combine's [numSplits, B, S, H, dv]).
            combine.oSplit = static_cast<int64_t>(batch) * numHeads * seqlenQ * dv;
            combine.oBatch = static_cast<int64_t>(numHeads) * seqlenQ * dv;
            combine.oHead = static_cast<int64_t>(seqlenQ) * dv;
            combine.oSeq = dv;
            combine.lSplit = static_cast<int64_t>(batch) * numHeads * seqlenQ;
            combine.lBatch = static_cast<int64_t>(numHeads) * seqlenQ;
            combine.lHead = seqlenQ;
            combine.lSeq = 1;
            // out is a contiguous BSND block [B, S, H, dv]; LSE is [B, H, S].
            combine.outBatch = static_cast<int64_t>(seqlenQ) * numHeads * dv;
            combine.outSeq = static_cast<int64_t>(numHeads) * dv;
            combine.outHead = dv;
            combine.lseOutBatch = static_cast<int64_t>(numHeads) * seqlenQ;
            combine.lseOutHead = seqlenQ;
        }

        fa_profile::RunAiCore("ascendc_fa_mx_combine", combine.aclStream, combine.launchBlockDim,
                              {"950/FA4/FAInferMxCombine",
                               FA_DFX_IN({"out_partial", partialO}, {"lse_partial", partialLse}),
                               FA_DFX_OUT(out, return_lse ? &softmaxlse : nullptr), forwardAttrs},
                              [combine] { launch_combine_bf16(combine); });
    }

    // ── 13. restore TND unused token rows clobbered by combine ─────────────
    if (restoreTndUnused) {
        at::Tensor unused;
        if (!capturing) {
            const at::Tensor unusedCpu = at::empty({totalQ}, at::device(at::kCPU).dtype(at::kBool));
            bool* p = unusedCpu.data_ptr<bool>();
            for (int64_t t = 0; t < totalQ; ++t) {
                p[t] = true;
            }
            for (int64_t b = 0; b < batch; ++b) {
                const int64_t begin = qOffsets[b];
                const int64_t end = std::min<int64_t>(begin + qLens[b], totalQ);
                for (int64_t t = begin; t < end; ++t) {
                    p[t] = false;
                }
            }
            unused = unusedCpu.to(q.device());
        } else {
            const at::Tensor rowsT = at::arange(totalQ, longOpts);
            at::Tensor used = at::zeros({totalQ}, q.options().dtype(at::kBool));
            for (int64_t b = 0; b < batch; ++b) {
                const at::Tensor ge = rowsT >= qOffsetsT[b];
                const at::Tensor lt = rowsT < (qOffsetsT[b] + qLensT[b]);
                used = at::logical_or(used, at::logical_and(ge, lt));
            }
            unused = at::logical_not(used);
        }
        out.copy_(at::where(unused.unsqueeze(1).unsqueeze(2).expand({totalQ, numHeads, dv}), outBackup, out));
        if (return_lse) {
            softmaxlse.copy_(at::where(unused.unsqueeze(0).expand({numHeads, totalQ}), lseBackup, softmaxlse));
        }
    }

    for (const auto& tensor : {qCanon, qScaleCanon, kCanon, kScaleCanon, vCanon, vScaleCanon, seqlenMeta, tokenBase,
                               out, softmaxlse, partialO, partialLse, pScaleDump, mxMetadata, outBackup, lseBackup}) {
        if (tensor.defined()) {
            c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), current);
        }
    }
    if (direct) {
        for (const auto& tensor : {q, k, v, mx_scale_q, mx_scale_k, mx_scale_v, pageTable, directMeta}) {
            if (tensor.defined()) {
                c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), current);
            }
        }
    }
    if (deviceTndMeta) {
        c10_npu::NPUCachingAllocator::recordStream(cuQ.storage().data_ptr(), current);
        c10_npu::NPUCachingAllocator::recordStream(seqused_k_->storage().data_ptr(), current);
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
