// Copyright (c) 2026, Minghua Shen.

// Pybind entrypoint for `flash_attn_npu_4_950` — the Ascend 950 backend
// for FlashAttention v4.

#include <torch/extension.h>
#include <cmath>
#include <cstring>

#include "device_triu_mask.h"
#include "fa_metadata_args.h"
#include "../../profiling/fa_profiled_command.hpp"
#include "mha_fwd.cpp"
#include "mha_bwd.cpp"
#include "combine_dispatch.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"

// The AICPU metadata kernel is launched from aicpu_launch.cpp (ASC TU);
// flash_api.cpp is a host TU and must not use ASC launch syntax.
#include "aicpu_launch.hpp"

// Opt-in MXFP8 build switches. Both default to 0, so a production build exposes
// neither the M1 spike nor the debug P-scale readback (setup.py passes the
// matching -D to THIS host toolchain only, from FLASH_ATTN_MX_SPIKE=1 /
// FLASH_ATTN_MX_PSCALE_DUMP=1).
#ifndef FA950_MX_SPIKE_ENABLED
#define FA950_MX_SPIKE_ENABLED 0
#endif
#ifndef FA950_MX_PSCALE_DUMP_ENABLED
#define FA950_MX_PSCALE_DUMP_ENABLED 0
#endif

// M1 native-MXFP8 spike: the kernels live in mx_spike_kernel.cpp (ASC TU) and
// only the POD launch ABI is shared with this host TU. The M2-0 blind review
// requires the prototype to stay out of the production .so, so both the include
// and the operator below are gated on FA950_MX_SPIKE_ENABLED.
#if FA950_MX_SPIKE_ENABLED
#include "mxfp8/mx_spike_args.hpp"
#endif

// M2-0 gate kernel: same split, the fused AIC/AIV kernel lives in
// mx_verify_kernel.cpp (ASC TU).
#include "mxfp8/mx_verify_args.hpp"

template <typename Writer>
static at::Tensor GetSchedulerMetadataImpl(FAMetadataArgs args, const at::Tensor& cache_seqlens,
                                           const std::optional<at::Tensor>& cu_seqlens_q,
                                           const std::optional<at::Tensor>& seqused_q, const at::Tensor& runtime,
                                           const at::Tensor& launch_cu_seqlens_k, const char* kv_name, Writer&& write)
{
    auto metadata =
        at::empty({static_cast<int64_t>(fa_metadata::MetadataBytes(false))}, cache_seqlens.options().dtype(at::kByte));
    args.metaOutAddr = reinterpret_cast<uint64_t>(metadata.data_ptr());
    const bool cache_k_offsets = (args.runtime.coreStartOffsetMask & CORE_START_K_OFFSET_VALID) != 0U;
    if (cache_k_offsets) {
        args.cuSeqlensKAddr = reinterpret_cast<uint64_t>(launch_cu_seqlens_k.data_ptr());
    }
    const auto current = c10_npu::getCurrentNPUStream();
    const auto current_handle = current.stream(false);
    // The calling stream orders the length producers, metadata write and forward consumer.
    fa_profile::RunAiCpu(
        "ascendc_fa_metadata",
        {"950/FA4/ComputeFAMetadata",
         FA_DFX_IN({kv_name, cache_seqlens}, {"cu_seqlens_q", cu_seqlens_q}, {"seqused_q", seqused_q}),
         FA_DFX_OUT(metadata, runtime), write},
        [current_handle, args]() mutable { fa_aicpu::fa_metadata_950_v4_launch(&args, sizeof(args), current_handle); });
    c10_npu::NPUCachingAllocator::recordStream(metadata.storage().data_ptr(), current);
    c10_npu::NPUCachingAllocator::recordStream(cache_seqlens.storage().data_ptr(), current);
    if (cu_seqlens_q.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(cu_seqlens_q->storage().data_ptr(), current);
    }
    if (seqused_q.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(seqused_q->storage().data_ptr(), current);
    }
    if (cache_k_offsets) {
        c10_npu::NPUCachingAllocator::recordStream(launch_cu_seqlens_k.storage().data_ptr(), current);
    }
    if (runtime.defined()) {
        c10_npu::NPUCachingAllocator::recordStream(runtime.storage().data_ptr(), current);
    }
    return metadata;
}

namespace FaMxFwd {
at::Tensor mx_build_scheduler_metadata(FAMetadataArgs args, const at::Tensor& seqlens_k,
                                       const std::optional<at::Tensor>& cu_seqlens_q,
                                       const std::optional<at::Tensor>& seqused_q,
                                       const at::Tensor& launch_cu_seqlens_k, const char* kv_name)
{
    // Native MXFP8 self-schedules from MxFwdArgs; the metadata still goes
    // through the shared AICPU entry (quantMode = 2, no runtime tiling buffer)
    // so its provenance byte and auto-FlashDecode policy match the BF16 path.
    return GetSchedulerMetadataImpl(
        args, seqlens_k, cu_seqlens_q, seqused_q, at::Tensor(), launch_cu_seqlens_k, kv_name,
        FA_DFX_ATTRS({"quant_mode", args.quantMode}, {"max_seqlen_q", args.maxQSeqlen}, {"nheads", args.numHeads},
                     {"nheads_kv", args.numHeadsK}, {"headdim", args.embeddingSize}, {"headdim_v", args.embeddingSizeV},
                     {"causal", args.maskType == 1U},
                     {"window_size", fa_profile::WindowSize{args.windowSizeLeft, args.windowSizeRight}},
                     {"num_splits", args.numSplits}));
}
} // namespace FaMxFwd

at::Tensor get_scheduler_metadata(int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t num_heads_q,
                                  int64_t num_heads_kv, int64_t headdim, int64_t headdim_v,
                                  std::optional<at::Tensor> cache_seqlens,
                                  std::optional<at::Tensor> cu_seqlens_q = std::nullopt, bool causal = false,
                                  int64_t window_left = -1, int64_t window_right = -1, int64_t num_splits = 0,
                                  std::optional<bool> pack_gqa = std::nullopt, int64_t = 0,
                                  std::optional<at::Tensor> seqused_q = std::nullopt, uint32_t quantMode = 0,
                                  std::optional<at::Tensor> cu_seqlens_k = std::nullopt)
{
    const bool use_cache_seqlens = cache_seqlens.has_value();
    TORCH_CHECK(use_cache_seqlens || cu_seqlens_k.has_value(), "cache_seqlens or cu_seqlens_k is required");
    auto& kv_lengths = use_cache_seqlens ? *cache_seqlens : *cu_seqlens_k;
    const c10::OptionalDeviceGuard device_guard(device_of(kv_lengths));
    TORCH_CHECK(kv_lengths.device().type() == at::kPrivateUse1,
                use_cache_seqlens ? "cache_seqlens must be on NPU" : "cu_seqlens_k must be on NPU");
    const int64_t kv_batch_size = use_cache_seqlens ? kv_lengths.numel() : kv_lengths.numel() - 1;
    TORCH_CHECK(kv_lengths.dtype() == at::kInt && kv_lengths.dim() == 1 && kv_batch_size == batch_size,
                use_cache_seqlens ? "cache_seqlens must be int32 [batch]" : "cu_seqlens_k must be int32 [batch + 1]");
    TORCH_CHECK(batch_size > 0 && num_heads_q > 0 && num_heads_kv > 0 && num_heads_q % num_heads_kv == 0,
                "invalid batch or head dimensions");
    TORCH_CHECK(!pack_gqa.has_value() || !pack_gqa.value(), "pack_gqa is not supported on Ascend 950 FA4");
    const uint32_t block_dim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(block_dim), "num_splits must be in [0, ",
                block_dim, "]");
    const bool is_varlen_q = cu_seqlens_q.has_value();
    if (is_varlen_q) {
        auto cq = cu_seqlens_q.value();
        TORCH_CHECK(cq.device() == kv_lengths.device() && cq.dtype() == at::kInt && cq.is_contiguous() &&
                        cq.numel() == batch_size + 1,
                    "invalid cu_seqlens_q");
    }
    if (seqused_q.has_value()) {
        const auto& sq = seqused_q.value();
        TORCH_CHECK(sq.device() == kv_lengths.device() && sq.dtype() == at::kInt && sq.is_contiguous() &&
                        sq.dim() == 1 && sq.numel() == batch_size,
                    "seqused_q must be a contiguous int32 tensor of shape [batch] on NPU");
    }
    // Tri-state wire value: 0 = none, 1 = tensorwise FP8, 2 = native MXFP8.
    // Native MXFP8 metadata records quantMode = 2 (provenance / auto-FD policy
    // alignment with BF16); all three modes share the same metadata entry.
    TORCH_CHECK(quantMode == kQuantModeNone || quantMode == kQuantModeTensorwiseFp8 || quantMode == kQuantModeMxFp8,
                "unsupported quantization mode");
    TORCH_CHECK(quantMode != kQuantModeTensorwiseFp8 || (headdim == 128 && headdim_v == 128),
                "950 V4 FP8 requires Q/K/V head dimensions of 128");
    kv_lengths = kv_lengths.contiguous();
    FAMetadataArgs args{};
    args.quantMode = quantMode;
    args.cuSeqlensQAddr = is_varlen_q ? reinterpret_cast<uint64_t>(cu_seqlens_q->data_ptr()) : 0;
    args.seqlensQAddr = seqused_q.has_value() ? reinterpret_cast<uint64_t>(seqused_q->data_ptr()) : 0;
    args.hasSequsedQ = seqused_q.has_value() ? 1u : 0u;
    args.seqlensKAddr = reinterpret_cast<uint64_t>(kv_lengths.data_ptr());
    args.batch = batch_size;
    args.numHeads = num_heads_q;
    args.numHeadsK = num_heads_kv;
    args.embeddingSize = headdim;
    args.embeddingSizeV = headdim_v;
    args.maxQSeqlen = max_seqlen_q;
    args.blockDim = block_dim;
    args.isVarlen = is_varlen_q;
    args.isVarlenKv = !use_cache_seqlens;
    args.numSplits = num_splits;
    bool normalized_causal = false;
    bool local = false;
    fa_window::NormalizeAttentionWindow(causal, max_seqlen_q, max_seqlen_k, window_left, window_right,
                                        normalized_causal, local);
    args.maskType = normalized_causal ? 1 : (local ? 2 : 0);
    args.windowSizeLeft = window_left;
    args.windowSizeRight = window_right;
    return GetSchedulerMetadataImpl(
        args, kv_lengths, cu_seqlens_q, seqused_q, {}, {}, use_cache_seqlens ? "seqused_k" : "cu_seqlens_k",
        FA_DFX_ATTRS({"max_seqlen_q", max_seqlen_q}, {"max_seqlen_k", max_seqlen_k}, {"nheads", num_heads_q},
                     {"nheads_kv", num_heads_kv}, {"headdim", headdim}, {"headdim_v", headdim_v}, {"causal", causal},
                     {"window_size_left", window_left}, {"window_size_right", window_right}, {"num_splits", num_splits},
                     {"quant_mode", args.quantMode}));
}

// ---------------------------------------------------------------------------
// Split-attention combine (flash_attn_combine / fwd_combine).
//
// The FA2/FA3/FA4 forward kernels already merge FlashDecode partials inside
// their own workspace; that path is gated to paged-KV/TND decode shapes and its
// buffers are not caller-visible. This operator is the standalone, public
// counterpart: it consumes caller-owned dense fp16/bf16/fp32 partials
// (num_splits, B, S, H, D) or (num_splits, T, H, D) and mirrors the NV
// flash_attn_3::fwd_combine contract.
// ---------------------------------------------------------------------------
std::vector<at::Tensor> mha_combine(at::Tensor out_partial, at::Tensor lse_partial,
                                    std::optional<at::Tensor> out_ = std::nullopt,
                                    std::optional<at::ScalarType> out_dtype_ = std::nullopt,
                                    std::optional<at::Tensor> cu_seqlens = std::nullopt,
                                    std::optional<at::Tensor> seqused = std::nullopt,
                                    std::optional<at::Tensor> virtual_batch_idx = std::nullopt, bool return_lse = true)
{
    TORCH_CHECK(out_partial.device().type() == at::kPrivateUse1, "out_partial must be on NPU");
    TORCH_CHECK(lse_partial.device().type() == at::kPrivateUse1, "lse_partial must be on NPU");
    const auto partial_dtype = out_partial.scalar_type();
    TORCH_CHECK(partial_dtype == at::kFloat || partial_dtype == at::kHalf || partial_dtype == at::kBFloat16,
                "out_partial must be fp16, bf16, or fp32");
    if (partial_dtype != at::kFloat) {
        out_partial = out_partial.to(at::kFloat);
    }
    TORCH_CHECK(lse_partial.scalar_type() == at::kFloat, "Attention combine function only support fp32 data type");
    TORCH_CHECK(out_partial.dim() == 4 || out_partial.dim() == 5, "out_partial must have 4 or 5 dimensions");
    TORCH_CHECK(out_partial.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    const bool is_dense = out_partial.dim() == 5;
    TORCH_CHECK(lse_partial.dim() == out_partial.dim() - 1,
                "lse_partial must have one dimension less than out_partial");

    const int64_t num_splits = out_partial.size(0);
    TORCH_CHECK(num_splits >= 1, "num_splits must be positive");
    TORCH_CHECK(num_splits <= 256, "FlashAttention combine only supports num_splits at most 256");

    int64_t batch_size = 1;
    int64_t seqlen = 0;
    int64_t num_heads = 0;
    int64_t head_dim = 0;
    if (is_dense) {
        batch_size = out_partial.size(1);
        seqlen = out_partial.size(2);
        num_heads = out_partial.size(3);
        head_dim = out_partial.size(4);
        TORCH_CHECK(lse_partial.size(0) == num_splits && lse_partial.size(1) == batch_size &&
                        lse_partial.size(2) == seqlen && lse_partial.size(3) == num_heads,
                    "lse_partial shape must match out_partial, got lse_partial=", lse_partial.sizes(),
                    " out_partial=", out_partial.sizes());
    } else {
        seqlen = out_partial.size(1);
        num_heads = out_partial.size(2);
        head_dim = out_partial.size(3);
        TORCH_CHECK(lse_partial.size(0) == num_splits && lse_partial.size(1) == seqlen &&
                        lse_partial.size(2) == num_heads,
                    "lse_partial shape must match out_partial, got lse_partial=", lse_partial.sizes(),
                    " out_partial=", out_partial.sizes());
    }

    const auto out_type = out_.has_value() ? out_->scalar_type() : out_dtype_.value_or(partial_dtype);
    TORCH_CHECK(out_type == at::kFloat || out_type == at::kHalf || out_type == at::kBFloat16,
                "Output type must be FP32, FP16 or BF16");

    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.device().type() == at::kPrivateUse1, "out must be on NPU");
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        if (is_dense) {
            TORCH_CHECK(out.dim() == 4 && out.size(0) == batch_size && out.size(1) == seqlen &&
                            out.size(2) == num_heads && out.size(3) == head_dim,
                        "out shape must be (batch, seqlen, num_heads, head_dim)");
        } else {
            TORCH_CHECK(out.dim() == 3 && out.size(0) == seqlen && out.size(1) == num_heads && out.size(2) == head_dim,
                        "out shape must be (total_q, num_heads, head_dim)");
        }
    } else if (is_dense) {
        out = at::empty({batch_size, seqlen, num_heads, head_dim}, out_partial.options().dtype(out_type));
    } else {
        out = at::empty({seqlen, num_heads, head_dim}, out_partial.options().dtype(out_type));
    }

    // NV returns the combined LSE as (B, S, H) / (T, H) with the seqlen dim
    // contiguous; allocate (B, H, S) / (H, T) and return the transposed view.
    at::Tensor lse_out;
    if (return_lse) {
        if (is_dense) {
            lse_out =
                at::empty({batch_size, num_heads, seqlen}, out_partial.options().dtype(at::kFloat)).transpose(1, 2);
        } else {
            lse_out = at::empty({num_heads, seqlen}, out_partial.options().dtype(at::kFloat)).transpose(0, 1);
        }
    }

    // Accepted for API parity; combine still processes every row independently.
    if (cu_seqlens.has_value()) {
        TORCH_CHECK(cu_seqlens->scalar_type() == at::kInt && cu_seqlens->dim() == 1 && cu_seqlens->numel() >= 2,
                    "cu_seqlens must be a 1-D int32 tensor with at least 2 elements");
    }
    if (seqused.has_value()) {
        TORCH_CHECK(seqused->scalar_type() == at::kInt && seqused->dim() == 1 && seqused->numel() >= 1,
                    "seqused must be a 1-D int32 tensor");
    }
    if (virtual_batch_idx.has_value()) {
        TORCH_CHECK(virtual_batch_idx->device().type() == at::kPrivateUse1 &&
                        virtual_batch_idx->scalar_type() == at::kInt && virtual_batch_idx->dim() == 1 &&
                        virtual_batch_idx->is_contiguous(),
                    "virtual_batch_idx must be a contiguous 1-D int32 NPU tensor");
        if (is_dense) {
            TORCH_CHECK(virtual_batch_idx->numel() == batch_size, "virtual_batch_idx must have batch_size elements");
        }
    }

    if (seqlen == 0 || num_heads == 0) {
        return {out, lse_out};
    }

    const uint32_t ns = static_cast<uint32_t>(num_splits);
    const uint32_t ns_align = (ns + 7U) / 8U * 8U;
    const uint32_t out_bytes = (out_type == at::kFloat) ? 4U : 2U;
    const uint32_t elem_align = (out_bytes == 4U) ? 8U : 16U;
    const uint32_t d_align = (static_cast<uint32_t>(head_dim) + elem_align - 1U) / elem_align * elem_align;
    // Choose tileRows up to 32 while per-tile UB usage stays below 150 KiB.
    const uint64_t per_row =
        static_cast<uint64_t>(ns_align) * 16U + static_cast<uint64_t>(16U + out_bytes + 4U) * d_align;
    uint32_t tile_rows = 8U;
    for (uint32_t candidate : {32U, 24U, 16U, 8U}) {
        if (static_cast<uint64_t>(candidate) * per_row <= 150U * 1024U) {
            tile_rows = candidate;
            break;
        }
    }
    TORCH_CHECK(static_cast<uint64_t>(tile_rows) * per_row <= 150U * 1024U,
                "combine tile exceeds 150 KiB UB budget for head_dim=", head_dim);

    const uint64_t head_batch =
        is_dense ? static_cast<uint64_t>(batch_size) * num_heads : static_cast<uint64_t>(num_heads);
    const uint64_t row_blocks = (static_cast<uint64_t>(seqlen) + tile_rows - 1U) / tile_rows;
    const uint64_t total_tasks = head_batch * row_blocks;
    const uint32_t aiv = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const uint32_t launch_block_dim =
        static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(aiv, 1U), std::max<uint64_t>(total_tasks, 1U)));

    CombineLaunchArgs args{};
    args.aclStream = c10_npu::getCurrentNPUStream().stream(false);
    args.launchBlockDim = launch_block_dim;
    args.isDense = is_dense ? 1U : 0U;
    args.writeLse = return_lse ? 1U : 0U;
    args.numSplits = ns;
    args.batch = static_cast<uint32_t>(batch_size);
    args.seqlen = static_cast<uint32_t>(seqlen);
    args.numHeads = static_cast<uint32_t>(num_heads);
    args.headDim = static_cast<uint32_t>(head_dim);
    args.tileRows = tile_rows;
    args.outPartial = static_cast<uint8_t*>(out_partial.data_ptr());
    args.lsePartial = static_cast<uint8_t*>(lse_partial.data_ptr());
    args.out = static_cast<uint8_t*>(out.data_ptr());
    args.lseOut = return_lse ? static_cast<uint8_t*>(lse_out.data_ptr()) : nullptr;
    args.virtualBatchIdx =
        virtual_batch_idx.has_value() ? static_cast<uint8_t*>(virtual_batch_idx->data_ptr()) : nullptr;
    if (is_dense) {
        args.oSplit = out_partial.stride(0);
        args.oBatch = out_partial.stride(1);
        args.oSeq = out_partial.stride(2);
        args.oHead = out_partial.stride(3);
        args.lSplit = lse_partial.stride(0);
        args.lBatch = lse_partial.stride(1);
        args.lSeq = lse_partial.stride(2);
        args.lHead = lse_partial.stride(3);
        args.outBatch = out.stride(0);
        args.outSeq = out.stride(1);
        args.outHead = out.stride(2);
        args.lseOutBatch = num_heads * seqlen;
        args.lseOutHead = seqlen;
    } else {
        args.oSplit = out_partial.stride(0);
        args.oBatch = 0;
        args.oSeq = out_partial.stride(1);
        args.oHead = out_partial.stride(2);
        args.lSplit = lse_partial.stride(0);
        args.lBatch = 0;
        args.lSeq = lse_partial.stride(1);
        args.lHead = lse_partial.stride(2);
        args.outBatch = 0;
        args.outSeq = out.stride(0);
        args.outHead = out.stride(1);
        args.lseOutBatch = 0;
        args.lseOutHead = seqlen;
    }

    const bool is_fp16 = (out_type == at::kHalf);
    const bool is_bf16 = (out_type == at::kBFloat16);
    fa_profile::RunAiCore(
        "ascendc_fa_combine", args.aclStream, args.launchBlockDim,
        {FA_DFX_IN(out_partial, lse_partial, virtual_batch_idx), FA_DFX_OUT(out, return_lse ? &lse_out : nullptr)},
        [args, is_fp16, is_bf16] {
            if (is_fp16) {
                launch_combine_fp16(args);
            } else if (is_bf16) {
                launch_combine_bf16(args);
            } else {
                launch_combine_fp32(args);
            }
        });
    return {out, lse_out};
}

#if FA950_MX_SPIKE_ENABLED
// M1 native-MXFP8 spike (design doc 7.2). Debug entry: it runs the single-tile
// prototype chain of csrc/ascend950/common/mxfp8/mx_spike.hpp on already padded
// buffers and returns the FP32 result, the LSE and the device-written P / P
// scale so a probe can check the dynamic E8M0 quantization against the golden.
// It is not a public API and takes no part in the BF16 / FP16 / FP8 paths.
std::vector<at::Tensor> mx_spike_fwd(at::Tensor q, at::Tensor q_scale, at::Tensor k, at::Tensor k_scale, at::Tensor v,
                                     at::Tensor v_scale, at::Tensor mask, double softmax_scale, int64_t sq, int64_t skv,
                                     int64_t dqk, int64_t dv)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    TORCH_CHECK(q.device().type() == at::kPrivateUse1, "mx_spike_fwd requires NPU tensors");
    const auto check = [](const at::Tensor& t, at::ScalarType dtype, const char* name) {
        TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == dtype && t.is_contiguous(), name,
                    " must be a contiguous NPU tensor of the expected dtype");
    };
    check(q, at::kByte, "q");
    check(q_scale, at::kByte, "q_scale");
    check(k, at::kByte, "k");
    check(k_scale, at::kByte, "k_scale");
    check(v, at::kByte, "v");
    check(v_scale, at::kByte, "v_scale");
    check(mask, at::kFloat, "mask");

    TORCH_CHECK(q.dim() == 2 && k.dim() == 2 && v.dim() == 2, "q/k/v must be [rows, cols]");
    const int64_t sq_pad = q.size(0), dqk_pad = q.size(1);
    const int64_t skv_pad = k.size(0), dv_pad = v.size(1);
    TORCH_CHECK(k.size(1) == dqk_pad && v.size(0) == skv_pad, "q/k/v padded shapes disagree");
    TORCH_CHECK(q_scale.dim() == 2 && q_scale.size(0) == sq_pad && q_scale.size(1) == dqk_pad / 32,
                "q_scale must be [sqPad, dqkPad / 32]");
    TORCH_CHECK(k_scale.dim() == 2 && k_scale.size(0) == skv_pad && k_scale.size(1) == dqk_pad / 32,
                "k_scale must be [skvPad, dqkPad / 32]");
    TORCH_CHECK(v_scale.dim() == 3 && v_scale.size(0) == skv_pad / 64 && v_scale.size(1) == dv_pad &&
                    v_scale.size(2) == 2,
                "v_scale must be [skvPad / 64, dvPad, 2]");
    TORCH_CHECK(mask.dim() == 1 && mask.size(0) == skv_pad, "mask must be [skvPad]");
    TORCH_CHECK(sq_pad % 128 == 0 && skv_pad % 128 == 0 && dqk_pad % 64 == 0 && dv_pad % 128 == 0,
                "padded shapes must be 128/128/64/128 aligned");
    TORCH_CHECK(sq > 0 && sq <= sq_pad && skv > 0 && skv <= skv_pad && dqk > 0 && dqk <= dqk_pad && dv > 0 &&
                    dv <= dv_pad,
                "logical extents must fit inside the padded shapes");

    const auto float_options = q.options().dtype(at::kFloat);
    const auto byte_options = q.options().dtype(at::kByte);
    at::Tensor s = at::empty({sq_pad, skv_pad}, float_options);
    at::Tensor p = at::empty({sq_pad, skv_pad}, byte_options);
    at::Tensor p_scale = at::empty({sq_pad, skv_pad / 32}, byte_options);
    at::Tensor pv = at::empty({sq_pad, dv_pad}, float_options);
    at::Tensor stats = at::empty({sq_pad, FaMxSpike::kStatsFloats}, float_options);
    at::Tensor out = at::empty({sq_pad, dv_pad}, float_options);
    at::Tensor lse = at::empty({sq_pad, FaMxSpike::kStatsFloats}, float_options);

    FaMxSpike::MxSpikeArgs args{};
    args.qAddr = reinterpret_cast<uint64_t>(q.data_ptr());
    args.qScaleAddr = reinterpret_cast<uint64_t>(q_scale.data_ptr());
    args.kAddr = reinterpret_cast<uint64_t>(k.data_ptr());
    args.kScaleAddr = reinterpret_cast<uint64_t>(k_scale.data_ptr());
    args.vAddr = reinterpret_cast<uint64_t>(v.data_ptr());
    args.vScaleAddr = reinterpret_cast<uint64_t>(v_scale.data_ptr());
    args.maskAddr = reinterpret_cast<uint64_t>(mask.data_ptr());
    args.sAddr = reinterpret_cast<uint64_t>(s.data_ptr());
    args.pAddr = reinterpret_cast<uint64_t>(p.data_ptr());
    args.pScaleAddr = reinterpret_cast<uint64_t>(p_scale.data_ptr());
    args.pvAddr = reinterpret_cast<uint64_t>(pv.data_ptr());
    args.statsAddr = reinterpret_cast<uint64_t>(stats.data_ptr());
    args.outAddr = reinterpret_cast<uint64_t>(out.data_ptr());
    args.lseAddr = reinterpret_cast<uint64_t>(lse.data_ptr());
    args.sqPad = static_cast<uint32_t>(sq_pad);
    args.skvPad = static_cast<uint32_t>(skv_pad);
    args.dqkPad = static_cast<uint32_t>(dqk_pad);
    args.dvPad = static_cast<uint32_t>(dv_pad);
    args.aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    args.aivCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    args.softmaxScale = static_cast<float>(softmax_scale);

    const auto current = c10_npu::getCurrentNPUStream();
    FaMxSpike::mx_spike_launch(args, reinterpret_cast<void*>(current.stream(false)));
    for (const auto& tensor : {q, q_scale, k, k_scale, v, v_scale, mask, s, p, p_scale, pv, stats, out, lse}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), current);
    }
    return {out.narrow(0, 0, sq).narrow(1, 0, dv).contiguous(), lse.narrow(0, 0, sq).select(1, 0).contiguous(), p,
            p_scale};
}
#endif // FA950_MX_SPIKE_ENABLED

// M2-0 gate kernel (design doc 10.3). Debug entry: it runs the fused AIC/AIV
// verification kernel of csrc/ascend950/common/mxfp8/mx_verify.hpp on already
// padded buffers and returns the FP32 result, the LSE and the device-read-back
// L1P P-scale tiles, so a probe can check the dynamic per-32 E8M0 P scale
// against an independent CPU golden without any GM transit of P or P scale.
// It is not a public API and takes no part in the BF16 / FP16 / FP8 paths.
std::vector<at::Tensor> mx_verify_fwd(at::Tensor q, at::Tensor q_scale, at::Tensor k, at::Tensor k_scale, at::Tensor v,
                                      at::Tensor v_scale, at::Tensor mask, double softmax_scale, double softcap,
                                      int64_t sq, int64_t skv, int64_t dqk, int64_t dv)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    TORCH_CHECK(q.device().type() == at::kPrivateUse1, "mx_verify_fwd requires NPU tensors");
    const auto check = [](const at::Tensor& t, at::ScalarType dtype, const char* name) {
        TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == dtype && t.is_contiguous(), name,
                    " must be a contiguous NPU tensor of the expected dtype");
    };
    check(q, at::kByte, "q");
    check(q_scale, at::kByte, "q_scale");
    check(k, at::kByte, "k");
    check(k_scale, at::kByte, "k_scale");
    check(v, at::kByte, "v");
    check(v_scale, at::kByte, "v_scale");
    check(mask, at::kFloat, "mask");

    const auto roundUp = [](int64_t value, int64_t align) { return ((value + align - 1) / align) * align; };

    TORCH_CHECK(q.dim() == 2 && k.dim() == 2 && v.dim() == 2, "q/k/v must be [rows, cols]");
    const int64_t sq_pad = q.size(0), dqk_pad = q.size(1);
    const int64_t kv_rows = k.size(0), dv_pad = v.size(1);
    TORCH_CHECK(sq_pad == FaMxVerify::kQRows, "q must be padded to [kQRows, dqkPad]");
    TORCH_CHECK(k.size(1) == dqk_pad && v.size(0) == kv_rows, "q/k/v padded shapes disagree");
    TORCH_CHECK(kv_rows % FaMxVerify::kKvTile == 0, "k/v rows must be a whole number of KV tiles");
    const int64_t kv_tiles = kv_rows / FaMxVerify::kKvTile;
    TORCH_CHECK(kv_tiles >= 1 && kv_tiles <= FaMxVerify::kMaxKvTiles, "kvTiles out of gate range");
    TORCH_CHECK(dqk_pad > 0 && dqk_pad <= 128 && dqk_pad % 64 == 0, "dqkPad must be 64-aligned and <= 128");
    TORCH_CHECK(dv_pad > 0 && dv_pad <= 128 && dv_pad % 16 == 0, "dvPad must be 16-aligned and <= 128");

    const int64_t k_groups = dqk_pad / FaMxVerify::kGroupSize;
    const int64_t k_scale_cols = roundUp(k_groups, 2);
    TORCH_CHECK(q_scale.dim() == 2 && q_scale.size(0) == sq_pad && q_scale.size(1) == k_scale_cols,
                "q_scale must be [sqPad, RoundUp(dqkPad / 32, 2)]");
    TORCH_CHECK(k_scale.dim() == 2 && k_scale.size(0) == kv_rows && k_scale.size(1) == k_scale_cols,
                "k_scale must be [kvRows, RoundUp(dqkPad / 32, 2)]");
    TORCH_CHECK(v_scale.dim() == 3 && v_scale.size(0) == kv_rows / (2 * FaMxVerify::kGroupSize) &&
                    v_scale.size(1) == dv_pad && v_scale.size(2) == 2,
                "v_scale must be [kvRows / 64, dvPad, 2]");
    TORCH_CHECK(mask.dim() == 3 && mask.size(0) == kv_tiles && mask.size(1) == sq_pad &&
                    mask.size(2) == FaMxVerify::kKvTile,
                "mask must be [kvTiles, sqPad, kKvTile]");
    TORCH_CHECK(sq > 0 && sq <= sq_pad && skv > 0 && skv <= kv_rows && dqk > 0 && dqk <= dqk_pad && dv > 0 &&
                    dv <= dv_pad,
                "logical extents must fit inside the padded shapes");

    const auto float_options = q.options().dtype(at::kFloat);
    const auto byte_options = q.options().dtype(at::kByte);
    at::Tensor out = at::empty({sq_pad, dv_pad}, float_options);
    at::Tensor lse = at::empty({sq_pad}, float_options);
    at::Tensor readback = at::empty({kv_tiles, FaMxVerify::kReadbackBytes}, byte_options);

    FaMxVerify::MxVerifyArgs args{};
    args.qAddr = reinterpret_cast<uint64_t>(q.data_ptr());
    args.qScaleAddr = reinterpret_cast<uint64_t>(q_scale.data_ptr());
    args.kAddr = reinterpret_cast<uint64_t>(k.data_ptr());
    args.kScaleAddr = reinterpret_cast<uint64_t>(k_scale.data_ptr());
    args.vAddr = reinterpret_cast<uint64_t>(v.data_ptr());
    args.vScaleAddr = reinterpret_cast<uint64_t>(v_scale.data_ptr());
    args.maskAddr = reinterpret_cast<uint64_t>(mask.data_ptr());
    args.outAddr = reinterpret_cast<uint64_t>(out.data_ptr());
    args.lseAddr = reinterpret_cast<uint64_t>(lse.data_ptr());
    args.readbackAddr = reinterpret_cast<uint64_t>(readback.data_ptr());
    args.sq = static_cast<uint32_t>(sq);
    args.skv = static_cast<uint32_t>(skv);
    args.dqk = static_cast<uint32_t>(dqk);
    args.dv = static_cast<uint32_t>(dv);
    args.kvTiles = static_cast<uint32_t>(kv_tiles);
    args.sqPad = static_cast<uint32_t>(sq_pad);
    args.dqkPad = static_cast<uint32_t>(dqk_pad);
    args.dvPad = static_cast<uint32_t>(dv_pad);
    args.softmaxScale = static_cast<float>(softmax_scale);
    args.softcap = static_cast<float>(softcap);

    const auto current = c10_npu::getCurrentNPUStream();
    FaMxVerify::mx_verify_launch(args, reinterpret_cast<void*>(current.stream(false)));
    for (const auto& tensor : {q, q_scale, k, k_scale, v, v_scale, mask, out, lse, readback}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), current);
    }
    return {out.narrow(0, 0, sq).narrow(1, 0, dv).contiguous(), lse.narrow(0, 0, sq).contiguous(), readback};
}

#if FA950_MX_PSCALE_DUMP_ENABLED
// Debug-only DFX operator (design doc 10.5 decision 5): the production MX
// pipeline plus the byte-level L1 -> UB -> GM readback of the consumed L1P
// P-scale tile on cross-core flag id 7. It is compiled only in a
// FLASH_ATTN_MX_PSCALE_DUMP=1 build and is never reachable through mha_fwd, so
// production keeps exactly one MX kernel instance: the one without readback.
std::vector<at::Tensor> mx_fwd_pscale_dump(at::Tensor q, at::Tensor k, at::Tensor v, std::optional<at::Tensor> out_,
                                           std::optional<at::Tensor> cu_seqlens_k_,
                                           std::optional<at::Tensor> seqused_k_, std::optional<float> softmax_scale_,
                                           bool is_causal, int64_t window_size_left, int64_t window_size_right,
                                           float softcap, int64_t num_splits, bool return_lse, int64_t layout,
                                           at::Tensor mx_scale_q, at::Tensor mx_scale_k, at::Tensor mx_scale_v)
{
    return FaMxFwd::mx_fwd_pscale_dump_host(q, k, v, out_, std::nullopt, cu_seqlens_k_, std::nullopt, seqused_k_,
                                            std::nullopt, std::nullopt, std::nullopt, softmax_scale_, is_causal,
                                            window_size_left, window_size_right, softcap, num_splits, return_lse,
                                            std::nullopt, layout, false, mx_scale_q, mx_scale_k, mx_scale_v);
}
#endif // FA950_MX_PSCALE_DUMP_ENABLED

PYBIND11_MODULE(flash_attn_npu_4_950, m)
{
    fa_profile::RegisterProfilingCallback();
    m.doc() = "FlashAttention v4 — Ascend 950 backend";
    m.def("fwd", &mha_fwd, "Forward pass, with KV-cache (Ascend 950)", py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("qv"), py::arg("out"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("seqused_q"),
          py::arg("seqused_k"), py::arg("max_seqlen_q"), py::arg("max_seqlen_k"), py::arg("min_seqlen_k"),
          py::arg("page_table"), py::arg("gather_kv_indices"), py::arg("softmax_scale"), py::arg("causal"),
          py::arg("window_size_left"), py::arg("window_size_right"), py::arg("softcap"), py::arg("num_splits"),
          py::arg("pack_gqa"), py::arg("learnable_sink"), py::arg("return_lse"), py::arg("scheduler_metadata"),
          py::arg("layout"), py::arg("q_descale"), py::arg("k_descale"), py::arg("v_descale"),
          py::arg("build_scheduler_metadata") = false,
          // Native MXFP8 E8M0 block scales; appended so the historical
          // positional order is unchanged.
          py::arg("mx_scale_q") = py::none(), py::arg("mx_scale_k") = py::none(), py::arg("mx_scale_v") = py::none());
    m.def("bwd", &mha_bwd, "Backward pass (Ascend 950)");
    m.def("get_scheduler_metadata", &get_scheduler_metadata, "Precompute scheduler metadata", py::arg("batch_size"),
          py::arg("max_seqlen_q"), py::arg("max_seqlen_k"), py::arg("num_heads_q"), py::arg("num_heads_kv"),
          py::arg("headdim"), py::arg("headdim_v"), py::arg("cache_seqlens"), py::arg("cu_seqlens_q"),
          py::arg("causal"), py::arg("window_size_left"), py::arg("window_size_right"), py::arg("num_splits"),
          py::arg("pack_gqa"), py::arg("sm_margin"), py::arg("seqused_q"), py::arg("quant_mode"),
          py::arg("cu_seqlens_k") = py::none());
    m.def("fwd_combine", &mha_combine, "Combine split attention partial outputs", py::arg("out_partial"),
          py::arg("lse_partial"), py::arg("out") = py::none(), py::arg("out_dtype") = py::none(),
          py::arg("cu_seqlens") = py::none(), py::arg("seqused") = py::none(),
          py::arg("virtual_batch_idx") = py::none(), py::arg("return_lse") = true);
    // M1 native-MXFP8 spike debug entry (design doc 7.2); not a public API and
    // absent from a production build.
#if FA950_MX_SPIKE_ENABLED
    m.def("mx_spike_fwd", &mx_spike_fwd, "M1 native-MXFP8 spike (padded single-tile prototype)", py::arg("q"),
          py::arg("q_scale"), py::arg("k"), py::arg("k_scale"), py::arg("v"), py::arg("v_scale"), py::arg("mask"),
          py::arg("softmax_scale"), py::arg("sq"), py::arg("skv"), py::arg("dqk"), py::arg("dv"));
#endif
    // M2-0 gate kernel debug entry (design doc 10.3); not a public API.
    m.def("mx_verify_fwd", &mx_verify_fwd, "M2-0 MXFP8 gate kernel (fused AIC/AIV, no P GM transit)", py::arg("q"),
          py::arg("q_scale"), py::arg("k"), py::arg("k_scale"), py::arg("v"), py::arg("v_scale"), py::arg("mask"),
          py::arg("softmax_scale"), py::arg("softcap"), py::arg("sq"), py::arg("skv"), py::arg("dqk"), py::arg("dv"));
#if FA950_MX_PSCALE_DUMP_ENABLED
    // Debug-only P-scale readback of the production MX pipeline; never reachable
    // through mha_fwd and absent from a production build.
    m.def("mx_fwd_pscale_dump", &mx_fwd_pscale_dump, "Debug-only MXFP8 forward with L1P P-scale readback", py::arg("q"),
          py::arg("k"), py::arg("v"), py::arg("out") = py::none(), py::arg("cu_seqlens_k") = py::none(),
          py::arg("seqused_k") = py::none(), py::arg("softmax_scale") = py::none(), py::arg("causal") = false,
          py::arg("window_size_left") = -1, py::arg("window_size_right") = -1, py::arg("softcap") = 0.0,
          py::arg("num_splits") = 0, py::arg("return_lse") = true, py::arg("layout") = 1, py::arg("mx_scale_q"),
          py::arg("mx_scale_k"), py::arg("mx_scale_v"));
#endif
}
