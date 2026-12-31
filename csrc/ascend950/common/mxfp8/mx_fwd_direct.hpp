// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_FWD_DIRECT_HPP
#define FA950_COMMON_MXFP8_MX_FWD_DIRECT_HPP

// Host-side direct-read plan for the native-MXFP8 forward kernel (eager path).
//
// The canonical path copies Q / K / V and their E8M0 scales into padded
// head-major contiguous buffers before launching the kernel. When the caller's
// operands already satisfy the kernel's direct-read contract (padded head dims,
// kvLen a whole number of KV tiles, supported strides / alignment / hardware
// stride ranges, and not an aclgraph capture), the host can skip every one of
// those torch copies and launch the kernel on the original tensors. The kernel
// then walks the caller's layouts using the per-tensor strides in MxFwdArgs.
//
// Every condition is conservative: if anything is outside the verified direct
// contract the plan stays disabled and the canonical path (with all its
// validation messages) runs unchanged.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <torch/extension.h>

#include "mx_fwd_args.hpp"

namespace FaMxFwd {
namespace mx_direct {

struct DirectInputs {
    const at::Tensor* q{nullptr};
    const at::Tensor* k{nullptr};
    const at::Tensor* v{nullptr};
    const at::Tensor* qScale{nullptr}; // byte view of mx_scale_q
    const at::Tensor* kScale{nullptr}; // byte view of mx_scale_k
    const at::Tensor* vScale{nullptr}; // byte view of mx_scale_v
    const at::Tensor* pageTable{nullptr};
    bool isTnd{false};
    bool isBnsd{false};
    bool paged{false};
    bool capturing{false};
    int64_t batch{0};
    int64_t numHeads{0};
    int64_t numHeadsKv{0};
    int64_t seqlenQ{0};
    int64_t pageBlock{0};
    int64_t pageTableCols{0};
    uint32_t dqk{0};
    uint32_t dv{0};
    uint32_t dqkPad{0};
    uint32_t dvPad{0};
    uint32_t kvTile{0};
    uint32_t kGroups{0};
    uint32_t taskHeads{0};
    uint32_t headFusion{1};
    uint32_t effMaxQ{0};
    const std::vector<int64_t>* kvLens{nullptr};
    const std::vector<int64_t>* qOffsets{nullptr};
    const std::vector<int64_t>* kSrcOffsets{nullptr};
    const std::vector<int64_t>* vScaleGroupOffsets{nullptr};
};

struct DirectPlan {
    bool available{false};
    bool metaNeeded{false};
    uint32_t qKind{0};
    uint32_t kvKind{0};
    uint32_t paged{0};
    uint32_t pageBlock{0};
    uint32_t pageTableCols{0};
    uint32_t qTokenStride{0};
    uint32_t qHeadStride{0};
    uint32_t qBatchStride{0};
    uint32_t kTokenStride{0};
    uint32_t kHeadStride{0};
    uint32_t kBatchStride{0};
    uint32_t vTokenStride{0};
    uint32_t vHeadStride{0};
    uint32_t vBatchStride{0};
    uint32_t kPageStride{0};
    uint32_t vPageStride{0};
    uint32_t qScaleTokenStride{0};
    uint32_t qScaleHeadStride{0};
    uint32_t qScaleBatchStride{0};
    uint32_t kScaleTokenStride{0};
    uint32_t kScaleHeadStride{0};
    uint32_t kScaleBatchStride{0};
    uint32_t vScalePairStride{0};
    uint32_t vScaleHeadStride{0};
    uint32_t vScaleBatchStride{0};
    // Flattened [batch, 3] int64 direct metadata (qTokenOff, kTokenOff,
    // vScaleGroupOff) for TND calls; empty when no per-batch offset is nonzero.
    std::vector<int64_t> meta;
};

inline DirectPlan BuildDirectPlan(const DirectInputs& in)
{
    DirectPlan plan{};
    if (in.capturing || in.q == nullptr || in.k == nullptr || in.v == nullptr || in.qScale == nullptr ||
        in.kScale == nullptr || in.vScale == nullptr || in.kvLens == nullptr) {
        return plan;
    }
    if (in.dqk != in.dqkPad || in.dv != in.dvPad) {
        return plan;
    }
    // Fused GQA heads write one head's rows into a partial L1 scale fractal; a
    // run of qLen rows must stay inside one 16-row block when qLen is neither 1
    // nor 16 (the head-fusion eligibility limits qLen to [1, 16]).
    if (in.headFusion > 1U && !(in.effMaxQ == 1U || in.effMaxQ == 16U)) {
        return plan;
    }
    if (in.batch <= 0 || in.numHeads <= 0 || in.numHeadsKv <= 0 || in.taskHeads == 0U) {
        return plan;
    }
    for (int64_t b = 0; b < in.batch; ++b) {
        const int64_t len = (*in.kvLens)[b];
        if (len < 0 || len % static_cast<int64_t>(in.kvTile) != 0) {
            return plan;
        }
    }

    const at::Tensor& q = *in.q;
    const at::Tensor& k = *in.k;
    const at::Tensor& v = *in.v;
    const at::Tensor& qScale = *in.qScale;
    const at::Tensor& kScale = *in.kScale;
    const at::Tensor& vScale = *in.vScale;

    if (q.dim() < 1 || k.dim() < 1 || v.dim() < 1 || q.stride(q.dim() - 1) != 1 || k.stride(k.dim() - 1) != 1 ||
        v.stride(v.dim() - 1) != 1) {
        return plan;
    }

    const int64_t u32Max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    auto validDataStride = [u32Max](int64_t s) { return s > 0 && s <= u32Max && (s % 16) == 0; };
    auto validDataRowStride = [&](int64_t s, int64_t minBytes) {
        return validDataStride(s) && s >= minBytes && s <= 65535;
    };
    auto validScaleStride = [u32Max](int64_t s) { return s > 0 && s <= u32Max && (s % 2) == 0; };
    auto validScaleRowStride = [&](int64_t s, int64_t minBytes) {
        if (s <= 0 || s > u32Max || (s % 2) != 0 || s < minBytes) {
            return false;
        }
        const int64_t half = s / 2;
        return half >= 1 && half <= 65535;
    };
    auto ptrAligned = [](const at::Tensor& t, uintptr_t align) {
        return (reinterpret_cast<uintptr_t>(t.data_ptr()) % align) == 0;
    };

    int64_t qToken = 0;
    int64_t qHead = 0;
    int64_t qBatch = 0;
    if (in.isTnd) {
        qToken = q.stride(0);
        qHead = q.stride(1);
        qBatch = 0;
    } else if (in.isBnsd) {
        qToken = q.stride(2);
        qHead = q.stride(1);
        qBatch = q.stride(0);
    } else {
        qToken = q.stride(1);
        qHead = q.stride(2);
        qBatch = q.stride(0);
    }
    int64_t kToken = 0;
    int64_t kHead = 0;
    int64_t kBatch = 0;
    int64_t kPage = 0;
    int64_t vToken = 0;
    int64_t vHead = 0;
    int64_t vBatch = 0;
    int64_t vPage = 0;
    if (in.paged) {
        kPage = k.stride(0);
        kToken = k.stride(1);
        kHead = k.stride(2);
        kBatch = 0;
        vPage = v.stride(0);
        vToken = v.stride(1);
        vHead = v.stride(2);
        vBatch = 0;
    } else if (in.isTnd) {
        kToken = k.stride(0);
        kHead = k.stride(1);
        kBatch = 0;
        vToken = v.stride(0);
        vHead = v.stride(1);
        vBatch = 0;
    } else if (in.isBnsd) {
        kToken = k.stride(2);
        kHead = k.stride(1);
        kBatch = k.stride(0);
        vToken = v.stride(2);
        vHead = v.stride(1);
        vBatch = v.stride(0);
    } else {
        kToken = k.stride(1);
        kHead = k.stride(2);
        kBatch = k.stride(0);
        vToken = v.stride(1);
        vHead = v.stride(2);
        vBatch = v.stride(0);
    }

    if (!ptrAligned(q, 16) || !ptrAligned(k, 16) || !ptrAligned(v, 16) ||
        !validDataRowStride(qToken, static_cast<int64_t>(in.dqkPad)) || !validDataStride(qHead)) {
        return plan;
    }
    if (!in.isTnd && !validDataStride(qBatch)) {
        return plan;
    }
    if (!validDataRowStride(kToken, static_cast<int64_t>(in.dqkPad)) || !validDataStride(kHead) ||
        !validDataRowStride(vToken, static_cast<int64_t>(in.dvPad)) || !validDataStride(vHead)) {
        return plan;
    }
    if (in.paged) {
        if (!validDataStride(kPage) || !validDataStride(vPage)) {
            return plan;
        }
        if (in.pageTable == nullptr || in.pageBlock <= 0 || in.pageBlock > u32Max ||
            static_cast<uint64_t>(in.pageBlock) % static_cast<uint64_t>(in.kvTile) != 0U || in.pageTableCols <= 0 ||
            in.pageTableCols > u32Max) {
            return plan;
        }
        if (static_cast<uint64_t>(in.batch) * static_cast<uint64_t>(in.pageTableCols) > static_cast<uint64_t>(u32Max)) {
            return plan;
        }
    } else if (!in.isTnd && (!validDataStride(kBatch) || !validDataStride(vBatch))) {
        return plan;
    }

    int64_t qsToken = 0;
    int64_t qsHead = 0;
    int64_t qsBatch = 0;
    if (in.isTnd) {
        qsToken = qScale.stride(0);
        qsHead = qScale.stride(1);
        qsBatch = 0;
    } else {
        qsToken = qScale.stride(2);
        qsHead = qScale.stride(1);
        qsBatch = qScale.stride(0);
    }
    int64_t ksToken = 0;
    int64_t ksHead = 0;
    int64_t ksBatch = 0;
    if (in.isTnd && !in.paged) {
        ksToken = kScale.stride(0);
        ksHead = kScale.stride(1);
        ksBatch = 0;
    } else {
        ksToken = kScale.stride(2);
        ksHead = kScale.stride(1);
        ksBatch = kScale.stride(0);
    }
    int64_t vsPair = 0;
    int64_t vsHead = 0;
    int64_t vsBatch = 0;
    if (in.isTnd && !in.paged) {
        vsPair = vScale.stride(0);
        vsHead = vScale.stride(1);
        vsBatch = 0;
    } else {
        vsPair = vScale.stride(2);
        vsHead = vScale.stride(1);
        vsBatch = vScale.stride(0);
    }

    if (!ptrAligned(qScale, 2) || !ptrAligned(kScale, 2) || !ptrAligned(vScale, 2)) {
        return plan;
    }
    if (!validScaleRowStride(qsToken, static_cast<int64_t>(in.kGroups)) || !validScaleStride(qsHead) ||
        !validScaleRowStride(ksToken, static_cast<int64_t>(in.kGroups)) || !validScaleStride(ksHead) ||
        !validScaleRowStride(vsPair, static_cast<int64_t>(in.dvPad) * 2) || !validScaleStride(vsHead)) {
        return plan;
    }
    if (!in.isTnd && (!validScaleStride(qsBatch) || !validScaleStride(vsBatch))) {
        return plan;
    }
    if (!(in.isTnd && !in.paged) && !validScaleStride(ksBatch)) {
        return plan;
    }
    // Fused GQA with qLen == 1 copies all fused heads' A scales in one Dn2Nz
    // whose row stride is the scale head stride, so it must satisfy the same
    // hardware row-stride range as the token-row stride.
    if (in.headFusion > 1U && in.effMaxQ == 1U && !validScaleRowStride(qsHead, static_cast<int64_t>(in.kGroups))) {
        return plan;
    }

    // Direct metadata only carries TND token / group offsets; dense layouts all
    // start at offset 0 and therefore leave directMetaAddr = 0.
    std::vector<int64_t> meta(static_cast<size_t>(in.batch) * 3U, 0);
    bool metaNeeded = false;
    if (in.isTnd) {
        if (in.qOffsets == nullptr || in.kSrcOffsets == nullptr || in.vScaleGroupOffsets == nullptr) {
            return plan;
        }
        for (int64_t b = 0; b < in.batch; ++b) {
            const int64_t qOff = (*in.qOffsets)[b];
            const int64_t kOff = in.paged ? 0 : (*in.kSrcOffsets)[b];
            const int64_t vOff = in.paged ? 0 : (*in.vScaleGroupOffsets)[b];
            if (qOff < 0 || kOff < 0 || vOff < 0) {
                return plan;
            }
            meta[static_cast<size_t>(b) * 3U + 0U] = qOff;
            meta[static_cast<size_t>(b) * 3U + 1U] = kOff;
            meta[static_cast<size_t>(b) * 3U + 2U] = vOff;
            if (qOff != 0 || kOff != 0 || vOff != 0) {
                metaNeeded = true;
            }
        }
    }

    // The canonical path performs this coverage check inside its per-batch copy
    // loop. When every other direct condition holds, reproduce the exact check
    // here instead of silently bypassing it; otherwise leave the plan disabled
    // so the canonical path reports it unchanged.
    if (in.paged) {
        const int64_t maxBlocksPerSeq = in.pageTable->size(1);
        for (int64_t b = 0; b < in.batch; ++b) {
            const int64_t len = (*in.kvLens)[b];
            if (len == 0) {
                continue;
            }
            const int64_t nPages = (len + in.pageBlock - 1) / in.pageBlock;
            TORCH_CHECK(nPages <= maxBlocksPerSeq, "page_table has ", maxBlocksPerSeq,
                        " page columns but the KV lengths need ", nPages);
        }
    }

    plan.available = true;
    plan.metaNeeded = metaNeeded;
    plan.meta = std::move(meta);
    plan.qKind = (in.headFusion > 1U) ? 2U : (in.isTnd ? 1U : 0U);
    plan.kvKind = in.paged ? 1U : 0U;
    plan.paged = in.paged ? 1U : 0U;
    plan.pageBlock = static_cast<uint32_t>(in.pageBlock);
    plan.pageTableCols = static_cast<uint32_t>(in.pageTableCols);
    plan.qTokenStride = static_cast<uint32_t>(qToken);
    plan.qHeadStride = static_cast<uint32_t>(qHead);
    plan.qBatchStride = static_cast<uint32_t>(qBatch);
    plan.kTokenStride = static_cast<uint32_t>(kToken);
    plan.kHeadStride = static_cast<uint32_t>(kHead);
    plan.kBatchStride = static_cast<uint32_t>(kBatch);
    plan.vTokenStride = static_cast<uint32_t>(vToken);
    plan.vHeadStride = static_cast<uint32_t>(vHead);
    plan.vBatchStride = static_cast<uint32_t>(vBatch);
    plan.kPageStride = static_cast<uint32_t>(kPage);
    plan.vPageStride = static_cast<uint32_t>(vPage);
    plan.qScaleTokenStride = static_cast<uint32_t>(qsToken);
    plan.qScaleHeadStride = static_cast<uint32_t>(qsHead);
    plan.qScaleBatchStride = static_cast<uint32_t>(qsBatch);
    plan.kScaleTokenStride = static_cast<uint32_t>(ksToken);
    plan.kScaleHeadStride = static_cast<uint32_t>(ksHead);
    plan.kScaleBatchStride = static_cast<uint32_t>(ksBatch);
    plan.vScalePairStride = static_cast<uint32_t>(vsPair);
    plan.vScaleHeadStride = static_cast<uint32_t>(vsHead);
    plan.vScaleBatchStride = static_cast<uint32_t>(vsBatch);
    return plan;
}

inline void ApplyDirectArgs(MxFwdArgs& args, const DirectPlan& plan, uint64_t directMetaAddr, uint64_t pageTableAddr)
{
    if (!plan.available) {
        args.directMode = 0U;
        return;
    }
    args.directMode = 1U;
    args.directMetaAddr = directMetaAddr;
    args.pageTableAddr = pageTableAddr;
    args.directQKind = plan.qKind;
    args.directKvKind = plan.kvKind;
    args.directPaged = plan.paged;
    args.directPageBlock = plan.pageBlock;
    args.directPageTableCols = plan.pageTableCols;
    args.directQTokenStride = plan.qTokenStride;
    args.directQHeadStride = plan.qHeadStride;
    args.directQBatchStride = plan.qBatchStride;
    args.directKTokenStride = plan.kTokenStride;
    args.directKHeadStride = plan.kHeadStride;
    args.directKBatchStride = plan.kBatchStride;
    args.directVTokenStride = plan.vTokenStride;
    args.directVHeadStride = plan.vHeadStride;
    args.directVBatchStride = plan.vBatchStride;
    args.directKPageStride = plan.kPageStride;
    args.directVPageStride = plan.vPageStride;
    args.directQScaleTokenStride = plan.qScaleTokenStride;
    args.directQScaleHeadStride = plan.qScaleHeadStride;
    args.directQScaleBatchStride = plan.qScaleBatchStride;
    args.directKScaleTokenStride = plan.kScaleTokenStride;
    args.directKScaleHeadStride = plan.kScaleHeadStride;
    args.directKScaleBatchStride = plan.kScaleBatchStride;
    args.directVScalePairStride = plan.vScalePairStride;
    args.directVScaleHeadStride = plan.vScaleHeadStride;
    args.directVScaleBatchStride = plan.vScaleBatchStride;
}

} // namespace mx_direct
} // namespace FaMxFwd

#endif // FA950_COMMON_MXFP8_MX_FWD_DIRECT_HPP
