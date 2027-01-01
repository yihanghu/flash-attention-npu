// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_MX_FWD_ARGS_HPP
#define FA950_COMMON_MXFP8_MX_FWD_ARGS_HPP

// Host/device launch ABI of the production native-MXFP8 forward kernel
// (design doc 10.2 / 10.3 / 10.5).
//
// The host canonicalises Q / K / V and their E8M0 scales into contiguous
// head-major padded buffers, because the blocks' tla GM -> L1 copies assume
// contiguous rows of dqkPad / dvPad. Everything the kernel walks is therefore a
// plain address plus a padded extent, and the logical extents are only carried
// so the device can assert that they fit.
//
// Padded geometry the kernel requires (all rows padded with data 0 / scale 127,
// which is E8M0_ONE and therefore the value the golden emits for a zero group):
//
//   q        [batch, numHeads,   qSeqPad, dqkPad]              fp8   RowMajor A
//   qScale   [batch, numHeads,   qSeqPad, kGroups]             E8M0  RowMajor A GM
//   k        [batch, numHeadsKv, kvSeqPad, dqkPad]             fp8   == ColumnMajor B
//   kScale   [batch, numHeadsKv, kvSeqPad, kGroups]            E8M0  ColumnMajor B GM
//   v        [batch, numHeadsKv, kvSeqPad, dvPad]              fp8   RowMajor B
//   vScale   [batch, numHeadsKv, kvSeqPad / 64, dvPad, 2]      E8M0  RowMajor B GM
//
// with kGroups = dqkPad / 32 (even, because dqkPad is 64-aligned), qSeqPad a
// multiple of qTile and kvSeqPad a multiple of kvTile (and therefore of 64).
//
// Results:
//
//   out          caller layout, BF16 (design doc 10.5 decision 1: MX output is
//                always BF16, never Q's fp8 dtype), written with byte-granular
//                DataCopyPad because dv is not required to be 32 B aligned;
//   lse          caller layout, FP32, rows contiguous per (batch, head);
//   partialO     FP32, FlashDecode. Dense/paged (partialLayout == 0):
//                [numSplits, batch, numHeads, maxQSeqlen, dv];
//                packed TND (partialLayout == 1):
//                [numSplits, numHeads, total_q, dv], head-major token contiguous;
//   partialLse   FP32, FlashDecode. Dense/paged (partialLayout == 0):
//                [numSplits, batch, numHeads, maxQSeqlen];
//                packed TND (partialLayout == 1):
//                [numSplits, numHeads, total_q], head-major token contiguous.
//
// Per-batch device metadata (the kernel reads it once per task):
//
//   seqlenMeta   int32 [batch, 2]  (qLen, kvLen)
//   tokenBase    int64 [batch, 2]  (out element base, lse element base) of row 0
//                                  of that batch, already including the batch
//                                  offset of the caller's layout (BSND, BNSD or
//                                  TND). This is what lets one kernel serve all
//                                  three output layouts.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace FaMxFwd {

struct MxFwdArgs {
    // ── canonical head-major operands ──
    uint64_t qAddr{0};
    uint64_t qScaleAddr{0};
    uint64_t kAddr{0};
    uint64_t kScaleAddr{0};
    uint64_t vAddr{0};
    uint64_t vScaleAddr{0};

    // ── results ──
    uint64_t outAddr{0};
    uint64_t lseAddr{0};
    uint64_t partialOAddr{0};
    uint64_t partialLseAddr{0};
    // Debug-only DFX sink of the consumed L1P P-scale tile. Production never
    // sets it and never instantiates the kernel that reads it.
    uint64_t pScaleDumpAddr{0};

    // ── per-batch device metadata ──
    uint64_t seqlenMetaAddr{0};
    uint64_t tokenBaseAddr{0};
    uint64_t reservedAddr{0};

    // ── logical extents ──
    uint32_t batch{0};
    uint32_t numHeads{0};
    uint32_t numHeadsKv{0};
    uint32_t dqk{0};
    uint32_t dv{0};

    // ── padded extents the kernel walks ──
    uint32_t dqkPad{0};
    uint32_t dvPad{0};
    uint32_t qTile{0};
    uint32_t kvTile{0};
    uint32_t qSeqPad{0};
    uint32_t kvSeqPad{0};

    // ── schedule ──
    uint32_t numSplits{0};
    uint32_t maxQSeqlen{0};
    uint32_t maxKvSeqlen{0};
    // fa_window::NormalizeAttentionWindow semantics: negative means unlimited.
    int32_t windowLeft{-1};
    int32_t windowRight{-1};
    uint32_t blockDim{0};
    uint32_t returnLse{0};
    uint32_t flashDecode{0};

    float softmaxScale{1.0f};
    float softcap{0.0f};

    // ── result strides, in elements ──
    uint32_t outHeadStride{0};
    uint32_t outSeqStride{0};
    uint32_t lseHeadStride{0};
    uint32_t partialOHeadStride{0};
    // Must equal dv: the FlashDecode partial O rows are exactly dv apart.
    uint32_t partialOSeqStride{0};
    uint32_t partialLseHeadStride{0};

    // ── FlashDecode split width, in KV tiles (debug dump stride only) ──
    uint32_t kvTilesPerSplit{0};
    // ── FlashDecode partial layout: 0 = dense [splits, B, H, S, dv], 1 = TND
    //    head-major token contiguous [splits, H, total_q, dv] ──
    uint32_t partialLayout{0};
    // ── GQA decode / FlashDecode head fusion: one task owns headFusion
    //    consecutive query heads of one KV head and packs their maxQSeqlen
    //    rows (hl * maxQSeqlen + token) into a single qTile. 1 disables ──
    uint32_t headFusion{1};

    // ── direct-read operands (eager path only; canonical when directMode == 0) ──
    // When directMode == 1 the host skips the canonicalisation copies and the
    // kernel reads the caller's Q/K/V data and E8M0 scale tensors directly
    // through the per-tensor strides below. The canonical padded geometry
    // fields above still carry the kernel tile shape (dqkPad == dqk,
    // dvPad == dv in direct mode), and maxKvSeqlen is a whole number of KV
    // tiles. directMetaAddr is a CPU-built int64 [batch, 3] table
    // (qTokOff, kTokOff, vScaleGroupOff); it is only read for packed TND and
    // only when nonzero.
    uint64_t directMetaAddr{0};
    uint64_t pageTableAddr{0};
    // 0 = canonical padded operands, 1 = direct caller-layout operands.
    uint32_t directMode{0};
    // Q layout kind: 0 dense BSND/BNSD, 1 packed TND, 2 fused heads (dense/TND).
    uint32_t directQKind{0};
    // K/V layout kind: 0 dense or packed TND, 1 paged.
    uint32_t directKvKind{0};
    uint32_t directPaged{0};
    uint32_t directPageBlock{0};
    uint32_t directPageTableCols{0};
    // Q data strides, in bytes (element size 1).
    uint32_t directQTokenStride{0};
    uint32_t directQHeadStride{0};
    uint32_t directQBatchStride{0};
    // K/V data strides, in bytes. Paged K/V use token = token-in-page.
    uint32_t directKTokenStride{0};
    uint32_t directKHeadStride{0};
    uint32_t directKBatchStride{0};
    uint32_t directVTokenStride{0};
    uint32_t directVHeadStride{0};
    uint32_t directVBatchStride{0};
    // Paged K/V outer physical-page strides, in bytes.
    uint32_t directKPageStride{0};
    uint32_t directVPageStride{0};
    // Q scale strides, in bytes.
    uint32_t directQScaleTokenStride{0};
    uint32_t directQScaleHeadStride{0};
    uint32_t directQScaleBatchStride{0};
    // K scale strides, in bytes. Dense/paged token = row stride (kGroups).
    uint32_t directKScaleTokenStride{0};
    uint32_t directKScaleHeadStride{0};
    uint32_t directKScaleBatchStride{0};
    // V scale strides, in bytes. Pair = one [dv][2] group-pair plane.
    uint32_t directVScalePairStride{0};
    uint32_t directVScaleHeadStride{0};
    uint32_t directVScaleBatchStride{0};
    // Per-batch KV length read directly from the caller's int32 device tensor
    // (nil = lengths come from seqlenMeta / reservedAddr). Every batch then
    // shares qLen from reservedAddr >> 32, so eager decode paths can launch
    // without a host readback of seqused_k; maxKvSeqlen is the caller's
    // declared bound and every KV tile read stays within the allocated scales
    // and KV cache (whole KV tiles, verified by the host before setting this).
    uint64_t sequsedKAddr{0};
    // Per-batch Q start offset read directly from the caller's cu_seqlens_q
    // (int32 [batch + 1]) device tensor (nil = Q lengths and offsets come from
    // seqlenMeta / reservedAddr / tokenBase). Used by eager paged TND calls so
    // the host can skip the cu_seqlens_q / seqused_k D2H readback: qStart is
    // cu[b], qLen is cu[b + 1] - cu[b], the declared maxQSeqlen bounds every
    // tile load, and the kernel packs each fused head's rows at stride
    // maxQSeqlen so any qLen <= maxQSeqlen is safe.
    uint64_t cuSeqQAddr{0};
};

// Cross-frontend ABI guard: the host TU fills this struct and the ASC TU reads
// it, so any layout divergence has to break the build instead of silently
// reading the wrong address.
static_assert(std::is_trivially_copyable<MxFwdArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<MxFwdArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, qAddr) == 0, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, qScaleAddr) == 8, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, kAddr) == 16, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, kScaleAddr) == 24, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, vAddr) == 32, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, vScaleAddr) == 40, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, outAddr) == 48, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, lseAddr) == 56, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialOAddr) == 64, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialLseAddr) == 72, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, pScaleDumpAddr) == 80, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, seqlenMetaAddr) == 88, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, tokenBaseAddr) == 96, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, reservedAddr) == 104, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, batch) == 112, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, numHeads) == 116, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, numHeadsKv) == 120, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, dqk) == 124, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, dv) == 128, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, dqkPad) == 132, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, dvPad) == 136, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, qTile) == 140, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, kvTile) == 144, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, qSeqPad) == 148, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, kvSeqPad) == 152, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, numSplits) == 156, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, maxQSeqlen) == 160, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, maxKvSeqlen) == 164, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, windowLeft) == 168, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, windowRight) == 172, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, blockDim) == 176, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, returnLse) == 180, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, flashDecode) == 184, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, softmaxScale) == 188, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, softcap) == 192, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, outHeadStride) == 196, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, outSeqStride) == 200, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, lseHeadStride) == 204, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialOHeadStride) == 208, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialOSeqStride) == 212, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialLseHeadStride) == 216, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, kvTilesPerSplit) == 220, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, partialLayout) == 224, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, headFusion) == 228, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directMetaAddr) == 232, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, pageTableAddr) == 240, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directMode) == 248, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQKind) == 252, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKvKind) == 256, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directPaged) == 260, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directPageBlock) == 264, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directPageTableCols) == 268, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQTokenStride) == 272, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQHeadStride) == 276, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQBatchStride) == 280, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKTokenStride) == 284, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKHeadStride) == 288, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKBatchStride) == 292, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVTokenStride) == 296, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVHeadStride) == 300, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVBatchStride) == 304, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKPageStride) == 308, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVPageStride) == 312, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQScaleTokenStride) == 316, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQScaleHeadStride) == 320, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directQScaleBatchStride) == 324, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKScaleTokenStride) == 328, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKScaleHeadStride) == 332, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directKScaleBatchStride) == 336, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVScalePairStride) == 340, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVScaleHeadStride) == 344, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, directVScaleBatchStride) == 348, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, sequsedKAddr) == 352, "cross-frontend launch ABI");
static_assert(offsetof(MxFwdArgs, cuSeqQAddr) == 360, "cross-frontend launch ABI");
static_assert(sizeof(MxFwdArgs) == 368, "cross-frontend launch ABI");

// Defined in the ASC translation unit (mx_fwd_kernel.cpp); the host TU must not
// use ASC launch syntax. This entry ALWAYS instantiates the production kernel,
// which has no P-scale readback.
void mx_fwd_launch(const MxFwdArgs& args, void* stream);

// Debug-only DFX entry: the same kernel with the L1P P-scale readback compiled
// in. It lives in its own ASC TU (mx_fwd_dump_kernel.cpp) that is only added to
// the build when FLASH_ATTN_MX_PSCALE_DUMP=1, and it is reachable only through
// the separate mx_fwd_pscale_dump operator, never through mha_fwd.
void mx_fwd_dump_launch(const MxFwdArgs& args, void* stream);

} // namespace FaMxFwd

#endif // FA950_COMMON_MXFP8_MX_FWD_ARGS_HPP
