// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_CUSTOM_MASK_TREE_MX_SOFTMAX_HPP
#define FA950_CUSTOM_MASK_TREE_MX_SOFTMAX_HPP

// Production AIV-side online softmax of the native MXFP8 forward path
// (design doc 10.3 / 10.5).
//
// This is the production sibling of online_softmax_mx.hpp, which stays
// byte-unchanged so the M2-0 gate evidence keeps its meaning. The differences
// are exactly the ones the gate had to deviate on:
//
//   1. Staged S / O-tmp / L1P buffers. Every hand-over offset is a parameter,
//      so one kernel template covers every tile shape and the cross-core flag
//      ids rotate with the stage (mx_l1_plan.hpp SFlagId / PFlagId / OFlagId).
//   2. The mask is built on the device. Production never materialises a
//      [kvTiles][sqPad][kvTile] fp32 mask in GM: the AIV derives the keep range
//      from the per-batch lengths and the attention window, fills an 8-row chunk
//      in UB, and skips the add entirely when the whole chunk is visible.
//   3. The final store casts through a BF16 RNE staging buffer and uses
//      byte-granular DataCopyPad, because dv is not required to be 32 B
//      aligned. A row with no visible key anywhere writes out = 0 and LSE = +inf
//      (design doc 10.7: native MX aligns with BF16 FA4 950 / tensorwise FP8).
//      FlashDecode writes FP32 partials instead, where the sentinel depends on
//      whether the row is empty only in this split (-FLT_MAX, so the standalone
//      fwd_combine's max ignores it and weights it to exactly 0) or in the whole
//      KV (+inf, so the combine reports +inf).
//   4. There is no P-scale readback here at all. The debug readback lives in a
//      separate compile-time instance (mx_fwd_kernel.hpp, kDumpPScale) that the
//      production launcher never instantiates.
//
// The P scale never transits GM and is never seeded with an all-ones constant:
// the AIV writes P data and P scale bytes straight into the L1P slot of
// fa950_mx_plan::L1Plan, the AIC's BlockPvMatmulMx reads that same slot into
// L0A, and the two agree because they both derive every offset from the plan
// and both use FaMx::MakeL1ScaleLayoutA / FaMx::L1ScaleOffsetA.
//
// MX LSE and rowsum deliberately keep the FP32 unquantized denominator: there is
// no P_SCALE_RECIPROCAL = 1/256 and no LN_P_SCALE anywhere in this block.
//
// Row ownership: with a SPLIT_M fixpipe, sub-core 0 owns rows [0, qRows/2) and
// sub-core 1 rows [qRows/2, qRows), each in its own UB instance at the same
// logical addresses. Nothing here adds a sub-core offset to a UB address.

#include <cstdint>
#include <limits>

#include "mxfp8/mx_block_common.hpp"
#include "mxfp8/mx_quant.hpp"

namespace FaMxBlock {

// Per-task geometry the mask builder needs. All rows / columns are absolute
// positions inside the batch's own sequence, never tile-local.
struct TreeMxMaskSpec {
    __gm__ uint8_t* treeMask{nullptr};
    __gm__ uint8_t* packedMask{nullptr};
    uint64_t treeMaskRowStride{0};
    uint64_t packedMaskRowStride{0};
    uint64_t maskRows{0};
};

struct MxSoftmaxTask {
    uint32_t qRowStart{0};   // absolute Q row of row 0 of this tile
    uint32_t kvColStart{0};  // absolute KV column of column 0 of this tile
    uint32_t qLen{0};        // this batch's Q length
    uint32_t kvLen{0};       // this batch's KV length
    uint64_t maskRowBase{0}; // global row of batch's Q token 0 in the custom mask
};

// Where the final store writes. Row 0 of the sub-core's own row block is at
// element offset outRowBase / lseRowBase; consecutive rows are outSeqStride
// elements apart in the out tensor. LSE rows are always contiguous in both
// supported layouts (BSND [B, H, S] and TND [H, total_q]), so it needs no
// stride.
//
// writeLse is 0 only for a non-FlashDecode call that did not ask for the LSE;
// a FlashDecode partial always writes it, because the standalone fwd_combine
// reads every split's row.
struct MxStoreTarget {
    uint64_t outRowBase{0};
    uint32_t outSeqStride{0};
    uint64_t lseRowBase{0};
    uint32_t nrows{0};
    uint32_t writeLse{1};
};

class BlockOnlineSoftmaxMxTreeFwd {
  public:
    // The 8-row chunk keeps every reduce source, mask chunk and broadcast slice
    // inside one 32 B aligned tile and keeps the adv_api reduction scratch at
    // 16 KiB.
    static constexpr uint32_t kChunkRows = 8U;

    __aicore__ inline BlockOnlineSoftmaxMxTreeFwd(Catlass::Arch::Resource<ArchTag>& resource,
                                                  const fa950_mx_plan::L1Plan& l1Plan,
                                                  const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows,
                                                  uint32_t kvTile, uint32_t dvPad, uint32_t dv, float scaleValue,
                                                  float softcapValue, int32_t windowLeft, int32_t windowRight,
                                                  const TreeMxMaskSpec& maskSpec)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dvPad_(dvPad), dv_(dv),
          subRows_(qRows / 2U), kvGroups_(kvTile / FaMx::GROUP_SIZE), scaleValue_(scaleValue),
          softcapValue_(softcapValue), windowLeft_(windowLeft), windowRight_(windowRight), maskSpec_(maskSpec),
          sStageFloats_(ubPlan.sBytes / sizeof(float)), oTmpStageFloats_(ubPlan.oTmpBytes / sizeof(float))
    {
        ASCENDC_ASSERT((qRows_ % (2U * kChunkRows) == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "qRows must be a multiple of 16"); });
        ASCENDC_ASSERT((kvTile_ % (2U * FaMx::GROUP_SIZE) == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "kvTile must cover group pairs"); });
        ASCENDC_ASSERT((kvTile_ % 32U == 0U), { KERNEL_LOG(KERNEL_ERROR, "kvTile must be a multiple of 32"); });
        ASCENDC_ASSERT((dv_ >= 1U && dv_ <= dvPad_ && dvPad_ % 16U == 0U),
                       { KERNEL_LOG(KERNEL_ERROR, "dv must fit inside a 16-aligned dvPad"); });

        sBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.s);
        oTmpBase_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oTmp);
        oAcc_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.oAcc);
        oOut_ = resource_.ubBuf.template GetBufferByByte<bfloat16_t>(ubPlan_.oOut);
        p_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.p);
        pScale_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.pScale);
        maskChunk_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.maskChunk);
        bcast_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.bcast);
        chunk_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.chunk);
        quantAbs_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.quantAbs);
        quantMul_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.quantMul);
        quantQ_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.quantQ);
        rowMax_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowMax);
        rowSum_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.rowSum);
        alpha_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.alpha);
        amax0_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.amax0);
        amax1_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.amax1);
        ln_ = resource_.ubBuf.template GetBufferByByte<float>(ubPlan_.ln);
        redTmp_ = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubPlan_.redTmp);
    }

    // Once per launch, BEFORE the task loop: hand every S UB stage and every O
    // tmp UB stage to the AIC. The counters are never re-seeded afterwards: the
    // per-tile handshake below is balanced, so every counter is back at 1 after
    // each tile and the next task inherits a clean state.
    __aicore__ inline void InitFlags()
    {
        for (uint32_t s = 0U; s < fa950_mx_plan::UB_S_BUF_STAGES; ++s) {
            AivSetCrossCore<PIPE_V>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(s)));
        }
        for (uint32_t o = 0U; o < fa950_mx_plan::UB_OTMP_BUF_STAGES; ++o) {
            AivSetCrossCore<PIPE_V>(static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(o)));
        }
    }

    // Per task: only the online state is reset. The flags are NOT touched.
    __aicore__ inline void ResetState()
    {
        AscendC::Duplicate(rowMax_, FaMx::kRowMaxInit, static_cast<int32_t>(subRows_));
        AscendC::Duplicate(rowSum_, 0.0f, static_cast<int32_t>(subRows_));
        AscendC::Duplicate(oAcc_, 0.0f, static_cast<int32_t>(subRows_ * dvPad_));
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // One KV tile.
    __aicore__ inline void operator()(const MxSoftmaxTask& task, uint32_t sStage, uint32_t pStage, uint32_t oStage)
    {
        const auto sFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::SFlagId(sStage));
        const auto pFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::PFlagId(pStage));
        const auto oFlag = static_cast<Catlass::Arch::FlagID>(fa950_mx_plan::OFlagId(oStage));

        AivWaitCrossCore<PIPE_V>(sFlag);

        Softmax(task, sStage);
        Quantize(sStage);

        // S is fully consumed now, so the AIC may fixpipe the next tile over it.
        AivSetCrossCore<PIPE_V>(sFlag);

        AivWaitCrossCore<PIPE_MTE3>(pFlag);
        WriteL1P(pStage);
        AivSetCrossCore<PIPE_MTE3>(pFlag);

        AivWaitCrossCore<PIPE_V>(oFlag);
        AccumulateO(oStage);
        AivSetCrossCore<PIPE_V>(oFlag);
    }

    // Final normalize, BF16 RNE cast and store into the caller's out / LSE
    // tensors. Rows past nrows are normalized in UB but never written, so the
    // store can never run past the caller's buffers.
    //
    // A row that never saw a live KV column has l == 0 exactly (kRowMaxInit sits
    // far above kMaskValue, so exp(s - m) underflows to 0), keeps out = 0 and
    // reports LSE = +inf, matching BF16 FA4 950 (design doc 10.7).
    __aicore__ inline void StoreBf16(const MxStoreTarget& t, AscendC::GlobalTensor<bfloat16_t> gOut,
                                     AscendC::GlobalTensor<float> gLse)
    {
        Normalize();
        AscendC::Cast(oOut_, oAcc_, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(subRows_ * dvPad_));
        AscendC::PipeBarrier<PIPE_ALL>();
        FinalizeLse(std::numeric_limits<float>::infinity());

        if (t.nrows == 0U) {
            return;
        }
        // The UB staging row pitch is dvPad bf16, which is exactly
        // AlignUp(dv * 2, 32) because dvPad = RoundUp(dv, 16): the source
        // stride is therefore always 0 and only the GM side needs one.
        AscendC::DataCopyPad(
            gOut[t.outRowBase], oOut_,
            AscendC::DataCopyExtParams(static_cast<uint16_t>(t.nrows), static_cast<uint32_t>(dv_ * sizeof(bfloat16_t)),
                                       0U, static_cast<uint32_t>((t.outSeqStride - dv_) * sizeof(bfloat16_t)), 0U));
        if (t.writeLse != 0U) {
            AscendC::DataCopyPad(
                gLse[t.lseRowBase], chunk_,
                AscendC::DataCopyExtParams(1U, static_cast<uint32_t>(t.nrows * sizeof(float)), 0U, 0U, 0U));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // FlashDecode: FP32 partials, never normalized by the global LSE. An empty
    // row writes -FLT_MAX when the row is live in another split, which the
    // standalone fwd_combine classifies as a plain finite row and weights to
    // exactly 0, and +inf when no split can ever see a live column, which the
    // combine reports as +inf (design doc 10.7).
    __aicore__ inline void StorePartialFp32(const MxStoreTarget& t, const MxSoftmaxTask& task,
                                            AscendC::GlobalTensor<float> gPartialO,
                                            AscendC::GlobalTensor<float> gPartialLse)
    {
        Normalize();
        FinalizePartialLse(task);

        if (t.nrows == 0U) {
            return;
        }
        // Same argument as StoreBf16: dvPad * 4 == AlignUp(dv * 4, 32), so the
        // UB source stride is 0 and the GM rows are exactly dv apart.
        AscendC::DataCopyPad(gPartialO[t.outRowBase], oAcc_,
                             AscendC::DataCopyExtParams(static_cast<uint16_t>(t.nrows),
                                                        static_cast<uint32_t>(dv_ * sizeof(float)), 0U, 0U, 0U));
        AscendC::DataCopyPad(
            gPartialLse[t.lseRowBase], chunk_,
            AscendC::DataCopyExtParams(1U, static_cast<uint32_t>(t.nrows * sizeof(float)), 0U, 0U, 0U));
        AscendC::PipeBarrier<PIPE_ALL>();
    }

  private:
    // O_acc /= max(l, 1) and LSE scratch = m + ln(max(l, 1)).
    //
    // safeL = max(l, 1): a row that never saw a live KV column divides by 1 and
    // keeps out = 0 instead of producing a NaN.
    __aicore__ inline void Normalize()
    {
        AscendC::Maxs(chunk_, rowSum_, 1.0f, static_cast<int32_t>(subRows_));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t c = 0U; c < subRows_ / kChunkRows; ++c) {
            const uint32_t row0 = c * kChunkRows;
            for (uint32_t r = 0U; r < kChunkRows; ++r) {
                AscendC::Duplicate(bcast_[r * dvPad_], chunk_.GetValue(row0 + r), static_cast<int32_t>(dvPad_));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Div(oAcc_[row0 * dvPad_], oAcc_[row0 * dvPad_], bcast_, static_cast<int32_t>(kChunkRows * dvPad_));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // LSE = m + ln(l), with the empty-row sentinel forced afterwards.
    __aicore__ inline void FinalizeLse(float emptySentinel)
    {
        AscendC::Ln(chunk_, chunk_, static_cast<int32_t>(subRows_));
        AscendC::Add(chunk_, rowMax_, chunk_, static_cast<int32_t>(subRows_));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0U; r < subRows_; ++r) {
            if (!(rowSum_.GetValue(r) > 0.0f)) {
                chunk_.SetValue(r, emptySentinel);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // FlashDecode partial LSE. A partial whose rowsum is 0 is empty for THIS
    // split: it must stay finite (-FLT_MAX) so the standalone combine's max
    // ignores it and weights it to exactly 0. Only a row with no visible key
    // anywhere in the batch's KV is empty in every split, and that one carries
    // +inf so the combine reports +inf (design doc 10.7).
    __aicore__ inline void FinalizePartialLse(const MxSoftmaxTask& task)
    {
        const uint32_t rowBase = AscendC::GetSubBlockIdx() * subRows_;
        AscendC::Ln(chunk_, chunk_, static_cast<int32_t>(subRows_));
        AscendC::Add(chunk_, rowMax_, chunk_, static_cast<int32_t>(subRows_));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0U; r < subRows_; ++r) {
            if (!(rowSum_.GetValue(r) > 0.0f)) {
                const bool noVisibleKey = RowHasNoVisibleKey(task, task.qRowStart + rowBase + r);
                chunk_.SetValue(r, noVisibleKey ? std::numeric_limits<float>::infinity()
                                                : std::numeric_limits<float>::lowest());
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // True when the row has no visible key anywhere in the batch's whole KV
    // range. Tree MX masks are data driven, so the check scans the custom mask
    // rows directly. It is only called for empty rows on the FlashDecode path.
    __aicore__ inline bool RowHasNoVisibleKey(const MxSoftmaxTask& task, uint32_t absRow)
    {
        if (absRow >= task.qLen || task.kvLen == 0U) {
            return true;
        }
        const bool usePacked = maskSpec_.packedMask != nullptr;
        __gm__ uint8_t* maskGm = usePacked ? maskSpec_.packedMask : maskSpec_.treeMask;
        const uint64_t rowStride = usePacked ? maskSpec_.packedMaskRowStride : maskSpec_.treeMaskRowStride;
        const uint32_t tileRowBytes = usePacked ? 32U : 128U;
        if (maskGm == nullptr || task.maskRowBase >= maskSpec_.maskRows ||
            static_cast<uint64_t>(absRow) >= maskSpec_.maskRows - task.maskRowBase) {
            return true;
        }
        const uint64_t globalRow = task.maskRowBase + static_cast<uint64_t>(absRow);
        const uint32_t kvTiles = (task.kvLen + kvTile_ - 1U) / kvTile_;
        for (uint32_t t = 0U; t < kvTiles; ++t) {
            const uint32_t kvStart = t * kvTile_;
            const uint32_t validCols = (task.kvLen - kvStart < kvTile_) ? (task.kvLen - kvStart) : kvTile_;
            const uint64_t byteCol = usePacked ? (static_cast<uint64_t>(kvStart) / 8U) : static_cast<uint64_t>(kvStart);
            const uint64_t byteStart = usePacked ? (byteCol & ~31ULL) : byteCol;
            const uint32_t halfBytes = usePacked ? static_cast<uint32_t>(byteCol & 31U) : 0U;
            if (byteStart >= rowStride || rowStride - byteStart < tileRowBytes) {
                continue;
            }
            AscendC::GlobalTensor<uint8_t> gScan;
            gScan.SetGlobalBuffer(maskGm + globalRow * rowStride + byteStart);
            AscendC::DataCopyPad(p_, gScan, AscendC::DataCopyExtParams(1U, tileRowBytes, 0U, 0U, 0U),
                                 AscendC::DataCopyPadExtParams<uint8_t>(false, 0, 0, 0));
            AscendC::PipeBarrier<PIPE_ALL>();
            if (usePacked) {
                for (uint32_t c = 0U; c < validCols; ++c) {
                    const uint8_t b = p_.GetValue(halfBytes + (c >> 3));
                    if (((b >> (c & 7U)) & 1U) != 0U) {
                        return false;
                    }
                }
            } else {
                for (uint32_t c = 0U; c < validCols; ++c) {
                    if (p_.GetValue(c) == 0U) {
                        return false;
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return true;
    }

    // Build the [kChunkRows, kvTile] fp32 mask in UB from the custom tree mask.
    // Blocked int8 rows keep a column when the raw byte is 0; packed uint8 rows
    // keep a column when its LSB-first bit is 1. Every invalid row/column and
    // every tile outside the mask width is masked. Always returns false because
    // the custom mask is data driven.
    __aicore__ inline bool BuildMaskChunk(const MxSoftmaxTask& task, uint32_t chunkRow0)
    {
        const uint32_t rowBase = AscendC::GetSubBlockIdx() * subRows_;
        const bool usePacked = maskSpec_.packedMask != nullptr;
        __gm__ uint8_t* maskGm = usePacked ? maskSpec_.packedMask : maskSpec_.treeMask;
        const uint64_t rowStride = usePacked ? maskSpec_.packedMaskRowStride : maskSpec_.treeMaskRowStride;
        const uint32_t tileRowBytes = usePacked ? 32U : 128U;
        const uint64_t byteCol =
            usePacked ? (static_cast<uint64_t>(task.kvColStart) / 8U) : static_cast<uint64_t>(task.kvColStart);
        const uint64_t byteStart = usePacked ? (byteCol & ~31ULL) : byteCol;
        const uint32_t halfBytes = usePacked ? static_cast<uint32_t>(byteCol & 31U) : 0U;
        const bool tileInBounds = (byteStart < rowStride) && (rowStride - byteStart >= tileRowBytes);
        const uint32_t validCols =
            (task.kvLen > task.kvColStart)
                ? ((task.kvLen - task.kvColStart < kvTile_) ? (task.kvLen - task.kvColStart) : kvTile_)
                : 0U;

        AscendC::Duplicate(maskChunk_, FaMx::kMaskValue, static_cast<int32_t>(kChunkRows * kvTile_));
        AscendC::PipeBarrier<PIPE_ALL>();
        if (maskGm == nullptr || validCols == 0U || !tileInBounds) {
            return false;
        }

        uint32_t validRows = 0U;
        for (uint32_t r = 0U; r < kChunkRows; ++r) {
            const uint32_t absRow = task.qRowStart + rowBase + chunkRow0 + r;
            if (absRow >= task.qLen || task.maskRowBase >= maskSpec_.maskRows ||
                static_cast<uint64_t>(absRow) >= maskSpec_.maskRows - task.maskRowBase) {
                break;
            }
            ++validRows;
        }
        if (validRows == 0U) {
            return false;
        }

        const uint64_t firstRow = task.maskRowBase + static_cast<uint64_t>(task.qRowStart + rowBase + chunkRow0);
        AscendC::GlobalTensor<uint8_t> gMask;
        gMask.SetGlobalBuffer(maskGm + firstRow * rowStride + byteStart);
        AscendC::DataCopyPad(p_, gMask,
                             AscendC::DataCopyExtParams(static_cast<uint16_t>(validRows), tileRowBytes,
                                                        static_cast<int64_t>(rowStride - tileRowBytes), 0U, 0U),
                             AscendC::DataCopyPadExtParams<uint8_t>(false, 0, 0, 0));
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t r = 0U; r < validRows; ++r) {
            const uint32_t rowOff = r * tileRowBytes;
            const uint32_t chunkOff = r * kvTile_;
            if (usePacked) {
                const uint32_t base = rowOff + halfBytes;
                for (uint32_t c = 0U; c < validCols; ++c) {
                    const uint8_t b = p_.GetValue(base + (c >> 3));
                    if (((b >> (c & 7U)) & 1U) != 0U) {
                        maskChunk_.SetValue(chunkOff + c, 0.0f);
                    }
                }
            } else {
                for (uint32_t c = 0U; c < validCols; ++c) {
                    if (p_.GetValue(rowOff + c) == 0U) {
                        maskChunk_.SetValue(chunkOff + c, 0.0f);
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return false;
    }

    // Keep range of one row in tile-local columns, inclusive. lo > hi means the
    // row sees nothing in this tile.
    //
    // Bottom-right alignment, exactly like fa_window::NormalizeAttentionWindow
    // and the DSL golden: keep iff
    //   row + kvLen - qLen - left <= key <= row + kvLen - qLen + right
    // with left < 0 / right < 0 meaning unlimited.
    __aicore__ inline void KeepRange(const MxSoftmaxTask& task, uint32_t absRow, uint32_t& lo, uint32_t& hi) const
    {
        lo = 1U;
        hi = 0U;
        if (absRow >= task.qLen) {
            return;
        }
        const int64_t kvLast = static_cast<int64_t>(task.kvLen) - 1;
        const int64_t center =
            static_cast<int64_t>(absRow) + static_cast<int64_t>(task.kvLen) - static_cast<int64_t>(task.qLen);
        int64_t absLo = 0;
        int64_t absHi = kvLast;
        if (windowLeft_ >= 0) {
            absLo = center - static_cast<int64_t>(windowLeft_);
        }
        if (windowRight_ >= 0) {
            absHi = center + static_cast<int64_t>(windowRight_);
        }
        if (absLo < 0) {
            absLo = 0;
        }
        if (absHi > kvLast) {
            absHi = kvLast;
        }
        int64_t tileLo = absLo - static_cast<int64_t>(task.kvColStart);
        int64_t tileHi = absHi - static_cast<int64_t>(task.kvColStart);
        if (tileHi < 0 || tileLo > static_cast<int64_t>(kvTile_) - 1) {
            return;
        }
        if (tileLo < 0) {
            tileLo = 0;
        }
        if (tileHi > static_cast<int64_t>(kvTile_) - 1) {
            tileHi = static_cast<int64_t>(kvTile_) - 1;
        }
        lo = static_cast<uint32_t>(tileLo);
        hi = static_cast<uint32_t>(tileHi);
    }

    // scale -> softcap -> mask -> rowmax -> alpha / running max -> p -> rowsum.
    //
    // The order matches production exactly: the mask is added AFTER the scale
    // and the softcap, so a masked column ends at ~-3e38 and exp() of it is
    // exactly 0.
    __aicore__ inline void Softmax(const MxSoftmaxTask& task, uint32_t sStage)
    {
        const int32_t chunkCount = static_cast<int32_t>(kChunkRows * kvTile_);
        uint32_t shape[2] = {kChunkRows, kvTile_};
        auto sStageBase = sBase_[sStage * sStageFloats_];

        for (uint32_t c = 0U; c < subRows_ / kChunkRows; ++c) {
            const uint32_t row0 = c * kChunkRows;
            auto sChunk = sStageBase[row0 * kvTile_];

            AscendC::Muls(sChunk, sChunk, scaleValue_, chunkCount);
            if (softcapValue_ > 0.0f) {
                ApplySoftcap(sChunk, chunkCount);
            }
            if (!BuildMaskChunk(task, row0)) {
                AscendC::Add(sChunk, sChunk, maskChunk_, chunkCount);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            // Tile rowmax for this chunk, into the plan's 32 B ln slot.
            AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(ln_, sChunk, redTmp_, shape, true);
            AscendC::PipeBarrier<PIPE_ALL>();

            // m_new = max(m_old, m_tile); alpha = exp(m_old - m_new); m_old = m_new.
            // ln_ becomes m_new in place, so no extra slice is needed.
            auto mOld = rowMax_[row0];
            auto alphaChunk = alpha_[row0];
            AscendC::Max(ln_, ln_, mOld, static_cast<int32_t>(kChunkRows));
            AscendC::Sub(alphaChunk, mOld, ln_, static_cast<int32_t>(kChunkRows));
            AscendC::Exp(alphaChunk, alphaChunk, static_cast<int32_t>(kChunkRows));
            AscendC::Muls(mOld, ln_, 1.0f, static_cast<int32_t>(kChunkRows));
            AscendC::PipeBarrier<PIPE_ALL>();

            // p = exp(s - m_new), with m_new broadcast across the chunk.
            for (uint32_t r = 0U; r < kChunkRows; ++r) {
                AscendC::Duplicate(bcast_[r * kvTile_], ln_.GetValue(r), static_cast<int32_t>(kvTile_));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Sub(sChunk, sChunk, bcast_, chunkCount);
            AscendC::Exp(sChunk, sChunk, chunkCount);

            // rowsum, reusing ln_ now that m_new has been consumed.
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(ln_, sChunk, redTmp_, shape, true);
            AscendC::PipeBarrier<PIPE_ALL>();

            // l = l * alpha + rowsum, FP32 and unquantized.
            AscendC::Mul(rowSum_[row0], rowSum_[row0], alphaChunk, static_cast<int32_t>(kChunkRows));
            AscendC::Add(rowSum_[row0], rowSum_[row0], ln_, static_cast<int32_t>(kChunkRows));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // Production softcap (online_softmax_quant.hpp:179-190):
    //   s = min(s * scaleValue, 17.6); s = (exp(s) - 1) * softcap / (exp(s) + 1)
    // where scaleValue already carries the 2 / softcap factor from the host.
    __aicore__ inline void ApplySoftcap(AscendC::LocalTensor<float> sChunk, int32_t count)
    {
        AscendC::Mins(sChunk, sChunk, 17.6f, count);
        AscendC::Exp(chunk_, sChunk, count);
        AscendC::Subs(bcast_, chunk_, 1.0f, count);
        AscendC::Muls(bcast_, bcast_, softcapValue_, count);
        AscendC::Adds(chunk_, chunk_, 1.0f, count);
        AscendC::Div(sChunk, bcast_, chunk_, count);
    }

    // Dynamic per-32 E8M0 quantization of the sub-core's rows.
    //
    // Two groups per register pass, so the FP32 -> E4M3FN RNE store always
    // covers a whole 64-lane register (the classic vconv path has no
    // float8_e4m3_t on 3510). The scale bytes go straight into a staging buffer
    // that is already in L1 zZ order for this sub-core's rows, so the L1P write
    // is a single contiguous burst.
    //
    // A padded row or a padded group has p == 0, so GroupExponent returns 0 and
    // the scale byte is E8M0_ONE, which is exactly what the CPU golden emits for
    // an all-zero group.
    __aicore__ inline void Quantize(uint32_t sStage)
    {
        const int32_t pairFloats = static_cast<int32_t>(2U * FaMx::GROUP_SIZE);
        const int32_t groupFloats = static_cast<int32_t>(FaMx::GROUP_SIZE);
        uint32_t groupShape[2] = {1U, FaMx::GROUP_SIZE};
        auto sStageBase = sBase_[sStage * sStageFloats_];

        for (uint32_t r = 0U; r < subRows_; ++r) {
            auto rowS = sStageBase[r * kvTile_];
            for (uint32_t g = 0U; g < kvGroups_; g += 2U) {
                const uint32_t col = g * FaMx::GROUP_SIZE;
                AscendC::Abs(quantAbs_, rowS[col], pairFloats);
                AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(amax0_, quantAbs_, redTmp_, groupShape,
                                                                               true);
                AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(amax1_, quantAbs_[FaMx::GROUP_SIZE],
                                                                               redTmp_, groupShape, true);
                AscendC::PipeBarrier<PIPE_ALL>();

                const int32_t e0 = FaMx::GroupExponent(amax0_.GetValue(0));
                const int32_t e1 = FaMx::GroupExponent(amax1_.GetValue(0));
                pScale_.SetValue(FaMx::L1ScaleOffsetA(r, g, kvGroups_), FaMx::ScaleByte(e0));
                pScale_.SetValue(FaMx::L1ScaleOffsetA(r, g + 1U, kvGroups_), FaMx::ScaleByte(e1));

                AscendC::Duplicate(quantMul_, FaMx::ScaleReciprocal(e0), groupFloats);
                AscendC::Duplicate(quantMul_[FaMx::GROUP_SIZE], FaMx::ScaleReciprocal(e1), groupFloats);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Mul(quantQ_, rowS[col], quantMul_, pairFloats);
                AscendC::PipeBarrier<PIPE_ALL>();

                FaMx::StoreFp8Rne(reinterpret_cast<__ubuf__ float*>(quantQ_.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint8_t*>(p_.GetPhyAddr()) + r * kvTile_ + col);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // UB -> L1P, no GM transit.
    //
    // P data: the staging is row-major, the L1 slot is zN, so one burst per
    // (row fractal, 32-column block) of 16 x 32 B blocks with a source stride of
    // kvTile - 32 B. In L1 zN a fixed column block g and row fractal f live at
    //   g * (RoundUp(qRows, 16) * 32) + f * 512
    // and the 16 rows of the fractal are 16 consecutive 32 B blocks.
    //
    // P scale: the staging is already zZ, so it is a single burst into this
    // sub-core's half of the slot.
    __aicore__ inline void WriteL1P(uint32_t pStage)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t fractalsPerSubCore = subRows_ / 16U;
        const uint32_t colBlocks = kvTile_ / 32U;
        const uint32_t znColBlockStride = fa950_mx_plan::RoundUpTo(qRows_, 16U) * 32U;

        auto pDataBytes = L1PDataBytes(resource_, l1Plan_, pStage);
        AscendC::DataCopyParams dataParams;
        dataParams.blockCount = 16U;
        dataParams.blockLen = 1U;
        dataParams.srcStride = kvTile_ / 32U - 1U;
        dataParams.dstStride = 0U;
        for (uint32_t f = 0U; f < fractalsPerSubCore; ++f) {
            for (uint32_t g = 0U; g < colBlocks; ++g) {
                const uint32_t srcOffset = (f * 16U) * kvTile_ + 32U * g;
                const uint32_t dstOffset = g * znColBlockStride + (subBlockIdx * fractalsPerSubCore + f) * 512U;
                AscendC::DataCopy(pDataBytes[dstOffset], p_[srcOffset], dataParams);
            }
        }

        auto pScaleBytes = L1PScaleBytes(resource_, l1Plan_, pStage);
        AscendC::DataCopyParams scaleParams;
        scaleParams.blockCount = 1U;
        scaleParams.blockLen = fa950_mx_plan::ScaleTileBytesA(subRows_, kvGroups_) / 32U;
        scaleParams.srcStride = 0U;
        scaleParams.dstStride = 0U;
        AscendC::DataCopy(pScaleBytes[subBlockIdx * fa950_mx_plan::PScaleHalfBytes(qRows_, kvTile_)], pScale_,
                          scaleParams);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // O_acc = O_acc * alpha + O_tmp, one 8-row chunk at a time so the alpha
    // broadcast stays inside the bcast slice.
    __aicore__ inline void AccumulateO(uint32_t oStage)
    {
        const int32_t chunkCount = static_cast<int32_t>(kChunkRows * dvPad_);
        auto oTmpStage = oTmpBase_[oStage * oTmpStageFloats_];
        for (uint32_t c = 0U; c < subRows_ / kChunkRows; ++c) {
            const uint32_t row0 = c * kChunkRows;
            for (uint32_t r = 0U; r < kChunkRows; ++r) {
                AscendC::Duplicate(bcast_[r * dvPad_], alpha_.GetValue(row0 + r), static_cast<int32_t>(dvPad_));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(oAcc_[row0 * dvPad_], oAcc_[row0 * dvPad_], bcast_, chunkCount);
            AscendC::Add(oAcc_[row0 * dvPad_], oAcc_[row0 * dvPad_], oTmpStage[row0 * dvPad_], chunkCount);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    fa950_mx_plan::UbPlanStaged ubPlan_;
    uint32_t qRows_;
    uint32_t kvTile_;
    uint32_t dvPad_;
    uint32_t dv_;
    uint32_t subRows_;
    uint32_t kvGroups_;
    float scaleValue_;
    float softcapValue_;
    int32_t windowLeft_;
    int32_t windowRight_;
    TreeMxMaskSpec maskSpec_;
    uint32_t sStageFloats_;
    uint32_t oTmpStageFloats_;

    AscendC::LocalTensor<float> sBase_;
    AscendC::LocalTensor<float> oTmpBase_;
    AscendC::LocalTensor<float> oAcc_;
    AscendC::LocalTensor<bfloat16_t> oOut_;
    AscendC::LocalTensor<uint8_t> p_;
    AscendC::LocalTensor<uint8_t> pScale_;
    AscendC::LocalTensor<float> maskChunk_;
    AscendC::LocalTensor<float> bcast_;
    AscendC::LocalTensor<float> chunk_;
    AscendC::LocalTensor<float> quantAbs_;
    AscendC::LocalTensor<float> quantMul_;
    AscendC::LocalTensor<float> quantQ_;
    AscendC::LocalTensor<float> rowMax_;
    AscendC::LocalTensor<float> rowSum_;
    AscendC::LocalTensor<float> alpha_;
    AscendC::LocalTensor<float> amax0_;
    AscendC::LocalTensor<float> amax1_;
    AscendC::LocalTensor<float> ln_;
    AscendC::LocalTensor<uint8_t> redTmp_;
};

} // namespace FaMxBlock

#endif // FA950_CUSTOM_MASK_TREE_MX_SOFTMAX_HPP
