// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_QK_MATMUL_MX_HPP
#define FA950_COMMON_MXFP8_QK_MATMUL_MX_HPP

// AIC-side QK matmul of the repo-internal MXFP8 path (design doc 10.3).
//
// This is a repo-internal block, not the CATLASS block_mmad_fai_qk_mx_tla.hpp:
// that one hardcodes its cross-core event ids ({9, 10}), unconditionally seeds
// an all-ones MX scale in a block-private L1 slot, and allocates its own L1.
// Here every L1 offset comes from fa950_mx_plan::L1Plan, every cross-core flag
// id comes from the caller, and the P scale of the paired PV block is the
// AIV-written L1P slot rather than a constant.
//
// Operand orientation is NOT transposed. A = Q, B = K, so S lands in UB as
// [qRows][kvTile] row-major and the SPLIT_M fixpipe hands sub-core 0 rows
// [0, qRows/2) and sub-core 1 rows [qRows/2, qRows). Production transposes QK
// (A = K, B = Q) only to get a kv-major [kv][64] S in UB; the gate kernel does
// not need that and M1 measured this orientation on hardware.
//
//   Q  A side  GM RowMajor [qRows][dqkPad]        -> L1 zN, scale zZ
//   K  B side  GM ColumnMajor (dqkPad, kvTile)    -> L1 nZ, scale nN
//   S  L0C -> UB RowMajor [qRows][kvTile], SPLIT_M
//
// The K GM tensor is ColumnMajor, so the per-tile offset must be applied by
// pre-offsetting the GlobalTensor: tla::GetTile linearizes with
// HadamardU32(coord, shape), which is only valid for row-major flattening.

#include "mxfp8/mx_block_common.hpp"

namespace FaMxBlock {

class BlockQkMatmulMx {
  public:
    __aicore__ inline BlockQkMatmulMx(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                      const fa950_mx_plan::UbPlan& ubPlan, uint32_t qRows, uint32_t kvTile,
                                      uint32_t dqkPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dqkPad_(dqkPad),
          kGroups_(dqkPad / FaMx::GROUP_SIZE)
    {}

    // Production overload: the staged UB plan. Only the S base is kept, and only
    // so that the gate-shaped operator() below still works; the production
    // kernel calls LoadK / ComputeQK with an explicit per-stage S offset.
    __aicore__ inline BlockQkMatmulMx(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                      const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows, uint32_t kvTile,
                                      uint32_t dqkPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_{ubPlan.s, ubPlan.oTmp}, qRows_(qRows), kvTile_(kvTile),
          dqkPad_(dqkPad), kGroups_(dqkPad / FaMx::GROUP_SIZE)
    {}

    // Q is persistent across the KV tile loop, so it is loaded once. The Q data
    // slot and the Q scale slot both come from the plan.
    __aicore__ inline void LoadQ(AscendC::GlobalTensor<ElementData> qGm, AscendC::GlobalTensor<ElementScale> qScaleGm)
    {
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                               tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_)),
                          RtGm(qGm, tla::MakeLayout<ElementData, TagRow>(qRows_, dqkPad_)));
        // A side: GM RowMajor [rows][groups] -> L1 zZ.
        CopyGmToL1ScaleA{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                                FaMx::MakeL1ScaleLayoutA(qRows_, kGroups_)),
                           RtGm(qScaleGm, tla::MakeMxScaleLayout<ElementScale, TagRow, false>(qRows_, kGroups_)));
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Direct-read Q load (eager path, directMode == 1).
    //
    // Same L1 destination layouts as LoadQ, but the GM operands are the
    // caller's native tensors with arbitrary (validated) row strides. The
    // source layouts are built explicitly so the CATLASS copies read the
    // runtime row / scale strides (in bytes == elements for 1-byte types)
    // instead of the packed dqkPad / kGroups strides. The destination tensor
    // keeps the full qRows_ shape so the zN / zZ fractal strides still match
    // the L1 consumer; the L1 base is pre-offset to the first destination row
    // (zN row R sits at R * 32 bytes, zZ row offset via L1ScaleOffsetA).
    // No barrier here: the caller emits one PIPE_ALL after all Q heads.
    __aicore__ inline void LoadQDirectDataRows(AscendC::GlobalTensor<ElementData> qGm, uint32_t rows,
                                               uint32_t dataRowStride, uint32_t l1RowStart)
    {
        if (rows == 0U) {
            return;
        }
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData + l1RowStart * 32U),
                               tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_)),
                          RtGm(qGm, tla::MakeLayout(tla::MakeShape(rows, dqkPad_),
                                                    tla::MakeStride(static_cast<int64_t>(dataRowStride), tla::Int<1>{}),
                                                    tla::MakeShape(rows, dqkPad_))));
    }

    __aicore__ inline void LoadQDirectScaleRows(AscendC::GlobalTensor<ElementScale> qScaleGm, uint32_t rows,
                                                uint32_t scaleRowStride, uint32_t l1RowStart)
    {
        if (rows == 0U) {
            return;
        }
        CopyGmToL1ScaleA{}(
            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale +
                                                                        FaMx::L1ScaleOffsetA(l1RowStart, 0U, kGroups_)),
                 FaMx::MakeL1ScaleLayoutA(qRows_, kGroups_)),
            RtGm(qScaleGm, tla::MakeLayout(tla::MakeShape(rows, tla::MakeShape(tla::Int<2>{}, kGroups_ / 2U)),
                                           tla::MakeStride(static_cast<int64_t>(scaleRowStride),
                                                           tla::MakeStride(tla::Int<1>{}, tla::Int<2>{})),
                                           tla::MakeShape(rows, kGroups_))));
    }

    __aicore__ inline void LoadQDirectRows(AscendC::GlobalTensor<ElementData> qGm,
                                           AscendC::GlobalTensor<ElementScale> qScaleGm, uint32_t rows,
                                           uint32_t dataRowStride, uint32_t scaleRowStride, uint32_t l1RowStart)
    {
        LoadQDirectDataRows(qGm, rows, dataRowStride, l1RowStart);
        LoadQDirectScaleRows(qScaleGm, rows, scaleRowStride, l1RowStart);
    }

    // One KV tile. kGm / kScaleGm must already point at this tile.
    //
    // sFlag is the S UB hand-over: the AIC waits for the AIV to release the
    // slice before the fixpipe and sets it again once S is there. The same id
    // carries both directions, which is why it is both waited on and set here.
    //
    // This is the stage-0 form the M2-0 gate kernel uses; the production kernel
    // calls LoadK / ComputeQK with explicit per-stage offsets instead.
    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementData> kGm,
                                      AscendC::GlobalTensor<ElementScale> kScaleGm, Catlass::Arch::FlagID sFlag)
    {
        LoadK(kGm, kScaleGm, l1Plan_.kData, l1Plan_.kScale);
        ComputeQK(l1Plan_.kData, l1Plan_.kScale, ubPlan_.s, sFlag);
    }

    // GM -> L1 for one K tile, into the K L1 stage at kDataOffset / kScaleOffset.
    //
    // Split out of operator() so the production pipeline can prefetch the next
    // tile into the other K stage while this tile's matmul runs. The GM -> L1
    // copies run on MTE2 and ComputeQK reads the slot on MTE1, so the trailing
    // MTE2_MTE1 event pair (EVENT_ID0) orders them without a full PIPE_ALL
    // barrier that would stall the other AIC pipes.
    __aicore__ inline void LoadK(AscendC::GlobalTensor<ElementData> kGm, AscendC::GlobalTensor<ElementScale> kScaleGm,
                                 uint32_t kDataOffset, uint32_t kScaleOffset)
    {
        // K data: GM ColumnMajor (d, kv) -> L1 nZ.
        CopyGmToL1ColNz{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_)),
                          RtGm(kGm, tla::MakeLayout<ElementData, TagCol>(dqkPad_, kvTile_)));
        // K scale: B side, GM ColumnMajor (groups, kv) -> L1 nN. The GM element
        // order is the native head-major [kv][groups], so no host adaptation is
        // needed as long as the group count is even (dqkPad is 64-aligned).
        CopyGmToL1ScaleBCol{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                   FaMx::MakeL1ScaleLayoutB(kGroups_, kvTile_)),
                              RtGm(kScaleGm, tla::MakeMxScaleLayout<ElementScale, TagCol, true>(kGroups_, kvTile_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    // L1 -> L0 -> mmad -> UB for one KV tile. sUbOffset selects the S UB stage.
    __aicore__ inline void ComputeQK(uint32_t kDataOffset, uint32_t kScaleOffset, uint32_t sUbOffset,
                                     Catlass::Arch::FlagID sFlag)
    {
        // L1 -> L0. The A side keeps the zZ scale tile it was loaded with and
        // the B side keeps the nN one: isMxScaleForzZ / isMxScaleFornN are
        // rank-only predicates that both accept either tile, so a swapped pair
        // would compile and silently produce wrong results. The pairing is
        // therefore spelled out at every call site.
        //
        // Order the MTE2 K load against the MTE1 L1 -> L0 reads. Q was loaded
        // once by LoadQ behind a full barrier, so only K needs this wait.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_));
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_));
        CopyL1ToL0A{}(l0A,
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                           tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_)),
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                           FaMx::MakeL1ScaleLayoutA(qRows_, kGroups_)));
        CopyL1ToL0BFromNz{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                                 tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                 FaMx::MakeL1ScaleLayoutB(kGroups_, kvTile_)));
        AscendC::PipeBarrier<PIPE_ALL>();

        auto l0C =
            RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(qRows_, kvTile_));
        Mmad{}(l0C, l0A, l0B, qRows_, kvTile_, dqkPad_);
        AscendC::PipeBarrier<PIPE_ALL>();

        // The AIV owns the S UB slice: fixpipe only runs once it has released
        // the previous tile's S. The dst tensor is the FULL tile because
        // SPLIT_M writes mSize / 2 rows into each sub-core's own UB at the same
        // logical base address.
        AicWaitCrossCore<PIPE_FIX>(sFlag);
        CopyL0CToUbSplitM{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(sUbOffset),
                                 tla::MakeLayout<ElementAcc, TagRow>(qRows_, kvTile_)),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(sFlag);
    }

    // ── production pipelined variants ───────────────────────────────────
    //
    // The production kernel double-buffers K/V in L1 and issues tile t+1's
    // QK before tile t's PV. These variants replace the PIPE_ALL barriers of
    // the gate-shaped path with targeted event pairs on the shared L0A / L0B
    // / L0C buffers. The caller seeds the free events once before the task
    // loop:
    //   MTE1_MTE2  ids 0,1 (K stages) and 2,3 (V stages, see BlockPvMatmulMx)
    //   M_MTE1     ids 0 (L0A), 1 (L0B)
    //   FIX_M      id 0 (L0C)
    // and drains them after the loop; each tile consumes and restores them.
    __aicore__ inline void LoadKPipe(AscendC::GlobalTensor<ElementData> kGm,
                                     AscendC::GlobalTensor<ElementScale> kScaleGm, uint32_t kDataOffset,
                                     uint32_t kScaleOffset, uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));
        CopyGmToL1ColNz{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_)),
                          RtGm(kGm, tla::MakeLayout<ElementData, TagCol>(dqkPad_, kvTile_)));
        CopyGmToL1ScaleBCol{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                   FaMx::MakeL1ScaleLayoutB(kGroups_, kvTile_)),
                              RtGm(kScaleGm, tla::MakeMxScaleLayout<ElementScale, TagCol, true>(kGroups_, kvTile_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
    }

    // Direct-read K load with the production MTE1_MTE2 / MTE2_MTE1 event
    // protocol preserved. kGm points at the first K token of this tile and
    // kScaleGm at the first K scale row; kTokenStride is the token-row byte
    // stride and kScaleTokenStride the scale-row byte stride.
    __aicore__ inline void LoadKPipeDirect(AscendC::GlobalTensor<ElementData> kGm,
                                           AscendC::GlobalTensor<ElementScale> kScaleGm, uint32_t kTokenStride,
                                           uint32_t kScaleTokenStride, uint32_t kDataOffset, uint32_t kScaleOffset,
                                           uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));
        CopyGmToL1ColNz{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_)),
                          RtGm(kGm, tla::MakeLayout(tla::MakeShape(dqkPad_, kvTile_),
                                                    tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(kTokenStride)),
                                                    tla::MakeShape(dqkPad_, kvTile_))));
        CopyGmToL1ScaleBCol{}(
            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                 FaMx::MakeL1ScaleLayoutB(kGroups_, kvTile_)),
            RtGm(kScaleGm, tla::MakeLayout(tla::MakeShape(tla::MakeShape(tla::Int<2>{}, kGroups_ / 2U), kvTile_),
                                           tla::MakeStride(tla::MakeStride(tla::Int<1>{}, tla::Int<2>{}),
                                                           static_cast<int64_t>(kScaleTokenStride)),
                                           tla::MakeShape(kGroups_, kvTile_))));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
    }

    __aicore__ inline void ComputeQKPipe(uint32_t kDataOffset, uint32_t kScaleOffset, uint32_t sUbOffset,
                                         Catlass::Arch::FlagID sFlag, uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_));
        CopyL1ToL0A{}(l0A,
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                           tla::MakeLayout<ElementData, TagZn>(qRows_, dqkPad_)),
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                           FaMx::MakeL1ScaleLayoutA(qRows_, kGroups_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_));
        CopyL1ToL0BFromNz{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                                 tla::MakeLayout<ElementData, TagNz>(dqkPad_, kvTile_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                 FaMx::MakeL1ScaleLayoutB(kGroups_, kvTile_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        auto l0C =
            RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(qRows_, kvTile_));
        Mmad{}(l0C, l0A, l0B, qRows_, kvTile_, dqkPad_);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AicWaitCrossCore<PIPE_FIX>(sFlag);
        CopyL0CToUbSplitM{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(sUbOffset),
                                 tla::MakeLayout<ElementAcc, TagRow>(qRows_, kvTile_)),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(sFlag);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

  private:
    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    fa950_mx_plan::UbPlan ubPlan_;
    uint32_t qRows_;
    uint32_t kvTile_;
    uint32_t dqkPad_;
    uint32_t kGroups_;
};

// Transposed production QK: A = K, B = Q, so S lands in each AIV's UB as
// kv-major [kvTile][qRows / 2] through a SPLIT_N fixpipe. Keeping the
// lane/row axis of the softmax on qRows/2 lets one vector lane own one
// attention row, which is what the transposed softmax/quantizer below expects.
//
//   K  A side  GM RowMajor [kvTile][dqkPad]       -> L1 zN, scale zZ
//   Q  B side  GM ColumnMajor (dqkPad, qRows)     -> L1 nZ, scale nN
//   S  L0C -> UB RowMajor [kvTile][qRows/2], SPLIT_N
//
// The public method set mirrors BlockQkMatmulMx, so the production kernel only
// switches the class name. The old row-major class stays unchanged for the
// gate kernel and mx_verify.
class BlockQkMatmulMxT {
  public:
    __aicore__ inline BlockQkMatmulMxT(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                       const fa950_mx_plan::UbPlan& ubPlan, uint32_t qRows, uint32_t kvTile,
                                       uint32_t dqkPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dqkPad_(dqkPad),
          kGroups_(dqkPad / FaMx::GROUP_SIZE)
    {}

    __aicore__ inline BlockQkMatmulMxT(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                       const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows, uint32_t kvTile,
                                       uint32_t dqkPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_{ubPlan.s, ubPlan.oTmp}, qRows_(qRows), kvTile_(kvTile),
          dqkPad_(dqkPad), kGroups_(dqkPad / FaMx::GROUP_SIZE)
    {}

    // Production transposed-plan overload (design doc 10.11 P1-1).
    __aicore__ inline BlockQkMatmulMxT(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                       const fa950_mx_plan::UbPlanTransposed& ubPlan, uint32_t qRows, uint32_t kvTile,
                                       uint32_t dqkPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_{ubPlan.s, ubPlan.oTmp}, qRows_(qRows), kvTile_(kvTile),
          dqkPad_(dqkPad), kGroups_(dqkPad / FaMx::GROUP_SIZE)
    {}

    // Q is persistent across the KV tile loop. B side: GM ColumnMajor
    // (dqkPad, qRows), which is the native token-major [qRows][dqkPad] buffer
    // read transposed, lands in L1 nZ; its scale is the B-side nN tile.
    __aicore__ inline void LoadQ(AscendC::GlobalTensor<ElementData> qGm, AscendC::GlobalTensor<ElementScale> qScaleGm)
    {
        CopyGmToL1ColNz{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                               tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_)),
                          RtGm(qGm, tla::MakeLayout<ElementData, TagCol>(dqkPad_, qRows_)));
        CopyGmToL1ScaleBCol{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                                   FaMx::MakeL1ScaleLayoutB(kGroups_, qRows_)),
                              RtGm(qScaleGm, tla::MakeMxScaleLayout<ElementScale, TagCol, true>(kGroups_, qRows_)));
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Direct-read Q data rows. In the nZ B-side tile a q row is a column, and
    // column c starts at byte offset c * 32 in the L1 tile, so pre-offsetting
    // the L1 base by l1RowStart * 32 is exact.
    __aicore__ inline void LoadQDirectDataRows(AscendC::GlobalTensor<ElementData> qGm, uint32_t rows,
                                               uint32_t dataRowStride, uint32_t l1RowStart)
    {
        if (rows == 0U) {
            return;
        }
        CopyGmToL1ColNz{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData + l1RowStart * 32U),
                               tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_)),
                          RtGm(qGm, tla::MakeLayout(tla::MakeShape(dqkPad_, rows),
                                                    tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(dataRowStride)),
                                                    tla::MakeShape(dqkPad_, rows))));
    }

    __aicore__ inline void LoadQDirectScaleRows(AscendC::GlobalTensor<ElementScale> qScaleGm, uint32_t rows,
                                                uint32_t scaleRowStride, uint32_t l1RowStart)
    {
        if (rows == 0U) {
            return;
        }
        CopyGmToL1ScaleBCol{}(
            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale +
                                                                        FaMx::L1ScaleOffsetB(0U, l1RowStart, kGroups_)),
                 FaMx::MakeL1ScaleLayoutB(kGroups_, qRows_)),
            RtGm(qScaleGm, tla::MakeLayout(tla::MakeShape(tla::MakeShape(tla::Int<2>{}, kGroups_ / 2U), rows),
                                           tla::MakeStride(tla::MakeStride(tla::Int<1>{}, tla::Int<2>{}),
                                                           static_cast<int64_t>(scaleRowStride)),
                                           tla::MakeShape(kGroups_, rows))));
    }

    __aicore__ inline void LoadQDirectRows(AscendC::GlobalTensor<ElementData> qGm,
                                           AscendC::GlobalTensor<ElementScale> qScaleGm, uint32_t rows,
                                           uint32_t dataRowStride, uint32_t scaleRowStride, uint32_t l1RowStart)
    {
        LoadQDirectDataRows(qGm, rows, dataRowStride, l1RowStart);
        LoadQDirectScaleRows(qScaleGm, rows, scaleRowStride, l1RowStart);
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementData> kGm,
                                      AscendC::GlobalTensor<ElementScale> kScaleGm, Catlass::Arch::FlagID sFlag)
    {
        LoadK(kGm, kScaleGm, l1Plan_.kData, l1Plan_.kScale);
        ComputeQK(l1Plan_.kData, l1Plan_.kScale, ubPlan_.s, sFlag);
    }

    // A-side K: GM RowMajor [kvTile][dqkPad] -> L1 zN, scale RowMajor -> zZ.
    __aicore__ inline void LoadK(AscendC::GlobalTensor<ElementData> kGm, AscendC::GlobalTensor<ElementScale> kScaleGm,
                                 uint32_t kDataOffset, uint32_t kScaleOffset)
    {
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_)),
                          RtGm(kGm, tla::MakeLayout<ElementData, TagRow>(kvTile_, dqkPad_)));
        CopyGmToL1ScaleA{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                FaMx::MakeL1ScaleLayoutA(kvTile_, kGroups_)),
                           RtGm(kScaleGm, tla::MakeMxScaleLayout<ElementScale, TagRow, false>(kvTile_, kGroups_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void ComputeQK(uint32_t kDataOffset, uint32_t kScaleOffset, uint32_t sUbOffset,
                                     Catlass::Arch::FlagID sFlag)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_));
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_));
        CopyL1ToL0A{}(l0A,
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                           tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_)),
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                           FaMx::MakeL1ScaleLayoutA(kvTile_, kGroups_)));
        CopyL1ToL0BFromNz{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                                 tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                                 FaMx::MakeL1ScaleLayoutB(kGroups_, qRows_)));
        AscendC::PipeBarrier<PIPE_ALL>();

        auto l0C =
            RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(kvTile_, qRows_));
        Mmad{}(l0C, l0A, l0B, kvTile_, qRows_, dqkPad_);
        AscendC::PipeBarrier<PIPE_ALL>();

        AicWaitCrossCore<PIPE_FIX>(sFlag);
        CopyL0CToUbSplitN{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(sUbOffset),
                                 tla::MakeLayout(tla::MakeShape(kvTile_, qRows_),
                                                 tla::MakeStride(static_cast<int64_t>(qRows_ / 2U), tla::Int<1>{}),
                                                 tla::MakeShape(kvTile_, qRows_))),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(sFlag);
    }

    __aicore__ inline void LoadKPipe(AscendC::GlobalTensor<ElementData> kGm,
                                     AscendC::GlobalTensor<ElementScale> kScaleGm, uint32_t kDataOffset,
                                     uint32_t kScaleOffset, uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_)),
                          RtGm(kGm, tla::MakeLayout<ElementData, TagRow>(kvTile_, dqkPad_)));
        CopyGmToL1ScaleA{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                                FaMx::MakeL1ScaleLayoutA(kvTile_, kGroups_)),
                           RtGm(kScaleGm, tla::MakeMxScaleLayout<ElementScale, TagRow, false>(kvTile_, kGroups_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
    }

    __aicore__ inline void LoadKPipeDirect(AscendC::GlobalTensor<ElementData> kGm,
                                           AscendC::GlobalTensor<ElementScale> kScaleGm, uint32_t kTokenStride,
                                           uint32_t kScaleTokenStride, uint32_t kDataOffset, uint32_t kScaleOffset,
                                           uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_)),
                          RtGm(kGm, tla::MakeLayout(tla::MakeShape(kvTile_, dqkPad_),
                                                    tla::MakeStride(static_cast<int64_t>(kTokenStride), tla::Int<1>{}),
                                                    tla::MakeShape(kvTile_, dqkPad_))));
        CopyGmToL1ScaleA{}(
            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                 FaMx::MakeL1ScaleLayoutA(kvTile_, kGroups_)),
            RtGm(kScaleGm, tla::MakeLayout(tla::MakeShape(kvTile_, tla::MakeShape(tla::Int<2>{}, kGroups_ / 2U)),
                                           tla::MakeStride(static_cast<int64_t>(kScaleTokenStride),
                                                           tla::MakeStride(tla::Int<1>{}, tla::Int<2>{})),
                                           tla::MakeShape(kvTile_, kGroups_))));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
    }

    __aicore__ inline void ComputeQKPipe(uint32_t kDataOffset, uint32_t kScaleOffset, uint32_t sUbOffset,
                                         Catlass::Arch::FlagID sFlag, uint32_t kStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(kStage));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_));
        CopyL1ToL0A{}(l0A,
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(kDataOffset),
                           tla::MakeLayout<ElementData, TagZn>(kvTile_, dqkPad_)),
                      RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(kScaleOffset),
                           FaMx::MakeL1ScaleLayoutA(kvTile_, kGroups_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_));
        CopyL1ToL0BFromNz{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(l1Plan_.qData),
                                 tla::MakeLayout<ElementData, TagNz>(dqkPad_, qRows_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(l1Plan_.qScale),
                                 FaMx::MakeL1ScaleLayoutB(kGroups_, qRows_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(kStage));

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        auto l0C =
            RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(kvTile_, qRows_));
        Mmad{}(l0C, l0A, l0B, kvTile_, qRows_, dqkPad_);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AicWaitCrossCore<PIPE_FIX>(sFlag);
        CopyL0CToUbSplitN{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(sUbOffset),
                                 tla::MakeLayout(tla::MakeShape(kvTile_, qRows_),
                                                 tla::MakeStride(static_cast<int64_t>(qRows_ / 2U), tla::Int<1>{}),
                                                 tla::MakeShape(kvTile_, qRows_))),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(sFlag);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

  private:
    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    fa950_mx_plan::UbPlan ubPlan_;
    uint32_t qRows_;
    uint32_t kvTile_;
    uint32_t dqkPad_;
    uint32_t kGroups_;
};

} // namespace FaMxBlock

#endif // FA950_COMMON_MXFP8_QK_MATMUL_MX_HPP
