// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_COMMON_MXFP8_PV_MATMUL_MX_HPP
#define FA950_COMMON_MXFP8_PV_MATMUL_MX_HPP

// AIC-side PV matmul of the repo-internal MXFP8 path (design doc 10.3).
//
// This is a repo-internal block, not the CATLASS block_mmad_fai_pv_mx_tla.hpp:
// that one hardcodes its cross-core event ids ({7, 8}), unconditionally seeds
// an all-ones MX scale in a block-private L1 slot, and allocates its own L1.
// Here the A-side P scale slot is the per-P-buffer L1P area that
// online_softmax_mx.hpp wrote with the dynamic per-32 E8M0 factors, taken from
// fa950_mx_plan::L1Plan, and every cross-core flag id comes from the caller.
//
//   P  A side  AIV writes L1P directly        -> L1 zN, scale zZ
//   V  B side  GM RowMajor [kvTile][dvPad]    -> L1 zN, scale nN
//   O  L0C -> UB RowMajor [qRows][dvPad], SPLIT_M
//
// The V GM tensor is RowMajor, so the per-tile offset could be a tla::GetTile
// coord; it is applied by pre-offsetting the GlobalTensor anyway, to keep the
// two blocks' contract identical.
//
// P never transits GM. The only GM traffic for P is the AIV's UB -> L1P
// DataCopy and the AIC's L1P -> L0A load.

#include "mxfp8/mx_block_common.hpp"

namespace FaMxBlock {

class BlockPvMatmulMx {
  public:
    __aicore__ inline BlockPvMatmulMx(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                      const fa950_mx_plan::UbPlan& ubPlan, uint32_t qRows, uint32_t kvTile,
                                      uint32_t dvPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_(ubPlan), qRows_(qRows), kvTile_(kvTile), dvPad_(dvPad),
          kvGroups_(kvTile / FaMx::GROUP_SIZE)
    {}

    // Production overload: the staged UB plan. Only the O-tmp base is kept, and
    // only so that the gate-shaped operator() below still works; the production
    // kernel calls LoadV / ComputePV with an explicit per-stage O offset.
    __aicore__ inline BlockPvMatmulMx(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                      const fa950_mx_plan::UbPlanStaged& ubPlan, uint32_t qRows, uint32_t kvTile,
                                      uint32_t dvPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_{ubPlan.s, ubPlan.oTmp}, qRows_(qRows), kvTile_(kvTile),
          dvPad_(dvPad), kvGroups_(kvTile / FaMx::GROUP_SIZE)
    {}

    // Production transposed-plan overload (design doc 10.11 P1-1).
    __aicore__ inline BlockPvMatmulMx(Catlass::Arch::Resource<ArchTag>& resource, const fa950_mx_plan::L1Plan& l1Plan,
                                      const fa950_mx_plan::UbPlanTransposed& ubPlan, uint32_t qRows, uint32_t kvTile,
                                      uint32_t dvPad)
        : resource_(resource), l1Plan_(l1Plan), ubPlan_{ubPlan.s, ubPlan.oTmp}, qRows_(qRows), kvTile_(kvTile),
          dvPad_(dvPad), kvGroups_(kvTile / FaMx::GROUP_SIZE)
    {}

    // One KV tile.
    //
    // pFlag is the L1P P buffer hand-over and oFlag the O tmp UB hand-over;
    // both are caller supplied and bidirectional. operator() consumes the L1P
    // slot but does NOT release it: the caller must call ReleasePBuffer(pFlag)
    // afterwards, which is what lets a debug readback of the consumed P scale
    // tile run before the AIV is allowed to overwrite it.
    //
    // This is the stage-0 form the M2-0 gate kernel uses; the production kernel
    // calls LoadV / ComputePV with explicit per-stage offsets instead.
    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementData> vGm,
                                      AscendC::GlobalTensor<ElementScale> vScaleGm, Catlass::Arch::FlagID pFlag,
                                      Catlass::Arch::FlagID oFlag)
    {
        LoadV(vGm, vScaleGm, l1Plan_.vData, l1Plan_.vScale);
        ComputePV(l1Plan_.vData, l1Plan_.vScale, 0U, ubPlan_.oTmp, pFlag, oFlag);
    }

    // GM -> L1 for one V tile, into the V L1 stage at vDataOffset / vScaleOffset.
    //
    // The L1 -> L0 copies in ComputePV run on MTE1 while this load runs on
    // MTE2, and the hardware does not track the address dependency between the
    // two, so the trailing MTE2_MTE1 event pair (EVENT_ID1) orders them; the
    // FIX -> M ordering of the previous tile's fixpipe is still covered by the
    // PIPE_ALL barrier inside ComputePV before its Mmad.
    __aicore__ inline void LoadV(AscendC::GlobalTensor<ElementData> vGm, AscendC::GlobalTensor<ElementScale> vScaleGm,
                                 uint32_t vDataOffset, uint32_t vScaleOffset)
    {
        // V data: GM RowMajor (kv, dvPad) -> L1 zN. dvPad is the native padded
        // head dim, so the kernel never reads an unpadded Dv stride.
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                          RtGm(vGm, tla::MakeLayout<ElementData, TagRow>(kvTile_, dvPad_)));
        // V scale: B side, GM RowMajor (kvGroups, dvPad) -> L1 nN. The GM
        // element order is the native [groupPairs][dvPad][2].
        CopyGmToL1ScaleBRow{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                                   FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)),
                              RtGm(vScaleGm, tla::MakeMxScaleLayout<ElementScale, TagRow, true>(kvGroups_, dvPad_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
    }

    // L1 -> L0 -> mmad -> UB for one KV tile. pStage selects the L1P P stage and
    // oTmpUbOffset the O tmp UB stage.
    __aicore__ inline void ComputePV(uint32_t vDataOffset, uint32_t vScaleOffset, uint32_t pStage,
                                     uint32_t oTmpUbOffset, Catlass::Arch::FlagID pFlag, Catlass::Arch::FlagID oFlag)
    {
        // Wait for the AIV's P. The waiter pipe is MTE1 because the consumer of
        // the L1P slot is the L1 -> L0A load.
        AicWaitCrossCore<PIPE_MTE1>(pFlag);
        // Order the MTE2 V load against the MTE1 L1 -> L0B read.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(qRows_, kvTile_));
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(kvTile_, dvPad_));
        // A side: the L1P P data tile plus the L1P P scale tile from the plan,
        // both written by online_softmax_mx.hpp. There is no all-ones seeding
        // anywhere in this block: a P scale that was never written is a bug in
        // the producer, not something the consumer papers over.
        CopyL1ToL0A{}(l0A, L1PDataTensor(resource_, l1Plan_, qRows_, kvTile_, pStage),
                      L1PScaleTensor(resource_, l1Plan_, qRows_, kvTile_, pStage));
        CopyL1ToL0BFromZn{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                                 tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                                 FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)));
        AscendC::PipeBarrier<PIPE_ALL>();

        auto l0C = RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(qRows_, dvPad_));
        Mmad{}(l0C, l0A, l0B, qRows_, dvPad_, kvTile_);
        AscendC::PipeBarrier<PIPE_ALL>();

        // The AIV owns the O tmp UB slice.
        AicWaitCrossCore<PIPE_FIX>(oFlag);
        CopyL0CToUbSplitM{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(oTmpUbOffset),
                                 tla::MakeLayout<ElementAcc, TagRow>(qRows_, dvPad_)),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(oFlag);
    }

    // Hand the L1P P slot back to the AIV. The setter pipe is MTE1 because the
    // last reader of the slot was the L1 -> L0A load.
    __aicore__ inline void ReleasePBuffer(Catlass::Arch::FlagID pFlag)
    {
        AicSetCrossCore<PIPE_MTE1>(pFlag);
    }

    // ── production pipelined variants ───────────────────────────────────
    //
    // Event conventions match BlockQkMatmulMx::LoadKPipe / ComputeQKPipe:
    // V L1 stages own MTE1_MTE2 / MTE2_MTE1 event ids 2 and 3, while L0A /
    // L0B / L0C are shared with QK through M_MTE1 ids 0/1 and FIX_M id 0.
    __aicore__ inline void LoadVPipe(AscendC::GlobalTensor<ElementData> vGm,
                                     AscendC::GlobalTensor<ElementScale> vScaleGm, uint32_t vDataOffset,
                                     uint32_t vScaleOffset, uint32_t vStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(2U + vStage));
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                          RtGm(vGm, tla::MakeLayout<ElementData, TagRow>(kvTile_, dvPad_)));
        CopyGmToL1ScaleBRow{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                                   FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)),
                              RtGm(vScaleGm, tla::MakeMxScaleLayout<ElementScale, TagRow, true>(kvGroups_, dvPad_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(2U + vStage));
    }

    // Direct-read V load with the production MTE1_MTE2 / MTE2_MTE1 event
    // protocol preserved. vGm points at the first V token of this tile and
    // vScaleGm at the first V scale group pair; vTokenStride is the token-row
    // byte stride and vScalePairStride the byte stride between group-pair
    // planes [dvPad][2] of the native V scale layout.
    __aicore__ inline void LoadVPipeDirect(AscendC::GlobalTensor<ElementData> vGm,
                                           AscendC::GlobalTensor<ElementScale> vScaleGm, uint32_t vTokenStride,
                                           uint32_t vScalePairStride, uint32_t vDataOffset, uint32_t vScaleOffset,
                                           uint32_t vStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(2U + vStage));
        CopyGmToL1RowZn{}(RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                               tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                          RtGm(vGm, tla::MakeLayout(tla::MakeShape(kvTile_, dvPad_),
                                                    tla::MakeStride(static_cast<int64_t>(vTokenStride), tla::Int<1>{}),
                                                    tla::MakeShape(kvTile_, dvPad_))));
        CopyGmToL1ScaleBRow{}(
            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                 FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)),
            RtGm(vScaleGm,
                 tla::MakeLayout(tla::MakeShape(tla::MakeShape(tla::Int<2>{}, kvGroups_ / 2U), dvPad_),
                                 tla::MakeStride(tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(vScalePairStride)),
                                                 tla::Int<2>{}),
                                 tla::MakeShape(kvGroups_, dvPad_))));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(2U + vStage));
    }

    __aicore__ inline void ComputePVPipe(uint32_t vDataOffset, uint32_t vScaleOffset, uint32_t pStage,
                                         uint32_t oTmpUbOffset, Catlass::Arch::FlagID pFlag,
                                         Catlass::Arch::FlagID oFlag, uint32_t vStage)
    {
        AicWaitCrossCore<PIPE_MTE1>(pFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(2U + vStage));

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(qRows_, kvTile_));
        CopyL1ToL0A{}(l0A, L1PDataTensor(resource_, l1Plan_, qRows_, kvTile_, pStage),
                      L1PScaleTensor(resource_, l1Plan_, qRows_, kvTile_, pStage));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(kvTile_, dvPad_));
        CopyL1ToL0BFromZn{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                                 tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                                 FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(2U + vStage));

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        auto l0C = RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(0U), tla::MakeLayoutL0C(qRows_, dvPad_));
        Mmad{}(l0C, l0A, l0B, qRows_, dvPad_, kvTile_);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AicWaitCrossCore<PIPE_FIX>(oFlag);
        CopyL0CToUbSplitM{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(oTmpUbOffset),
                                 tla::MakeLayout<ElementAcc, TagRow>(qRows_, dvPad_)),
                            l0C);
        AicSetCrossCore<PIPE_FIX>(oFlag);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    // Two-pass PV: every visible tile accumulates into the same L0C region
    // (at l0cOffset, disjoint from the QK S accumulator at offset 0), so no
    // per-tile fixpipe and no UB O staging is needed. The caller still owns
    // the L1P P slot and must call ReleasePBuffer(pFlag) after any debug
    // readback. The L0C region's FIX <-> M ordering uses EVENT_ID1, leaving
    // EVENT_ID0 to QK.
    __aicore__ inline void ComputePVTwoPass(uint32_t vDataOffset, uint32_t vScaleOffset, uint32_t pStage,
                                            uint32_t oAccUbOffset, Catlass::Arch::FlagID pFlag,
                                            Catlass::Arch::FlagID oFlag, uint32_t vStage, bool isFirst,
                                            bool isLast, uint32_t l0cOffset)
    {
        AicWaitCrossCore<PIPE_MTE1>(pFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<int32_t>(2U + vStage));

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        auto l0A = RtL0A(resource_.l0ABuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagZn>(qRows_, kvTile_));
        CopyL1ToL0A{}(l0A, L1PDataTensor(resource_, l1Plan_, qRows_, kvTile_, pStage),
                      L1PScaleTensor(resource_, l1Plan_, qRows_, kvTile_, pStage));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        auto l0B = RtL0B(resource_.l0BBuf.template GetBufferByByte<ElementDataMx>(0U),
                         tla::MakeLayout<ElementData, TagNz>(kvTile_, dvPad_));
        CopyL1ToL0BFromZn{}(l0B,
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementData>(vDataOffset),
                                 tla::MakeLayout<ElementData, TagZn>(kvTile_, dvPad_)),
                            RtL1(resource_.l1Buf.template GetBufferByByte<ElementScale>(vScaleOffset),
                                 FaMx::MakeL1ScaleLayoutB(kvGroups_, dvPad_)));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(2U + vStage));

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        if (isFirst) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        }
        auto l0C = RtL0C(resource_.l0CBuf.template GetBufferByByte<ElementAcc>(l0cOffset),
                         tla::MakeLayoutL0C(qRows_, dvPad_));
        Mmad{}(l0C, l0A, l0B, qRows_, dvPad_, kvTile_, isFirst);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);

        if (isLast) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AicWaitCrossCore<PIPE_FIX>(oFlag);
            CopyL0CToUbSplitM{}(RtUb(resource_.ubBuf.template GetBufferByByte<ElementAcc>(oAccUbOffset),
                                     tla::MakeLayout<ElementAcc, TagRow>(qRows_, dvPad_)),
                                l0C);
            AicSetCrossCore<PIPE_FIX>(oFlag);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        }
    }

  private:
    Catlass::Arch::Resource<ArchTag>& resource_;
    fa950_mx_plan::L1Plan l1Plan_;
    fa950_mx_plan::UbPlan ubPlan_;
    uint32_t qRows_;
    uint32_t kvTile_;
    uint32_t dvPad_;
    uint32_t kvGroups_;
};

} // namespace FaMxBlock

#endif // FA950_COMMON_MXFP8_PV_MATMUL_MX_HPP
