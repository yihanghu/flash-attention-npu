// Copyright (c) 2026, Minghua Shen.
//
// ASC TU: launcher for the debug-only MXFP8 P-scale DFX kernel.
//
// This TU is added to the build ONLY when FLASH_ATTN_MX_PSCALE_DUMP=1 (see
// setup.py) and is reachable ONLY through the separate mx_fwd_pscale_dump
// operator, never through mha_fwd. It runs the exact production pipeline plus
// the L1 -> UB -> GM readback of the consumed L1P P-scale tile on flag id 7,
// which is the byte-level evidence of design doc 10.5 decision 5 (production
// itself has no such readback).
//
// FA950_MX_FWD_NO_PROD_ENTRY keeps the production entry out of this TU: the ASC
// frontend gives a CATLASS_GLOBAL function external linkage, so both entries
// must not be defined by the same object.

#define FA950_MX_FWD_NO_PROD_ENTRY

#include "mxfp8/mx_fwd_kernel.hpp"

namespace FaMxFwd {

void mx_fwd_dump_launch(const MxFwdArgs& args, void* stream)
{
    LaunchMxFwdPscaleDump(args, static_cast<aclrtStream>(stream));
}

} // namespace FaMxFwd
