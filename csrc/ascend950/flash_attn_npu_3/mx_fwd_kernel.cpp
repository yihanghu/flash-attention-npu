// Copyright (c) 2026, Minghua Shen.
//
// ASC TU: launcher for the production native-MXFP8 forward kernel.
//
// flash_api.cpp / mha_fwd.cpp are host TUs (torch >= 2.14 headers need C++20,
// which the bisheng ASC frontend cannot parse), so they call this instead of
// using ASC launch syntax.
//
// FA950_MX_FWD_NO_DUMP_ENTRY keeps the debug P-scale-readback entry out of this
// TU: the ASC frontend gives a CATLASS_GLOBAL function external linkage, so both
// entries must not be defined by the same object. The readback entry lives in
// mx_fwd_dump_kernel.cpp, which is only compiled when FLASH_ATTN_MX_PSCALE_DUMP=1
// and is only reachable through the separate mx_fwd_pscale_dump operator.
//
// This launcher therefore ALWAYS instantiates MxFwdBody<false>, the production
// instance: no P-scale readback, cross-core flag ids 0..6 only (design doc 10.5
// decisions 4 and 5).

#define FA950_MX_FWD_NO_DUMP_ENTRY

#include "mxfp8/mx_fwd_kernel.hpp"

namespace FaMxFwd {

void mx_fwd_launch(const MxFwdArgs& args, void* stream)
{
    LaunchMxFwd(args, static_cast<aclrtStream>(stream));
}

} // namespace FaMxFwd
