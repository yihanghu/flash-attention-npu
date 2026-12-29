// Copyright (c) 2026, Minghua Shen.
//
// ASC TU: launcher for the M2-0 gate kernel. flash_api.cpp is a host TU
// (torch >= 2.14 headers need C++20, which the bisheng ASC frontend cannot
// parse), so it calls this instead of using ASC launch syntax.

#include "mxfp8/mx_verify.hpp"

namespace FaMxVerify {

void mx_verify_launch(const MxVerifyArgs& args, void* stream)
{
    LaunchMxVerify(args, static_cast<aclrtStream>(stream));
}

} // namespace FaMxVerify
