// Copyright (c) 2026, Minghua Shen.
//
// ASC TU: launcher for the M1 native-MXFP8 spike. flash_api.cpp is a host TU
// (torch >= 2.14 headers need C++20, which the bisheng ASC frontend cannot
// parse), so it calls this instead of using ASC launch syntax.

#include "mxfp8/mx_spike.hpp"

namespace FaMxSpike {

void mx_spike_launch(const MxSpikeArgs& args, void* stream)
{
    LaunchMxSpike(args, static_cast<aclrtStream>(stream));
}

} // namespace FaMxSpike
