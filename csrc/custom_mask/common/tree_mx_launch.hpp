// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "mxfp8/mx_fwd_args.hpp"

struct FwdLaunchArgs;

namespace fa3_mask {

// Host/device launch ABI for the native-MXFP8 tree custom-mask kernel. The
// mask geometry mirrors TreeArgs and adds the number of rows in the padded
// custom-mask tensors (total_q) so a tree MX kernel never reads past a batch's
// packed tokens.
struct TreeMxMaskArgs {
    uint8_t* mask;
    uint8_t* packed;
    uint64_t maskStride;
    uint64_t packedStride;
    uint64_t maskRows;
};

static_assert(std::is_trivially_copyable<TreeMxMaskArgs>::value && std::is_standard_layout<TreeMxMaskArgs>::value,
              "TreeMxMaskArgs must be safe to pass across frontends");
static_assert(sizeof(TreeMxMaskArgs) == 40 && offsetof(TreeMxMaskArgs, packed) == 8 &&
                  offsetof(TreeMxMaskArgs, maskStride) == 16 && offsetof(TreeMxMaskArgs, packedStride) == 24 &&
                  offsetof(TreeMxMaskArgs, maskRows) == 32,
              "cross-frontend tree MX launch ABI");

void launch_tree_mxfwd(const FwdLaunchArgs& args, const FaMxFwd::MxFwdArgs& mx, const TreeMxMaskArgs& tree);

} // namespace fa3_mask
