// Copyright (c) 2026, Minghua Shen.

#ifndef FWD_DISPATCH_HPP
#define FWD_DISPATCH_HPP

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include "acl/acl.h"
#include "kernel_common.hpp" // Format / CacheMode / PageShape / MaskCategory / CacheLayout
// Tri-state quantMode values shared by the host entry and the ASC dispatch
// TUs. The host derives 0 (BF16/FP16) and 1 (tensorwise FP8) from the input
// dtype and the supplied scale kind; 2 (native MXFP8) routes to the production
// MX kernel in mx_fwd_kernel.cpp.
#include "../common/quant_mode.hpp"
// Native MXFP8 launch ABI (POD only, host-compilable): the production MX kernel
// has its own schedule (design doc 10.5 decision 3), so the whole argument set
// travels inside FwdLaunchArgs instead of the FA4 tiling data.
#include "../common/mxfp8/mx_fwd_args.hpp"

struct FwdLaunchArgs {
    bool is_bf16;
    Format layout; // TND, BSND or BNSD
    MaskCategory mask_category;
    bool paged_kv;
    bool enable_dn;   // use the FAInferDn fast path
    bool lse_mode;    // return softmax LSE
    bool has_softcap; // softcap > 0: selects the softcap kernel instance
    uint32_t block_dim;
    aclrtStream stream;
    uint8_t* q_device;
    uint8_t* k_device;
    uint8_t* v_device;
    uint8_t* mask_device;        // may be nullptr when not masked
    uint8_t* block_table_device; // may be nullptr when !paged_kv
    uint8_t* o_device;
    uint8_t* lse_device;
    uint8_t* q_seq_device;
    uint8_t* kv_seq_device;
    uint8_t* seq_used_q_device;  // per-batch used Q lengths (seqused_q); nullptr when absent
    uint8_t* seq_used_kv_device; // per-batch used KV lengths (seqused_k); nullptr when absent
    uint8_t* workspace_device;
    uint8_t* tiling_device;
    uint8_t* runtime_tiling_device;
    int64_t kv_seqlen_allocated; // allocated KV sequence length (BNSD head plane)
    // Tri-state: kQuantModeNone / kQuantModeTensorwiseFp8 / kQuantModeMxFp8.
    uint32_t quant_mode = 0;
    uint8_t* q_descale_device = nullptr;
    uint8_t* k_descale_device = nullptr;
    uint8_t* v_descale_device = nullptr;
    FAInferRuntimeData fp8_runtime{};
    FwdStorageParams storage{};
    bool kv_bnbd = false;
    // Native MXFP8 block scales: E8M0 bytes in the native head-major GM layout
    // of csrc/ascend950/common/mxfp8/mx_layout.hpp, appended after kv_bnbd so
    // the existing launch ABI is untouched. Only consumed when
    // quant_mode == kQuantModeMxFp8, which launch_fwd_dispatch() routes to the
    // production MX kernel (mx_fwd_kernel.cpp) instead of a BF16/FP8 kernel.
    uint8_t* q_mx_scale_device = nullptr;
    uint8_t* k_mx_scale_device = nullptr;
    uint8_t* v_mx_scale_device = nullptr;
    // The complete production MX argument set (canonical padded operands, tile
    // geometry, FlashDecode split and result strides). It is the tail of the
    // struct so the existing aggregate initialisers stay valid.
    FaMxFwd::MxFwdArgs mx_args{};
};

// Cross-frontend ABI guard: the host TU builds FwdLaunchArgs and ASC TUs
// consume it; both toolchains compile this header (-std=c++17 on the ASC
// side, C++17/C++20 on the host side), so these pinned offsets turn any
// header-region layout divergence into a compile error instead of a silent
// cross-frontend mismatch.
static_assert(std::is_trivially_copyable<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(FwdLaunchArgs, stream) == 24, "cross-frontend launch ABI");
// The MX scale pointers plus the MX argument block are the tail of the launch
// ABI: a member inserted in front of them, or a frontend that pads the tail
// differently, must not slip through on one side only.
static_assert(offsetof(FwdLaunchArgs, q_mx_scale_device) + 3 * sizeof(uint8_t*) + sizeof(FaMxFwd::MxFwdArgs) ==
                  sizeof(FwdLaunchArgs),
              "cross-frontend launch ABI");

// Per-(dtype, layout) implementation, defined in fwd_dispatch_impl.hpp and
// explicitly instantiated per (dtype, Format) in
// autogen/fwd_dispatch_<dtype>_<layout>.cpp.
template <typename DType, Format kLayout>
void launch_fwd_impl(const FwdLaunchArgs& a);

// Explicit instantiations live in the ASC autogen TUs; host TUs must not
// name the ASC dtype types, so hide the declarations from the host build.
#if defined(__CCE__)
extern template void launch_fwd_impl<float8_e4m3_t, Format::TND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<float8_e4m3_t, Format::BSND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<float8_e4m3_t, Format::BNSD>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<bfloat16_t, Format::TND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<bfloat16_t, Format::BSND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<bfloat16_t, Format::BNSD>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<half, Format::TND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<half, Format::BSND>(const FwdLaunchArgs& a);
extern template void launch_fwd_impl<half, Format::BNSD>(const FwdLaunchArgs& a);
#endif

// Dtype/quant-agnostic entry, defined in fwd_dispatch_impl.hpp. Host TUs call
// this so they never name the ASC dtype types (unavailable to the host frontend
// that compiles flash_api.cpp / mha_fwd.cpp for torch >= 2.14).
void launch_fwd_dispatch(const FwdLaunchArgs& a);

// Runtime entry: kLayout is picked from a.layout at runtime, then the matching
// dtype's launcher is selected. launch_fwd_impl is explicitly instantiated
// per (dtype, Format) in the autogen TUs.
inline void launch_fwd(const FwdLaunchArgs& a)
{
    launch_fwd_dispatch(a);
}

#endif // FWD_DISPATCH_HPP
