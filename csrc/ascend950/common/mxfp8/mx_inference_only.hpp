// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_MX_INFERENCE_ONLY_HPP
#define FA950_MX_INFERENCE_ONLY_HPP

// Native MXFP8 forward is inference-only: there is no MX backward kernel, so
// any autograd-tracked operand must be rejected instead of silently running a
// forward that drops the gradient. The Python adapters check this before the
// call; the C++ host entries enforce it too so the raw pybind `fwd` /
// `tree_fwd` bindings cannot bypass the contract.

#include <torch/extension.h>

namespace FaMxFwd {

inline void CheckMxInferenceOnly(const at::Tensor& t, const char* name)
{
    TORCH_CHECK_NOT_IMPLEMENTED(!t.requires_grad(), "MXFP8 supports inference forward only; ", name,
                                " must not require gradients");
}

inline void CheckMxInferenceOnly(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                 const at::Tensor& mx_scale_q, const at::Tensor& mx_scale_k,
                                 const at::Tensor& mx_scale_v)
{
    CheckMxInferenceOnly(q, "q");
    CheckMxInferenceOnly(k, "k");
    CheckMxInferenceOnly(v, "v");
    CheckMxInferenceOnly(mx_scale_q, "mx_scale_q");
    CheckMxInferenceOnly(mx_scale_k, "mx_scale_k");
    CheckMxInferenceOnly(mx_scale_v, "mx_scale_v");
}

} // namespace FaMxFwd

#endif // FA950_MX_INFERENCE_ONLY_HPP
