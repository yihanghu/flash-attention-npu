# Copyright (c) 2026, Minghua Shen.

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Splits the v4 (950) forward FAInfer dispatch into six per-(dtype, layout)
# translation units so the FAInfer / FAInferDn kernel templates compile in
# parallel. head_dim is a runtime tiling axis (not a template parameter), so it
# is not a generation axis. Each generated .cpp holds exactly ONE explicit
# instantiation of launch_fwd_impl<DType, kLayout>; the generic dispatch body
# (which selects the per-(dtype, layout) case set with if constexpr) lives in
# the shared fwd_dispatch_impl.hpp header (one directory up).

# dtype key -> C++ type token
DTYPE_MAP = {
    "fp16": "half",
    "bf16": "bfloat16_t",
    "fp8": "float8_e4m3_t",
}

# layout key -> (display name, Format token)
LAYOUTS = [
    ("bsnd", "BSND", "Format::BSND"),
    ("tnd", "TND", "Format::TND"),
    ("bnsd", "BNSD", "Format::BNSD"),
]

PRELUDE = "// Copyright (c) 2026, Minghua Shen.\n"


@dataclass
class Kernel:
    dtype: str
    layout: str
    filename: str
    content: str


def fwd_kernel(dtype_key: str, layout: tuple) -> Kernel:
    ctype = DTYPE_MAP[dtype_key]
    layout_key, display, fmt = layout
    content = (
        PRELUDE + f"// v4 (950) forward FAInfer dispatch, {dtype_key} x {display} variant.\n"
        "// One explicit instantiation per translation unit so the FAInfer / FAInferDn\n"
        "// kernel templates compile in parallel across cores; head_dim is a runtime\n"
        "// tiling axis (not a template parameter), so it is not a generation axis.\n\n"
        + '#include "fwd_dispatch_impl.hpp"\n\n'
        + f"template void launch_fwd_impl<{ctype}, {fmt}>(\n"
        "    const FwdLaunchArgs &a);\n"
    )
    return Kernel(
        dtype=dtype_key,
        layout=layout_key,
        filename=f"fwd_dispatch_{dtype_key}_{layout_key}.cpp",
        content=content,
    )


def mxfp8_placeholder() -> Kernel:
    """Native MXFP8 dispatch contract TU (no kernel instantiation).

    The production MX kernel lives in its own ASC TU (mx_fwd_kernel.cpp): design
    doc 10.5 decision 3 gives MX a different QK orientation (A = Q / B = K) than
    the FAInfer pipeline, so it cannot be an instantiation of launch_fwd_impl.
    launch_fwd_dispatch() therefore routes quantMode == 2 to
    FaMxFwd::mx_fwd_launch() instead of a BF16/FP8 kernel.

    This TU still has to compile: it is the build-time proof that the shared MX
    layout contract parses under the device toolchain, that the MX fields of
    FwdLaunchArgs agree across both frontends, and that the production MX launch
    ABI is the pinned 224-byte POD with production-only cross-core flag ids.
    """
    content = (
        PRELUDE + "// v4 (950) native MXFP8 dispatch contract TU.\n"
        "//\n"
        "// The production MX kernel has its own ASC TU (mx_fwd_kernel.cpp); this TU\n"
        "// instantiates nothing and only pins the shared contract.\n\n"
        + '#include "fwd_dispatch.hpp"\n'
        + '#include "mxfp8/mx_l1_plan.hpp"\n'
        + '#include "mxfp8/mx_layout.hpp"\n\n'
        + "namespace {\n"
        + "// Pin the shared contract in this TU: a change to the L1 scale block\n"
        + "// geometry or to the native GM row size breaks the build here.\n"
        + 'static_assert(FaMx::L1ScaleTileBytesA(128, 4) == 512, "Q/K scale tile, D=128");\n'
        + 'static_assert(FaMx::L1ScaleTileBytesB(4, 128) == 512, "V scale tile, KV=128 D=128");\n'
        + 'static_assert(FaMx::ScaleRowBytes(80) == 4, "D=80 pads to four scale groups");\n'
        + "// Production MX launch ABI and cross-core flag-id budget (design doc 10.5\n"
        + "// decision 4): ids 0..6 only, id 7 is the debug-only readback.\n"
        + 'static_assert(sizeof(FaMxFwd::MxFwdArgs) == 232, "production MX launch ABI");\n'
        + 'static_assert(fa950_mx_plan::kProductionFlagIdMax == 6U, "production flag ids 0..6");\n'
        + "static_assert(fa950_mx_plan::kProductionFlagIdMax < fa950_mx_plan::kFlagIdDebugReadback,\n"
        + '              "production never reaches the debug readback id");\n'
        + "} // namespace\n"
    )
    return Kernel(
        dtype="mxfp8",
        layout="placeholder",
        filename="fwd_dispatch_mxfp8_placeholder.cpp",
        content=content,
    )


def get_all_kernels() -> List[Kernel]:
    return [fwd_kernel(dtype, layout) for dtype in DTYPE_MAP for layout in LAYOUTS] + [
        mxfp8_placeholder()
    ]


def main(output_dir: Optional[str]) -> None:
    output_dir = Path(output_dir or "build/generated/ascend950/flash_attn_npu_4/autogen")
    output_dir.mkdir(parents=True, exist_ok=True)
    for kernel in get_all_kernels():
        (output_dir / kernel.filename).write_text(kernel.content)
    print(f"Generated {len(get_all_kernels())} dispatch TUs in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate_kernels",
        description="Generate the v4 (950) forward dispatch template instantiations "
        "(per dtype x layout; head_dim is a runtime axis and is not generated).",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        help="Output directory for dispatch files (under build/generated by default).",
    )
    args = parser.parse_args()
    main(args.output_dir)
