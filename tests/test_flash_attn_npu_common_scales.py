# Copyright (c) 2026, Minghua Shen.

"""Contract tests for the shared ``flash_attn_npu_common`` package.

The package must stay importable without any native extension or device
library, and ``BlockScales`` / ``TensorwiseScales`` must remain drop-in
compatible with the definitions FA4 used before they were shared.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import pytest
import torch

import flash_attn_npu_common as common
from flash_attn_npu_common import mxfp8_utils, scales

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "flash_attn_npu_common"
FORBIDDEN_TOP_LEVEL = (
    "torch_npu",
    "flash_attn_npu",
    "flash_attn_npu_3",
    "flash_attn_npu_4",
    "flash_attn_npu_3_950",
    "flash_attn_npu_4_950",
)


# The pre-M0 FA4 definitions, kept here verbatim as the compatibility reference.
# They intentionally carry the public names, so repr/qualname/name comparisons
# against the shared types are exact.
class TensorwiseScales(NamedTuple):
    """Native AscendC FP32 descales of shape (batch, KV heads) for E4M3FN Q/K/V.

    A missing member means scale 1. Forward inference only, head_dim=128; rejects
    Flex score/mask callbacks, sparse metadata or auxiliary inputs.
    """

    q: Optional[torch.Tensor] = None
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None


class BlockScales(NamedTuple):
    """MXFP8 E8M0 group32 scales in Ascend BSND/TND packing.

    q/k: E4M3FN Q/K, scaled in 32-channel blocks.
    v: E4M3FN V, scaled in 32-key blocks; required on Ascend 950.
    All scales use uint8 or float8_e8m0fnu; CUDA interleave_sf is unsupported.
    Forward inference only, head_dim=128; output BF16, optional LSE FP32.
    See catlass_dsl/README.md for scale shapes and encoding.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor | None = None


ISOLATION_WORKER = """
import sys

import flash_attn_npu_common
from flash_attn_npu_common import mxfp8_utils, scales

forbidden = sorted(
    {name for name in sys.modules if name.split(".")[0] in %(forbidden)r}
)
print("FORBIDDEN=" + ",".join(forbidden))
print("TYPES=" + scales.BlockScales.__name__ + "," + scales.TensorwiseScales.__name__)
print("ISOLATION_OK")
"""


def test_import_does_not_load_native_extensions():
    """Importing the shared package must not pull in torch_npu or any extension."""
    env = dict(os.environ)
    # torch itself auto-loads torch_npu as a device backend; disable that so the
    # assertion is about flash_attn_npu_common, not about torch's autoload.
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), *(path for path in [env.get("PYTHONPATH")] if path)]
    )
    worker = ISOLATION_WORKER % {"forbidden": FORBIDDEN_TOP_LEVEL}
    result = subprocess.run(
        [sys.executable, "-c", worker],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORBIDDEN=\n" in result.stdout, result.stdout + result.stderr
    assert "TYPES=BlockScales,TensorwiseScales" in result.stdout
    assert "ISOLATION_OK" in result.stdout


def test_sources_import_only_torch_and_stdlib():
    """No module of the package may import torch_npu, an FA package or a *_950 ext."""
    modules = sorted(PACKAGE_ROOT.glob("*.py"))
    assert modules, "flash_attn_npu_common has no modules"
    for path in modules:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue  # intra-package relative import
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top not in FORBIDDEN_TOP_LEVEL, f"{path.name} imports {name}"
                assert not top.endswith("_950"), f"{path.name} imports {name}"


def test_package_exports_the_shared_types():
    assert common.BlockScales is scales.BlockScales
    assert common.TensorwiseScales is scales.TensorwiseScales
    assert "BlockScales" in common.__all__
    assert "TensorwiseScales" in common.__all__


@pytest.mark.parametrize(
    "shared,legacy",
    [
        (common.BlockScales, BlockScales),
        (common.TensorwiseScales, TensorwiseScales),
    ],
    ids=["BlockScales", "TensorwiseScales"],
)
def test_namedtuple_contract_matches_legacy(shared, legacy):
    assert shared._fields == legacy._fields == ("q", "k", "v")
    assert shared._field_defaults == legacy._field_defaults
    assert shared.__annotations__ == legacy.__annotations__
    assert shared.__doc__ == legacy.__doc__
    assert shared.__qualname__ == legacy.__qualname__
    assert issubclass(shared, tuple)
    assert shared._make.__self__ is shared

    q = torch.zeros(2, 2, dtype=torch.uint8)
    k = torch.ones(3, dtype=torch.uint8)
    v = torch.full((2,), 7, dtype=torch.uint8)
    actual, expected = shared(q, k, v), legacy(q, k, v)
    assert repr(actual) == repr(expected)
    assert list(actual._asdict()) == list(expected._asdict()) == ["q", "k", "v"]
    assert tuple(actual) == tuple(expected)
    assert actual._replace(v=None) == expected._replace(v=None)
    assert isinstance(actual, shared)
    assert isinstance(actual, tuple)


def test_block_scales_keeps_required_q_and_k():
    q = torch.zeros(2, 2, dtype=torch.uint8)
    with pytest.raises(TypeError):
        common.BlockScales()
    with pytest.raises(TypeError):
        common.BlockScales(q)
    assert common.BlockScales(q, q).v is None
    assert common.BlockScales(q=q, k=q) == common.BlockScales(q, q)
    assert common.BlockScales(q=q, k=q)._field_defaults == {"v": None}


def test_tensorwise_scales_keeps_all_defaults():
    empty = common.TensorwiseScales()
    assert empty == (None, None, None)
    assert empty.q is empty.k is empty.v is None
    scale = torch.ones(2, 2)
    assert common.TensorwiseScales(scale) == (scale, None, None)
    assert common.TensorwiseScales(scale, k=scale).v is None


def test_scale_encoding_constants():
    assert common.MX_GROUP_SIZE == 32
    assert common.MX_PAIR == 2
    assert common.MX_BLOCK_SIZE == 64
    assert common.E8M0_ONE == 127
    assert common.FP8_E4M3_DTYPE is torch.float8_e4m3fn
    assert torch.uint8 in common.MX_SCALE_DTYPES
    assert common.is_mx_scale_dtype(torch.uint8)
    assert not common.is_mx_scale_dtype(torch.float32)
    assert common.scale_groups(128) == 4
    assert common.scale_pairs(128) == 2
    assert common.scale_pairs(80) == 2
    assert common.scale_groups(80) == 3


def _dense_inputs(batch=2, sq=17, sk=23, hq=4, hkv=2, d=128, dv=128, layout="BSND"):
    q = torch.zeros(batch, sq, hq, d, dtype=torch.float8_e4m3fn)
    k = torch.zeros(batch, sk, hkv, d, dtype=torch.float8_e4m3fn)
    v = torch.zeros(batch, sk, hkv, dv, dtype=torch.float8_e4m3fn)
    if layout == "BNSD":
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    return q, k, v


def _dense_scales(q, k, v, *, layout="BSND"):
    qs, ks, vs = (
        torch.zeros(shape, dtype=torch.uint8)
        for shape in scales.expected_block_scale_shapes(q, k, v, layout=layout)
    )
    return qs, ks, vs


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
def test_expected_shapes_match_the_dsl_contract(layout):
    q, k, v = _dense_inputs(layout=layout)
    shapes = scales.expected_block_scale_shapes(q, k, v, layout=layout)
    qs, ks, vs = shapes
    # D=128 keeps the historical "(2, 2) replaces the head dimension" contract.
    assert tuple(qs)[-2:] == (2, 2)
    assert tuple(ks)[-2:] == (2, 2)
    assert tuple(vs)[-1] == 2 and tuple(vs)[-2] == 128
    tensors = tuple(torch.zeros(shape, dtype=torch.uint8) for shape in shapes)
    assert scales.validate_block_scales(tensors, q, k, v, layout=layout) is not None


def test_expected_shapes_generalize_head_dim():
    q, k, v = _dense_inputs(d=80, dv=59)
    shapes = scales.expected_block_scale_shapes(q, k, v, layout="BSND")
    assert tuple(shapes[0]) == (2, 17, 4, 2, 2)
    assert tuple(shapes[2]) == (2, 1, 2, 59, 2)
    tensors = tuple(torch.zeros(shape, dtype=torch.uint8) for shape in shapes)
    assert scales.validate_block_scales(tensors, q, k, v, layout="BSND") is not None


def test_packed_shapes_and_extra_v_capacity():
    q = torch.zeros(34, 4, 128, dtype=torch.float8_e4m3fn)
    k = torch.zeros(46, 2, 128, dtype=torch.float8_e4m3fn)
    v = torch.zeros(46, 2, 128, dtype=torch.float8_e4m3fn)
    shapes = scales.expected_block_scale_shapes(q, k, v, layout="TND")
    assert tuple(shapes[0]) == (34, 4, 2, 2)
    assert tuple(shapes[1]) == (46, 2, 2, 2)
    assert tuple(shapes[2]) == (1, 2, 128, 2)
    qs = torch.zeros(shapes[0], dtype=torch.uint8)
    ks = torch.zeros(shapes[1], dtype=torch.uint8)
    packed = torch.zeros(4, 2, 128, 2, dtype=torch.uint8)
    assert scales.validate_block_scales((qs, ks, packed), q, k, v, layout="TND") is not None
    with pytest.raises(ValueError, match="sufficient capacity"):
        scales.validate_block_scales(
            (qs, ks, torch.zeros(0, 2, 128, 2, dtype=torch.uint8)), q, k, v, layout="TND"
        )


def test_native_layout_conversion():
    q, k, v = _dense_inputs(layout="BSND")
    qs, ks, vs = _dense_scales(q, k, v, layout="BSND")
    native = scales.to_native_block_scales((qs, ks, vs), layout="BSND")
    assert [tuple(t.shape) for t in native] == [
        (2, 4, 17, 2, 2),
        (2, 2, 23, 2, 2),
        (2, 2, 1, 128, 2),
    ]
    assert all(t.is_contiguous() for t in native)
    assert torch.equal(native[0], qs.permute(0, 2, 1, 3, 4))

    qb, kb, vb = _dense_inputs(layout="BNSD")
    bnsd = _dense_scales(qb, kb, vb, layout="BNSD")
    assert scales.to_native_block_scales(bnsd, layout="BNSD") == bnsd
    assert all(
        converted is original
        for converted, original in zip(scales.to_native_block_scales(bnsd, layout="BNSD"), bnsd)
    )


def test_padding_helpers_fill_e8m0_one():
    q, k, v = _dense_inputs(d=80, dv=59)
    qs, ks, vs = _dense_scales(q, k, v)
    padded_q = scales.pad_qk_scale_pairs(qs, head_dim=80)
    assert padded_q.dtype is torch.uint8
    assert tuple(padded_q.shape) == tuple(qs.shape)
    assert padded_q[0, 0, 0, 1, 1].item() == 127  # 4th 32-group only covers padding
    assert padded_q[0, 0, 0, 1, 0].item() == 0  # 3rd group covers real channels
    padded_v = scales.pad_v_scale_groups(vs, seqlen=23)
    assert padded_v[0, 0, 0, 0, 1].item() == 127
    padded_v = scales.pad_v_scale_columns(padded_v, head_dim_v=59)
    assert tuple(padded_v.shape) == (2, 1, 2, 64, 2)  # DvPad = RoundUp(59, 16)
    assert padded_v[0, 0, 0, -1, 0].item() == 127

    aligned_q, _, aligned_v = _dense_scales(*_dense_inputs())
    assert scales.pad_qk_scale_pairs(aligned_q, head_dim=128) is aligned_q
    assert scales.pad_v_scale_columns(aligned_v, head_dim_v=128) is aligned_v


@pytest.mark.parametrize(
    "head_dim_v,expected",
    [
        (1, 16),
        (15, 16),
        (16, 16),
        (17, 32),
        (31, 32),
        (32, 32),
        (59, 64),
        (64, 64),
        (65, 80),
        (80, 80),
        (128, 128),
        (192, 192),
        (256, 256),
        (512, 512),
    ],
)
def test_dv_pad_is_round_up_16(head_dim_v, expected):
    """Design doc 10.2: the native V extent is ``DvPad = RoundUp(Dv, 16)``."""
    assert common.MX_V_COLUMN_ALIGN == 16
    assert scales.dv_pad(head_dim_v) == expected


def test_dv_pad_rejects_nonpositive():
    for bad in (0, -16):
        with pytest.raises(ValueError, match="positive integer"):
            scales.dv_pad(bad)


def test_pad_v_scale_columns_pads_to_dv_pad():
    """Public ``[..., Dv, 2]`` -> native ``[..., DvPad, 2]``, real bytes kept."""
    public = (
        torch.arange(2 * 3 * 59 * 2, dtype=torch.int64).remainder(251).to(torch.uint8)
    ).reshape(2, 3, 59, 2)
    native = scales.pad_v_scale_columns(public, head_dim_v=59)
    assert tuple(native.shape) == (2, 3, 64, 2)
    assert native.dtype is torch.uint8 and native.is_contiguous()
    assert torch.equal(native[..., :59, :], public)
    assert bool((native[..., 59:, :] == scales.E8M0_ONE).all())
    # The native form is already aligned, so padding it again is a no-op.
    assert scales.pad_v_scale_columns(native, head_dim_v=64) is native
    # The public extent must match, so a double padding cannot slip through.
    with pytest.raises(ValueError, match="expected head_dim_v=59"):
        scales.pad_v_scale_columns(native, head_dim_v=59)
    # Unequal qk/v head dims keep their own padding on each side.
    assert tuple(
        scales.pad_v_scale_columns(torch.zeros(1, 65, 2, dtype=torch.uint8), head_dim_v=65).shape
    ) == (
        1,
        80,
        2,
    )
    assert tuple(
        scales.pad_v_scale_columns(torch.zeros(1, 80, 2, dtype=torch.uint8), head_dim_v=80).shape
    ) == (
        1,
        80,
        2,
    )


def test_to_native_block_scales_pads_v_to_dv_pad():
    q, k, v = _dense_inputs(d=80, dv=59, layout="BSND")
    qs, ks, vs = _dense_scales(q, k, v)
    native = scales.to_native_block_scales((qs, ks, vs), layout="BSND", v_head_dim=59)
    # BSND [B, P, Hkv, Dv, 2] -> head-major [B, Hkv, P, DvPad, 2].
    assert tuple(native[2].shape) == (2, 2, 1, 64, 2)
    assert torch.equal(native[2][..., :59, :], vs.permute(0, 2, 1, 3, 4))
    assert bool((native[2][..., 59:, :] == scales.E8M0_ONE).all())

    qb, kb, vb = _dense_inputs(d=80, dv=59, layout="BNSD")
    bnsd = _dense_scales(qb, kb, vb, layout="BNSD")
    padded = scales.to_native_block_scales(bnsd, layout="BNSD", v_head_dim=59)
    assert tuple(padded[2].shape) == (2, 2, 1, 64, 2)
    assert torch.equal(padded[2][..., :59, :], bnsd[2])

    # BNSD with an aligned Dv stays zero copy, and omitting v_head_dim keeps the
    # historical behaviour of returning the public extent untouched.
    aligned_bnsd = _dense_scales(*_dense_inputs(layout="BNSD"))
    assert (
        scales.to_native_block_scales(aligned_bnsd, layout="BNSD", v_head_dim=128)[2]
        is aligned_bnsd[2]
    )
    assert scales.to_native_block_scales(aligned_bnsd, layout="BNSD")[2] is aligned_bnsd[2]


def test_paged_native_v_scale_uses_dv_pad():
    """Design doc 3.3.2: the native paged V scale cache is ``[..., DvPad, 2]``."""
    k_shape, v_shape = mxfp8_utils.expected_paged_native_scale_shapes(
        2, 4096, 2, 128, 59, layout="BSND"
    )
    assert tuple(k_shape) == (2, 4096, 2, 2, 2)
    assert tuple(v_shape) == (2, 64, 2, 64, 2)
    k_shape, v_shape = mxfp8_utils.expected_paged_native_scale_shapes(
        2, 4096, 2, 128, 128, layout="BNSD"
    )
    assert tuple(k_shape) == (2, 2, 4096, 2, 2)
    assert tuple(v_shape) == (2, 2, 64, 128, 2)

    public = torch.zeros(2, 64, 2, 59, 2, dtype=torch.uint8)
    native = mxfp8_utils.to_native_paged_v_scale(public, v_head_dim=59)
    assert tuple(native.shape) == (2, 64, 2, 64, 2)
    assert bool((native[..., 59:, :] == scales.E8M0_ONE).all())
    aligned = torch.zeros(2, 64, 2, 128, 2, dtype=torch.uint8)
    assert mxfp8_utils.to_native_paged_v_scale(aligned, v_head_dim=128) is aligned


def test_canonicalize_scale_returns_aligned_uint8():
    scale = torch.zeros(4, 4, dtype=torch.float8_e8m0fnu)
    canonical = scales.canonicalize_scale(scale)
    assert canonical.dtype is torch.uint8
    assert canonical.is_contiguous()
    assert canonical.data_ptr() % 16 == 0


def test_validation_error_contracts():
    q, k, v = _dense_inputs()
    qs, ks, vs = _dense_scales(q, k, v)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        scales.validate_block_scales((qs, ks, vs), q.float(), k, v)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        scales.validate_block_scales((qs.float(), ks, vs), q, k, v)
    with pytest.raises(ValueError, match="all three tensors"):
        scales.validate_block_scales((qs, None, vs), q, k, v)
    with pytest.raises(ValueError, match="V scale shape"):
        scales.validate_block_scales((qs, ks, vs[:, :0]), q, k, v)
    with pytest.raises(NotImplementedError, match="inference forward only"):
        scales.validate_block_scales((qs, ks, vs), q.requires_grad_(), k, v)
    with pytest.raises(ValueError, match="head dimension"):
        scales.require_supported_head_dims(128, 300)
    scales.require_supported_head_dims(128, 64)
    scales.require_supported_head_dims(512, 512)


def test_paged_logical_scale_contract():
    k_scale, v_scale = mxfp8_utils.expected_paged_logical_scale_shapes(
        2, 4096, 2, 128, 128, layout="BSND"
    )
    assert tuple(k_scale) == (2, 4096, 2, 2, 2)
    assert tuple(v_scale) == (2, 64, 2, 128, 2)
    k = torch.zeros(k_scale, dtype=torch.uint8)
    v = torch.zeros(v_scale, dtype=torch.uint8)
    assert (
        mxfp8_utils.validate_paged_logical_scales(
            k, v, batch=2, capacity=4096, kv_heads=2, head_dim=128, v_head_dim=128
        )
        is not None
    )
    with pytest.raises(ValueError, match="paged K scale shape"):
        mxfp8_utils.validate_paged_logical_scales(
            v, k, batch=2, capacity=4096, kv_heads=2, head_dim=128, v_head_dim=128
        )
