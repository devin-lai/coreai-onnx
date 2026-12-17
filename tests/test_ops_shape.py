# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Parity tests for shape & data-movement op lowerings (Task 7)."""

import math
import zlib

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

import coreai_onnx
from coreai_onnx._ir import EXPANSION_LIMIT, mlir_module_of
from coreai_onnx.errors import ConversionError

from .helpers import (
    COREAI_RUNTIME_MARKS,
    assert_parity,
    requires_coreai_runtime,
    run_aimodel,
    single_op_model,
    skip_on_compute_unit,
)

pytestmark = [pytest.mark.ops, *COREAI_RUNTIME_MARKS, requires_coreai_runtime]

_skip_gpu_const_output = skip_on_compute_unit(
    "gpu",
    reason="Core AI GPU specializer fails to load any model with a constant-valued output (upstream issue); default/CPU/ANE are fine",
)

INT64_MAX = np.iinfo(np.int64).max
INT64_MIN = np.iinfo(np.int64).min


@pytest.mark.parametrize("op_type", ["ConstantOfShape", "Range"])
def test_constant_expansion_lowering_stays_compact(op_type, monkeypatch):
    from coreai_onnx._passes import _fold

    monkeypatch.setattr(_fold, "_FOLD_SIZE_LIMIT", 1024)
    if op_type == "ConstantOfShape":
        initializers = {"shape": np.array([100_000], np.int64)}
    else:
        initializers = {
            "start": np.array(0, np.int64),
            "end": np.array(100_000, np.int64),
            "delta": np.array(1, np.int64),
        }
    model = single_op_model(op_type, {}, initializers=initializers)
    program = coreai_onnx.convert(model)
    ir = str(mlir_module_of(program))
    assert len(ir) < 10_000


@pytest.mark.parametrize("axis", [1, 2, -1])
async def test_flatten_dynamic_dimensions_on_both_sides(axis):
    model = _manual_model(
        [helper.make_node("Flatten", ["x"], ["out0"], axis=axis)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["b", "c", "d"])],
        ["out0"],
    )
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    await assert_parity(model, {"x": x})


def _seed(key: str) -> int:
    return zlib.crc32(key.encode()) & 0xFFFFFFFF


def _manual_model(nodes, input_vis, output_names, initializers=None, opset=22):
    """Multi-node / dynamic-dim model that single_op_model can't express."""
    initializers = initializers or {}
    graph = helper.make_graph(
        list(nodes),
        "test_manual",
        list(input_vis),
        [
            helper.make_tensor_value_info(n, TensorProto.UNDEFINED, None)
            for n in output_names
        ],
        initializer=[
            onnx.numpy_helper.from_array(a, name=n) for n, a in initializers.items()
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10
    )
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


# ---------------------------------------------------------------------------
# Reshape
# ---------------------------------------------------------------------------


async def test_reshape_explicit():
    rng = np.random.default_rng(_seed("reshape-explicit"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model(
        "Reshape", {"x": x}, initializers={"shape": np.array([4, 6], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_reshape_infer_minus_one():
    rng = np.random.default_rng(_seed("reshape-minus-one"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model(
        "Reshape", {"x": x}, initializers={"shape": np.array([-1, 6], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_reshape_zero_copies_input_dim():
    rng = np.random.default_rng(_seed("reshape-zero"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model(
        "Reshape", {"x": x}, initializers={"shape": np.array([0, 12], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_reshape_zero_and_minus_one():
    rng = np.random.default_rng(_seed("reshape-zero-minus-one"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model(
        "Reshape", {"x": x}, initializers={"shape": np.array([0, -1], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


def _runtime_shape_reshape_model(x_dims, shape_len):
    return _manual_model(
        [helper.make_node("Reshape", ["x", "shape"], ["out0"])],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, x_dims),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [shape_len]),
        ],
        ["out0"],
    )


async def test_reshape_runtime_shape_zero_copies_dim():
    # allowzero=0: a 0 in the *runtime* shape tensor copies the input dim.
    rng = np.random.default_rng(_seed("reshape-runtime-zero"))
    x = rng.random((2, 3)).astype(np.float32)
    model = _runtime_shape_reshape_model([2, 3], 2)
    await assert_parity(model, {"x": x, "shape": np.array([0, 3], dtype=np.int64)})


async def test_reshape_runtime_shape_zero_lower_rank():
    # Runtime shape shorter than the input rank, with a 0 in head position.
    rng = np.random.default_rng(_seed("reshape-runtime-zero-lo"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = _runtime_shape_reshape_model([2, 3, 4], 2)
    await assert_parity(model, {"x": x, "shape": np.array([0, 12], dtype=np.int64)})


async def test_reshape_runtime_shape_zero_higher_rank():
    # Runtime shape longer than the input rank; the 0 copies input dim 0.
    rng = np.random.default_rng(_seed("reshape-runtime-zero-hi"))
    x = rng.random((2, 3)).astype(np.float32)
    model = _runtime_shape_reshape_model([2, 3], 3)
    await assert_parity(model, {"x": x, "shape": np.array([0, 3, 1], dtype=np.int64)})


async def test_reshape_const_zero_copies_dynamic_input_dim():
    # Constant shape [0, -1] copying a dynamic batch dim falls back to runtime
    # get_shape resolution instead of failing conversion.
    x = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    model = _manual_model(
        [helper.make_node("Reshape", ["x", "shape"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 2, 3])],
        ["out0"],
        initializers={"shape": np.array([0, -1], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Transpose
# ---------------------------------------------------------------------------


async def test_transpose_with_perm():
    rng = np.random.default_rng(_seed("transpose-perm"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Transpose", {"x": x}, attrs={"perm": [2, 0, 1]})
    await assert_parity(model, {"x": x})


async def test_transpose_default_reverses_axes():
    rng = np.random.default_rng(_seed("transpose-default"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Transpose", {"x": x})
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Concat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [1, -1])
async def test_concat_three_inputs(axis):
    rng = np.random.default_rng(_seed(f"concat-{axis}"))
    a = rng.random((2, 2)).astype(np.float32)
    b = rng.random((2, 3)).astype(np.float32)
    c = rng.random((2, 1)).astype(np.float32)
    inputs = {"a": a, "b": b, "c": c}
    model = single_op_model("Concat", inputs, attrs={"axis": axis})
    await assert_parity(model, inputs)


async def test_concat_4d_channel_axis():
    rng = np.random.default_rng(_seed("concat-4d-channel"))
    a = rng.random((1, 2, 4, 4)).astype(np.float32)
    b = rng.random((1, 3, 4, 4)).astype(np.float32)
    c = rng.random((1, 1, 4, 4)).astype(np.float32)
    inputs = {"a": a, "b": b, "c": c}
    model = single_op_model("Concat", inputs, attrs={"axis": 1})
    await assert_parity(model, inputs)


@pytest.mark.parametrize("axis", [0, 1, -1])
async def test_concat_mask_broadcasts_over_other_dimensions(axis):
    inputs = {}
    for i, width in enumerate([1, 3, 2]):
        shape = [2, 3, 4]
        shape[axis] = width
        values = np.arange(math.prod(shape), dtype=np.float32).reshape(shape) + i * 50
        values.flat[0] = -0.0
        inputs[f"x{i}"] = values
    model = single_op_model("Concat", inputs, attrs={"axis": axis})
    (out,) = await run_aimodel(model, inputs)
    expected = np.concatenate(list(inputs.values()), axis=axis)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(np.signbit(out), np.signbit(expected))


async def test_concat_inputs_disagree_on_which_dims_are_static():
    # a has a dynamic width while b has a static width. Both widths are equal
    # at runtime; the lowering uses b's width to refine a's type.
    rng = np.random.default_rng(_seed("concat-dynamic-mixed"))
    a = rng.random((2, 3, 4)).astype(np.float32)
    b = rng.random((2, 5, 4)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Concat", ["a", "b"], ["y"], axis=1)],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ["n", 3, "w"]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, ["n", "k", 4]),
        ],
        ["y"],
    )
    await assert_parity(model, {"a": a, "b": b})


async def test_concat_static_with_dynamic_sibling():
    rng = np.random.default_rng(_seed("concat-static-dynamic"))
    a = rng.random((2, 3)).astype(np.float32)
    b = rng.random((4, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Concat", ["a", "b"], ["y"], axis=0)],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, "c"]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, ["n", 3]),
        ],
        ["y"],
    )
    await assert_parity(model, {"a": a, "b": b})


async def test_concat_wide_fanin_survives_runtime():
    """A static concat of 12+ inputs lowered as one pad+where chain makes the
    MPSGraph compiler emit a fused kernel that exceeds Metal's buffer-argument
    table ('Unable to get MPS kernel ndArrayIdentity ... invalid location'),
    aborting the process on the GPU/default unit (seen in stereonet's 27-way
    and SSD's 80-way concats). The lowering must chunk wide concats."""
    rng = np.random.default_rng(_seed("concat-wide"))
    inputs = {
        f"x{i:02d}": rng.random((1, 2, 4, 4)).astype(np.float32) for i in range(27)
    }
    model = single_op_model("Concat", inputs, attrs={"axis": 1})
    await assert_parity(model, inputs)


async def test_concat_wide_fanin_integer_survives_runtime():
    """Same as above for the integer pad+add composite path."""
    rng = np.random.default_rng(_seed("concat-wide-int"))
    inputs = {
        f"x{i:02d}": rng.integers(-9, 9, (1, 2, 4, 4)).astype(np.int32)
        for i in range(27)
    }
    model = single_op_model("Concat", inputs, attrs={"axis": 1})
    await assert_parity(model, inputs)


async def test_concat_preserves_float_signed_zero():
    a = np.array([[-0.0]], dtype=np.float32)
    b = np.array([[0.0]], dtype=np.float32)
    model = _manual_model(
        [
            helper.make_node("Concat", ["a", "b"], ["cat"], axis=1),
            helper.make_node("Reciprocal", ["cat"], ["out0"]),
        ],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, a.shape),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, b.shape),
        ],
        ["out0"],
    )
    await assert_parity(model, {"a": a, "b": b})


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


async def test_split_equal_num_outputs():
    rng = np.random.default_rng(_seed("split-num-outputs"))
    x = rng.random((4, 6)).astype(np.float32)
    model = single_op_model(
        "Split", {"x": x}, n_outputs=2, attrs={"axis": 0, "num_outputs": 2}
    )
    await assert_parity(model, {"x": x})


async def test_split_uneven_num_outputs():
    # dim 5 into 2 outputs: ONNX spec gives [3, 2]
    rng = np.random.default_rng(_seed("split-uneven"))
    x = rng.random((5, 2)).astype(np.float32)
    model = single_op_model(
        "Split", {"x": x}, n_outputs=2, attrs={"axis": 0, "num_outputs": 2}
    )
    await assert_parity(model, {"x": x})


async def test_split_explicit_sizes():
    rng = np.random.default_rng(_seed("split-sizes"))
    x = rng.random((4, 3)).astype(np.float32)
    model = single_op_model(
        "Split",
        {"x": x},
        n_outputs=2,
        attrs={"axis": 0},
        initializers={"split": np.array([1, 3], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_split_negative_axis():
    rng = np.random.default_rng(_seed("split-neg-axis"))
    x = rng.random((2, 6)).astype(np.float32)
    model = single_op_model(
        "Split", {"x": x}, n_outputs=2, attrs={"axis": -1, "num_outputs": 2}
    )
    await assert_parity(model, {"x": x})


@pytest.mark.parametrize("dim", [1, 2])
def test_split_num_outputs_exceeding_dim_rejected(dim):
    # ONNX Runtime rejects num_outputs > dim ("Invalid num_outputs value of 3.
    # Size of dimension being split is 1"); without the guard the equal-chunk
    # formula underflows the uint32 section sizes (dim=1 -> [1, 1, -1]).
    model = single_op_model(
        "Split",
        {"x": np.zeros((dim, 2), dtype=np.float32)},
        n_outputs=3,
        attrs={"axis": 0, "num_outputs": 3},
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="num_outputs"):
        converter.to_coreai()


@pytest.mark.parametrize(("dim", "num_outputs"), [(5, 4), (7, 5)])
def test_split_num_outputs_not_partitionable_rejected(dim, num_outputs):
    model = single_op_model(
        "Split",
        {"x": np.zeros((dim, 2), dtype=np.float32)},
        n_outputs=num_outputs,
        attrs={"axis": 0, "num_outputs": num_outputs},
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="num_outputs"):
        converter.to_coreai()


# ---------------------------------------------------------------------------
# Slice
# ---------------------------------------------------------------------------


async def test_slice_basic():
    rng = np.random.default_rng(_seed("slice-basic"))
    x = rng.random((5, 6)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([1, 2], dtype=np.int64),
            "ends": np.array([4, 5], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_negative_bounds():
    rng = np.random.default_rng(_seed("slice-negative"))
    x = rng.random((5, 6)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([-4, -5], dtype=np.int64),
            "ends": np.array([-1, -2], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_axes_subset():
    rng = np.random.default_rng(_seed("slice-axes"))
    x = rng.random((5, 6)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([2], dtype=np.int64),
            "ends": np.array([5], dtype=np.int64),
            "axes": np.array([1], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_steps():
    rng = np.random.default_rng(_seed("slice-steps"))
    x = rng.random((8, 3)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([0], dtype=np.int64),
            "ends": np.array([INT64_MAX], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
            "steps": np.array([2], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_negative_step_full_reverse():
    rng = np.random.default_rng(_seed("slice-reverse"))
    x = rng.random((5, 4)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([-1], dtype=np.int64),
            "ends": np.array([INT64_MIN], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
            "steps": np.array([-1], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_negative_step_partial():
    rng = np.random.default_rng(_seed("slice-reverse-partial"))
    x = rng.random((6, 2)).astype(np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([4], dtype=np.int64),
            "ends": np.array([0], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
            "steps": np.array([-2], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_last_token_dynamic_axis():
    # starts=[-1], ends=[INT64_MAX] on a dynamic axis: the canonical
    # last-token slice emitted by transformer exporters.
    rng = np.random.default_rng(_seed("slice-last-token"))
    x = rng.random((4, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Slice", ["x", "starts", "ends", "axes"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
        initializers={
            "starts": np.array([-1], dtype=np.int64),
            "ends": np.array([INT64_MAX], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_slice_runtime_starts_ends():
    # starts/ends arrive as graph inputs (runtime tensors), step 1.
    rng = np.random.default_rng(_seed("slice-runtime-bounds"))
    x = rng.random((5, 4)).astype(np.float32)
    starts = np.array([1, -3], dtype=np.int64)
    ends = np.array([10, 3], dtype=np.int64)
    model = _manual_model(
        [helper.make_node("Slice", ["x", "starts", "ends"], ["out0"])],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [5, 4]),
            helper.make_tensor_value_info("starts", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("ends", TensorProto.INT64, [2]),
        ],
        ["out0"],
    )
    await assert_parity(model, {"x": x, "starts": starts, "ends": ends})


def test_slice_negative_step_dynamic_axis_unsupported():
    model = _manual_model(
        [helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
        initializers={
            "starts": np.array([-1], dtype=np.int64),
            "ends": np.array([INT64_MIN], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
            "steps": np.array([-1], dtype=np.int64),
        },
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="negative steps"):
        converter.to_coreai()


# ---------------------------------------------------------------------------
# Squeeze / Unsqueeze
# ---------------------------------------------------------------------------


async def test_squeeze_with_axes():
    rng = np.random.default_rng(_seed("squeeze-axes"))
    x = rng.random((1, 3, 1, 4)).astype(np.float32)
    model = single_op_model(
        "Squeeze", {"x": x}, initializers={"axes": np.array([0, 2], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_squeeze_negative_axes():
    rng = np.random.default_rng(_seed("squeeze-neg"))
    x = rng.random((3, 1, 4)).astype(np.float32)
    model = single_op_model(
        "Squeeze", {"x": x}, initializers={"axes": np.array([-2], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_squeeze_all_unit_dims():
    rng = np.random.default_rng(_seed("squeeze-all"))
    x = rng.random((1, 3, 1, 4)).astype(np.float32)
    model = single_op_model("Squeeze", {"x": x})
    await assert_parity(model, {"x": x})


async def test_unsqueeze():
    rng = np.random.default_rng(_seed("unsqueeze"))
    x = rng.random((3, 4)).astype(np.float32)
    model = single_op_model(
        "Unsqueeze", {"x": x}, initializers={"axes": np.array([0, 3], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_unsqueeze_negative_axis():
    rng = np.random.default_rng(_seed("unsqueeze-neg"))
    x = rng.random((3, 4)).astype(np.float32)
    model = single_op_model(
        "Unsqueeze", {"x": x}, initializers={"axes": np.array([-1], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Flatten
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
async def test_flatten(axis):
    rng = np.random.default_rng(_seed(f"flatten-{axis}"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Flatten", {"x": x}, attrs={"axis": axis})
    await assert_parity(model, {"x": x})


async def test_flatten_default_axis():
    rng = np.random.default_rng(_seed("flatten-default"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Flatten", {"x": x})
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Expand / Tile
# ---------------------------------------------------------------------------


async def test_expand_rank_extension():
    rng = np.random.default_rng(_seed("expand-rank"))
    x = rng.random((3, 1)).astype(np.float32)
    model = single_op_model(
        "Expand", {"x": x}, initializers={"shape": np.array([2, 3, 4], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_expand_bidirectional():
    # ONNX Expand is numpy-style: a 1 in `shape` keeps the input dim
    rng = np.random.default_rng(_seed("expand-bidir"))
    x = rng.random((3, 4)).astype(np.float32)
    model = single_op_model(
        "Expand", {"x": x}, initializers={"shape": np.array([2, 1, 4], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


async def test_expand_dynamic_input_const_keepdim_shape():
    # x: ['n', 3] with shape=[1, 3]: bidirectional broadcast keeps the dynamic
    # batch dim. Regression: this used to SIGABRT the process at .aimodel load
    # ('mps.broadcast_to' inferred (2,3) vs declared (1,3) type conflict).
    rng = np.random.default_rng(_seed("expand-dyn-keepdim"))
    x = rng.random((2, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Expand", ["x", "shape"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
        initializers={"shape": np.array([1, 3], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_expand_dynamic_input_lower_rank_shape():
    # `shape` may have lower rank than the input (left-padded with 1s).
    rng = np.random.default_rng(_seed("expand-dyn-lower-rank"))
    x = rng.random((2, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Expand", ["x", "shape"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
        initializers={"shape": np.array([3], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


@pytest.mark.parametrize(
    ("input_shape", "target", "expected_type"),
    [
        (["n", 1, 8], [1, 4, 8], "?x4x8"),
        (["n", 1, 1], [4, 8], "?x4x8"),
        (["n", 3], [1, 3], "?x3"),
    ],
)
async def test_expand_dynamic_batch_preserves_static_dims(
    input_shape, target, expected_type
):
    model = _manual_model(
        [helper.make_node("Expand", ["x", "shape"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        ["out0"],
        initializers={"shape": np.array(target, dtype=np.int64)},
    )
    ir = str(coreai_onnx.convert(model, optimize=False))
    assert "coreai.broadcast_shapes" not in ir
    assert "coreai.get_shape" not in ir
    assert f"-> (tensor<{expected_type}xf32>" in ir
    x = np.arange(2 * math.prod(input_shape[1:]), dtype=np.float32)
    await assert_parity(model, {"x": x.reshape(2, *input_shape[1:])})


@pytest.mark.parametrize("batch", [1, 4])
async def test_expand_dynamic_axis_with_nonunit_target(batch):
    # Only the runtime knows whether the leading dimension must expand.
    model = _manual_model(
        [helper.make_node("Expand", ["x", "shape"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
        initializers={"shape": np.array([4, 3], dtype=np.int64)},
    )
    x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
    await assert_parity(model, {"x": x})


async def test_expand_shape_from_graph_input():
    # 'shape' arrives as a runtime tensor (a BlockArgument): regression for
    # "'Block' object has no attribute 'name'" in the broadcast_to builder.
    rng = np.random.default_rng(_seed("expand-shape-input"))
    x = rng.random((2, 3)).astype(np.float32)
    shape = np.array([2, 2, 3], dtype=np.int64)
    model = _manual_model(
        [helper.make_node("Expand", ["x", "shape"], ["out0"])],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [3]),
        ],
        ["out0"],
    )
    await assert_parity(model, {"x": x, "shape": shape})


async def test_tile():
    rng = np.random.default_rng(_seed("tile"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model(
        "Tile", {"x": x}, initializers={"repeats": np.array([2, 3], dtype=np.int64)}
    )
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Pad
# ---------------------------------------------------------------------------


async def test_pad_constant():
    rng = np.random.default_rng(_seed("pad-constant"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        initializers={"pads": np.array([1, 0, 2, 1], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_pad_constant_value():
    rng = np.random.default_rng(_seed("pad-value"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        initializers={
            "pads": np.array([0, 1, 1, 0], dtype=np.int64),
            "value": np.array(1.5, dtype=np.float32),
        },
    )
    await assert_parity(model, {"x": x})


async def test_pad_axes_subset():
    rng = np.random.default_rng(_seed("pad-axes"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        initializers={
            "pads": np.array([1, 2], dtype=np.int64),
            "value": np.array(0.0, dtype=np.float32),
            "axes": np.array([1], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


async def test_pad_reflect():
    rng = np.random.default_rng(_seed("pad-reflect"))
    x = rng.random((3, 4)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        attrs={"mode": "reflect"},
        initializers={"pads": np.array([1, 2, 1, 2], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_pad_edge():
    # ONNX 'edge' replicates the border row/column (maps to Core AI 'replicate').
    rng = np.random.default_rng(_seed("pad-edge"))
    x = rng.random((1, 4, 5, 6)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        attrs={"mode": "edge"},
        initializers={"pads": np.array([0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_pad_wrap():
    # ONNX 'wrap' wraps around the borders (maps to Core AI 'circular').
    rng = np.random.default_rng(_seed("pad-wrap"))
    x = rng.random((3, 4)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        attrs={"mode": "wrap"},
        initializers={"pads": np.array([1, 2, 1, 2], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


@pytest.mark.parametrize("mode", ["constant", "reflect", "edge"])
async def test_pad_negative_pads_crop(mode):
    # A negative pad removes elements; here one side of each dim is cropped
    # while the other is padded.
    rng = np.random.default_rng(_seed(f"pad-negative-{mode}"))
    x = rng.random((1, 2, 4, 5)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        attrs={"mode": mode},
        initializers={"pads": np.array([0, 0, -1, 2, 0, 0, 1, -1], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_pad_all_negative_is_a_crop():
    rng = np.random.default_rng(_seed("pad-all-negative"))
    x = rng.random((1, 2, 5, 6)).astype(np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        initializers={"pads": np.array([0, 0, -1, -1, 0, 0, -1, -2], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_pad_negative_pads_dynamic_input_shape():
    # The cropped dim has no static size, so the slice end is resolved from
    # the runtime shape.
    rng = np.random.default_rng(_seed("pad-negative-dynamic"))
    x = rng.random((2, 3, 6)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Pad", ["x", "pads"], ["y"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["b", 3, "w"])],
        ["y"],
        {"pads": np.array([0, 1, -2, 0, 0, -1], dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


@pytest.mark.parametrize("mode", ["constant", "reflect"])
async def test_pad_runtime_pads(mode):
    # 'pads' is a graph input, not a constant.
    rng = np.random.default_rng(_seed(f"pad-runtime-{mode}"))
    x = rng.random((1, 2, 4, 5)).astype(np.float32)
    pads = np.array([0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64)
    model = _manual_model(
        [helper.make_node("Pad", ["x", "pads"], ["y"], mode=mode)],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 5]),
            helper.make_tensor_value_info("pads", TensorProto.INT64, [8]),
        ],
        ["y"],
    )
    await assert_parity(model, {"x": x, "pads": pads})


async def test_pad_runtime_pads_with_axes_and_value():
    rng = np.random.default_rng(_seed("pad-runtime-axes"))
    x = rng.random((1, 2, 4, 5)).astype(np.float32)
    pads = np.array([1, 2, 3, 4], dtype=np.int64)
    model = _manual_model(
        [helper.make_node("Pad", ["x", "pads", "value", "axes"], ["y"])],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 5]),
            helper.make_tensor_value_info("pads", TensorProto.INT64, [4]),
        ],
        ["y"],
        {
            "value": np.array(0.5, dtype=np.float32),
            "axes": np.array([2, 3], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x, "pads": pads})


async def test_pad_to_multiple_from_shape_arithmetic():
    # Pad the last dim up to a multiple of 4 — pad = (4 - w % 4) % 4, with w
    # read from the runtime shape (the "pad to stride" export pattern).
    rng = np.random.default_rng(_seed("pad-to-multiple"))
    x = rng.random((1, 2, 3, 6)).astype(np.float32)
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "i3"], ["w"]),
        helper.make_node("Mod", ["w", "four"], ["r"]),
        helper.make_node("Sub", ["four", "r"], ["d"]),
        helper.make_node("Mod", ["d", "four"], ["p"]),
        helper.make_node("Unsqueeze", ["p", "ax0"], ["p1"]),
        helper.make_node("Concat", ["zeros", "p1"], ["pads"], axis=0),
        helper.make_node("Pad", ["x", "pads"], ["y"]),
    ]
    model = _manual_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3, "w"])],
        ["y"],
        {
            "i3": np.array(3, dtype=np.int64),
            "four": np.array(4, dtype=np.int64),
            "ax0": np.array([0], dtype=np.int64),
            "zeros": np.zeros(7, dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


def test_pad_unknown_mode_unsupported():
    x = np.zeros((2, 3), dtype=np.float32)
    model = single_op_model(
        "Pad",
        {"x": x},
        attrs={"mode": "symmetric"},
        initializers={"pads": np.array([1, 1, 1, 1], dtype=np.int64)},
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="symmetric"):
        converter.to_coreai()


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


async def test_identity_feeding_graph_output():
    rng = np.random.default_rng(_seed("identity"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model("Identity", {"x": x})
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Cast / CastLike
# ---------------------------------------------------------------------------


async def test_cast_f32_to_f16():
    rng = np.random.default_rng(_seed("cast-f16"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model("Cast", {"x": x}, attrs={"to": TensorProto.FLOAT16})
    await assert_parity(model, {"x": x})


async def test_cast_f32_to_i32_truncates():
    x = np.array([1.7, -1.7, 0.5, -0.5, 2.0], dtype=np.float32)
    model = single_op_model("Cast", {"x": x}, attrs={"to": TensorProto.INT32})
    await assert_parity(model, {"x": x})


async def test_cast_i32_to_bool():
    x = np.array([0, 1, -2, 0, 7], dtype=np.int32)
    model = single_op_model("Cast", {"x": x}, attrs={"to": TensorProto.BOOL})
    await assert_parity(model, {"x": x})


async def test_cast_bool_to_f32():
    x = np.array([True, False, True], dtype=np.bool_)
    model = single_op_model("Cast", {"x": x}, attrs={"to": TensorProto.FLOAT})
    await assert_parity(model, {"x": x})


async def test_cast_like_f32_to_f16():
    rng = np.random.default_rng(_seed("castlike"))
    x = rng.random((2, 3)).astype(np.float32)
    model = single_op_model(
        "CastLike",
        {"x": x},
        initializers={"target": np.zeros((1,), dtype=np.float16)},
    )
    await assert_parity(model, {"x": x})


def _cast_round_trip_model(
    via: int, *, between: str | None = None, back_to: int = TensorProto.FLOAT
) -> onnx.ModelProto:
    """Relu -> Cast(via) [-> between] -> Cast(back_to) -> Add(back, back).

    The surrounding ops matter: a program that is nothing but casts is a
    separate degenerate case for the cpu_only backend.
    """
    nodes = [
        helper.make_node("Relu", ["x"], ["r"]),
        helper.make_node("Cast", ["r"], ["narrow"], to=via),
    ]
    last = "narrow"
    if between == "Reshape":
        nodes.append(helper.make_node("Reshape", [last, "shape"], ["moved"]))
        last = "moved"
    elif between == "Transpose":
        nodes.append(helper.make_node("Transpose", [last], ["moved"], perm=[1, 0]))
        last = "moved"
    nodes.append(helper.make_node("Cast", [last], ["back"], to=back_to))
    nodes.append(helper.make_node("Add", ["back", "back"], ["y"]))
    out_shape = {None: [2, 4], "Reshape": [4, 2], "Transpose": [4, 2]}[between]
    graph = helper.make_graph(
        nodes,
        "cast_round_trip",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", back_to, out_shape)],
        initializer=[
            onnx.numpy_helper.from_array(np.array([4, 2], dtype=np.int64), "shape")
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10
    )


_ROUND_TRIP_X = np.array(
    [[-2.5, -1.5, -0.5, 0.0], [0.5, 1.5, 2.5, 100.7]], dtype=np.float32
)


@pytest.mark.parametrize(
    "via",
    [TensorProto.INT32, TensorProto.INT64, TensorProto.INT8, TensorProto.UINT8],
    ids=["int32", "int64", "int8", "uint8"],
)
@pytest.mark.parametrize("between", [None, "Reshape", "Transpose"])
async def test_cast_float_int_float_truncates(via, between):
    # x.long().float(): Core AI fuses the cast pair into a no-op, so the
    # lowering has to compute the truncation itself.
    model = _cast_round_trip_model(via, between=between)
    await assert_parity(model, {"x": _ROUND_TRIP_X})


async def test_cast_float_bool_float_binarizes():
    model = _cast_round_trip_model(TensorProto.BOOL)
    await assert_parity(model, {"x": _ROUND_TRIP_X})


async def test_cast_float_int_f16_truncates():
    model = _cast_round_trip_model(TensorProto.INT32, back_to=TensorProto.FLOAT16)
    await assert_parity(model, {"x": _ROUND_TRIP_X})


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
async def test_cast_to_bool_is_nonzero(dtype):
    x = np.array([0, 1, 2, 0, 7, 0], dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        x = np.array([0.0, -0.0, 0.25, np.nan, -3.0, 1e-30], dtype=dtype)
    model = single_op_model("Cast", {"x": x}, attrs={"to": TensorProto.BOOL})
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Shape / Size
# ---------------------------------------------------------------------------


@_skip_gpu_const_output
async def test_shape_full_with_start_attr():
    # the start attr keeps preprocess from folding the node away
    rng = np.random.default_rng(_seed("shape-full"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Shape", {"x": x}, attrs={"start": 0})
    await assert_parity(model, {"x": x})


@_skip_gpu_const_output
async def test_shape_start_end():
    rng = np.random.default_rng(_seed("shape-start-end"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Shape", {"x": x}, attrs={"start": 1, "end": 3})
    await assert_parity(model, {"x": x})


@_skip_gpu_const_output
async def test_shape_negative_end():
    rng = np.random.default_rng(_seed("shape-neg-end"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Shape", {"x": x}, attrs={"end": -1})
    await assert_parity(model, {"x": x})


async def test_shape_dynamic_dim():
    rng = np.random.default_rng(_seed("shape-dyn"))
    x = rng.random((5, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Shape", ["x"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


@_skip_gpu_const_output
async def test_size_static():
    rng = np.random.default_rng(_seed("size"))
    x = rng.random((2, 3, 4)).astype(np.float32)
    model = single_op_model("Size", {"x": x})
    await assert_parity(model, {"x": x})


async def test_size_dynamic_dim():
    rng = np.random.default_rng(_seed("size-dyn"))
    x = rng.random((5, 3)).astype(np.float32)
    model = _manual_model(
        [helper.make_node("Size", ["x"], ["out0"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# DepthToSpace / SpaceToDepth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["DCR", "CRD"])
async def test_depth_to_space(mode):
    rng = np.random.default_rng(_seed(f"d2s-{mode}"))
    x = rng.random((1, 8, 2, 3)).astype(np.float32)
    model = single_op_model(
        "DepthToSpace", {"x": x}, attrs={"blocksize": 2, "mode": mode}
    )
    await assert_parity(model, {"x": x})


async def test_space_to_depth():
    rng = np.random.default_rng(_seed("s2d"))
    x = rng.random((1, 2, 4, 6)).astype(np.float32)
    model = single_op_model("SpaceToDepth", {"x": x}, attrs={"blocksize": 2})
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Trilu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("upper", [0, 1])
async def test_trilu_default_k(upper):
    rng = np.random.default_rng(_seed(f"trilu-{upper}"))
    x = rng.random((4, 5)).astype(np.float32)
    model = single_op_model("Trilu", {"x": x}, attrs={"upper": upper})
    await assert_parity(model, {"x": x})


@pytest.mark.parametrize("upper", [0, 1])
@pytest.mark.parametrize("k", [1, -1])
async def test_trilu_with_k(upper, k):
    rng = np.random.default_rng(_seed(f"trilu-k-{upper}-{k}"))
    x = rng.random((4, 4)).astype(np.float32)
    model = single_op_model(
        "Trilu",
        {"x": x},
        attrs={"upper": upper},
        initializers={"k": np.array(k, dtype=np.int64)},
    )
    await assert_parity(model, {"x": x})


async def test_trilu_batched():
    rng = np.random.default_rng(_seed("trilu-batch"))
    x = rng.random((2, 3, 3)).astype(np.float32)
    model = single_op_model("Trilu", {"x": x}, attrs={"upper": 1})
    await assert_parity(model, {"x": x})


def _largest_constant(program) -> int:
    biggest = 0

    def walk(op):
        nonlocal biggest
        if op.name == "coreai.constant":
            dims = list(op.results[0].type.shape)
            biggest = max(biggest, int(np.prod(dims)) if dims else 1)
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    walk(inner)

    for op in mlir_module_of(program).body.operations:
        walk(op)
    return biggest


def _trilu_program(size: int, *, optimize: bool):
    x = np.zeros((size, size), dtype=np.float32)
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(single_op_model("Trilu", {"x": x}, attrs={"upper": 1}))
    return converter.to_coreai(optimize=optimize)


def test_trilu_mask_constant_is_not_dense():
    # The keep-mask must be built from O(rows+cols) iota constants, not a
    # dense rows*cols matrix embedded in the model (4096-context causal masks
    # would otherwise add ~16.8M constant elements per Trilu node).
    biggest = _largest_constant(_trilu_program(128, optimize=False))
    assert biggest <= 256, f"largest constant has {biggest} elements"


def test_trilu_mask_stays_compact_after_optimization():
    # Core AI's rewrite would fold the iota comparison back into the dense
    # matrix; the converter's fold guard has to keep it out of what ships.
    size = 1024
    assert size * size > EXPANSION_LIMIT
    biggest = _largest_constant(_trilu_program(size, optimize=True))
    assert biggest <= 2 * size, f"largest constant has {biggest} elements"


async def test_trilu_large_mask_parity():
    # The unfolded mask is computed at inference; it must still be the mask.
    rng = np.random.default_rng(_seed("trilu-large"))
    x = rng.random((300, 300)).astype(np.float32)
    assert x.size > EXPANSION_LIMIT
    for upper in (1, 0):
        model = single_op_model("Trilu", {"x": x}, attrs={"upper": upper})
        await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Constant / ConstantOfShape
# ---------------------------------------------------------------------------


async def test_constant_value_tensor():
    rng = np.random.default_rng(_seed("constant"))
    x = rng.random((3,)).astype(np.float32)
    const = onnx.numpy_helper.from_array(
        np.array([1.0, 2.0, 3.0], dtype=np.float32), name="cval"
    )
    model = _manual_model(
        [
            helper.make_node("Constant", [], ["c"], value=const),
            helper.make_node("Add", ["x", "c"], ["out0"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


@_skip_gpu_const_output
async def test_constant_of_shape_static_int():
    # Shape-with-attrs survives preprocess, so the lowering's static path runs.
    rng = np.random.default_rng(_seed("cos-static"))
    x = rng.random((2, 3)).astype(np.float32)
    value = helper.make_tensor("v", TensorProto.INT32, [1], [5])
    model = _manual_model(
        [
            helper.make_node("Shape", ["x"], ["s"], start=0),
            helper.make_node("ConstantOfShape", ["s"], ["out0"], value=value),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


@_skip_gpu_const_output
async def test_constant_of_shape_default_value():
    rng = np.random.default_rng(_seed("cos-default"))
    x = rng.random((2, 4)).astype(np.float32)
    model = _manual_model(
        [
            helper.make_node("Shape", ["x"], ["s"], start=0),
            helper.make_node("ConstantOfShape", ["s"], ["out0"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


async def test_constant_of_shape_dynamic():
    rng = np.random.default_rng(_seed("cos-dynamic"))
    x = rng.random((3, 2)).astype(np.float32)
    value = helper.make_tensor("v", TensorProto.FLOAT, [1], [1.5])
    model = _manual_model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("ConstantOfShape", ["s"], ["out0"], value=value),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 2])],
        ["out0"],
    )
    await assert_parity(model, {"x": x})


async def test_constant_of_shape_shape_from_graph_input():
    # 'input' (the shape) is a runtime tensor (a BlockArgument): regression
    # for "'Block' object has no attribute 'name'" in the broadcast_to builder.
    shape = np.array([2, 3], dtype=np.int64)
    model = _manual_model(
        [helper.make_node("ConstantOfShape", ["s"], ["out0"])],
        [helper.make_tensor_value_info("s", TensorProto.INT64, [2])],
        ["out0"],
    )
    await assert_parity(model, {"s": shape})


# ---------------------------------------------------------------------------
# Range
# ---------------------------------------------------------------------------


@_skip_gpu_const_output
async def test_range_static_int():
    model = single_op_model(
        "Range",
        {},
        initializers={
            "start": np.array(0, dtype=np.int32),
            "limit": np.array(10, dtype=np.int32),
            "delta": np.array(2, dtype=np.int32),
        },
    )
    await assert_parity(model, {})


@_skip_gpu_const_output
async def test_range_static_float():
    model = single_op_model(
        "Range",
        {},
        initializers={
            "start": np.array(1.0, dtype=np.float32),
            "limit": np.array(2.5, dtype=np.float32),
            "delta": np.array(0.5, dtype=np.float32),
        },
    )
    await assert_parity(model, {})


async def test_range_dynamic_int():
    inputs = {
        "start": np.array(0, dtype=np.int32),
        "limit": np.array(10, dtype=np.int32),
        "delta": np.array(2, dtype=np.int32),
    }
    model = single_op_model("Range", inputs)
    await assert_parity(model, inputs)


async def test_range_dynamic_float():
    inputs = {
        "start": np.array(0.0, dtype=np.float32),
        "limit": np.array(1.0, dtype=np.float32),
        "delta": np.array(0.25, dtype=np.float32),
    }
    model = single_op_model("Range", inputs)
    await assert_parity(model, inputs)


# ---------------------------------------------------------------------------
# DepthToSpace / SpaceToDepth divisibility validation
# ---------------------------------------------------------------------------


def test_depth_to_space_channel_not_divisible():
    # C=7 is not divisible by blocksize²=4
    x = np.zeros((1, 7, 4, 4), dtype=np.float32)
    model = single_op_model(
        "DepthToSpace", {"x": x}, attrs={"blocksize": 2, "mode": "DCR"}
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="not divisible"):
        converter.to_coreai()


def test_space_to_depth_hw_not_divisible():
    # H=3 is not divisible by blocksize=2
    x = np.zeros((1, 1, 3, 4), dtype=np.float32)
    model = single_op_model("SpaceToDepth", {"x": x}, attrs={"blocksize": 2})
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="not divisible"):
        converter.to_coreai()


# ---------------------------------------------------------------------------
# Slice: empty-result parity (starts == ends on an axis)
# ---------------------------------------------------------------------------


async def test_slice_empty_result():
    x = np.arange(5, dtype=np.float32)
    model = single_op_model(
        "Slice",
        {"x": x},
        initializers={
            "starts": np.array([2], dtype=np.int64),
            "ends": np.array([2], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
        },
    )
    await assert_parity(model, {"x": x})


# ---------------------------------------------------------------------------
# Reshape allowzero=1 with a 0-size dimension
# ---------------------------------------------------------------------------


def test_reshape_allowzero_zero_dim():
    x = np.zeros((2, 3), dtype=np.float32)
    model = single_op_model(
        "Reshape",
        {"x": x},
        initializers={"shape": np.array([0, 6], dtype=np.int64)},
        attrs={"allowzero": 1},
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="allowzero"):
        converter.to_coreai()


# ---------------------------------------------------------------------------
# Pad: duplicate axes
# ---------------------------------------------------------------------------


def test_pad_duplicate_axes():
    # ONNX strict shape inference rejects duplicate axes, so build the model
    # by hand with a pre-populated (plausible) output shape to get past
    # onnx.checker.check_model inside add_onnx_model.
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    pads_init = onnx.numpy_helper.from_array(
        np.array([1, 1, 1, 1], dtype=np.int64), name="pads"
    )
    value_init = onnx.numpy_helper.from_array(
        np.array(0.0, dtype=np.float32), name="value"
    )
    axes_init = onnx.numpy_helper.from_array(
        np.array([0, 0], dtype=np.int64), name="axes"
    )
    node = helper.make_node(
        "Pad", inputs=["x", "pads", "value", "axes"], outputs=["out0"]
    )
    out_vi = helper.make_tensor_value_info("out0", TensorProto.FLOAT, [4, 3])
    graph = helper.make_graph(
        [node],
        "test_pad_dup_axes",
        [x_vi],
        [out_vi],
        initializer=[pads_init, value_init, axes_init],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10
    )
    converter = coreai_onnx.OnnxConverter()
    converter.add_onnx_model(model)
    with pytest.raises(ConversionError, match="duplicate"):
        converter.to_coreai()


async def test_split_with_omitted_optional_output():
    # ONNX allows "" placeholders in Split outputs; only requested slots bind.
    x = np.arange(6, dtype=np.float32)
    # Explicit split input
    g_split = helper.make_graph(
        [helper.make_node("Split", ["x", "s"], ["a", "", "c"], axis=0)],
        "split_omit",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [6])],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, [3]),
        ],
        initializer=[onnx.numpy_helper.from_array(np.array([1, 2, 3], np.int64), "s")],
    )
    m_split = helper.make_model(
        g_split, opset_imports=[helper.make_opsetid("", 22)], ir_version=10
    )
    a, c = await run_aimodel(m_split, {"x": x})
    np.testing.assert_array_equal(a, x[:1])
    np.testing.assert_array_equal(c, x[3:])

    # Implicit equal split (opset 17): count all output slots including "".
    g_eq = helper.make_graph(
        [helper.make_node("Split", ["x"], ["a", "", "c"], axis=0)],
        "split_omit_eq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [6])],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, [2]),
        ],
    )
    m_eq = helper.make_model(
        g_eq, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )
    a2, c2 = await run_aimodel(m_eq, {"x": x})
    np.testing.assert_array_equal(a2, x[:2])
    np.testing.assert_array_equal(c2, x[4:])


@pytest.mark.ir
def test_constant_lowering_narrows_int64_sentinels():
    from coreai_onnx._ir import InsertionPoint, Location, Module
    from coreai_onnx._lowerings._shape import replace_constant
    from coreai_onnx.converter import Context

    with Context():
        mod = Module.create()
        with InsertionPoint(mod.body):
            v1 = replace_constant(
                {},
                helper.make_node("Constant", [], ["c1"], value_int=INT64_MAX),
                Location.unknown(),
            )
            v2 = replace_constant(
                {},
                helper.make_node(
                    "Constant", [], ["c2"], value_ints=[0, INT64_MAX, INT64_MIN]
                ),
                Location.unknown(),
            )
    assert "si32" in str(v1.type)
    assert "3xsi32" in str(v2.type)
