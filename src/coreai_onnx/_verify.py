# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Numerical verification of a Core AI asset against an onnxruntime reference."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import onnx
from onnx import TensorProto

from ._type_mapping import narrow_array
from .errors import CoreaiOnnxError, ModelValidationError

if TYPE_CHECKING:
    from PIL.Image import Image

_ONNX_TO_NUMPY: dict[int, np.dtype] = {
    TensorProto.FLOAT: np.dtype(np.float32),
    TensorProto.FLOAT16: np.dtype(np.float16),
    TensorProto.DOUBLE: np.dtype(np.float64),
    TensorProto.INT8: np.dtype(np.int8),
    TensorProto.INT16: np.dtype(np.int16),
    TensorProto.INT32: np.dtype(np.int32),
    TensorProto.INT64: np.dtype(np.int64),
    TensorProto.UINT8: np.dtype(np.uint8),
    TensorProto.UINT16: np.dtype(np.uint16),
    TensorProto.UINT32: np.dtype(np.uint32),
    TensorProto.UINT64: np.dtype(np.uint64),
    TensorProto.BOOL: np.dtype(np.bool_),
}


def generate_inputs(
    model: onnx.ModelProto, *, seed: int = 0, dynamic_dim_size: int = 2
) -> dict[str, np.ndarray]:
    """Seeded random feed for every graph input not shadowed by an initializer."""
    rng = np.random.default_rng(seed)
    initializer_names = {init.name for init in model.graph.initializer}
    inputs: dict[str, np.ndarray] = {}
    for vi in model.graph.input:
        if vi.name in initializer_names:
            continue
        tensor_type = vi.type.tensor_type
        dtype = _ONNX_TO_NUMPY.get(tensor_type.elem_type)
        if dtype is None:
            name = TensorProto.DataType.Name(tensor_type.elem_type)
            raise CoreaiOnnxError(
                f"cannot generate inputs for '{vi.name}': unsupported dtype {name}"
            )
        shape = tuple(
            d.dim_value if d.HasField("dim_value") else dynamic_dim_size
            for d in tensor_type.shape.dim
        )
        if dtype.kind == "f":
            arr = rng.standard_normal(shape).astype(dtype)
        elif dtype.kind == "b":
            arr = rng.integers(0, 2, size=shape).astype(dtype)
        else:
            arr = rng.integers(0, 9, size=shape).astype(dtype)
        inputs[vi.name] = arr
    return inputs


def _run_onnxruntime(
    model: onnx.ModelProto, inputs: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Build a CPU InferenceSession for *model* and run it once on *inputs*.

    Returns ``{graph_output_name: array}``. Raises ``CoreaiOnnxError`` if
    onnxruntime is not installed; any session-build or run error propagates
    unchanged (callers wrap it with the context that fits them).
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise CoreaiOnnxError(
            'onnxruntime is required - pip install "coreai-onnx[verify]"'
        ) from exc

    # Quiet onnxruntime's own C++ logger (per-session, so a consumer's global
    # ORT settings are untouched): a kernel failure is already re-raised as an
    # exception we surface cleanly, and its ERROR log line to stderr is just
    # redundant noise in front of that message.
    options = ort.SessionOptions()
    options.log_severity_level = 4  # FATAL only
    # Disable graph optimizations entirely: the reference must reflect ONNX
    # spec semantics, and ORT's rewrites have produced wrong references at
    # every level on macOS arm64 (1.26.0) - EXTENDED's com.microsoft.FusedConv
    # miscomputes non-depthwise grouped Conv, and even BASIC's constant
    # folding corrupts rf_detr's box head by O(100). Node-by-node execution
    # is slower, but the reference runs once per verification.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # Disable Arm KleidiAI SGEMM kernels: on Apple Silicon, ORT 1.24-1.26
    # miscomputes Conv through them when weights are highly sparse (pruned
    # models), independent of the optimization level. The key is silently
    # ignored by builds/platforms without KleidiAI.
    options.add_session_config_entry("mlas.disable_kleidiai", "1")
    sess = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    output_names = [o.name for o in model.graph.output]
    return dict(zip(output_names, sess.run(None, inputs), strict=True))


def validate_onnxruntime(
    model: onnx.ModelProto | str | Path,
    *,
    inputs: dict[str, np.ndarray] | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Check that *model* loads and runs on ONNX Runtime; return its outputs.

    This is the pre-conversion gate. It catches models that pass the static
    ``onnx.checker`` but fail to build an InferenceSession or error at run time
    (bad shapes, unsupported op/version combinations, out-of-range indices,
    ...). On any such failure it raises ``ModelValidationError`` so the problem
    is reported against the input model rather than surfacing later as an opaque
    conversion or runtime failure.

    A seeded random feed is generated when ``inputs`` is omitted; pass explicit
    ``inputs`` for models whose generated values would be invalid (e.g. gather
    indices). The returned ``{output_name: array}`` mapping can be reused as the
    reference for a subsequent precision check, so ONNX Runtime runs only once.
    """
    if not isinstance(model, onnx.ModelProto):
        model = onnx.load(str(model))
    if inputs is None:
        inputs = generate_inputs(model, seed=seed)
    try:
        return _run_onnxruntime(model, inputs)
    except CoreaiOnnxError:
        # onnxruntime-not-installed: a setup problem, not a model problem.
        raise
    except Exception as exc:
        raise ModelValidationError(
            "the input ONNX model failed to run on ONNX Runtime: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


@dataclass
class OutputReport:
    name: str
    max_abs_error: float
    max_rel_error: float
    psnr: float
    passed: bool
    #: Count of non-finite (NaN/Inf) values in the *reference* output. Nonzero
    #: means the input model itself produces non-finite values on the probe
    #: input - parity at those positions is checked by mask, and the error
    #: metrics describe only the finite-overlap region.
    expected_nonfinite: int = 0
    #: Whether the strict elementwise check (allclose / exact for integers)
    #: passed on its own, before any ``min_psnr`` acceptance. ``passed and not
    #: elementwise_passed`` means the output was accepted as benign accumulation
    #: noise via PSNR, not a bit-for-bit match - callers surface that distinctly.
    elementwise_passed: bool = True


@dataclass
class VerifyReport:
    outputs: list[OutputReport]
    passed: bool


# Default tolerances by output dtype. float16 machine epsilon is ~9.8e-4, so
# the fp32 defaults (1e-3/1e-4) sit at ~1 ULP and would spuriously fail any
# nontrivial fp16 computation.
_DEFAULT_RTOL = 1e-3
_DEFAULT_ATOL = 1e-4
_F16_RTOL = 1e-2
_F16_ATOL = 1e-3
_COMPARE_CHUNK_SIZE = 64 * 1024


def _comparison_chunks(*arrays: np.ndarray) -> np.nditer:
    # Bounded, paired views even for strided tensors. Flattening first can
    # silently copy an entire non-contiguous output.
    return np.nditer(
        arrays,
        flags=["external_loop", "buffered", "zerosize_ok"],
        buffersize=_COMPARE_CHUNK_SIZE,
    )


def _compare(
    name: str,
    expected: np.ndarray,
    got: np.ndarray,
    rtol: float | None,
    atol: float | None,
    min_psnr: float | None = None,
) -> OutputReport:
    # Broadcasting is useful inside a model, but must never hide an output
    # shape error during verification (including scalar vs length-one).
    if expected.shape != got.shape:
        n_expected_finite = sum(
            int(np.count_nonzero(np.isfinite(chunk)))
            for chunk in _comparison_chunks(expected)
        )
        return OutputReport(
            name=name,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            psnr=float("-inf"),
            passed=False,
            expected_nonfinite=expected.size - n_expected_finite,
            elementwise_passed=False,
        )
    if rtol is None:
        rtol = _F16_RTOL if expected.dtype == np.float16 else _DEFAULT_RTOL
    if atol is None:
        atol = _F16_ATOL if expected.dtype == np.float16 else _DEFAULT_ATOL

    is_float = expected.dtype.kind == "f"
    elementwise = nonfinite_match = True
    expected_nonfinite = n_finite = 0
    max_abs = max_rel = peak = scaled_sse = 0.0
    with np.errstate(over="ignore", under="ignore"):
        for e, g in _comparison_chunks(expected, got):
            finite = np.isfinite(e)
            expected_nonfinite += e.size - int(np.count_nonzero(finite))
            finite &= np.isfinite(g)
            if not finite.all():
                # NaNs and signed infinities must match even under min_psnr.
                # Only finite pairs contribute to the error metrics.
                if not np.array_equal(e[~finite], g[~finite], equal_nan=True):
                    nonfinite_match = elementwise = False
                e, g = e[finite], g[finite]
                if not e.size:
                    continue

            # Compare in the original dtypes before promoting the metrics.
            # In particular, adjacent int64 values may round to the same float.
            if elementwise:
                elementwise = (
                    np.allclose(g, e, rtol=rtol, atol=atol)
                    if is_float
                    else np.array_equal(g, e)
                )

            n_finite += e.size
            abs_err = np.abs(np.subtract(g, e, dtype=np.float64))
            denom = np.abs(e, dtype=np.float64)
            peak = max(peak, float(denom.max()))
            # Relative error is zero where the reference is zero.
            np.divide(abs_err, denom, out=denom, where=denom > 0)
            max_rel = max(max_rel, float(denom.max()))

            # Accumulate sum((error / max_abs)**2), rescaling earlier
            # chunks whenever the maximum grows so squaring stays in range.
            chunk_max = float(abs_err.max())
            if chunk_max > max_abs:
                scaled_sse *= (max_abs / chunk_max) ** 2
                max_abs = chunk_max
            if 0.0 < max_abs < float("inf"):
                scaled_sse += float(np.sum((abs_err / max_abs) ** 2))

    if max_abs == 0.0:
        psnr = float("inf")
    elif peak == 0.0 or max_abs == float("inf"):
        psnr = float("-inf")
    else:
        # Keep RMSE in log space so even subnormal errors cannot round to zero.
        psnr = float(
            20 * (np.log10(peak) - np.log10(max_abs))
            - 10 * np.log10(scaled_sse / n_finite)
        )
    passed = elementwise or (
        is_float and nonfinite_match and min_psnr is not None and psnr >= min_psnr
    )
    return OutputReport(
        name=name,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        psnr=psnr,
        passed=passed,
        expected_nonfinite=expected_nonfinite,
        elementwise_passed=elementwise,
    )


async def _execute_asset(
    aimodel_path: str | Path,
    inputs: dict[str, np.ndarray],
    asset_output_names: Sequence[str],
    entrypoint: str,
    compute_unit: str | None,
) -> dict[str, np.ndarray]:
    """Load the saved Core AI asset and run *entrypoint* once on *inputs*.

    This is the only step of verification that enters the native Core AI
    runtime. A program the runtime cannot execute on the selected compute unit
    can *abort the process* here (e.g. an MPSGraph ``IOSurface`` assertion on
    the GPU path) - an abort no ``try``/``except`` can catch. ``verify`` runs
    this in-process; the CLI and the long-lived MCP server run it out-of-process
    (see ``_verify_worker``) so such an abort becomes a structured
    ``precision_check_error`` instead of killing the caller.

    The feed is narrowed to Core AI's 32-bit representation (int64->int32,
    uint64->uint32, double->float32) so its dtypes match the asset's narrowed
    inputs; this reuses the conversion-side policy so the two never drift.
    Returns ``{asset_output_name: array}``.
    """
    # Some native loaders crash on a missing bundle. Surface the filesystem
    # error (including the path) before entering the runtime.
    path = Path(aimodel_path)
    path.stat()

    from coreai.authoring import AIModelAsset
    from coreai.runtime import NDArray

    options = _specialization_options(compute_unit)
    if path.suffix.lower() == ".aimodelc":
        from coreai.runtime import SpecializationOptions

        from ._aot import check_native_asset

        if not SpecializationOptions.is_supported():
            raise CoreaiOnnxError(
                "verifying a compiled .aimodelc requires macOS 27+ with the system "
                "Core AI runtime. On a supported Mac, unset USE_LOCAL_COREAI "
                "and set USE_OS_COREAI=1 before importing coreai."
            )
        check_native_asset(path)
        # With None the runtime looks for the portable source program, which
        # a compiled bundle lacks. Explicit defaults select the native loader.
        if options is None:
            options = SpecializationOptions.default()

    asset = AIModelAsset.load(path)
    # The runtime feed/output types are NDArray | Image; this feed is all
    # NDArrays and graph outputs are always tensors, hence the cast below.
    feed: dict[str, NDArray | Image] = {
        k: NDArray(narrow_array(v, context=f"input '{k}'")) for k, v in inputs.items()
    }
    async with asset.executable(options) as ai_model:
        fn = ai_model.load_function(entrypoint)
        out = await fn(feed)
        return {
            k: np.asarray(cast("NDArray", out[k]).numpy()) for k in asset_output_names
        }


_COMPUTE_UNITS = ("cpu_only", "cpu", "gpu", "ane")


def _specialization_options(compute_unit: str | None):
    """Map a compute-unit name to runtime SpecializationOptions (None: default).

    ``cpu_only`` restricts execution to the CPU (fp32 - the unit that proves
    conversion fidelity); ``cpu``/``gpu``/``ane`` set a preferred unit. GPU and
    ANE execute in float16, which changes what "matching precision" means for
    numerically sensitive models - see docs/cli.md.
    """
    if compute_unit is None:
        return None
    if compute_unit == "cpu_only":
        from coreai.runtime import SpecializationOptions

        return SpecializationOptions.cpu_only()
    if compute_unit not in _COMPUTE_UNITS:
        raise CoreaiOnnxError(
            f"unknown compute_unit '{compute_unit}' "
            f"(expected one of {', '.join(_COMPUTE_UNITS)})"
        )

    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    kinds = {
        "cpu": ComputeUnitKind.cpu,
        "gpu": ComputeUnitKind.gpu,
        "ane": ComputeUnitKind.neural_engine,
    }
    return SpecializationOptions.from_preferred_compute_unit_kind(kinds[compute_unit]())


async def verify(
    model: onnx.ModelProto | str | Path,
    aimodel_path: str | Path,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    min_psnr: float | None = None,
    seed: int = 0,
    inputs: dict[str, np.ndarray] | None = None,
    expected: dict[str, np.ndarray] | None = None,
    entrypoint: str = "main",
    output_names: Sequence[str] | None = None,
    compute_unit: str | None = None,
    isolate_execution: bool = False,
) -> VerifyReport:
    """Compare a saved .aimodel or .aimodelc against an onnxruntime reference run.

    A compiled ``.aimodelc`` must match the host architecture and support the
    requested compute settings. Verification never substitutes a portable sibling.
    For compiled assets, ``isolate_execution=True`` selects the system runtime
    unless overridden. For in-process use, set ``USE_OS_COREAI=1`` before
    importing ``coreai`` if your installation defaults to its bundled runtime.

    ``rtol``/``atol`` default per output dtype (float16: 1e-2/1e-3, otherwise
    1e-3/1e-4); pass explicit values to override. ``min_psnr`` additionally
    accepts an output that fails the elementwise tolerances but reaches the
    given PSNR (dB) - the right metric when output magnitudes span orders and
    accumulation noise makes elementwise tolerances meaningless. ``entrypoint``
    and ``output_names`` must match the values the model was converted with, if
    those were customized. ``expected`` lets a caller supply onnxruntime outputs
    already computed (keyed by graph output name) so ONNX Runtime is not re-run;
    when omitted they are computed here from ``inputs``. ``compute_unit``
    selects which units the runtime may use (``cpu_only``/``cpu``/``gpu``/
    ``ane``; default: runtime's choice). With ``isolate_execution`` the native
    runtime step runs in a child process so a runtime abort (which no
    ``try``/``except`` can catch) surfaces as a ``CoreaiOnnxError`` instead of
    killing this process; the CLI and MCP server enable it so a single bad
    model cannot take down the tool or the server.
    """
    _specialization_options(compute_unit)  # fail fast on a bad name
    if not isinstance(model, onnx.ModelProto):
        model = onnx.load(str(model))
    if inputs is None:
        inputs = generate_inputs(model, seed=seed)

    onnx_output_names = [o.name for o in model.graph.output]
    if expected is None:
        expected = _run_onnxruntime(model, inputs)

    if output_names is None:
        asset_output_names = list(onnx_output_names)
    else:
        if len(output_names) != len(onnx_output_names):
            raise CoreaiOnnxError(
                f"output_names has {len(output_names)} name(s) but the graph "
                f"has {len(onnx_output_names)} output(s)"
            )
        asset_output_names = list(output_names)

    if isolate_execution:
        from ._verify_worker import run_asset_isolated

        got = run_asset_isolated(
            aimodel_path, inputs, asset_output_names, entrypoint, compute_unit
        )
    else:
        got = await _execute_asset(
            aimodel_path, inputs, asset_output_names, entrypoint, compute_unit
        )

    # Compare against the true onnxruntime output (do NOT narrow it): the asset
    # output is already 32-bit, and _compare promotes both to float64 / compares
    # integers by value. Narrowing the reference would hide a genuinely lossy
    # 64-bit conversion behind a matching wrap and report a spurious pass.
    reports = [
        _compare(asset_name, expected[onnx_name], got[asset_name], rtol, atol, min_psnr)
        for onnx_name, asset_name in zip(
            onnx_output_names, asset_output_names, strict=True
        )
    ]
    return VerifyReport(outputs=reports, passed=all(r.passed for r in reports))
