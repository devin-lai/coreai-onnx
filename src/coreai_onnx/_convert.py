# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

import onnx
from coreai.authoring import AIProgram

from ._aot import DEFAULT_DEPLOYMENT_VERSION, AOTResult, prepare_aot
from .converter import OnnxConverter


def convert(
    model: onnx.ModelProto | str | Path,
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    entrypoint_name: str = "main",
    repair: bool = False,
    optimize: bool = True,
) -> AIProgram:
    """Convert an ONNX model to a Core AI AIProgram.

    The returned program is already optimized (Core AI's pre-compilation
    rewrite has run); call .save_asset(path) on it to produce a .aimodel
    bundle. Pass ``optimize=False`` to keep the IR as the lowerings emitted
    it.

    With ``repair=True``, known-safe rewrites for documented Core AI runtime
    limitations are applied first (e.g. float16 programs are promoted to
    float32); each applied repair is reported via ``warnings.warn``. The
    rewrites are semantics-preserving — verify the result against ONNX Runtime
    (``verify``) to confirm parity.
    """
    if repair:
        from ._repair import apply_repairs

        if isinstance(model, str | Path):
            model = onnx.load(str(model))
        model, records = apply_repairs(model)
        for record in records:
            warnings.warn(f"coreai-onnx applied repair: {record.summary}", stacklevel=2)

    converter = OnnxConverter()
    converter.add_onnx_model(
        model,
        input_names=input_names,
        output_names=output_names,
        entrypoint_name=entrypoint_name,
    )
    return converter.to_coreai(optimize=optimize)


def convert_aot(
    model: onnx.ModelProto | str | Path,
    output: str | Path,
    *,
    platform: str | None = None,
    architectures: Sequence[str] | None = None,
    min_deployment_version: str = DEFAULT_DEPLOYMENT_VERSION,
    preferred_compute: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    entrypoint_name: str = "main",
    repair: bool = False,
    optimize: bool = True,
) -> AOTResult:
    """Convert once and compile with Xcode's Metal Toolchain on a Mac.

    A directory receives the portable model, a manifest and native assets
    for every supported iOS/iPadOS, macOS and visionOS architecture. Select
    a platform or specific architectures (default platform for a list: iOS).
    An output ending in .aimodelc writes only one native bundle, targeting
    this Mac when no platform or architecture is supplied.

    If an automatic build crashes, retry that platform preferring GPU.
    Pass an explicit preferred_compute (including "none") to disable retries.
    As with convert(), call verify() separately for numerical comparisons.
    """
    plan = prepare_aot(
        Path(output),
        platform=platform,
        architectures=architectures,
        min_deployment_version=min_deployment_version,
        preferred_compute=preferred_compute,
    )
    program = convert(
        model,
        input_names=input_names,
        output_names=output_names,
        entrypoint_name=entrypoint_name,
        repair=repair,
        optimize=optimize,
    )
    stem = Path(model).stem if isinstance(model, str | Path) else "model"
    with plan.save(program, stem) as (result, _):
        return result
