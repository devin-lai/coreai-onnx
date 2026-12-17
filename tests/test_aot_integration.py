# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Real Apple compiler and runtime checks, separate from the mock tool tests."""

import json
import os
import subprocess

import pytest

import coreai_onnx
from coreai_onnx._cli import main

from .helpers import COREAI_RUNTIME_MARKS, relu_model_file, requires_coreai_runtime

pytestmark = [*COREAI_RUNTIME_MARKS, requires_coreai_runtime]


@pytest.fixture
def compiler():
    if (
        not os.environ.get("COREAI_BUILD")
        and subprocess.run(
            ["xcrun", "--find", "coreai-build"], capture_output=True, check=False
        ).returncode
    ):
        pytest.skip("Install the Xcode Metal Toolchain to exercise AOT compilation")


def test_compile_all_platforms_and_run_native(tmp_path, compiler):
    source = relu_model_file(tmp_path)
    output = tmp_path / "All devices"
    result = coreai_onnx.convert_aot(source, output, entrypoint_name="predict")
    assert result.portable_path == output / "relu.aimodel"
    expected_hash = (result.portable_path / "main.hash").read_bytes()
    targets = {(a.platform, a.architecture) for a in result.assets}
    assert {"iOS", "macOS", "visionOS"} == {p for p, _ in targets}
    assert {("iOS", f"h{n}p") for n in range(16, 20)} <= targets
    for asset in result.assets:
        assert (
            asset.path
            == output / asset.platform / f"relu.{asset.architecture}.aimodelc"
        )
        metadata = json.loads((asset.path / "metadata.json").read_text())
        assert metadata["sourceHash"].lower() == expected_hash.hex()
        assert (
            metadata["creatorDefinedMetadata"]["coreai_onnx.platform"] == asset.platform
        )
        assert (asset.path / f"main-{asset.architecture}.mlirb").stat().st_size > 0

    from coreai_onnx._aot import device_architecture

    native = output / "macOS" / f"relu.{device_architecture()}.aimodelc"
    assert main(["verify", source, str(native), "--name", "predict"]) == 0
    # A cached specialization of the same graph must not hide an incompatible asset.
    foreign = output / "iOS" / "relu.h19p.aimodelc"
    assert main(["verify", source, str(foreign), "--name", "predict"]) == 1
    same_arch = output / "iOS" / native.name
    if same_arch.exists():
        assert main(["verify", source, str(same_arch), "--name", "predict"]) == 1


def test_convert_single_compiled_bundle(tmp_path, compiler, capsys):
    source = relu_model_file(tmp_path)
    output = tmp_path / "model.aimodelc"
    assert main(["convert", source, "-o", str(output), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["precision"]["passed"]
    assert result["aot"]["portable_path"] is None
    assert result["aot"]["assets"][0]["path"] == str(output)
    assert main(["verify", source, str(output)]) == 0
