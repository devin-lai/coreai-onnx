# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Cross-platform AOT tests. No system compiler or Core AI runtime needed."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

import coreai_onnx
from coreai_onnx import _aot, _coreai_build, _service
from coreai_onnx._cli import main

from .helpers import relu_model_file

_IOS = ("h16p", "h17p", "h18p", "h19p")
_DIGEST = hashlib.sha256(b"portable").digest()


class _Program:
    def __init__(self):
        self.saves = 0

    def save_asset(self, path, **kwargs):
        self.saves += 1
        path.mkdir()
        (path / "metadata.json").write_text("{}")
        (path / "main.mlirb").write_bytes(b"portable")
        (path / "main.hash").write_bytes(_DIGEST)


class _Toolchain:
    """Respond to Apple's actual argv and copy its output layout."""

    def __init__(self):
        self.targets = {
            "iOS": ("h13g", *_IOS),
            "macOS": ("h13g", "h17g", "h17p"),
            "visionOS": ("h14g.n301", "h17g.n301a"),
        }
        self.calls = []
        self.failure = None
        self.program = _Program()

    def run(self, cmd, *, capture_output, **kwargs):
        assert capture_output
        assert not kwargs.get("shell")
        if cmd[0] == "xcrun":
            assert "AIModel.deviceArchitectureName" in cmd[-1]
            return subprocess.CompletedProcess(cmd, 0, "h17g\n", "")
        assert cmd[0] == "/Xcode Beta/coreai-build"
        platform = cmd[cmd.index("--platform") + 1]
        if cmd[1] == "list-architectures":
            assert "--minimum-deployment-version" in cmd
            return subprocess.CompletedProcess(
                cmd, 0, ", ".join(self.targets[platform]), ""
            )
        assert cmd[1] == "compile"
        source = Path(cmd[2])
        assert (source / "main.mlirb").read_bytes() == b"portable"
        folder = Path(cmd[cmd.index("--output") + 1])
        targets = cmd[cmd.index("--architecture") + 1 : cmd.index("--output")]
        self.calls.append((platform, targets, cmd))
        for arch in targets:
            if self.failure == "missing" and arch == "h19p":
                continue
            bundle = folder / f"{source.stem}.{arch}.aimodelc"
            bundle.mkdir()
            if (
                self.failure == "crash"
                or (
                    self.failure == "auto"
                    and cmd[cmd.index("--preferred-compute") + 1] == "none"
                )
            ) and arch == "h19p":
                return subprocess.CompletedProcess(
                    cmd, -6, "partial", "compiler aborted"
                )
            bytecode = arch.encode()
            (bundle / f"main-{arch}.mlirb").write_bytes(bytecode)
            digest = _DIGEST if self.failure != "mismatch" else b"?" * 32
            (bundle / "metadata.json").write_text(
                json.dumps({"sourceHash": digest.hex()})
            )
            # Both hashing policies have shipped in Xcode 27.
            stored = hashlib.sha256(bytecode).digest() if arch == "h16p" else _DIGEST
            (bundle / "main.hash").write_bytes(stored)
        return subprocess.CompletedProcess(cmd, 0, "Compiling...\n", "diagnostic")


@pytest.fixture
def toolchain(monkeypatch):
    tool = _Toolchain()
    monkeypatch.setenv("COREAI_BUILD", "/Xcode Beta/coreai-build")
    monkeypatch.setattr(_coreai_build.subprocess, "run", tool.run)
    monkeypatch.setattr(_aot, "_tag_platform", lambda *args: None)
    monkeypatch.setattr(coreai_onnx, "convert", lambda *args, **kwargs: tool.program)
    monkeypatch.setattr(_service, "optimize_program", lambda program: None)
    return tool


def _convert(model, output, capsys, *args, verify=False):
    argv = ["convert", str(model), "-o", str(output), "--no-validate", "--json", *args]
    if not verify:
        argv.append("--no-verify")
    code = main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_all_targets_are_distinct_and_manifest_is_relocatable(
    toolchain, tmp_path, capsys
):
    model = Path(relu_model_file(tmp_path)).rename(tmp_path / "my model.v1.onnx")
    out = tmp_path / "export"
    code, env = _convert(model, out, capsys, "--aot")
    assert code == 0, env
    assert toolchain.program.saves == 1
    assert len(toolchain.calls) == len(toolchain.targets)
    assert env["result"]["output_path"] == str(out)
    aot = env["result"]["aot"]
    assert aot["portable_path"] == str(out / "my model.v1.aimodel")
    assert aot["min_deployment_version"] == "27.0"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["portable_path"] == "my model.v1.aimodel"
    expected = {
        f"{platform}/my model.v1.{arch}.aimodelc"
        for platform, archs in toolchain.targets.items()
        for arch in archs
    }
    assert {a["path"] for a in manifest["assets"]} == expected
    assert {a["path"] for a in aot["assets"]} == {str(out / item) for item in expected}
    assert all((out / item).is_dir() for item in expected)
    # Rebuild with a subset. Old slices must not survive under the new manifest.
    code, env = _convert(
        model,
        out,
        capsys,
        "--aot",
        "--platform",
        "iPadOS",
        "--architecture",
        "h16p",
        "h17p",
        "--architecture",
        "h18p",
        "h19p",
        "--min-deployment-version",
        "27.2",
        "--preferred-compute",
        "gpu",
    )
    assert code == 0, env
    platform, archs, cmd = toolchain.calls[-1]
    assert platform == "iOS"
    assert archs == list(_IOS)
    assert cmd[cmd.index("--min-deployment-version") + 1] == "27.2"
    assert cmd[cmd.index("--preferred-compute") + 1] == "gpu"
    assert len(list(out.rglob("*.aimodelc"))) == 4
    assert not (out / "macOS").exists()


@pytest.mark.parametrize("target", ["h19p", None])
def test_single_compiles_exact_path_and_checks_portable_source(
    toolchain, tmp_path, capsys, monkeypatch, target
):
    out = tmp_path / "net.aimodelc"
    model = relu_model_file(tmp_path)
    checked = []

    def check(_model, path, *_args, **_kwargs):
        assert path.suffix == ".aimodel"
        assert (path / "main.mlirb").is_file()
        assert out.is_dir()
        checked.append(path)
        raise RuntimeError("precision failed")

    monkeypatch.setattr(_service, "_onnxruntime_available", lambda: True)
    monkeypatch.setattr(_service, "_coreai_runtime_available", lambda: True)
    monkeypatch.setattr(_service, "_run_precision_check", check)
    args = ["--architecture", target] if target else []
    code, env = _convert(model, out, capsys, *args, verify=True)
    assert code == 3
    assert env["error"]["code"] == "precision_check_error"
    assert len(checked) == 1
    assert not checked[0].exists()
    arch = target or "h17g"
    aot = env["result"]["aot"]
    assert aot["portable_path"] is None
    assert aot["precision_asset"] == "portable"
    assert aot["assets"] == [
        {
            "platform": "iOS" if target else "macOS",
            "architecture": arch,
            "path": str(out),
        }
    ]
    assert (out / f"main-{arch}.mlirb").read_bytes() == arch.encode()
    assert not (out / "main.mlirb").exists()
    assert set(tmp_path.iterdir()) == {Path(model), out}


@pytest.mark.parametrize("failure", ["crash", "missing", "mismatch"])
def test_failed_build_preserves_old_distribution(toolchain, tmp_path, capsys, failure):
    model = relu_model_file(tmp_path)
    out = tmp_path / "export"
    assert _convert(model, out, capsys, "--aot", "--architecture", "h16p")[0] == 0
    manifest = (out / "manifest.json").read_bytes()
    toolchain.failure = failure
    code, env = _convert(model, out, capsys, "--aot", "--platform", "iOS")
    assert code == 1
    assert env["error"]["code"] == "compiler_failed"
    if failure == "crash":
        assert "compiler aborted" in env["error"]["message"]
        assert env["error"]["details"]["returncode"] == -6
        assert env["error"]["details"]["platform"] == "iOS"
    assert (out / "manifest.json").read_bytes() == manifest
    assert (out / "iOS/relu.h16p.aimodelc/main-h16p.mlirb").exists()
    assert set(tmp_path.iterdir()) == {Path(model), out}


@pytest.mark.parametrize("entry", ["file", "symlink", "unrelated", "extra"])
def test_distributions_never_replace_unrelated_data(toolchain, tmp_path, capsys, entry):
    source = relu_model_file(tmp_path)
    out = tmp_path / "out"
    if entry == "file":
        out.write_text("keep")
    elif entry == "symlink":
        out.symlink_to(tmp_path / "missing", target_is_directory=True)
    else:
        if entry == "extra":
            assert _convert(source, out, capsys, "--aot")[0] == 0
        else:
            out.mkdir()
        (out / "notes").write_text("keep")
    code, env = _convert(source, out, capsys, "--aot")
    assert code == 1
    assert env["error"]["code"] == "io_error"
    if entry == "symlink":
        assert out.is_symlink()
    else:
        assert (out if entry == "file" else out / "notes").read_text() == "keep"


@pytest.mark.parametrize(
    ("name", "flags"),
    [
        ("out.aimodel", ["--architecture", "h19p"]),
        ("out.aimodel", ["--aot"]),
        ("out.aimodelc", ["--architecture", "h16p", "h17p"]),
        ("out.aimodelc", ["--platform", "iOS"]),
        ("out", ["--aot", "--platform", "watchOS"]),
        ("out", ["--aot", "--min-deployment-version", "26.0"]),
        ("out", ["--aot", "--platform", "macOS", "--architecture", "h19p"]),
        ("out", ["--aot", "--architecture", "../../h16p"]),
    ],
)
def test_invalid_targets_never_compile(toolchain, tmp_path, capsys, name, flags):
    out = tmp_path / name
    code, env = _convert(relu_model_file(tmp_path), out, capsys, *flags)
    assert code == 1
    assert env["error"]["code"] == "invalid_aot_target"
    assert not toolchain.calls
    assert not out.exists()


def test_missing_required_slice_is_not_silently_ignored(toolchain, tmp_path, capsys):
    toolchain.targets["iOS"] = _IOS[:-1]
    code, env = _convert(relu_model_file(tmp_path), tmp_path / "out", capsys, "--aot")
    assert code == 1
    assert env["error"]["code"] == "invalid_aot_target"
    assert "h19p" in env["error"]["message"]
    assert not toolchain.calls


def test_toolchain_is_optional_for_portable_conversion(
    toolchain, tmp_path, capsys, monkeypatch
):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("xcrun")

    monkeypatch.delenv("COREAI_BUILD")
    monkeypatch.setattr(_coreai_build.subprocess, "run", unavailable)
    model = relu_model_file(tmp_path)
    code, env = _convert(model, tmp_path / "export", capsys, "--aot")
    assert code == 1
    assert env["error"]["code"] == "aot_unavailable"
    assert "MetalToolchain" in env["error"]["message"]
    code, env = _convert(model, tmp_path / "out.aimodel", capsys)
    assert code == 0
    assert "aot" not in env["result"]


def test_compiled_failure_does_not_retry_on_cpu_only(monkeypatch):
    calls = []

    async def fail(*args, compute_unit, **kwargs):
        calls.append(compute_unit)
        raise RuntimeError("incompatible architecture")

    monkeypatch.setattr(coreai_onnx, "verify", fail)
    from coreai_onnx._cli import _build_parser

    args = _build_parser().parse_args(["verify", "model.onnx", "target.aimodelc"])
    with pytest.raises(RuntimeError, match="incompatible architecture"):
        _service._run_precision_check(None, args.aimodel, args, inputs={}, expected={})
    assert calls == [None]


@pytest.mark.parametrize("pinned", [False, True])
def test_only_retry_automatic_compiler_crash(toolchain, tmp_path, capsys, pinned):
    toolchain.failure = "auto"
    out = tmp_path / "models"
    flags = ["--preferred-compute", "none"] if pinned else []
    code, env = _convert(relu_model_file(tmp_path), out, capsys, "--aot", *flags)
    if pinned:
        assert code == 1
        assert len(toolchain.calls) == 1
        assert not out.exists()
        return
    assert code == 0
    assert [w["code"] for w in env["warnings"]] == ["aot_gpu_fallback"]
    assert env["result"]["aot"]["gpu_fallback_platforms"] == ["iOS"]
    assert json.loads((out / "manifest.json").read_text())[
        "gpu_fallback_platforms"
    ] == ["iOS"]
    assert [
        (platform, cmd[cmd.index("--preferred-compute") + 1])
        for platform, _, cmd in toolchain.calls
    ] == [("iOS", "none"), ("iOS", "gpu"), ("macOS", "none"), ("visionOS", "none")]


def test_xcode_component_selection_prefers_explicit_override(tmp_path, monkeypatch):
    def tool(version):
        binary = (
            tmp_path
            / f"com.apple.MobileAsset.MetalToolchain-v{version}.A/Metal.xctoolchain/usr/bin/coreai-build"
        )
        binary.parent.mkdir(parents=True)
        binary.touch()
        return str(binary)

    selected = tool("27.1")
    compatible = tool("27.2")
    tool("27.3")
    monkeypatch.setattr(_coreai_build, "_run", lambda cmd: selected)
    monkeypatch.setattr(_coreai_build.platform, "mac_ver", lambda: ("27.2.1", (), ""))
    monkeypatch.delenv("COREAI_BUILD", raising=False)
    assert _coreai_build.CoreAIBuild().binary == compatible
    monkeypatch.setenv("COREAI_BUILD", selected)
    assert _coreai_build.CoreAIBuild().binary == selected


def test_native_asset_requires_matching_architecture(tmp_path, monkeypatch):
    monkeypatch.setattr(_aot, "device_architecture", lambda: "h17g")
    (tmp_path / "metadata.json").write_text("{}")
    (tmp_path / "main-h19p.mlirb").write_bytes(b"other arch")
    with pytest.raises(coreai_onnx.CoreaiOnnxError, match="h17g"):
        _aot.check_native_asset(tmp_path)


def test_compiled_platform_checked_even_when_architecture_is_shared(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(_aot, "device_architecture", lambda: "h17g")
    metadata = {"creatorDefinedMetadata": {"coreai_onnx.platform": "iOS"}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "main-h17g.mlirb").write_bytes(b"tablet")
    with pytest.raises(coreai_onnx.CoreaiOnnxError, match="targets iOS"):
        _aot.check_native_asset(tmp_path)


def test_check_native_asset_handles_missing_or_malformed_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(_aot, "device_architecture", lambda: "h17g")
    with pytest.raises(coreai_onnx.CoreaiOnnxError, match=r"metadata\.json"):
        _aot.check_native_asset(tmp_path)
    (tmp_path / "metadata.json").write_text("not json")
    with pytest.raises(coreai_onnx.CoreaiOnnxError, match=r"metadata\.json"):
        _aot.check_native_asset(tmp_path)
    (tmp_path / "metadata.json").write_text('{"creatorDefinedMetadata": null}')
    with pytest.raises(coreai_onnx.CoreaiOnnxError, match="no compiled program"):
        _aot.check_native_asset(tmp_path)


def test_single_failure_preserves_previous_bundle(toolchain, tmp_path, capsys):
    source = relu_model_file(tmp_path)
    out = tmp_path / "out.aimodelc"
    rc, _ = _convert(source, out, capsys, "--architecture", "h16p")
    assert rc == 0
    toolchain.failure = "missing"
    rc, env = _convert(source, out, capsys, "--architecture", "h19p")
    assert rc == 1
    assert env["error"]["code"] == "compiler_failed"
    assert (out / "main-h16p.mlirb").read_bytes() == b"h16p"
    assert set(tmp_path.iterdir()) == {Path(source), out}


def test_human_output_groups_the_compiled_targets(toolchain, tmp_path, capsys):
    assert (
        main(
            [
                "convert",
                relu_model_file(tmp_path),
                "-o",
                str(tmp_path / "models"),
                "--aot",
                "--no-verify",
                "--no-validate",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "iOS  h13g, h16p, h17p, h18p, h19p" in out
    assert "visionOS  h14g.n301, h17g.n301a" in out
    assert "Manifest" in out
