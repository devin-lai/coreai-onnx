# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Target selection and packaging for ahead-of-time Core AI conversion."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from coreai.authoring import AIModelAsset, AIProgram

from ._assets import asset_metadata, check_bundle, staged_output
from ._coreai_build import CoreAIBuild, device_architecture
from .errors import AOTError, CoreaiOnnxError

PLATFORMS = ("iOS", "macOS", "visionOS")
DEFAULT_DEPLOYMENT_VERSION = "27.0"
REQUIRED_IOS_ARCHITECTURES = ("h16p", "h17p", "h18p", "h19p")
PREFERRED_COMPUTE = ("none", "gpu", "neural-engine")
_FORMAT = "coreai-onnx-aot-v1"


@dataclass(frozen=True)
class CompiledAsset:
    """One loadable, architecture-specific .aimodelc bundle."""

    platform: str
    architecture: str
    path: Path


@dataclass(frozen=True)
class AOTResult:
    """The installed artifacts. Only a distribution retains its portable source."""

    output_path: Path
    portable_path: Path | None
    assets: tuple[CompiledAsset, ...]
    min_deployment_version: str
    preferred_compute: str
    gpu_fallback_platforms: tuple[str, ...]

    def as_dict(self, *, relative: bool = False) -> dict:
        """Use relocatable paths in the manifest and caller paths in CLI/MCP results."""

        def path(p: Path) -> str:
            return p.relative_to(self.output_path).as_posix() if relative else str(p)

        return {
            "format": _FORMAT,
            "portable_path": path(self.portable_path) if self.portable_path else None,
            "min_deployment_version": self.min_deployment_version,
            "preferred_compute": self.preferred_compute,
            "gpu_fallback_platforms": list(self.gpu_fallback_platforms),
            "assets": [
                {
                    "platform": a.platform,
                    "architecture": a.architecture,
                    "path": path(a.path),
                }
                for a in self.assets
            ],
        }


def _invalid(message: str) -> AOTError:
    return AOTError(message, code="invalid_aot_target")


def _requested_targets(
    single: bool, platform: str | None, architectures: Sequence[str] | None
) -> dict[str, tuple[str, ...]]:
    """An empty architecture tuple means every target Xcode supports."""
    if isinstance(architectures, str) or (
        architectures is not None and not architectures
    ):
        raise _invalid("Pass architectures as a non-empty sequence of names.")
    requested = tuple(dict.fromkeys(architectures or ()))
    if platform is None:
        platform = "macOS" if single else "all"
        if requested:
            platform = "iOS"
    if platform == "iPadOS":
        platform = "iOS"
    if platform not in (*PLATFORMS, "all"):
        raise _invalid(
            f"Unsupported AOT platform {platform!r}. Use iOS (including iPadOS), "
            "macOS or visionOS. Use a portable .aimodel for tvOS and watchOS."
        )
    if platform == "all" and (single or requested):
        raise _invalid(
            "Select one platform for an architecture list or single .aimodelc."
        )
    if single and (len(requested) > 1 or (not requested and platform != "macOS")):
        raise _invalid(
            "A single .aimodelc needs one --architecture. "
            "Use --aot -o <directory> for multiple architectures."
        )
    if single and not requested:
        requested = (device_architecture(),)
    return dict.fromkeys(PLATFORMS if platform == "all" else (platform,), requested)


def prepare_aot(
    output: Path,
    *,
    platform: str | None,
    architectures: Sequence[str] | None,
    min_deployment_version: str | None,
    preferred_compute: str | None,
) -> AOTPlan:
    """Resolve the complete target set before validation and ONNX lowering."""
    if output.suffix.lower() == ".aimodel":
        raise _invalid(
            "Choose a distribution directory or a single .aimodelc file for AOT."
        )
    if preferred_compute is not None and preferred_compute not in PREFERRED_COMPUTE:
        raise _invalid(f"Expected preferred_compute to be one of {PREFERRED_COMPUTE}.")
    version = (
        DEFAULT_DEPLOYMENT_VERSION
        if min_deployment_version is None
        else min_deployment_version
    )
    if (
        not re.fullmatch(r"[0-9]{2,3}\.[0-9]{1,3}(?:\.[0-9]{1,3})?", version)
        or int(version.split(".")[0]) < 27
    ):
        raise _invalid("Use a minimum deployment version of 27.0 or later.")
    single = output.suffix.lower() == ".aimodelc"
    check = check_bundle if single else _check_distribution
    check(output)
    targets = _requested_targets(single, platform, architectures)
    compiler = CoreAIBuild()
    resolved = {}
    for platform, requested in targets.items():
        available = compiler.architectures(platform, version)
        required = requested or (
            REQUIRED_IOS_ARCHITECTURES if platform == "iOS" else ()
        )
        missing = sorted(set(required) - set(available))
        if not available or missing:
            raise _invalid(
                f"{platform} {version} cannot target {', '.join(missing) or 'any architecture'} "
                f"with this toolchain. Available: {', '.join(available) or 'none'}."
            )
        resolved[platform] = requested or available
    return AOTPlan(output, compiler, resolved, version, preferred_compute)


def _distribution_contents(output: Path) -> set[str]:
    """Walk the actual tree. Never resolve arbitrary paths from the manifest."""
    paths: set[str] = set()
    for entry in output.iterdir():
        if entry.name == "manifest.json":
            continue
        if entry.name in PLATFORMS and entry.is_dir() and not entry.is_symlink():
            for asset in entry.iterdir():
                check_bundle(asset)
                paths.add(asset.relative_to(output).as_posix())
        elif entry.suffix == ".aimodel":
            check_bundle(entry)
            paths.add(entry.name)
        else:
            raise OSError(f"Refusing to remove unexpected file '{entry}'.")
    return paths


def _check_distribution(output: Path) -> None:
    """Replace only an empty folder or an intact, converter-managed distribution."""
    error = OSError(
        f"Refusing to replace '{output}'. Choose a new or empty AOT output directory."
    )
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise error
    if not output.exists() or not any(output.iterdir()):
        return
    manifest = output / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise error
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        expected = {data["portable_path"], *(a["path"] for a in data["assets"])}
        if data["format"] != _FORMAT or expected != _distribution_contents(output):
            raise error
    except (ValueError, KeyError, TypeError) as exc:
        raise error from exc


def _check_compiled(path: Path, arch: str, digest: bytes) -> None:
    """A successful subprocess can still leave missing or incomplete output."""
    program = path / f"main-{arch}.mlirb"
    try:
        if any(
            p.is_symlink()
            for p in (path, program, path / "main.hash", path / "metadata.json")
        ):
            raise ValueError("linked asset")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        # Metal Toolchain 27.1 hashes compiled bytecode in main.hash.
        # Later versions copy the source digest. Preserve Apple's files.
        stored = (path / "main.hash").read_bytes()
        if stored != digest:
            with program.open("rb") as f:
                if stored != hashlib.file_digest(f, "sha256").digest():
                    raise ValueError("compiled program hash mismatch")
        valid = (
            program.is_file()
            and program.stat().st_size > 0
            and len(digest) == 32
            and isinstance(metadata, dict)
            and metadata.get("sourceHash", "").lower() == digest.hex()
        )
    except (OSError, ValueError, AttributeError):
        valid = False
    if not valid:
        raise AOTError(
            f"Missing, incomplete or mismatched {arch} output: {path.name}",
            architecture=arch,
        )


def check_native_asset(path: Path) -> None:
    """Avoid a false pass from a cached specialization with the same source hash."""
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CoreaiOnnxError(
            f"'{path}' is missing a valid metadata.json: {exc}"
        ) from exc
    if not isinstance(metadata, dict):
        raise CoreaiOnnxError(f"'{path}' has an invalid metadata.json.")
    creator = metadata.get("creatorDefinedMetadata")
    platform = (
        creator.get("coreai_onnx.platform") if isinstance(creator, dict) else None
    )
    if platform and platform != "macOS":
        raise CoreaiOnnxError(
            f"'{path}' targets {platform}. Verify the macOS bundle on this Mac."
        )
    arch = device_architecture()
    program = path / f"main-{arch}.mlirb"
    if not program.is_file() or not program.stat().st_size:
        raise CoreaiOnnxError(
            f"'{path}' has no compiled program for this Mac ({arch}). "
            "Verify a matching macOS .aimodelc or the portable .aimodel."
        )


def _tag_platform(path: Path, platform: str) -> None:
    # Shared architecture names (e.g. h17g) do not distinguish iPad and Mac.
    # Keep that information with the bundle even when copied out of its folder.
    asset = AIModelAsset.load(path)
    asset.update_metadata(
        lambda metadata: metadata.set_custom("coreai_onnx.platform", platform)
    )


@dataclass(frozen=True)
class AOTPlan:
    """Resolved build inputs shared by convert_aot, the CLI and MCP."""

    output: Path
    compiler: CoreAIBuild
    targets: dict[str, tuple[str, ...]]
    version: str
    preferred_compute: str | None

    @property
    def single(self) -> bool:
        return self.output.suffix.lower() == ".aimodelc"

    def _compile(self, source: Path, staged: Path) -> AOTResult:
        digest = (source / "main.hash").read_bytes()
        assets = []
        fallbacks = []
        for platform, architectures in self.targets.items():
            folder = source.parent / platform
            retried = self.compiler.compile(
                source,
                folder,
                platform=platform,
                architectures=architectures,
                version=self.version,
                preferred_compute=self.preferred_compute,
            )
            if retried:
                fallbacks.append(platform)
            if not self.single:
                (staged / platform).mkdir(parents=True)
            for arch in architectures:
                path = folder / f"{source.stem}.{arch}.aimodelc"
                _check_compiled(path, arch, digest)
                _tag_platform(path, platform)
                relative = Path() if self.single else Path(platform, path.name)
                path.rename(staged / relative)
                assets.append(CompiledAsset(platform, arch, self.output / relative))
        return AOTResult(
            self.output,
            None if self.single else self.output / source.name,
            tuple(assets),
            self.version,
            self.preferred_compute or "none",
            tuple(fallbacks),
        )

    @contextmanager
    def save(self, program: AIProgram, stem: str) -> Iterator[tuple[AOTResult, Path]]:
        """Publish all targets together and keep the portable source alive for parity."""
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".coreai_onnx_source_", dir=self.output.parent
        ) as tmp:
            source = Path(tmp) / f"{stem}.aimodel"
            program.save_asset(source, metadata=asset_metadata())
            name = "model.aimodelc" if self.single else "distribution"
            check = check_bundle if self.single else _check_distribution
            with staged_output(self.output, name, check) as staged:
                result = self._compile(source, staged)
                if not self.single:
                    source.rename(staged / source.name)
                    (staged / "manifest.json").write_text(
                        json.dumps(result.as_dict(relative=True), indent=2) + "\n",
                        encoding="utf-8",
                    )
            yield result, result.portable_path or source
