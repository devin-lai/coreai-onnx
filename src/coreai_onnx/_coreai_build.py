# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The only subprocess boundary for Apple's Core AI build tools."""

from __future__ import annotations

import os
import platform
import re
import shutil
import signal
import subprocess
from pathlib import Path

from .errors import AOTError

_TOOL_HINT = (
    "Use a Mac with Xcode 27+ and the Metal Toolchain "
    "(xcodebuild -downloadComponent MetalToolchain), or set COREAI_BUILD "
    "to a compatible coreai-build executable."
)


def _run(command: list[str], **details: object) -> str:
    # coreai-build emits diagnostics and progress on both streams. Neither
    # stream belongs on the CLI's JSON stdout or the server's MCP transport.
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, errors="replace", check=False
        )
    except OSError as exc:
        raise AOTError(
            f"Cannot run {command[0]}: {exc}. {_TOOL_HINT}",
            code="aot_unavailable",
            **details,
        ) from exc
    if proc.returncode:
        diagnostic = "\n".join(
            part.strip()[-2048:] for part in (proc.stdout, proc.stderr) if part.strip()
        )
        action = " ".join(command[:2])
        cause = f"exit code {proc.returncode}"
        if proc.returncode < 0:
            try:
                cause = signal.Signals(-proc.returncode).name
            except ValueError:
                cause = f"signal {-proc.returncode}"
        unavailable = command[0] == "xcrun" or "dyld[" in diagnostic
        raise AOTError(
            f"{action} failed ({cause})"
            + (f": {diagnostic}" if diagnostic else "")
            + (f" {_TOOL_HINT}" if unavailable else ""),
            code="aot_unavailable" if unavailable else "compiler_failed",
            returncode=proc.returncode,
            **details,
        )
    return proc.stdout.strip()


def _architecture(name: str) -> str:
    # visionOS targets include a device suffix, e.g. h14g.n301.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*", name):
        raise AOTError(f"Unexpected Core AI architecture name: {name!r}")
    return name


def device_architecture() -> str:
    """Ask Core AI, since arm64 and the chip marketing name are ambiguous."""
    return _architecture(
        _run(
            [
                "xcrun",
                "--sdk",
                "macosx",
                "swift",
                "-e",
                "import CoreAI; print(AIModel.deviceArchitectureName)",
            ]
        )
    )


def _find_compiler() -> str:
    if override := os.environ.get("COREAI_BUILD"):
        return override
    selected = _run(["xcrun", "--find", "coreai-build"])
    if not selected:
        raise AOTError(_TOOL_HINT, code="aot_unavailable")

    # The 27.1 component links to a CoreAIAsset symbol removed in macOS
    # 27.2. Avoid a dyld abort on every invocation when Apple has already
    # mounted exactly one component matching the host alongside that one.
    for component in Path(selected).parents:
        if not component.name.startswith("com.apple.MobileAsset.MetalToolchain-v27.1."):
            continue
        version = ".".join(platform.mac_ver()[0].split(".")[:2])
        if version.startswith("27.") and version not in ("27.0", "27.1"):
            pattern = (
                f"com.apple.MobileAsset.MetalToolchain-v{version}.*/"
                "Metal.xctoolchain/usr/bin/coreai-build"
            )
            matches = [p for p in component.parent.glob(pattern) if p.is_file()]
            if len(matches) == 1:
                return str(matches[0])
        break
    return selected


class CoreAIBuild:
    """Resolve the selected Xcode toolchain once per build, never at import."""

    def __init__(self) -> None:
        self.binary = _find_compiler()

    def architectures(self, platform: str, version: str) -> tuple[str, ...]:
        # Apple spells this option differently for list-architectures and compile.
        names = _run(
            [
                self.binary,
                "list-architectures",
                "--platform",
                platform,
                "--minimum-deployment-version",
                version,
            ],
        )
        return tuple(_architecture(name) for name in re.split(r"[,\s]+", names) if name)

    def compile(
        self,
        source: Path,
        output: Path,
        *,
        platform: str,
        architectures: tuple[str, ...],
        version: str,
        preferred_compute: str | None,
    ) -> bool:
        """Compile into a fresh private directory. Return whether GPU retry ran."""

        def run(preference: str) -> None:
            output.mkdir()
            _run(
                [
                    self.binary,
                    "compile",
                    str(source.absolute()),
                    "--platform",
                    platform,
                    "--min-deployment-version",
                    version,
                    "--preferred-compute",
                    preference,
                    "--architecture",
                    *architectures,
                    "--output",
                    str(output.absolute()),
                ],
                platform=platform,
                architectures=list(architectures),
                preferred_compute=preference,
            )

        try:
            run(preferred_compute or "none")
        except AOTError as exc:
            # A native crash of the automatic planner can be specific to
            # the choice of delegate. Respect any explicit preference.
            crashed = exc.details.get("returncode") in (
                -signal.SIGSEGV,
                -signal.SIGABRT,
            )
            if (
                preferred_compute is not None
                or not crashed
                or exc.code != "compiler_failed"
            ):
                raise
            shutil.rmtree(output)
            run("gpu")
            return True
        return False
