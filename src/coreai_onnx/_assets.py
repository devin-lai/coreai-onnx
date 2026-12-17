# Copyright 2026 coreai-onnx contributors.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Publish a complete model or distribution in one same-filesystem rename."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


def check_bundle(path: Path) -> None:
    """Never replace an unrelated path, or follow an output symlink."""
    if not path.is_symlink():
        if not path.exists():
            return
        if (
            path.is_dir()
            and (path / "metadata.json").is_file()
            and any(p.is_file() for p in path.glob("*.mlirb"))
        ):
            return
    suffix = ".aimodelc" if path.suffix.lower() == ".aimodelc" else ".aimodel"
    raise OSError(
        f"output path '{path}' exists and is not an {suffix} bundle; "
        "refusing to replace it — choose another path or remove it first"
    )


@contextmanager
def staged_output(
    output: Path,
    name: str,
    check: Callable[[Path], None] = check_bundle,
) -> Iterator[Path]:
    """Give the compiler a private path and install it only on success.

    Check twice because compilation may take a long time. Keep the original
    accessible even if a failed install is followed by a failed rollback.
    """
    check(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=".coreai_onnx_", dir=output.parent))
    backup = workdir / "previous"
    installed = False
    try:
        staged = workdir / name
        yield staged
        check(output)
        had_previous = output.exists()
        if had_previous:
            output.rename(backup)
        try:
            staged.rename(output)
            installed = True
        except BaseException:
            if had_previous:
                try:
                    backup.rename(output)
                except OSError as exc:
                    raise OSError(
                        f"could not restore previous asset to '{output}'; "
                        f"the original bundle is preserved at '{backup}'"
                    ) from exc
            raise
    finally:
        # Preserve the backup on interruption between renames, too.
        if installed or not backup.exists():
            shutil.rmtree(workdir)


# Converter metadata shared by portable and compiled bundles.
_CONVERTER_AUTHOR = "coreai-onnx contributors"
_CONVERTER_LICENSE = "BSD-3-Clause"
_CONVERTER_REPO_URL = "https://github.com/devin-lai/coreai-onnx"


def asset_metadata():
    """Return converter metadata for a saved Core AI bundle."""
    from coreai.runtime import AIModelAssetMetadata

    from .__version__ import __version__

    metadata = AIModelAssetMetadata()
    metadata.author = _CONVERTER_AUTHOR
    metadata.license = _CONVERTER_LICENSE
    metadata.model_description = f"Converted with coreai-onnx: {_CONVERTER_REPO_URL}"
    metadata.set_custom("coreai_onnx.repository", _CONVERTER_REPO_URL)
    metadata.set_custom("coreai_onnx.license", _CONVERTER_LICENSE)
    metadata.set_custom("coreai_onnx.version", __version__)
    return metadata
