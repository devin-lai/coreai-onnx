<h1 align="center">coreai-onnx</h1>

<p align="center">
  <strong>Convert ONNX models to Apple Core AI and check their outputs against ONNX Runtime.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/coreai-onnx/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/coreai-onnx?label=PyPI&amp;cacheSeconds=300"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.11–3.14" src="https://img.shields.io/badge/Python-3.11--3.14-3776AB"></a>
  <a href="https://github.com/devin-lai/coreai-onnx/actions/workflows/ci.yml"><img alt="Cross-platform CI" src="https://github.com/devin-lai/coreai-onnx/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="BSD 3-Clause license" src="https://img.shields.io/badge/license-BSD--3--Clause-28766c"></a>
</p>

![Convert model.onnx to a portable model.aimodel, then optionally compile it for a device as model.aimodelc](docs/images/conversion.svg)

<p align="center">
  <a href="https://devin-lai.github.io/coreai-onnx/"><strong>Documentation</strong></a> ·
  <a href="docs/coverage.md">143 built-in operator lowerings</a> ·
  <a href="docs/aot.md#load-the-model-in-swift">Swift loader</a> ·
  <a href="docs/mcp.md">MCP server</a> ·
  <a href="https://github.com/devin-lai/coreai-onnx/releases">Releases</a>
</p>

## Convert your first model

Start with an ONNX export from PyTorch or another framework. You can create a
portable `.aimodel` on **macOS, Linux or Windows** with Python 3.11–3.14.

```bash
python -m pip install coreai-onnx
coreai-onnx inspect model.onnx
coreai-onnx convert model.onnx -o model.aimodel
```

`inspect` counts the operators in your graph and lists any missing from the
converter. If an operator is missing, you can [add a custom lowering](docs/custom-lowerings.md)
or [request support](https://github.com/devin-lai/coreai-onnx/issues/new?template=op_request.yml).

<details>
<summary><strong>Need a sample model?</strong> Create a tiny ONNX graph with Python</summary>

Run this in a fresh directory after installation, then try the `inspect` and
`convert` commands above. The graph replaces negative values with zero.

```python
import onnx

model = onnx.parser.parse_model("""
    <ir_version: 9, opset_import: ["": 18]>
    demo (float[1,4] x) => (float[1,4] y) {
        y = Relu(x)
    }
""")
onnx.save(model, "model.onnx")
```

</details>

## Choose what to ship

| Output | When to use it | Build requirements |
| --- | --- | --- |
| `model.aimodel` | A portable model for Core AI devices running OS 27+, including Apple TV and Apple Watch | macOS, Linux or Windows |
| `model.aimodelc` | One precompiled bundle for a known platform and architecture | Mac with Xcode 27+ and the Metal Toolchain |
| `build/Model/` | Compiled bundles for multiple targets, a portable fallback and a manifest | Same Mac toolchain |

**New in 1.3.0** · Compile ahead of time to reduce the work Core AI does on
first load. One command builds every target the toolchain supports for
iPhone, iPad, Mac and Apple Vision Pro.

```bash
coreai-onnx convert model.onnx --aot -o build/Model
```

Use a dedicated output directory. Each build replaces the previous distribution.
Your app can use `manifest.json` to select a bundle by **platform and architecture**,
then load the portable model if no bundle matches.

[Select target architectures](docs/aot.md#select-targets) ·
[Load the model in Swift](docs/aot.md#load-the-model-in-swift)

## Check the outputs

Install the `verify` extra to have `convert` run the source model with ONNX Runtime
before conversion. On **macOS 27+** with Core AI, it also compares the portable
model's outputs on the same inputs and reports the error for each output.

```bash
python -m pip install "coreai-onnx[verify]"
coreai-onnx verify model.onnx model.aimodel
```

For example, a MobileNetV3-Small export from torchvision (opset 18, 159 nodes)
produced this result in one run.

| Output | Max absolute error | Max relative error | PSNR | Result |
| --- | ---: | ---: | ---: | --- |
| `400` | 7.7716e-16 | 9.1514e-03 | 136.28 dB | **PASS** |

To check **compiled execution** on this Mac, build a single native bundle
and pass it directly to `verify`. This runs the compiled model without a CPU
retry. Test builds for other devices on matching hardware.

```bash
coreai-onnx convert model.onnx -o model.aimodelc
coreai-onnx verify model.onnx model.aimodelc
```

[How verification works](docs/cli.md#the-default-precision-verdict) ·
[Repair float16 inputs](docs/repair.md) ·
[Known runtime limitations](CONTRIBUTING.md#known-runtime-quirks)

## Convert in Python

```python
from pathlib import Path

import coreai_onnx

program = coreai_onnx.convert("model.onnx")
program.save_asset(Path("model.aimodel"))
```

`convert()` accepts a path or an in-memory ONNX model and returns an optimized
program. Call `await coreai_onnx.verify("model.onnx", "model.aimodel")` separately
to compare outputs. To compile for multiple devices on a Mac, use `convert_aot()`.

```python
result = coreai_onnx.convert_aot("model.onnx", "build/Model")
for asset in result.assets:
    print(asset.platform, asset.architecture, asset.path)
```

## Automate with the CLI or MCP

Every CLI command accepts `--json`. Check `result.convertible` before converting
a batch of models and use `error.code` to handle failures in a script.

```bash
coreai-onnx inspect model.onnx --json
coreai-onnx schema --json
```

For a Model Context Protocol client, install `python -m pip install "coreai-onnx[mcp]"`
and register `coreai-onnx-mcp` as a stdio server. Its four tools return the
same JSON structure as the CLI.

[CLI reference](docs/cli.md) · [MCP setup](docs/mcp.md) ·
[Agent guide](AGENTS.md) · [llms.txt](https://devin-lai.github.io/coreai-onnx/llms.txt)

## How conversion works

The converter infers tensor shapes, folds constants and fuses matching attention,
GELU and SiLU patterns. It then maps ONNX operators to Core AI operations and
optimizes the program before saving it. Use `--no-optimize` or `optimize=False`
to inspect the program before the final optimization pass.

<details>
<summary>Architecture diagram and test coverage</summary>

The diagram shows the portable conversion path. In current versions the
converter optimizes the program internally. Ahead-of-time compilation starts
from the saved portable bundle.

![Portable conversion pipeline from the Python, CLI and MCP entry points through graph rewrites, operator lowering and precision checks](docs/images/Principle.png)

GitHub CI runs lint, bytecode compilation, cross-platform tests and package
checks. Maintainers run the Apple compiler and runtime tests locally on
macOS 27+ with Xcode 27+ and the Metal Toolchain. See the
[testing guide](CONTRIBUTING.md#running-tests) for commands.

</details>

## Contribute

[Report a conversion bug](https://github.com/devin-lai/coreai-onnx/issues/new?template=bug_report.yml)
with a minimal model and the command output, or follow the
[contributor guide](CONTRIBUTING.md) to add an operator and its parity tests.

You can use coreai-onnx commercially under the [BSD 3-Clause license](LICENSE).
If you build on it, please [cite the project](CITATION.cff) and link to
[devin-lai/coreai-onnx](https://github.com/devin-lai/coreai-onnx).
