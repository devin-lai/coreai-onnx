# Quickstart

## Installation

```bash
pip install coreai-onnx
```

To enable numerical verification against ONNX Runtime (requires `onnxruntime`):

```bash
pip install "coreai-onnx[verify]"
```

## Convert a model

```python
from pathlib import Path

import coreai_onnx

program = coreai_onnx.convert("model.onnx", input_names=["x"], output_names=["y"])
program.save_asset(Path("model.aimodel"))
```

That is the entire API for the common case. `convert()` accepts either a path string or
an `onnx.ModelProto` loaded in memory.

`convert()` and `OnnxConverter.to_coreai()` optimize the program before returning
it. Call `save_asset()` directly; coreai-core 1.0.0b3 removed the separate
`AIProgram.optimize()` method. Pass `optimize=False` to inspect the IR before
optimization.

## Compile ahead of time on a Mac

With Xcode 27+ and the Metal Toolchain, build every supported target for
iPhone, iPad, Mac and Apple Vision Pro in a single conversion.

```python
build = coreai_onnx.convert_aot("model.onnx", "build/Model")
for asset in build.assets:
    print(asset.platform, asset.architecture, asset.path)
```

The [AOT deployment guide](aot.md) shows how to select specific architectures,
load the right bundle on the device and use the portable fallback.

## CLI examples

**Inspect coverage before converting:**

```bash
coreai-onnx inspect model.onnx
```

**Convert to `.aimodel`:**

```bash
coreai-onnx convert model.onnx -o model.aimodel
```

**Verify numerical parity against ONNX Runtime:**

```bash
coreai-onnx verify model.onnx model.aimodel
```

## Attention fusion

Raw scaled-dot-product attention chains (`MatMul → scale → Softmax → MatMul`,
as exported by PyTorch, YOLO, BERT, etc.) crash the on-device GPU compiler —
the symptom is Xcode's Performance report aborting with
`MPSGraphExecutable: "MLIR pass manager failed"`. The converter therefore
fuses these chains automatically into the same `scaled_dot_product_attention`
composite op that `coreai-torch` emits, which the OS compilers replace with
their fused attention kernel. The rewrite is numerically equivalent; chains
that do not match the conservative pattern (dynamic shapes, masked softmax on
a non-final axis, multi-consumer intermediates, …) are left untouched and
convert exactly as before.

You can also instantiate the composite directly from a custom ONNX graph with
a `coreai::ScaledDotProductAttention` node — `query [.., L, E]`,
`key [.., S, E]`, `value [.., S, E]` inputs (rank 3 or 4), an optional float
additive mask, and a float `scale` attribute (default `E**-0.5`).

## Runtime note

**Portable conversion** works on macOS, Linux and Windows. **Execution** requires
a Core AI device running OS 27 or later. The CLI skips the automatic precision
check off macOS 27+. A standalone `verify` request on an unsupported host
returns `platform_unsupported`.

## Next steps

- [Supported ops](coverage.md) — 143 built-in op lowerings supported today
- [CLI reference](cli.md) — all subcommands and exit codes
- [Custom lowerings](custom-lowerings.md) — extend coverage for your own ops
