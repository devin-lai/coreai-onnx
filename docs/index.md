# coreai-onnx

**coreai-onnx** converts ONNX models into portable Core AI `.aimodel` and
precompiled `.aimodelc` bundles for Apple silicon. It supports 143 built-in ONNX operator
lowerings, graph optimization, and numerical verification against ONNX Runtime.

Convert models exported from PyTorch and other ONNX-compatible frameworks through
the Python API, command-line interface (CLI), or Model Context Protocol (MCP)
server. Portable conversion runs on macOS, Linux and Windows. Ahead-of-time
compilation requires Xcode 27+ and the Metal Toolchain on a Mac.

[Get started](quickstart.md) · [Supported ONNX operators](coverage.md) ·
[MCP server](mcp.md) · [GitHub](https://github.com/devin-lai/coreai-onnx) ·
[PyPI](https://pypi.org/project/coreai-onnx/)

```{toctree}
:maxdepth: 2
:caption: Contents

quickstart
aot
cli
agents
mcp
coverage
custom-lowerings
repair
```
