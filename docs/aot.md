# Deploy Core AI models with ahead-of-time compilation

Ahead-of-time (AOT) compilation on a Mac reduces the work Core AI does the
first time a device loads your model. Keep the portable `.aimodel` so devices
without a compatible `.aimodelc` can still load the model.

## Build a distribution

Use a Mac with Xcode 27+ and the Metal Toolchain. Install the component with
`xcodebuild -downloadComponent MetalToolchain` if needed. Set `COREAI_BUILD` to
the path of a compatible `coreai-build` executable to override `xcrun` lookup.
When Xcode selects the older 27.1 Metal component and a single compatible
component for this macOS version is mounted alongside it, the converter uses
the matching component. This selection is local to the build.

```bash
coreai-onnx convert model.onnx --aot -o build/Model
```

Use a dedicated output folder. By default the converter builds every
architecture the toolchain supports for iOS (including iPadOS), macOS and
visionOS. The input filename supplies the model name. An in-memory ONNX
model uses the name `model`. The converter stages the entire build before
replacing an existing distribution. Rebuilding with a smaller target list
removes the previous targets from that directory.

```text
build/Model/
  manifest.json
  model.aimodel
  iOS/model.<arch>.aimodelc
  macOS/model.<arch>.aimodelc
  visionOS/model.<arch>.aimodelc
```

`manifest.json` lists the platform, architecture and relative path of each
compiled bundle. Keep each bundle intact when copying or downloading it.
For large models, ship the portable bundle and download just the matching
compiled bundle. Match **both platform and architecture** because the same
architecture name can appear under multiple platforms.

## Select targets

`--platform iOS` covers iPhone and iPad. Its alias `--platform iPadOS` also
writes to `iOS/`. Omit `--architecture` to include all supported iPad models.
To limit the build to four architectures, use the CLI or Python.

```bash
coreai-onnx convert model.onnx --aot -o build/Phones \
    --platform iOS --architecture h16p h17p h18p h19p
```

```python
import coreai_onnx

result = coreai_onnx.convert_aot(
    "model.onnx",
    "build/Phones",
    platform="iOS",
    architectures=["h16p", "h17p", "h18p", "h19p"],
)
print(result.portable_path)
for asset in result.assets:
    print(asset.platform, asset.architecture, asset.path)
```

The minimum deployment version defaults to `27.0`. If you raise it with
`--min-deployment-version`, serve compiled bundles only to devices running that
version or later.

By default Apple chooses the compute units. If the compiler aborts or
segfaults, the converter discards that platform's partial results and tries
once more with a GPU preference. The manifest and Python result record
`gpu_fallback_platforms`. The CLI and MCP also report `aot_gpu_fallback`.
Pass `--preferred-compute none`, `gpu` or `neural-engine` to pin the preference
and disable the retry. A preference does not guarantee placement on a
particular compute unit. `--compute-unit` affects precision checks only.

## Load the model in Swift

Copy the `Model` folder into your app's resources, preserving its subdirectories.
Unwrap the URL from `Bundle.main.url(forResource: "Model", withExtension: nil)`
and pass it to `loadModel(from:)`. For a different input filename, replace
`model` in both asset names.

```swift
#if canImport(CoreAI)
import CoreAI
import Foundation

@available(iOS 27, macOS 27, visionOS 27, tvOS 27, watchOS 27, *)
func loadModel(from folder: URL) async throws -> AIModel {
    let platform: String?
    #if os(iOS) && !targetEnvironment(macCatalyst)
    platform = "iOS"
    #elseif os(macOS)
    platform = "macOS"
    #elseif os(visionOS)
    platform = "visionOS"
    #else
    platform = nil
    #endif

    if let platform {
        let name = "model.\(AIModel.deviceArchitectureName).aimodelc"
        let url = folder.appending(path: platform).appending(path: name)
        if FileManager.default.fileExists(atPath: url.path()),
           let model = try? await AIModel(contentsOf: url) {
            return model
        }
    }
    try Task.checkCancellation()
    return try await AIModel(contentsOf: folder.appending(path: "model.aimodel"))
}
#endif
```

[Apple’s compilation guide](https://developer.apple.com/documentation/coreai/compiling-core-ai-models-ahead-of-time)
limits AOT to Apple Intelligence-capable iPhone, iPad, Mac and Apple Vision Pro
devices. On tvOS and watchOS the loader uses the portable model directly.
It also falls back if the compiled bundle is missing or Core AI rejects it.
Guard calls with `#if canImport(CoreAI)` when building for simulator SDKs that
omit the framework.

## Build and verify a single bundle

An output ending in `.aimodelc` writes only one bundle, without a portable
fallback or manifest. Use it when you know the target architecture.

```bash
coreai-onnx convert model.onnx -o phone.aimodelc --platform iOS --architecture h19p
```

The CLI checks precision against the portable model, even for single-bundle
output. The Python API leaves verification to the caller. To test a compiled
bundle on this Mac, omit the target flags and run [`verify`](cli.md)
with ONNX Runtime installed. Automatic host selection and compiled verification
use `xcrun swift` and the macOS 27+ SDK to read `AIModel.deviceArchitectureName`.

```bash
coreai-onnx convert model.onnx -o model.aimodelc
coreai-onnx verify model.onnx model.aimodelc
```

The compiled verifier runs the specified bundle with its compute settings.
It never falls back to a portable sibling or retries on CPU. For Python, use
`await coreai_onnx.verify("model.onnx", "model.aimodelc", isolate_execution=True)`
to run in a separate process using the system Core AI runtime. To use the
system runtime in-process, set `USE_OS_COREAI=1` before importing Core AI.

Test iOS, iPadOS and visionOS bundles on matching devices.
