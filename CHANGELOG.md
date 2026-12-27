# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break the API.

## [Unreleased]

### Added

- `EstimatorSettings.checkpoint_loader()`, the `TransformersLoader` of
  [ModelLoader](https://github.com/ry-yoshida-dev/ModelLoader) that reads the configuration, image processor and
  safetensors weights of `weights_path`.

### Changed

- **Breaking:** how an estimator runs is in a section of its own, `execution`, which is the `RuntimeSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.4.0, also importable from the package:
  `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol` move there, in YAML
  files and Hydra overrides too (`estimator.device` is `estimator.execution.device`). `EstimatorSettings(device=...)` is
  `EstimatorSettings(execution=RuntimeSettings(device=...))`. The presets keep their batch sizes; settings that give
  none run 16 images per forward pass instead of 4, as `depth-estimate --weights` does without `--batch-size`.
- The Hugging Face Hub is reached with the defaults of `HubSettings` of
  [HuggingFaceAccount](https://github.com/ry-yoshida-dev/HuggingFaceAccount). `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, the
  stored login, `HF_ENDPOINT`, `HF_HUB_CACHE` and `HF_HUB_OFFLINE` work as before, but:
  - `HF_HUB_DISABLE_IMPLICIT_TOKEN` no longer keeps the token from being sent, and tokens of `HF_OIDC_RESOURCE` and
    Google Colab secrets are no longer used;
  - a token variable with whitespace inside the token raises `ValueError`;
  - `~` in the `weights_path` of a local checkpoint is expanded.
- **Breaking:** `depth_estimation.backends.checkpoint_config.CheckpointConfig.read` takes a `TransformersLoader` instead
  of the weights path.

- **Breaking:** `DepthExporter.export` takes the `OnnxExportSettings` of InferenceEngine 0.3.0, the new name of
  `GraphExportSettings`. Exports made before still load.

### Removed

- **Breaking:** `depth_estimation.backends.checkpoint.DepthCheckpoint`; use `EstimatorSettings.checkpoint_loader()`.

## [0.1.0] - 2026-12-27

### Added

- `depth_estimation.backends.export.DepthExporter().export(settings, directory, export_settings=None)` exports Depth
  Anything, DPT, GLPN, Prompt Depth Anything and TIPSv2 DPT checkpoints with a dynamic batch size, for ONNX Runtime or,
  with `GraphExportSettings(runtime=RuntimeKind.TRITON)`, for a Triton server. ZoeDepth and Depth Pro are refused.
- `EstimatorSettings.runtime`, `onnx_runtime`, `triton_url` and `triton_protocol`: with `runtime` `onnx` or `triton`,
  `weights_path` is an export directory. Presets and YAML files take them too, and `RuntimeKind`, `OnnxAccelerator`,
  `OnnxRuntimeOptions` and `TritonProtocol` are importable from `depth_estimation`.
- `depth-estimate --runtime`, the framework that runs `--weights`.
- The extras `onnx`, for exporting and ONNX Runtime, and `triton`, for the Triton client.

### Fixed

- Palette images whose palette itself holds alpha, such as those of `Image.quantize` on an RGBA image, are composited
  over white; the colors under their transparent pixels showed.

### Changed

- The command line reads images with the `ImageIterator` of
  [ImageContainer](https://github.com/ry-yoshida-dev/ImageContainer), and estimators convert images to RGB with its
  `PILImageContainer`. ImageContainer brings OpenCV; importing `depth_estimation` still loads neither it nor PyTorch.
- `EstimatorSettings` inherits `inference_engine.RuntimeSettings`. The fields that existed keep their names, defaults
  and results.
- A Depth Pro checkpoint without its field of view head is refused before its weights are loaded.
- `Device`, `Precision` and the PyTorch runtime are those of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.2.0.
- Presets and YAML files are read through [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) and
  [DataclassInitializer](https://github.com/ry-yoshida-dev/DataclassInitializer). Preset names, the YAML layout,
  `EstimatorSettings.from_mapping` and `PresetCatalog.names`, `load` and `load_file` stay, and valid values build the
  same settings.
- **Breaking:** `from_mapping` and `load_file` raise other errors for malformed values, as the last table lists.
  `depth-estimate --config` still reports them as argument errors, and now also a file that is not YAML.
- High bit depths are rejected with another message, still as `ValueError`.

### Removed

- **Breaking:** the modules below. Everything exported by `depth_estimation`, `depth_estimation.options`,
  `depth_estimation.result` and `depth_estimation.cli` keeps its name, and so does all of `depth_estimation.settings`
  except `ConfigValues`.

| Before | Now |
| --- | --- |
| `depth_estimation.runtime.TorchRuntime(settings)` | `inference_engine.TorchRuntime(settings.device, settings.precision)` |
| `depth_estimation.options.device`, `.precision` | `from depth_estimation import Device, Precision` |
| `depth_estimation.rgb_conversion.RgbConversion.convert(image)` | `image_container.PILImageContainer.from_pil(image, high_bit_depth=HighBitDepth.RAISE).value` |
| `depth_estimation.cli.image_files.ImageFiles.find(paths, is_recursive)` | `image_container.ImageIterator.find_paths(paths, is_recursive=...)` |
| `depth_estimation.cli.image_files.ImageFiles.load(path)` | `image_container.PILImageContainer.from_path(path).value` |
| `depth_estimation.cli.image_file_stream.ImageFileStream(paths, warnings)` | `image_container.ImageIterator(..., is_unreadable_skipped=True, warnings=warnings)` |
| `depth_estimation.settings.ConfigValues` | `dataclass_initializer.DataclassInitializer.build(SettingsClass, values)` |
| `PresetCatalog.PACKAGE`, `.PRESET_DIRECTORY`, `.PRESET_SUFFIX`, `.SECTION` | `package`, `directory`, `SUFFIX` and `section` of `PresetCatalog.PRESETS` |
| `depth_estimation.backends.core` | `depth_estimation.backends.transformers` |
| `depth_estimation.backends.depth_processor` | `depth_estimation.backends.processor` |
| `depth_estimation.settings.core` | `depth_estimation.settings.estimator` |
| `depth_estimation.options.depth_kind` | `depth_estimation.options.kind` |
| `depth_estimation.result.depth_map` | `depth_estimation.result.map` |
| `depth_estimation.prompt_depth` | `depth_estimation.prompt` |

| Malformed value | Error before | Error now |
| --- | --- | --- |
| Missing or unknown key | `KeyError` | `ValueError` |
| `weights_path: 1` | `TypeError` | `AttributeError` |
| `backend: 1`, `backend: null` | `ValueError` | `AttributeError` |
| `device: null`, `precision: null` | `ValueError` | `TypeError` |
| `batch_size: true` | `TypeError` | None: accepted as 1 |
