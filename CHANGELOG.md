# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break the API.

## [Unreleased]

## [0.4.0] - 2026-12-29

### Added

- `DepthEstimator.check_image` tells from the mode and size of an image whether the model can take it.
- `DepthBackend.is_float16_supported`.
- `PromptDepth.normalized`, `.lowest` and `.extent`.

### Fixed

- ZoeDepth checkpoints with several depth ranges (`zoedepth/nyu_kitti`) chose one range for the whole mini-batch, so
  outdoor images next to indoor ones got indoor depth. The range is now chosen for each image, and results no longer
  depend on the batch size. A mini-batch holding both kinds runs the model again for each range, about twice the work.
- `estimate_images` checks every image before the first one is estimated; an unusable last image wasted the work.
- `depth-estimate` skips and reports images the model cannot take, such as sides below 32 pixels with GLPN, instead of
  stopping in the middle of a directory.
- `depth-estimate` refuses an output directory in which a result would overwrite one of the input images, such as
  `a.png` next to `A.jpg` where the file system ignores case, and images whose names differ only in case or Unicode
  form. An output directory that is a file or cannot be written to is an argument error.
- Prompt Depth Anything in bfloat16 or float16 returned NaN for every pixel when the prompt depth was nearly flat, such
  as a wall at 2.000 to 2.003 m. Its output is now scaled to meters in float32, which also makes half precision more
  accurate.
- `PromptDepth` copies its array as float32. Rotated or flipped arrays and arrays in another byte order failed inside
  PyTorch, a sensor buffer reused before the estimation changed the prompt, and float64 values that float32 cannot tell
  apart gave NaN.
- `~` in the path of an export directory is expanded, as in that of a checkpoint, when exporting and when loading.
- `examples/prompt_depth.py` keeps a dot in `OUTPUT_STEM`, and creates its directory before the model runs.

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** settings with float16 for `zoedepth` and `tipsv2_dpt` raise `ValueError`. Both overflow in float16 and
  returned NaN, TIPSv2 for every pixel; use bfloat16.
- **Breaking:** images too small or too elongated for a processor raise `ValueError` naming their size, where ZoeDepth
  raised `RuntimeError`.
- **Breaking:** `PromptDepth.from_image` refuses palette images, whose palette indices it took for depth.

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `DepthExportManifest` | `ExportedDepthModels` |
  | `export.manifest` | `export.models` |

## [0.2.0] - 2026-12-28

InferenceEngine 0.4.0, ModelDownloader 0.4.0 and LicenseKit 0.4.0 or newer are needed. Export directories
written by 0.1.0 still load, and results are the same.

### Added

- `DepthBackend.model_class`, the `transformers` class of a family, which imports only that family.
- `DepthBackend.weights`, the pinned checkpoints of a family with their origin and license. Every preset but `glpn/nyu`,
  whose published licenses contradict each other, loads such a checkpoint and verifies its files.
- `DepthEstimator.license`, the license of the weights, always set.
- `model_downloader` of `EstimatorLoader.load` and `DepthExporter.export`, whose use policy refuses weights before they
  are downloaded.

### Changed

- **Breaking:** settings are plain values, `EstimatorLoader` loads the estimator, and `execution` holds
  `inference_engine.RuntimeSettings`, which `EstimatorSettings` inherited before. In YAML files, `batch_size`, `device`,
  `precision`, `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol` move into an `execution:` section. The
  default batch size is 16 instead of 4; the presets keep theirs.
- **Breaking:** `DepthEstimator` is the one estimator of every backend, no longer an abstract class. It is a frozen
  dataclass of `settings`, `processor`, `model` and `license`, given by keyword.
- **Breaking:** `import depth_estimation` loads PyTorch and OpenCV; the models of a family are still imported only when
  one is loaded.
- **Breaking:** an unknown backend in `depth-estimate --preset` is reported as an unknown preset.
- An export of another backend or depth kind, and one made for another runtime, are refused with other messages, still
  as `ValueError`.
- Without a `model_downloader`, the Hugging Face Hub is reached with the defaults of `HubSettings` of
  [HuggingFaceAccount](https://github.com/ry-yoshida-dev/HuggingFaceAccount). `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, the
  stored login, `HF_ENDPOINT`, `HF_HUB_CACHE` and `HF_HUB_OFFLINE` work as before, but:
  - `HF_HUB_DISABLE_IMPLICIT_TOKEN` no longer keeps the token from being sent, and tokens of `HF_OIDC_RESOURCE` and
    Google Colab secrets are no longer used;
  - a token variable with whitespace inside the token raises `ValueError`;
  - `~` in the path of a local checkpoint is expanded.
- **Breaking:** `SymbolicSize`, a helper of the ONNX export, is named after what it does; exports are the same.

  | Before | Now |
  | --- | --- |
  | `SymbolicSize.kept_open(model, backend)` | `SizeCastPatcher.patched(model, backend)` |
  | `depth_estimation.backends.export.symbolic_size` | `depth_estimation.export.onnx.size_cast_patcher` |

### Removed

- **Breaking:** the names below.

| Before | Now |
| --- | --- |
| `settings.build()` | `EstimatorLoader.load(settings)` |
| `EstimatorSettings(..., batch_size=8, device=Device.CPU)` | `EstimatorSettings(..., execution=RuntimeSettings(batch_size=8, device=Device.CPU))` |
| `EstimatorSettings(..., weights_path=name)` | `EstimatorSettings(..., weights=model_downloader.WeightsSettings(name=name))` |
| `weights_path: <name>` in YAML files | `weights: {name: <name>}`, with `license`, `revision` and `is_pickle_allowed` beside it |
| `settings.batch_size`, `.device`, `.runtime` and so on | `settings.execution.batch_size`, `.device`, `.runtime` and so on |
| `EstimatorSettings.from_mapping(values)` | `dataclass_initializer.DataclassInitializer.build(EstimatorSettings, values)` |
| `PresetCatalog.load(DepthBackend.DPT, "vit_large")` | `ESTIMATOR_PRESETS.load("dpt/vit_large")` |
| `PresetCatalog.names(backend)`, `.load_file(path)` | `ESTIMATOR_PRESETS.names()`, with `<backend>/` before each name, `.load_file(path)` |
| `Device`, `Precision`, `RuntimeKind`, `OnnxAccelerator`, `OnnxRuntimeOptions`, `TritonProtocol` of `depth_estimation` | the same names of `inference_engine` |
| `DepthEstimator.BACKENDS` | None: every backend has the same estimator |
| `TransformersDepthEstimator`, `ZoeDepthEstimator`, `DepthProEstimator`, `PromptDepthAnythingEstimator` | `DepthEstimator` |
| `depth_estimation.backends.export.DepthExporter` | `depth_estimation.DepthExporter` |
| `depth_estimation.backends.export.DepthExportManifest` | `depth_estimation.export.DepthExportManifest` |
| `GraphExportSettings` given to `DepthExporter.export` | `inference_engine.OnnxExportSettings` |
| `backends.checkpoint.DepthCheckpoint`, `backends.checkpoint_config.CheckpointConfig` | `depth_estimation.loading.CheckpointLoader` |
| `backends.graph.DepthGraph`, `backends.tensor_name.DepthTensorName` | `depth_estimation.loading.DepthModel` |
| `backends.processor`, `backends.prediction` | `depth_estimation.loading` |
| `backends.export.image_axis.DepthImageAxis` | None |
| `depth_estimation.options` | `depth_estimation.backend.DepthBackend`, `depth_estimation.results.DepthKind` |
| `depth_estimation.result` | `depth_estimation.results` |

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
