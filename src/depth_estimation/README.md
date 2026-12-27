# depth_estimation

## Overview

Model-independent interface, settings and result types for monocular depth estimation, the YAML presets of every
supported model, and the backends implementing the interface.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](./estimator.py) | `DepthEstimator`: base estimating images eagerly or streamed, with mini-batching, conversion to RGB over a white background, rejection of high bit depths and prompt depth validation. |
| [prompt.py](./prompt.py) | `PromptDepth`: validated low-resolution metric depth of one image, for Prompt Depth Anything. |
| [settings/](./settings/README.md) | `EstimatorSettings` with `from_mapping` and `build()`, and `PresetCatalog` loading packaged presets and YAML files. |
| [options/](./options/README.md) | `DepthBackend`, `DepthKind`, `Device`, `Precision` and `RuntimeKind`: options composing `EstimatorSettings`. |
| [result/](./result/README.md) | `DepthMap` and the `TurboColormap` rendering it. |
| [backends/](./backends/README.md) | Estimators of every family, on `transformers` depth estimation models, and their export to ONNX Runtime and Triton. |
| [config/](./config/README.md) | YAML presets of every backend, loaded by `PresetCatalog`. |
| [cli/](./cli/README.md) | `depth-estimate` command writing the depth of image files and directories. |

## Examples

```python
estimator = PresetCatalog.load(DepthBackend.DEPTH_ANYTHING, "v2_small").build()

depth_map = estimator.estimate(image)
depth_maps = estimator.estimate_images(images)
for depth_map in estimator.iter_estimate_images(lazily_loaded_images):
    ...
```
