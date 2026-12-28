# depth_estimation

## Overview

Settings, loading, estimation and result types for monocular depth estimation, and the YAML presets of every supported
model.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](./estimator.py) | `DepthEstimator`: estimates images eagerly or streamed, with mini-batching, conversion to RGB over a white background, rejection of images the model cannot take and prompt depth validation. |
| [estimator_loader.py](./estimator_loader.py) | `EstimatorLoader`: loads the estimator of its settings, from a checkpoint or an export. |
| [settings.py](./settings.py) | `EstimatorSettings`: backend, weights, depth kind and how the estimator runs. |
| [presets.py](./presets.py) | `ESTIMATOR_PRESETS`: reads the packaged presets, and YAML files of the same format. |
| [prompt.py](./prompt.py) | `PromptDepth`: validated low-resolution metric depth of one image, for Prompt Depth Anything. |
| [backend.py](./backend.py) | `DepthBackend`: the model families to choose from, with the depth kinds each can output, its pinned weights and its model class. |
| [weights/](./weights/README.md) | Pinned checkpoints of every backend, with their origin and license. |
| [results/](./results/README.md) | `DepthMap`, the `DepthKind` of its values, and the `TurboColormap` rendering it. |
| [loading/](./loading/README.md) | Checkpoints of `transformers` depth estimation models. |
| [export/](./export/README.md) | Export for ONNX Runtime and Triton. |
| [config/](./config/README.md) | YAML presets of every backend. |
| [cli/](./cli/README.md) | `depth-estimate` command writing the depth of image files and directories. |

## Examples

```python
estimator = EstimatorLoader.load(ESTIMATOR_PRESETS.load("depth_anything/v2_small"))

depth_map = estimator.estimate(image)
depth_maps = estimator.estimate_images(images)
for depth_map in estimator.iter_estimate_images(lazily_loaded_images):
    ...
```
