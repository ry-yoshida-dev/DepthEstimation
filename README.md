# DepthEstimation

## Overview

`depth_estimation` puts publicly available monocular depth models behind one interface, so models are swapped and
compared by changing configuration only. A `DepthEstimator` is built from YAML presets and returns a `DepthMap` at the
size of the source image, stating whether its values are metric (meters) or relative inverse depth. Models run on
PyTorch, or, [exported](src/depth_estimation/export/README.md), on ONNX Runtime or a Triton server.

| Backend | Models | Depth kind | Output beyond depth | Presets |
| ------- | ------ | ---------- | ------------------- | ------- |
| `depth_anything` | Depth Anything, Depth Anything V2, Distill-Any-Depth | relative, or metric by checkpoint | - | `v1_*`, `v2_*`, `v2_metric_indoor_*`, `v2_metric_outdoor_*`, `distill_*` |
| `dpt` | DPT, MiDaS 3.1 | relative | - | `vit_large`, `beit_*`, `swinv2_*` |
| `zoedepth` | ZoeDepth | metric | - | `nyu`, `kitti`, `nyu_kitti` |
| `depth_pro` | Apple Depth Pro | metric | Field of view, focal length | `base` |
| `glpn` | GLPN | metric | - | `nyu` |
| `prompt_depth_anything` | Prompt Depth Anything | metric, needs a `PromptDepth` per image | - | `small`, `small_transparent`, `large` |
| `tipsv2_dpt` | TIPSv2 with a DPT head | metric | - | `b14`, `l14`, `g14` |

**Licenses differ per checkpoint, and several forbid commercial use**; see [config/](src/depth_estimation/config/README.md)
before using a preset in a product.

## Installation

```bash
pip install .
# ONNX export and ONNX Runtime: .[onnx]; Triton client: .[triton]
```

## Usage

```python
from PIL import Image

from depth_estimation import ESTIMATOR_PRESETS, DepthMap, EstimatorLoader

estimator = EstimatorLoader.load(ESTIMATOR_PRESETS.load("depth_anything/v2_metric_indoor_small"))

depth_map: DepthMap = estimator.estimate(Image.open("room.jpg"))
print(depth_map.kind, depth_map.values.min(), depth_map.values.max())
depth_map.to_colored_image().save("room_depth.png")
```

Depth Pro also estimates the camera:

```python
depth_map = EstimatorLoader.load(ESTIMATOR_PRESETS.load("depth_pro/base")).estimate(image)
print(depth_map.values.mean(), depth_map.focal_length_pixels, depth_map.field_of_view_degrees)
```

Prompt Depth Anything takes its metric scale from a low-resolution depth image, e.g. from a phone LiDAR:

```python
from depth_estimation import PromptDepth

prompt_depth = PromptDepth.from_image(Image.open("arkit_depth.png"), meters_per_unit=0.001)
estimator = EstimatorLoader.load(ESTIMATOR_PRESETS.load("prompt_depth_anything/small"))
depth_map = estimator.estimate(image, prompt_depth)
```

Refuse weights a commercial product may not use, before they are downloaded; `estimator.license` is the license of the
loaded weights:

```python
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=True,
)
downloader = ModelDownloader(use_policy=UsePolicy(intended_use=use))
estimator = EstimatorLoader.load(ESTIMATOR_PRESETS.load("tipsv2_dpt/b14"), downloader)
```

Export a checkpoint, and run the export with ONNX Runtime; every backend except `zoedepth` and `depth_pro` can be
exported:

```python
from dataclasses import replace
from pathlib import Path

from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings

from depth_estimation import DepthExporter

settings = ESTIMATOR_PRESETS.load("depth_anything/v2_small")
DepthExporter().export(settings, Path("exports/v2_small"))
exported = replace(
    settings,
    weights=WeightsSettings(name="exports/v2_small"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
estimator = EstimatorLoader.load(exported)
```

Pass `OnnxExportSettings(runtime=RuntimeKind.TRITON)` of
[InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) to `export` for a Triton model repository, and
set `runtime` of `execution` to `TRITON` and its `triton_url` to the server. Its `onnx_runtime` holds the accelerator
of ONNX Runtime and its options.

From the command line, each image gets `<stem>.npy` with its raw values and `<stem>.png` with a colored rendering:

```bash
depth-estimate --list-presets
depth-estimate images/ --preset depth_anything/v2_small --output-directory depth/
depth-estimate images/ --weights exports/v2_small --backend depth_anything --depth-kind relative_inverse \
    --runtime onnx --output-directory depth/
```
