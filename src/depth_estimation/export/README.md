# export

## Overview

Export of checkpoints for ONNX Runtime or a Triton server, which `EstimatorLoader` then loads instead of the checkpoint. Depth Anything, DPT, GLPN, Prompt Depth Anything and TIPSv2 DPT can be exported; ZoeDepth and Depth Pro cannot.

## Components

| Component | Description |
| --------- | ----------- |
| [manifest.py](./manifest.py) | `DepthExportManifest`: the record of what was exported, checked against the settings that load it. |
| [onnx/](./onnx/README.md) | `DepthExporter`: the export to ONNX. |

## Examples

```python
settings = ESTIMATOR_PRESETS.load("depth_anything/v2_small")
DepthExporter().export(settings, Path("exports/v2_small"))
exported = replace(
    settings,
    weights=WeightsSettings(name="exports/v2_small"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
estimator = EstimatorLoader.load(exported)

DepthExporter().export(settings, Path("exports/v2_small_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON))
```
