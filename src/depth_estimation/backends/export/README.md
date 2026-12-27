# export

## Overview

Export of checkpoints to an ONNX file, or to a model repository a Triton server serves, which the estimators then run instead of the PyTorch model. Depth Anything, DPT, GLPN, Prompt Depth Anything and TIPSv2 DPT can be exported; ZoeDepth and Depth Pro cannot.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DepthExporter`, which writes the graph and what loading it needs. |
| [source.py](./source.py) | `DepthExportSource`, the graph, processor and manifest of a checkpoint as `OnnxCheckpointExporter` of InferenceEngine exports them. |
| [manifest.py](./manifest.py) | `DepthExportManifest`, the record of what was exported, checked against the settings that load it. |
| [image_axis.py](./image_axis.py) | `DepthImageAxis`, the input axes whose length a graph may leave open. |
| [symbolic_size.py](./symbolic_size.py) | `SymbolicSize`, which keeps the image size of Depth Anything models open while they are traced. |

## Examples

```python
settings = PresetCatalog.load(DepthBackend.DEPTH_ANYTHING, "v2_small")
DepthExporter().export(settings, Path("exports/v2_small"))
estimator = dataclasses.replace(
    settings,
    weights_path="exports/v2_small",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
).build()

DepthExporter().export(settings, Path("exports/v2_small_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON))
```
