# backends

## Overview

Concrete `DepthEstimator` implementations on `transformers` depth estimation models, run by PyTorch or, exported, by ONNX Runtime or Triton. Each backend module is imported only when `EstimatorSettings.build()` requests it.

## Components

| Component | Description |
| --------- | ----------- |
| [transformers.py](./transformers.py) | `TransformersDepthEstimator`: the shared implementation, used as is by Depth Anything, DPT, GLPN and TIPSv2 DPT. |
| [zoedepth.py](./zoedepth.py) | `ZoeDepthEstimator`: cuts the padding added by the ZoeDepth processor from its output. |
| [depth_pro.py](./depth_pro.py) | `DepthProEstimator`: reports the camera estimate. |
| [prompt_depth_anything.py](./prompt_depth_anything.py) | `PromptDepthAnythingEstimator`: feeds each image's prompt depth to the model. |
| [export/](./export/README.md) | Export of a checkpoint for ONNX Runtime or Triton. |
| [graph.py](./graph.py) | `DepthGraph`: a model reduced to named tensors, which PyTorch runs and the export writes. |
| [tensor_name.py](./tensor_name.py) | `DepthTensorName`: names of the graph inputs and outputs. |
| [checkpoint.py](./checkpoint.py) | `DepthCheckpoint`: loads the image processor and the model of a checkpoint. |
| [checkpoint_config.py](./checkpoint_config.py) | `CheckpointConfig`: checks a checkpoint's `config.json` against the settings without loading its weights. |
| [processor.py](./processor.py) | `DepthProcessor`: protocol of the image processor methods the estimators and the exporter use. |
| [prediction.py](./prediction.py) | `Prediction`: one image's entry in the post-processed output. |
