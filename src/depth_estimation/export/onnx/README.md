# onnx

## Overview

Export of a checkpoint to an ONNX file, or to a model repository a Triton server serves, through InferenceEngine.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DepthExporter`: loads a checkpoint and exports it. |
| [source.py](./source.py) | `DepthOnnxSource`: the model of a checkpoint, the inputs it is traced on and what is saved with it. |
| [size_cast_patcher.py](./size_cast_patcher.py) | `SizeCastPatcher`: keeps the image size of Depth Anything models open while they are traced. |
