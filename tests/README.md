# tests

## Overview

Unit tests that run without downloading model weights; `--run-pretrained` adds the tests that download real ones.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | `--run-pretrained` option and a tiny Depth Anything checkpoint. |
| [tiny_checkpoint.py](./tiny_checkpoint.py) | `TinyCheckpoint`: randomly initialised checkpoints of every architecture the presets use. |
| [use_policies.py](./use_policies.py) | `COMMERCIAL`: use policy of a product, for the license checks. |
| [test_configuration.py](./test_configuration.py) | Presets matching the `EstimatorSettings` schema, `ESTIMATOR_PRESETS`, settings validation, float16 support, pinned weights and their license, and backend capabilities. |
| [test_estimator.py](./test_estimator.py) | Shared mini-batching, streaming, RGB conversion, rejection of high bit depths before any work, and prompt depth rules. |
| [test_backends.py](./test_backends.py) | Every architecture on a tiny checkpoint against `transformers`, forward passes by input shape, output order and size, family-specific processing on real processors, the ZoeDepth range of each image, unusable image sizes, checkpoint checks, model classes and refusal of pickle weights. |
| [test_export.py](./test_export.py) | Exports on ONNX Runtime and an in-process Triton server against PyTorch, the license check of their source weights, and what the exporter refuses. |
| [test_depth_map.py](./test_depth_map.py) | `DepthMap` validation, `nearness` of both kinds, rendering and `TurboColormap`. |
| [test_prompt_depth.py](./test_prompt_depth.py) | `PromptDepth` validation and reading depth images. |
| [test_cli.py](./test_cli.py) | `depth-estimate` outputs, skipped files, input images kept, overrides and invalid arguments. |
| [test_package_import.py](./test_package_import.py) | Importing the package loads no depth model, ONNX Runtime or Triton client. |
| [test_pretrained.py](./test_pretrained.py) | Real models on the Hub, marked `pretrained`. |
