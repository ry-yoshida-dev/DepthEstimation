# loading

## Overview

Checkpoints of `transformers` depth estimation models: loading them, and the model and image processor they hold.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `CheckpointLoader`: checks a checkpoint's `config.json` against the settings, then loads its model and image processor. |
| [model.py](./model.py) | `DepthModel`: a `transformers` model reduced to named tensors, which PyTorch runs and the export writes. |
| [zoedepth_model.py](./zoedepth_model.py) | `ZoeDepthModel`: the `DepthModel` of ZoeDepth, choosing the depth range of each image instead of one for the batch. |
| [processor.py](./processor.py) | `DepthProcessor`: protocol of the image processor methods in use. |
| [prediction.py](./prediction.py) | `Prediction`: one image's entry in the post-processed output. |
