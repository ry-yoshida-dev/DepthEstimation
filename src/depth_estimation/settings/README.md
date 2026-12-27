# settings

## Overview

Everything needed to load and run an estimator, and reading it from YAML. A malformed configuration fails before a
model is loaded.

## Components

| Component | Description |
| --------- | ----------- |
| [estimator.py](./estimator.py) | `EstimatorSettings`: backend, weights, depth kind and batch size, with the device, precision and runtime of the `RuntimeSettings` it inherits; `from_mapping` reads plain values, `checkpoint_loader()` gives the loader of the weights and `build()` loads the estimator. |
| [presets.py](./presets.py) | `PresetCatalog`: lists and reads the packaged presets by backend, and YAML files of the same format, through DictConfigHandler. |

## Examples

```python
settings = PresetCatalog.load(DepthBackend.DPT, "swinv2_tiny_256")
settings = PresetCatalog.load_file(Path("my_settings.yaml"))
settings = EstimatorSettings(backend=DepthBackend.GLPN, weights_path="vinvino02/glpn-nyu", depth_kind=DepthKind.METRIC)
estimator = settings.build()
```
