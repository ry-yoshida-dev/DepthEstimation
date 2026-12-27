# cli

## Overview

The `depth-estimate` command, installed with the package. It writes `<stem>.npy` with the raw values and `<stem>.png` with a Turbo rendering for each image file; run `depth-estimate --help` for the options. Prompt Depth Anything is available through the Python API only.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](./command.py) | `EstimateCommand`: argument parsing and validation, settings construction, images read by the `ImageIterator` of ImageContainer with unusable files skipped, streaming estimation and output. |

## Examples

```bash
depth-estimate --list-presets
depth-estimate images/ --preset depth_anything/v2_small --output-directory depth/
depth-estimate images/ --recursive --preset depth_pro/base --precision float16 --output-directory depth/
depth-estimate photo.jpg --config my_settings.yaml --output-directory depth/
depth-estimate images/ --weights exports/glpn_nyu --backend glpn --depth-kind metric --runtime onnx --output-directory depth/
```
