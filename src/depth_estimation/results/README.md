# results

## Overview

The output type shared by every model, and its rendering.

## Components

| Component | Description |
| --------- | ----------- |
| [map.py](./map.py) | `DepthMap`: depth values at image size, their kind, the camera estimate where available, `nearness` and rendered images. |
| [kind.py](./kind.py) | `DepthKind`: whether values are meters or inverse depth. |
| [turbo_colormap.py](./turbo_colormap.py) | `TurboColormap`: maps values in `[0, 1]` to Turbo colors without a plotting library. |

## Examples

```python
depth_map.values
depth_map.nearness()
depth_map.to_colored_image().save("depth.png")
```
