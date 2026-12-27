# options

## Overview

Individual options composing `EstimatorSettings`, shared by every backend: which family runs, what its output means,
and where, in which precision and by which framework it runs. `Device`, `Precision` and `RuntimeKind` are those of
[InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine), re-exported here.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `DepthBackend`: estimator family, the depth kinds it can output and whether it needs a prompt depth. |
| [kind.py](./kind.py) | `DepthKind`: `metric` or `relative_inverse`. |

## Examples

```python
DepthBackend.ZOEDEPTH.supported_depth_kinds
DepthBackend.PROMPT_DEPTH_ANYTHING.is_prompt_depth_required
Device.MPS
```
