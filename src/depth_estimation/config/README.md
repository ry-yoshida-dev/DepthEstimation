# config

## Overview

Ready-made YAML presets, one folder per `DepthBackend` value, whose `estimator` section maps onto the fields of
[`EstimatorSettings`](../settings.py). The weights are pinned in [`weights/`](../weights/README.md), which states what each
license rests on. The terms of ImageNet and Objects365, on which most of them were trained, come on top of the license
below. To run other weights, replace `weights.name` and state their license in `weights.license`.

## Components

| Component | Presets | Weights | Depth kind | License |
| --------- | ------- | ------- | ---------- | ------- |
| [depth_anything/](./depth_anything/) | `v1_small`, `v1_base`, `v1_large` | `depth-anything-{small,base,large}-hf` | relative | Apache-2.0 |
| [depth_anything/](./depth_anything/) | `v2_small` | `depth-anything-v2-small-hf` | relative | Apache-2.0 |
| [depth_anything/](./depth_anything/) | `v2_base`, `v2_large` | `depth-anything-v2-{base,large}-hf` | relative | **CC-BY-NC-4.0** |
| [depth_anything/](./depth_anything/) | `v2_metric_indoor_small` | `depth-anything-v2-metric-indoor-small-hf` | metric, up to 20 m | Apache-2.0 |
| [depth_anything/](./depth_anything/) | `v2_metric_indoor_{base,large}` | `depth-anything-v2-metric-indoor-{base,large}-hf` | metric, up to 20 m | Apache-2.0 and **CC-BY-NC-4.0** |
| [depth_anything/](./depth_anything/) | `v2_metric_outdoor_small` | `depth-anything-v2-metric-outdoor-small-hf` | metric, up to 80 m | Apache-2.0 |
| [depth_anything/](./depth_anything/) | `v2_metric_outdoor_{base,large}` | `depth-anything-v2-metric-outdoor-{base,large}-hf` | metric, up to 80 m | Apache-2.0 and **CC-BY-NC-4.0** |
| [depth_anything/](./depth_anything/) | `distill_small` | `distill-any-depth-small-hf` | relative | MIT and Apache-2.0 |
| [depth_anything/](./depth_anything/) | `distill_large` | `distill-any-depth-large-hf` | relative | MIT and **CC-BY-NC-4.0** |
| [dpt/](./dpt/) | `vit_large` | `dpt-large` | relative | Apache-2.0 |
| [dpt/](./dpt/) | `beit_base_384`, `beit_large_384`, `beit_large_512` | `dpt-beit-*` | relative | MIT |
| [dpt/](./dpt/) | `swinv2_tiny_256`, `swinv2_base_384`, `swinv2_large_384` | `dpt-swinv2-*` | relative | MIT |
| [zoedepth/](./zoedepth/) | `nyu`, `kitti`, `nyu_kitti` | `zoedepth-{nyu,kitti,nyu-kitti}` | metric | MIT |
| [depth_pro/](./depth_pro/) | `base` | `depthpro-hf` | metric | **Apple Machine Learning Research Model (research only)** |
| [glpn/](./glpn/) | `nyu` | `vinvino02/glpn-nyu` | metric, up to 10 m | Not declared: the model card and the original repository contradict each other |
| [prompt_depth_anything/](./prompt_depth_anything/) | `small`, `small_transparent` | `prompt-depth-anything-{vits,vits-transparent}-hf` | metric | Apache-2.0 |
| [prompt_depth_anything/](./prompt_depth_anything/) | `large` | `prompt-depth-anything-vitl-hf` | metric | Apache-2.0 and **CC-BY-NC-4.0** |
| [tipsv2_dpt/](./tipsv2_dpt/) | `b14`, `l14`, `g14` | `tipsv2-{b14,l14,g14}-dpt` | metric, up to 10 m | Apache-2.0 |

## Examples

Fields left out take their defaults; the presets write every one, so that a Hydra command line can override it.

```yaml
estimator:
  backend: depth_anything
  weights:
    name: depth-anything-v2-small-hf
    license: null
    revision: null
    is_pickle_allowed: false
  depth_kind: relative_inverse
  execution:
    device: auto
    precision: float32
    batch_size: 8
    runtime: pytorch
```
