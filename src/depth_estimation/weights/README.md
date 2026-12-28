# weights

## Overview

Pinned checkpoints of every `DepthBackend`: their files, digests, origin and license, each module stating what the
license rests on. `DepthBackend.weights` imports the one of a backend. Other weights load by Hub repository id or folder,
with the license stated in the settings.

## Components

| Component | Description |
| --------- | ----------- |
| [depth_anything.py](./depth_anything.py) | `DEPTH_ANYTHING_WEIGHTS`: Depth Anything, Depth Anything V2 and Distill-Any-Depth. |
| [dpt.py](./dpt.py) | `DPT_WEIGHTS`: DPT and MiDaS 3.1. |
| [zoedepth.py](./zoedepth.py) | `ZOEDEPTH_WEIGHTS`: ZoeDepth. |
| [depth_pro.py](./depth_pro.py) | `DEPTH_PRO_WEIGHTS`: Depth Pro. |
| [glpn.py](./glpn.py) | `GLPN_WEIGHTS`: empty, as the published licenses of GLPN contradict each other. |
| [prompt_depth_anything.py](./prompt_depth_anything.py) | `PROMPT_DEPTH_ANYTHING_WEIGHTS`: Prompt Depth Anything. |
| [tipsv2_dpt.py](./tipsv2_dpt.py) | `TIPSV2_DPT_WEIGHTS`: TIPSv2 with DPT heads. |
