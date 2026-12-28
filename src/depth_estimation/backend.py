from enum import StrEnum
from typing import TYPE_CHECKING

from .results import DepthKind

if TYPE_CHECKING:
    from model_downloader import ModelCatalog
    from transformers import PreTrainedModel


class DepthBackend(StrEnum):
    """
    Depth estimator family; each value is the ``model_type`` of the checkpoints the family loads.

    Attributes
    ----------
    DEPTH_ANYTHING : str
        Depth Anything, Depth Anything V2 and Distill-Any-Depth; relative or metric by checkpoint.
    DPT : str
        DPT and MiDaS 3.1 (ViT, BEiT and SwinV2 backbones).
    ZOEDEPTH : str
        ZoeDepth; metric.
    DEPTH_PRO : str
        Apple Depth Pro; metric, with the estimated field of view and focal length.
    GLPN : str
        GLPN; metric.
    PROMPT_DEPTH_ANYTHING : str
        Prompt Depth Anything; metric, scaled by a low-resolution depth prompt, e.g. from a LiDAR.
    TIPSV2_DPT : str
        TIPSv2 with a DPT head; metric.
    """

    DEPTH_ANYTHING = "depth_anything"
    DPT = "dpt"
    ZOEDEPTH = "zoedepth"
    DEPTH_PRO = "depth_pro"
    GLPN = "glpn"
    PROMPT_DEPTH_ANYTHING = "prompt_depth_anything"
    TIPSV2_DPT = "tipsv2_dpt"

    @property
    def supported_depth_kinds(self) -> frozenset[DepthKind]:
        """
        Depth kinds checkpoints of the family can output.

        Returns
        -------
        frozenset[DepthKind]
            Both kinds for ``DEPTH_ANYTHING`` and ``DPT``, which have checkpoints trained for either, otherwise only
            ``METRIC``.
        """
        match self:
            case DepthBackend.DEPTH_ANYTHING | DepthBackend.DPT:
                return frozenset({DepthKind.METRIC, DepthKind.RELATIVE_INVERSE})
            case (
                DepthBackend.ZOEDEPTH
                | DepthBackend.DEPTH_PRO
                | DepthBackend.GLPN
                | DepthBackend.PROMPT_DEPTH_ANYTHING
                | DepthBackend.TIPSV2_DPT
            ):
                return frozenset({DepthKind.METRIC})

    @property
    def is_prompt_depth_required(self) -> bool:
        """
        Whether every image needs a prompt depth; without one, Prompt Depth Anything has no metric scale.

        Returns
        -------
        bool
            ``True`` for ``PROMPT_DEPTH_ANYTHING``; other families accept no prompt depth.
        """
        return self is DepthBackend.PROMPT_DEPTH_ANYTHING

    @property
    def is_float16_supported(self) -> bool:
        """
        Whether the models of the family compute in float16 without overflow.

        Returns
        -------
        bool
            ``False`` for ``ZOEDEPTH`` and ``TIPSV2_DPT``, whose activations exceed the largest float16 value, 65504, so
            that parts of the depth, or all of it, would be NaN; bfloat16 has the range of float32.
        """
        return self not in (DepthBackend.ZOEDEPTH, DepthBackend.TIPSV2_DPT)

    @property
    def weights(self) -> "ModelCatalog":
        """
        Checkpoints of the family with a pinned revision and a known license.

        Returns
        -------
        ModelCatalog
            Checkpoints by name and by Hub repository id; empty for ``GLPN``.
        """
        match self:
            case DepthBackend.DEPTH_ANYTHING:
                from .weights.depth_anything import DEPTH_ANYTHING_WEIGHTS

                return DEPTH_ANYTHING_WEIGHTS
            case DepthBackend.DPT:
                from .weights.dpt import DPT_WEIGHTS

                return DPT_WEIGHTS
            case DepthBackend.ZOEDEPTH:
                from .weights.zoedepth import ZOEDEPTH_WEIGHTS

                return ZOEDEPTH_WEIGHTS
            case DepthBackend.DEPTH_PRO:
                from .weights.depth_pro import DEPTH_PRO_WEIGHTS

                return DEPTH_PRO_WEIGHTS
            case DepthBackend.GLPN:
                from .weights.glpn import GLPN_WEIGHTS

                return GLPN_WEIGHTS
            case DepthBackend.PROMPT_DEPTH_ANYTHING:
                from .weights.prompt_depth_anything import PROMPT_DEPTH_ANYTHING_WEIGHTS

                return PROMPT_DEPTH_ANYTHING_WEIGHTS
            case DepthBackend.TIPSV2_DPT:
                from .weights.tipsv2_dpt import TIPSV2_DPT_WEIGHTS

                return TIPSV2_DPT_WEIGHTS

    @property
    def model_class(self) -> "type[PreTrainedModel]":
        """
        Model class of the family, importing the models of this family only.

        Returns
        -------
        type[PreTrainedModel]
            The class ``AutoModelForDepthEstimation`` picks for the ``model_type``.
        """
        # transformers imports the module of a model when its class is accessed.
        import transformers

        match self:
            case DepthBackend.DEPTH_ANYTHING:
                return transformers.DepthAnythingForDepthEstimation
            case DepthBackend.DPT:
                return transformers.DPTForDepthEstimation
            case DepthBackend.ZOEDEPTH:
                return transformers.ZoeDepthForDepthEstimation
            case DepthBackend.DEPTH_PRO:
                return transformers.DepthProForDepthEstimation
            case DepthBackend.GLPN:
                return transformers.GLPNForDepthEstimation
            case DepthBackend.PROMPT_DEPTH_ANYTHING:
                return transformers.PromptDepthAnythingForDepthEstimation
            case DepthBackend.TIPSV2_DPT:
                return transformers.Tipsv2DptForDepthEstimation
