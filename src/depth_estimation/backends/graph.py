from collections.abc import Mapping

import torch
import transformers

from ..options import DepthBackend
from .tensor_name import DepthTensorName


class DepthGraph(torch.nn.Module):
    """
    A ``transformers`` depth estimation model reduced to named input and output tensors: the graph PyTorch runs and
    ``DepthExporter`` writes to ONNX, so every runtime gives the estimators the same outputs.
    """

    def __init__(self, model: torch.nn.Module, backend: DepthBackend) -> None:
        """
        Parameters
        ----------
        model : torch.nn.Module
            Model taking the inputs of ``backend`` as keyword arguments and returning its outputs by name.
        backend : DepthBackend
            Family of the model.
        """
        super().__init__()
        self.model: torch.nn.Module = model
        self._output_names: tuple[str, ...] = self.output_names(backend)

    @staticmethod
    def model_class(backend: DepthBackend) -> type[transformers.PreTrainedModel]:
        """
        Model class of a family, the one ``AutoModelForDepthEstimation`` picks for its ``model_type``.

        Parameters
        ----------
        backend : DepthBackend
            Family of the model.

        Returns
        -------
        type[transformers.PreTrainedModel]
            Class whose models the graph of the family wraps.
        """
        # transformers imports the module of a model when its class is accessed, so only that of the family is loaded.
        match backend:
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

    @staticmethod
    def input_names(backend: DepthBackend) -> tuple[str, ...]:
        """
        Names of the tensors the graph of a family takes.

        Parameters
        ----------
        backend : DepthBackend
            Family of the model.

        Returns
        -------
        tuple[str, ...]
            ``pixel_values``, and ``prompt_depth`` where the family needs one.
        """
        if backend.is_prompt_depth_required:
            return (DepthTensorName.PIXEL_VALUES.value, DepthTensorName.PROMPT_DEPTH.value)
        return (DepthTensorName.PIXEL_VALUES.value,)

    @staticmethod
    def output_names(backend: DepthBackend) -> tuple[str, ...]:
        """
        Names of the tensors the graph of a family returns, in order.

        Parameters
        ----------
        backend : DepthBackend
            Family of the model.

        Returns
        -------
        tuple[str, ...]
            ``predicted_depth``, and ``field_of_view`` for Depth Pro.
        """
        if backend is DepthBackend.DEPTH_PRO:
            return (DepthTensorName.PREDICTED_DEPTH.value, DepthTensorName.FIELD_OF_VIEW.value)
        return (DepthTensorName.PREDICTED_DEPTH.value,)

    def forward(self, pixel_values: torch.Tensor, prompt_depth: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """
        Estimate the depth of a batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images of one size, shape (B, 3, H, W).
        prompt_depth : torch.Tensor | None
            Prompt depths of one size in meters, shape (B, 1, h, w), for the families that need them.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Tensors of ``output_names``.
        """
        inputs: dict[str, torch.Tensor] = {DepthTensorName.PIXEL_VALUES.value: pixel_values}
        if prompt_depth is not None:
            inputs[DepthTensorName.PROMPT_DEPTH.value] = prompt_depth
        outputs: Mapping[str, torch.Tensor] = self.model(**inputs)
        return tuple(outputs[name] for name in self._output_names)
