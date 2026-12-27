from collections.abc import Mapping
from typing import ClassVar

import torch
from transformers import PreTrainedModel

from ..backend import DepthBackend


class DepthModel(torch.nn.Module):
    """
    A ``transformers`` depth estimation model reduced to named input and output tensors, which PyTorch runs and
    ``DepthExporter`` writes to ONNX, so every runtime gives the estimators the same outputs.

    Attributes
    ----------
    PIXEL_VALUES : str
        Input: processed images.
    PROMPT_DEPTH : str
        Input of the families that need a prompt depth.
    model : PreTrainedModel
        The wrapped model.
    input_names : tuple[str, ...]
        ``PIXEL_VALUES``, and ``PROMPT_DEPTH`` where the family needs one.
    output_names : tuple[str, ...]
        ``predicted_depth``, and ``field_of_view`` for Depth Pro, in the order ``forward`` returns them.
    """

    PIXEL_VALUES: ClassVar[str] = "pixel_values"
    PROMPT_DEPTH: ClassVar[str] = "prompt_depth"

    def __init__(self, model: PreTrainedModel, backend: DepthBackend) -> None:
        """
        Parameters
        ----------
        model : PreTrainedModel
            Model taking the inputs of ``backend`` as keyword arguments and returning its outputs by name.
        backend : DepthBackend
            Family of the model.
        """
        super().__init__()
        self.model: PreTrainedModel = model
        self.input_names: tuple[str, ...] = (
            (self.PIXEL_VALUES, self.PROMPT_DEPTH) if backend.is_prompt_depth_required else (self.PIXEL_VALUES,)
        )
        self.output_names: tuple[str, ...] = (
            ("predicted_depth", "field_of_view") if backend is DepthBackend.DEPTH_PRO else ("predicted_depth",)
        )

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
            Tensors of ``output_names``: depth before post-processing, shape (B, H', W'), and the horizontal field of
            view in degrees, shape (B,).
        """
        inputs: dict[str, torch.Tensor] = {self.PIXEL_VALUES: pixel_values}
        if prompt_depth is not None:
            inputs[self.PROMPT_DEPTH] = prompt_depth
        outputs: Mapping[str, torch.Tensor] = self.model(**inputs)
        return tuple(outputs[name] for name in self.output_names)
