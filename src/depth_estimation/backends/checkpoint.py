from dataclasses import dataclass
from typing import cast

from transformers import AutoImageProcessor, AutoModelForDepthEstimation, PreTrainedModel

from .processor import DepthProcessor


@dataclass(frozen=True)
class DepthCheckpoint:
    """
    A ``transformers`` depth estimation checkpoint, whose image processor and model are loaded separately: an export
    keeps the processor of its checkpoint, but replaces the model.

    Attributes
    ----------
    weights_path : str
        Hugging Face Hub model id, local checkpoint directory, or, for the processor, export directory.
    """

    weights_path: str

    def load_processor(self) -> DepthProcessor:
        """
        Load the image processor.

        Returns
        -------
        DepthProcessor
            Processor with the settings of the checkpoint.

        Raises
        ------
        OSError
            If the checkpoint or its processor configuration cannot be found.
        """
        return cast(DepthProcessor, AutoImageProcessor.from_pretrained(self.weights_path))

    def load_model(self) -> PreTrainedModel:
        """
        Load the model, only from safetensors weights, since other formats can run code when unpickled.

        Returns
        -------
        PreTrainedModel
            Depth estimation model on the CPU.

        Raises
        ------
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        return cast(
            PreTrainedModel, AutoModelForDepthEstimation.from_pretrained(self.weights_path, use_safetensors=True)
        )
