from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import PreTrainedModel

from ...settings import EstimatorSettings
from ..graph import DepthGraph
from ..processor import DepthProcessor
from ..tensor_name import DepthTensorName
from .image_axis import DepthImageAxis
from .manifest import DepthExportManifest


@dataclass(frozen=True, eq=False)
class DepthExportSource(OnnxCheckpointSource[DepthExportManifest]):
    """
    The graph of a checkpoint as ``OnnxCheckpointExporter`` exports it, with its processor and manifest.

    Attributes
    ----------
    settings : EstimatorSettings
        Settings of the checkpoint.
    model : PreTrainedModel
        Model of the checkpoint, in float32 on the CPU.
    processor : DepthProcessor
        Image processor of the checkpoint, which prepares the blank images the graph is traced on.
    """

    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    PROMPT_DEPTH_SHAPE: ClassVar[tuple[int, int]] = (24, 32)
    BATCH_SIZE: ClassVar[int] = 2
    ESTIMATOR_ROLE: ClassVar[str] = "estimator"

    settings: EstimatorSettings
    model: PreTrainedModel
    processor: DepthProcessor

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        example_inputs: dict[str, torch.Tensor] = self._example_inputs()
        return {
            self.ESTIMATOR_ROLE: OnnxModelSource(
                module=DepthGraph(self.model, self.settings.backend),
                example_inputs=example_inputs,
                output_names=DepthGraph.output_names(self.settings.backend),
                dynamic_axes=self._dynamic_axes(example_inputs),
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.processor.save_pretrained(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> DepthExportManifest:
        return DepthExportManifest(
            backend=self.settings.backend,
            depth_kind=self.settings.depth_kind,
            source_weights=self.settings.weights_path,
            runtime=runtime,
            estimator=model_names[self.ESTIMATOR_ROLE],
        )

    def _example_inputs(self) -> dict[str, torch.Tensor]:
        inputs: dict[str, torch.Tensor] = {
            DepthTensorName.PIXEL_VALUES.value: torch.stack([self._pixels(self.PROBE_IMAGE_SIZES[0])] * self.BATCH_SIZE)
        }
        if self.settings.backend.is_prompt_depth_required:
            inputs[DepthTensorName.PROMPT_DEPTH.value] = torch.ones(self.BATCH_SIZE, 1, *self.PROMPT_DEPTH_SHAPE)
        return inputs

    def _dynamic_axes(self, example_inputs: dict[str, torch.Tensor]) -> dict[str, dict[int, str]]:
        input_shapes: set[torch.Size] = {self._pixels(size).shape for size in self.PROBE_IMAGE_SIZES}
        open_axes: dict[str, list[DepthImageAxis]] = {name: list(DepthImageAxis) for name in example_inputs}
        if len(input_shapes) == 1:
            open_axes[DepthTensorName.PIXEL_VALUES.value] = [DepthImageAxis.BATCH]
        return {
            name: {
                axis.value: axis.name.lower() if axis is DepthImageAxis.BATCH else f"{name}_{axis.name.lower()}"
                for axis in axes
            }
            for name, axes in open_axes.items()
        }

    def _pixels(self, size: tuple[int, int]) -> torch.Tensor:
        return self.processor(images=[Image.new("RGB", size)])[DepthTensorName.PIXEL_VALUES.value][0]
