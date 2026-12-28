from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointExporter, OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image

from ...loading import DepthModel, DepthProcessor
from ...settings import EstimatorSettings
from ..manifest import DepthExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class DepthOnnxSource(OnnxCheckpointSource[DepthExportManifest]):
    """
    What is exported of a loaded checkpoint: the ``DepthModel`` PyTorch runs, saved with its image processor.

    The model is traced on blank images the processor prepares. Checkpoints resizing every image to one size (DPT,
    TIPSv2 DPT) get a model of that input size; checkpoints whose input follows the image (Depth Anything, Prompt Depth
    Anything, GLPN) get dynamic height and width too.

    Attributes
    ----------
    settings : EstimatorSettings
        Settings the checkpoint was loaded with.
    model : DepthModel
        Model of the checkpoint.
    processor : DepthProcessor
        Image processor of the checkpoint.
    """

    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    PROBE_PROMPT_SHAPE: ClassVar[tuple[int, int]] = (24, 32)
    PROBE_COUNT: ClassVar[int] = 2

    settings: EstimatorSettings
    model: DepthModel
    processor: DepthProcessor

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Describe the one model of a depth checkpoint.

        Returns
        -------
        dict[str, OnnxModelSource]
            Model by ``DepthExportManifest.MODEL_NAME``.
        """
        # The fused attention of PyTorch cannot be decomposed for ONNX with the position bias of BEiT.
        self.model.model.set_attn_implementation("eager")
        probes: list[torch.Tensor] = [
            self.processor(images=[Image.new("RGB", size)])[DepthModel.PIXEL_VALUES][0]
            for size in self.PROBE_IMAGE_SIZES
        ]
        example_inputs: dict[str, torch.Tensor] = {DepthModel.PIXEL_VALUES: torch.stack([probes[0]] * self.PROBE_COUNT)}
        if self.settings.backend.is_prompt_depth_required:
            example_inputs[DepthModel.PROMPT_DEPTH] = torch.ones(self.PROBE_COUNT, 1, *self.PROBE_PROMPT_SHAPE)
        # Axes of (B, C, H, W); a processor giving every image one size leaves only the batch open.
        dynamic_axes: dict[str, dict[int, str]] = {
            name: {0: OnnxCheckpointExporter.BATCH_AXIS, 2: f"{name}_height", 3: f"{name}_width"}
            for name in example_inputs
        }
        if len({probe.shape for probe in probes}) == 1:
            dynamic_axes[DepthModel.PIXEL_VALUES] = {0: OnnxCheckpointExporter.BATCH_AXIS}
        return {
            DepthExportManifest.MODEL_NAME: OnnxModelSource(
                module=self.model.float(),
                example_inputs=example_inputs,
                output_names=self.model.output_names,
                dynamic_axes=dynamic_axes,
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the image processor.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.
        """
        self.processor.save_pretrained(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> DepthExportManifest:
        """
        Record the settings baked into the model.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.

        Returns
        -------
        DepthExportManifest
            Manifest of the export.
        """
        return DepthExportManifest(
            runtime=runtime,
            backend=self.settings.backend,
            depth_kind=self.settings.depth_kind,
            source_weights=self.settings.weights.name,
            estimator=model_names[DepthExportManifest.MODEL_NAME],
        )
