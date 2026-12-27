from pathlib import Path
from typing import ClassVar, cast

import torch
from inference_engine import GraphExporter, GraphExportSettings
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedModel

from ...options import DepthBackend
from ...settings import EstimatorSettings
from ..checkpoint_config import CheckpointConfig
from ..graph import DepthGraph
from ..processor import DepthProcessor
from ..tensor_name import DepthTensorName
from .image_axis import DepthImageAxis
from .manifest import DepthExportManifest
from .symbolic_size import SymbolicSize


class DepthExporter:
    """
    Exports the graph of a checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The graph is ``DepthGraph``, the module PyTorch runs, traced on blank images the checkpoint's processor prepares.
    Checkpoints resizing every image to one size (DPT, TIPSv2 DPT) get a graph of that input size; checkpoints whose
    input follows the image (Depth Anything, Prompt Depth Anything, GLPN) get dynamic height and width too. The
    processor and a ``DepthExportManifest`` are saved in the export directory, which the client keeps in either case.

    Only the families whose ``transformers`` implementation traces with a dynamic batch and runs in ONNX Runtime with
    the results of PyTorch are exported. Depth Pro fixes the batch size while tracing (``len`` of a tensor of image
    patches), and so does ZoeDepth (it stacks the features of every stage and splits them by the batch size); ZoeDepth
    with several depth ranges also chooses one by a value computed from the images, which a trace cannot follow.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[DepthBackend]] = frozenset(
        {
            DepthBackend.DEPTH_ANYTHING,
            DepthBackend.DPT,
            DepthBackend.GLPN,
            DepthBackend.PROMPT_DEPTH_ANYTHING,
            DepthBackend.TIPSV2_DPT,
        }
    )
    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    PROMPT_DEPTH_SHAPE: ClassVar[tuple[int, int]] = (24, 32)
    BATCH_SIZE: ClassVar[int] = 2
    ESTIMATOR_ROLE: ClassVar[str] = "estimator"

    def export(
        self, settings: EstimatorSettings, directory: Path, export_settings: GraphExportSettings | None = None
    ) -> DepthExportManifest:
        """
        Export the graph of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``runtime``.

        Parameters
        ----------
        settings : EstimatorSettings
            Settings of a checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``DepthExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        DepthExportManifest
            Manifest saved with the graph.

        Raises
        ------
        ValueError
            If the backend cannot be exported, ``runtime`` of the settings is not ``PYTORCH``, the checkpoint belongs
            to another backend or contradicts ``depth_kind``, or the Triton model name is not a valid directory name.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        settings.check_exportable()
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} checkpoints cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        loader: TransformersLoader = settings.checkpoint_loader()
        CheckpointConfig.read(loader).validate(settings)
        processor: DepthProcessor = cast(DepthProcessor, loader.load_image_processor())
        model: PreTrainedModel = loader.load_model(DepthGraph.model_class(settings.backend)).float()
        # The fused attention of PyTorch cannot be decomposed for ONNX with the position bias of BEiT.
        model.set_attn_implementation("eager")
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights_path
        )
        example_inputs: dict[str, torch.Tensor] = self._example_inputs(processor, settings.backend)
        with SymbolicSize.kept_open(model, settings.backend):
            estimator: str = graphs.export(
                self.ESTIMATOR_ROLE,
                DepthGraph(model, settings.backend),
                example_inputs,
                DepthGraph.output_names(settings.backend),
                self._dynamic_axes(processor, example_inputs),
            )
        processor.save_pretrained(directory)
        manifest: DepthExportManifest = DepthExportManifest(
            backend=settings.backend,
            depth_kind=settings.depth_kind,
            source_weights=settings.weights_path,
            runtime=graphs.runtime,
            estimator=estimator,
        )
        manifest.write(directory)
        return manifest

    @classmethod
    def _example_inputs(cls, processor: DepthProcessor, backend: DepthBackend) -> dict[str, torch.Tensor]:
        inputs: dict[str, torch.Tensor] = {
            DepthTensorName.PIXEL_VALUES.value: torch.stack(
                [cls._pixels(processor, cls.PROBE_IMAGE_SIZES[0])] * cls.BATCH_SIZE
            )
        }
        if backend.is_prompt_depth_required:
            inputs[DepthTensorName.PROMPT_DEPTH.value] = torch.ones(cls.BATCH_SIZE, 1, *cls.PROMPT_DEPTH_SHAPE)
        return inputs

    @classmethod
    def _dynamic_axes(
        cls, processor: DepthProcessor, example_inputs: dict[str, torch.Tensor]
    ) -> dict[str, dict[int, str]]:
        input_shapes: set[torch.Size] = {cls._pixels(processor, size).shape for size in cls.PROBE_IMAGE_SIZES}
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

    @staticmethod
    def _pixels(processor: DepthProcessor, size: tuple[int, int]) -> torch.Tensor:
        return processor(images=[Image.new("RGB", size)])[DepthTensorName.PIXEL_VALUES.value][0]
