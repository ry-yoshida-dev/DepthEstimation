from pathlib import Path
from typing import ClassVar, cast

from inference_engine import OnnxCheckpointExporter, OnnxExportSettings
from model_loader.transformers import TransformersLoader
from transformers import PreTrainedModel

from ...options import DepthBackend
from ...settings import EstimatorSettings
from ..checkpoint_config import CheckpointConfig
from ..graph import DepthGraph
from ..processor import DepthProcessor
from .manifest import DepthExportManifest
from .source import DepthExportSource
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

    def export(
        self, settings: EstimatorSettings, directory: Path, export_settings: OnnxExportSettings | None = None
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
        export_settings : OnnxExportSettings | None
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
        exporter: OnnxCheckpointExporter = (
            OnnxExportSettings() if export_settings is None else export_settings
        ).exporter(directory, settings.weights_path)
        with SymbolicSize.kept_open(model, settings.backend):
            return exporter.export_checkpoint(DepthExportSource(settings, model, processor))
