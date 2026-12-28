from pathlib import Path
from typing import ClassVar

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from ...backend import DepthBackend
from ...loading import CheckpointLoader
from ...settings import EstimatorSettings
from ..models import ExportedDepthModels
from .size_cast_patcher import SizeCastPatcher
from .source import DepthOnnxSource


class DepthExporter:
    """
    Exports a checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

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
        self,
        settings: EstimatorSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedDepthModels:
        """
        Export the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights.name`` and the exported runtime as
        ``execution.runtime``.

        Parameters
        ----------
        settings : EstimatorSettings
            Settings of a checkpoint; ``execution`` is ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing, ``~`` is expanded.
        export_settings : OnnxExportSettings | None
            Runtime, Triton models and operator set of the export; None writes files for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedDepthModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the backend cannot be exported, ``execution.runtime`` is not ``PYTORCH``, the checkpoint does not fit
            the settings, or the Triton model name is not a valid directory name.
        OSError
            If the checkpoint cannot be found or has only pickled weights and ``weights.is_pickle_allowed`` is False.
        ModuleNotFoundError
            If ``onnx`` or ``onnxscript`` is not installed.
        """
        settings.execution.check_exportable()
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} checkpoints cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        model, processor = CheckpointLoader.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        with SizeCastPatcher.patched(model.model, settings.backend):
            return targets.exporter(directory.expanduser(), settings.weights.name).export_checkpoint(
                DepthOnnxSource(settings=settings, model=model, processor=processor)
            )
