from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ...options import DepthBackend, DepthKind
from ...settings import EstimatorSettings


@dataclass(frozen=True, kw_only=True)
class DepthExportManifest(ExportManifest):
    """
    What ``DepthExporter`` records next to an exported graph, which settings are checked against when it is loaded.

    Attributes
    ----------
    backend : DepthBackend
        Family of the exported checkpoint.
    depth_kind : DepthKind
        ``depth_kind`` of the settings the graph was exported with.
    source_weights : str
        ``weights_path`` of the settings the graph was exported with.
    runtime : RuntimeKind
        ``ONNX`` when the graph is a file of the directory, ``TRITON`` when it is served by Triton.
    estimator : str
        The graph: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "depth_export.json"
    EXPORT_KIND: ClassVar[str] = "depth estimator"

    backend: DepthBackend
    depth_kind: DepthKind
    source_weights: str
    estimator: str

    @override
    def recorded_graphs(self) -> dict[str, str]:
        """
        Name of the graph of the export.

        Returns
        -------
        dict[str, str]
            ``estimator``, under the role of the same name.
        """
        return {"estimator": self.estimator}

    def validate(self, settings: EstimatorSettings) -> None:
        """
        Check that the export fits the settings.

        Parameters
        ----------
        settings : EstimatorSettings
            Settings naming this export.

        Raises
        ------
        ValueError
            If the export was made from another backend, with another depth kind or for another runtime.
        """
        if self.backend is not settings.backend:
            raise ValueError(
                f"{settings.weights_path} was exported from a {self.backend} checkpoint, not {settings.backend}."
            )
        if self.depth_kind is not settings.depth_kind:
            raise ValueError(
                f"{settings.weights_path} outputs {self.depth_kind} depth. settings say {settings.depth_kind}."
            )
        if self.runtime is not settings.runtime:
            raise ValueError(
                f"{settings.weights_path} was exported for runtime {self.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
