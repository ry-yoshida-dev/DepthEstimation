from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..backend import DepthBackend
from ..results import DepthKind


@dataclass(frozen=True, kw_only=True)
class DepthExportManifest(ExportManifest):
    """
    What an export directory records of its estimator, whose backend and depth kind are baked in.

    Attributes
    ----------
    MODEL_NAME : str
        What the file or Triton model of an export is named after.
    backend : DepthBackend
        Family of the exported checkpoint.
    depth_kind : DepthKind
        ``depth_kind`` of the settings the model was exported with.
    source_weights : str
        ``weights.name`` of the settings the model was exported with.
    estimator : str
        The model: its file name in the directory, or its Triton model name.
    """

    MANIFEST_FILE: ClassVar[str] = "depth_export.json"
    MODEL_NAME: ClassVar[str] = "estimator"
    EXPORT_KIND: ClassVar[str] = "depth estimator"

    backend: DepthBackend
    depth_kind: DepthKind
    source_weights: str
    estimator: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {self.MODEL_NAME: self.estimator}
