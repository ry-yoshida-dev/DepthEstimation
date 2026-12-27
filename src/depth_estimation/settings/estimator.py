from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeSettings

from ..options import DepthBackend, DepthKind

if TYPE_CHECKING:
    from model_loader.transformers import TransformersLoader

    from ..estimator import DepthEstimator


@dataclass(frozen=True, kw_only=True)
class EstimatorSettings(RuntimeSettings):
    """
    Everything needed to load and run a depth estimator, identical for every backend.

    The fields map one-to-one onto the ``estimator`` section of the YAML presets in this package (enums written by
    value), read by ``from_mapping`` or ``PresetCatalog``. ``device``, ``precision``, ``runtime`` and the options of
    ONNX Runtime and Triton are those of ``RuntimeSettings``. Depth maps are float32 with every precision.

    Attributes
    ----------
    backend : DepthBackend
        Estimator family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory, in the safetensors format; with ``runtime`` ``ONNX``
        or ``TRITON``, the directory ``DepthExporter`` wrote.
    depth_kind : DepthKind
        What the checkpoint outputs; one of ``backend.supported_depth_kinds``.
    batch_size : int
        Maximum number of images per forward pass.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``batch_size`` is not positive, the backend cannot output ``depth_kind``, or
        the runtime options are invalid, as ``RuntimeSettings`` says.
    """

    backend: DepthBackend
    weights_path: str
    depth_kind: DepthKind
    batch_size: int = 4

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.depth_kind not in self.backend.supported_depth_kinds:
            raise ValueError(
                f"{self.backend} cannot output {self.depth_kind} depth. "
                + f"supported: {sorted(kind.value for kind in self.backend.supported_depth_kinds)}"
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "EstimatorSettings":
        """
        Build settings from plain values, e.g. the ``estimator`` section of a parsed YAML or JSON document.

        Enums are given by value (``backend: dpt``); omitted optional fields take their defaults.

        Parameters
        ----------
        values : Mapping[str, object]
            Field values keyed by field name.

        Returns
        -------
        EstimatorSettings
            Validated settings.

        Raises
        ------
        ValueError
            If a required field is missing, an unknown field is given, an enum value is unknown or the settings are
            invalid.
        TypeError
            If a value has the wrong type.
        AttributeError
            If ``backend``, ``weights_path`` or ``triton_url`` has the wrong type, since the fields
            are used before they are checked.
        """
        return DataclassInitializer.build(cls, values)

    def checkpoint_loader(self) -> "TransformersLoader":
        """
        Create the loader of ``weights_path``, which reads weights only from safetensors.

        The Hugging Face Hub is reached with the defaults of ``HubSettings``. The loader of an export directory gives
        the image processor, but no model.

        Returns
        -------
        TransformersLoader
            Loader of the configuration, the image processor and the model; nothing is loaded yet.

        Raises
        ------
        ValueError
            If ``weights_path`` is on the Hub and the token in the environment is malformed.
        """
        from hugging_face_account import HubSettings
        from model_loader.transformers import TransformersLoader

        return TransformersLoader(HubSettings().pretrained_keywords(self.weights_path))

    def build(self) -> "DepthEstimator":
        """
        Load the estimator of ``backend`` with these settings; only the module of ``backend`` is imported.

        Returns
        -------
        DepthEstimator
            Loaded estimator.

        Raises
        ------
        ValueError
            If the checkpoint or export belongs to another backend or contradicts ``depth_kind``, or the export was
            made for another runtime.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        RuntimeError
            If the device, or the provider of ONNX Runtime running on it, is not available.
        """
        match self.backend:
            case DepthBackend.DEPTH_ANYTHING | DepthBackend.DPT | DepthBackend.GLPN | DepthBackend.TIPSV2_DPT:
                from ..backends.transformers import TransformersDepthEstimator

                return TransformersDepthEstimator(self)
            case DepthBackend.ZOEDEPTH:
                from ..backends.zoedepth import ZoeDepthEstimator

                return ZoeDepthEstimator(self)
            case DepthBackend.DEPTH_PRO:
                from ..backends.depth_pro import DepthProEstimator

                return DepthProEstimator(self)
            case DepthBackend.PROMPT_DEPTH_ANYTHING:
                from ..backends.prompt_depth_anything import PromptDepthAnythingEstimator

                return PromptDepthAnythingEstimator(self)
