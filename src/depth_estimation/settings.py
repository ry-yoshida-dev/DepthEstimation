from dataclasses import dataclass, field

from inference_engine import Precision, RuntimeSettings
from model_downloader import WeightsSettings

from .backend import DepthBackend
from .results import DepthKind


@dataclass(frozen=True, kw_only=True)
class EstimatorSettings:
    """
    Everything ``EstimatorLoader`` needs to load and run an estimator: the ``estimator`` section of a configuration.

    Attributes
    ----------
    backend : DepthBackend
        Model family of the weights, written by value.
    weights : WeightsSettings
        Which weights: a checkpoint of ``backend.weights``, a local checkpoint directory or another Hub repository, or,
        with ``execution.runtime`` ``ONNX`` or ``TRITON``, the directory ``DepthExporter`` wrote.
    depth_kind : DepthKind
        What the checkpoint outputs; one of ``backend.supported_depth_kinds``.
    execution : RuntimeSettings
        How the estimator runs, whatever the model: device, precision, images per forward pass, and PyTorch, ONNX
        Runtime or Triton. Depth maps are float32 with every precision.

    Raises
    ------
    ValueError
        If the backend cannot output ``depth_kind``, or ``execution.precision`` is float16 for a backend that overflows
        in it.
    """

    backend: DepthBackend
    weights: WeightsSettings
    depth_kind: DepthKind
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if self.depth_kind not in self.backend.supported_depth_kinds:
            raise ValueError(
                f"{self.backend} cannot output {self.depth_kind} depth. "
                + f"supported: {sorted(kind.value for kind in self.backend.supported_depth_kinds)}"
            )
        if self.execution.precision is Precision.FLOAT16 and not self.backend.is_float16_supported:
            raise ValueError(
                f"{self.backend} overflows in {Precision.FLOAT16} and gives NaN; use {Precision.BFLOAT16} or "
                + f"{Precision.FLOAT32}."
            )
