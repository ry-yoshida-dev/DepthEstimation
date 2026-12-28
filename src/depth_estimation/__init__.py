"""
Depth of single images with publicly available monocular depth models, metric or relative, behind one interface.
"""

from .backend import DepthBackend
from .estimator import DepthEstimator
from .estimator_loader import EstimatorLoader
from .export import DepthExporter
from .presets import ESTIMATOR_PRESETS
from .prompt import PromptDepth
from .results import DepthKind, DepthMap
from .settings import EstimatorSettings

__all__ = [
    "ESTIMATOR_PRESETS",
    "DepthBackend",
    "DepthEstimator",
    "DepthExporter",
    "DepthKind",
    "DepthMap",
    "EstimatorLoader",
    "EstimatorSettings",
    "PromptDepth",
]
