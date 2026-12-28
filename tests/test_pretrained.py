import numpy as np
import pytest
from PIL import Image

from depth_estimation import ESTIMATOR_PRESETS, DepthKind, DepthMap, EstimatorLoader

pytestmark = pytest.mark.pretrained


def gradient_image() -> Image.Image:
    gradient: np.ndarray[tuple[int, int], np.dtype[np.uint8]] = np.tile(
        np.linspace(240, 30, 240, dtype=np.uint8)[:, None], (1, 320)
    )
    return Image.fromarray(gradient).convert("RGB")


@pytest.mark.parametrize(
    ("preset", "kind"),
    [
        ("depth_anything/v2_small", DepthKind.RELATIVE_INVERSE),
        ("depth_anything/v2_metric_indoor_small", DepthKind.METRIC),
        ("dpt/swinv2_tiny_256", DepthKind.RELATIVE_INVERSE),
    ],
)
def test_real_model_returns_depth_at_image_size(preset: str, kind: DepthKind) -> None:
    depth_map: DepthMap = EstimatorLoader.load(ESTIMATOR_PRESETS.load(preset)).estimate(gradient_image())
    assert depth_map.values.shape == (240, 320)
    assert depth_map.kind is kind
    assert np.isfinite(depth_map.values).all()
    assert depth_map.values.std() > 0.0
