import numpy as np
import numpy.typing as npt
import pytest
from array_type import Float32Array
from PIL import Image

from depth_estimation import PromptDepth


def test_from_image_scales_16_bit_millimeters_to_meters() -> None:
    image: Image.Image = Image.fromarray(np.array([[1000, 2500]], dtype=np.uint16))
    prompt_depth: PromptDepth = PromptDepth.from_image(image, meters_per_unit=0.001)
    np.testing.assert_allclose(prompt_depth.meters, [[1.0, 2.5]])
    assert prompt_depth.meters.dtype == np.float32
    np.testing.assert_allclose(PromptDepth.from_image(image, meters_per_unit=0.01).meters, [[10.0, 25.0]])


@pytest.mark.parametrize(
    ("meters", "message"),
    [
        (np.zeros((2,), dtype=np.float32), "2-D"),
        (np.zeros((0, 2), dtype=np.float32), "2-D"),
        (np.array([[1.0, np.nan]], dtype=np.float32), "finite"),
        (np.array([[-1.0, 1.0]], dtype=np.float32), "negative"),
        (np.ones((2, 2), dtype=np.float32), "constant"),
        (np.array([[1.0, 1.0 + 1e-12]]), "constant"),
    ],
)
def test_invalid_meters_raise(meters: Float32Array, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PromptDepth(meters)


def test_from_image_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="one channel"):
        PromptDepth.from_image(Image.new("RGB", (2, 2)), meters_per_unit=0.001)
    with pytest.raises(ValueError, match="palette"):
        PromptDepth.from_image(Image.new("P", (2, 2)), meters_per_unit=0.001)
    with pytest.raises(ValueError, match="meters_per_unit"):
        PromptDepth.from_image(Image.new("L", (2, 2)), meters_per_unit=0.0)


def test_the_buffer_of_the_caller_may_be_reused() -> None:
    buffer: Float32Array = np.array([[1.0, 2.0]], dtype=np.float32)
    prompt_depth: PromptDepth = PromptDepth(buffer)
    buffer[:] = np.nan
    np.testing.assert_array_equal(prompt_depth.meters, [[1.0, 2.0]])


@pytest.mark.parametrize("dtype", [">f4", np.float64, np.uint16])
def test_rotated_arrays_of_any_number_type_become_float32(dtype: npt.DTypeLike) -> None:
    prompt_depth: PromptDepth = PromptDepth(np.rot90(np.array([[1, 2], [3, 5]], dtype=dtype)))
    assert prompt_depth.meters.dtype == np.float32
    assert prompt_depth.meters.dtype.isnative
    assert min(prompt_depth.meters.strides) > 0
    np.testing.assert_array_equal(prompt_depth.meters, [[2.0, 5.0], [1.0, 3.0]])


def test_normalized_spans_zero_to_one() -> None:
    prompt_depth: PromptDepth = PromptDepth(np.array([[2.0, 3.0, 6.0]], dtype=np.float32))
    assert (prompt_depth.lowest, prompt_depth.extent) == (2.0, 4.0)
    np.testing.assert_array_equal(prompt_depth.normalized(), [[0.0, 0.25, 1.0]])
