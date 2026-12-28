from dataclasses import dataclass

import numpy as np
from array_type import Float32Array
from PIL import Image


@dataclass(frozen=True, eq=False)
class PromptDepth:
    """
    Low-resolution metric depth of one image, e.g. from a LiDAR, giving Prompt Depth Anything its scale.

    The model maps its output onto the range between the lowest and highest prompt value, so pixels without a
    measurement (often stored as zero) must be filled in before building the prompt.

    Attributes
    ----------
    meters : Float32Array
        Distances in meters with shape (height, width); a copy of the given array, so a sensor buffer may be reused.

    Raises
    ------
    ValueError
        If ``meters`` is not a non-empty 2-D array, or, as float32, holds non-finite or negative values or is constant.
    """

    meters: Float32Array

    def __post_init__(self) -> None:
        # The class is frozen. Validating the copy covers float64 values that float32 rounds together or overflows.
        object.__setattr__(self, "meters", np.array(self.meters, dtype=np.float32, order="C"))
        if self.meters.ndim != 2 or self.meters.size == 0:
            raise ValueError(f"meters must be a non-empty 2-D array. got shape {self.meters.shape}")
        if not np.isfinite(self.meters).all():
            raise ValueError("meters must be finite.")
        lowest: float = float(self.meters.min())
        if lowest < 0.0:
            raise ValueError(f"meters must not be negative. got {lowest}")
        if lowest == float(self.meters.max()):
            raise ValueError(f"meters must not be constant, since their range sets the scale. got only {lowest}")

    @property
    def lowest(self) -> float:
        """
        Nearest distance of the prompt.

        Returns
        -------
        float
            Distance in meters.
        """
        return float(self.meters.min())

    @property
    def extent(self) -> float:
        """
        Difference between the farthest and the nearest distance of the prompt, by which the model scales its output.

        Returns
        -------
        float
            Positive length in meters.
        """
        return float(self.meters.max() - self.meters.min())

    def normalized(self) -> Float32Array:
        """
        Prompt mapped onto ``[0, 1]``, from its nearest to its farthest distance.

        Returns
        -------
        Float32Array
            ``(meters - lowest) / extent``.
        """
        lowest: np.float32 = self.meters.min()
        return (self.meters - lowest) / (self.meters.max() - lowest)

    @classmethod
    def from_image(cls, image: Image.Image, meters_per_unit: float) -> "PromptDepth":
        """
        Read a single-channel depth image, e.g. the 16-bit millimeter PNG of a phone LiDAR.

        Parameters
        ----------
        image : Image.Image
            Single-channel image holding depth values.
        meters_per_unit : float
            Meters per stored unit, e.g. ``0.001`` for millimeters.

        Returns
        -------
        PromptDepth
            Depth in meters.

        Raises
        ------
        ValueError
            If the image has several channels or a palette, ``meters_per_unit`` is not positive, or the depth is
            invalid.
        """
        if meters_per_unit <= 0.0:
            raise ValueError(f"meters_per_unit must be positive. got {meters_per_unit}")
        if len(image.getbands()) != 1:
            raise ValueError(f"a depth image must have one channel. got mode {image.mode}")
        if image.mode == "P":
            raise ValueError("a depth image must not have a palette, whose indices are not depth.")
        return cls(np.asarray(image, dtype=np.float32) * np.float32(meters_per_unit))
