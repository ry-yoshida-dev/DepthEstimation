from enum import IntEnum


class DepthImageAxis(IntEnum):
    """
    Axes of an image or prompt depth input whose length an exported graph may leave open, by position in
    ``(B, C, H, W)``.
    """

    BATCH = 0
    HEIGHT = 2
    WIDTH = 3
