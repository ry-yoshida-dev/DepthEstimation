from enum import StrEnum


class DepthTensorName(StrEnum):
    """
    Names of the inputs and outputs of a depth graph, as the ``transformers`` models and processors name them.

    Attributes
    ----------
    PIXEL_VALUES : str
        Input: processed images, shape (B, 3, H, W).
    PROMPT_DEPTH : str
        Input of Prompt Depth Anything: prompt depths in meters, shape (B, 1, h, w).
    PREDICTED_DEPTH : str
        Output: depth of every image before post-processing, shape (B, H', W').
    FIELD_OF_VIEW : str
        Output of Depth Pro: horizontal field of view of every image in degrees, shape (B,).
    """

    PIXEL_VALUES = "pixel_values"
    PROMPT_DEPTH = "prompt_depth"
    PREDICTED_DEPTH = "predicted_depth"
    FIELD_OF_VIEW = "field_of_view"
