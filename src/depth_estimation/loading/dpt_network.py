from typing import ClassVar

from transformers import DPTConfig, DPTForDepthEstimation


class DptNetwork(DPTForDepthEstimation):
    """
    DPT that loads from checkpoints without the weights it never uses.

    The first fusion layer has no earlier features to merge, so its first residual block never runs. Checkpoints such as
    ``Intel/dpt-large`` leave that block out, which must not count as a checkpoint lacking weights of the model.

    Parameters
    ----------
    config : DPTConfig
        Configuration of the checkpoint.
    """

    UNUSED_WEIGHTS: ClassVar[str] = r"^neck\.fusion_stage\.layers\.0\.residual_layer1\."

    def __init__(self, config: DPTConfig) -> None:
        super().__init__(config)
        self._keys_to_ignore_on_load_missing = {*(self._keys_to_ignore_on_load_missing or ()), self.UNUSED_WEIGHTS}
