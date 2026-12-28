from collections.abc import Mapping
from typing import cast, override

import torch

from .model import DepthModel


class ZoeDepthModel(DepthModel):
    """
    ZoeDepth with the metric head chosen for each image, not for the batch.

    Checkpoints with several depth ranges (indoor NYU up to 10 m, outdoor KITTI up to 80 m) classify every image, but
    ``transformers`` sums the scores of the batch and runs all of it through the one winning head. Outdoor images next
    to indoor ones would get indoor depth, so images of different ranges are run again, each range by itself.
    """

    @override
    def forward(self, pixel_values: torch.Tensor, prompt_depth: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """
        Estimate the depth of a batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images of one size, shape (B, 3, H, W).
        prompt_depth : torch.Tensor | None
            Not taken by ZoeDepth.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Depth in meters before post-processing, shape (B, H', W').

        Raises
        ------
        ValueError
            If a prompt depth is given.
        """
        if prompt_depth is not None:
            raise ValueError("ZoeDepth takes no prompt depth.")
        outputs: Mapping[str, torch.Tensor] = self.model(pixel_values=pixel_values)
        depth: torch.Tensor = outputs["predicted_depth"]
        # Absent for checkpoints with one depth range.
        domain_logits: torch.Tensor | None = outputs.get("domain_logits")
        if domain_logits is None or len(pixel_values) == 1:
            return (depth,)
        domains: torch.Tensor = domain_logits.argmax(dim=-1)
        present_domains: set[int] = set(cast(list[int], domains.tolist()))
        if len(present_domains) == 1:
            return (depth,)
        depth = depth.clone()
        for domain in present_domains:
            indices: torch.Tensor = (domains == domain).nonzero().squeeze(1)
            of_domain: Mapping[str, torch.Tensor] = self.model(pixel_values=pixel_values[indices])
            depth[indices] = of_domain["predicted_depth"]
        return (depth,)
