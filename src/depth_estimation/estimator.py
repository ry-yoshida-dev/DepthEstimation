from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched

import torch
from image_container import HighBitDepth, PILImageContainer
from inference_engine import ModelRuntime
from license_kit import LicenseExpression
from PIL import Image
from transformers.modeling_outputs import DepthEstimatorOutput

from .backend import DepthBackend
from .loading import DepthModel, DepthProcessor, Prediction
from .prompt import PromptDepth
from .results import DepthMap
from .settings import EstimatorSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class DepthEstimator:
    """
    Estimates the depth of images with the model of its settings, on any runtime; ``EstimatorLoader`` creates it.

    The image processor of the checkpoint prepares the images and turns raw outputs into depth. Processors keep the
    aspect ratio, so images of one mini-batch may reach the model at different sizes; those whose model inputs have the
    same shape share one forward pass.

    Images of any 8-bit mode are converted to RGB with transparency composited over white, since colors under fully
    transparent pixels are arbitrary. High bit depths are rejected, because their scale is the caller's to choose,
    and so are images too small or too elongated for the processor, as ``check_image`` says.

    Attributes
    ----------
    settings : EstimatorSettings
        Settings the model was loaded with.
    processor : DepthProcessor
        Image processor of the checkpoint.
    model : ModelRuntime
        Model from the arrays of the processor to the raw depth.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    """

    settings: EstimatorSettings
    processor: DepthProcessor
    model: ModelRuntime
    license: LicenseExpression

    def check_image(self, image: Image.Image) -> None:
        """
        Check that the model can take an image, from its mode and size alone.

        Some processors round the sides of the model input down to nothing: GLPN for images with a side below 32
        pixels, Depth Anything for a side about 75 times shorter than the other. Every image is checked before it is
        estimated; call this to sort out unusable images of a stream beforehand.

        Parameters
        ----------
        image : Image.Image
            Image to check.

        Raises
        ------
        ValueError
            If the image has a high bit depth or no pixels, or is too small or too elongated for the processor.
        """
        HighBitDepth.RAISE.to_8_bit(image)
        width, height = image.size
        if width == 0 or height == 0:
            raise ValueError(f"an image of {width}x{height} pixels has no depth.")
        message: str = f"an image of {width}x{height} pixels is too small or too elongated for the image processor."
        # A tensor without data goes through the arithmetic of the processor only, so its rules are not repeated here.
        probe: torch.Tensor = torch.empty((3, height, width), dtype=torch.uint8, device="meta")
        try:
            pixel_values: torch.Tensor = self.processor(images=[probe])[DepthModel.PIXEL_VALUES][0]
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"{message} {error}") from error
        if pixel_values.numel() == 0:
            raise ValueError(message)

    def estimate(self, image: Image.Image, prompt_depth: PromptDepth | None = None) -> DepthMap:
        """
        Estimate the depth of a single image.

        Parameters
        ----------
        image : Image.Image
            Input image.
        prompt_depth : PromptDepth | None
            Prompt depth of the image; required by ``PROMPT_DEPTH_ANYTHING`` and rejected by other backends.

        Returns
        -------
        DepthMap
            Depth at the size of the image.

        Raises
        ------
        ValueError
            If ``check_image`` refuses the image or the prompt depth breaks the rules of the backend.
        """
        return self.estimate_images([image], None if prompt_depth is None else [prompt_depth])[0]

    def estimate_images(
        self, images: Sequence[Image.Image], prompt_depths: Sequence[PromptDepth] | None = None
    ) -> list[DepthMap]:
        """
        Estimate the depth of many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and 8-bit mode.
        prompt_depths : Sequence[PromptDepth] | None
            One prompt depth per image; required by ``PROMPT_DEPTH_ANYTHING`` and rejected by other backends.

        Returns
        -------
        list[DepthMap]
            One depth map per image, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty, ``check_image`` refuses an image, or the prompt depths break the rules of the
            backend or differ in number from the images; raised before any image is estimated.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        if prompt_depths is not None and len(prompt_depths) != len(images):
            raise ValueError(f"expected one prompt depth per image ({len(images)}). got {len(prompt_depths)}")
        self._validate_prompt_depth_use(prompt_depths is not None)
        return list(self._iter_mini_batches(list(self._iter_checked(images)), prompt_depths))

    def iter_estimate_images(
        self, images: Iterable[Image.Image], prompt_depths: Iterable[PromptDepth] | None = None
    ) -> Iterator[DepthMap]:
        """
        Estimate the depth of a stream of images, reading one mini-batch at a time, so memory stays bounded.

        Parameters
        ----------
        images : Iterable[Image.Image]
            Input images of arbitrary size and 8-bit mode; consumed lazily.
        prompt_depths : Iterable[PromptDepth] | None
            One prompt depth per image; required by ``PROMPT_DEPTH_ANYTHING`` and rejected by other backends.

        Returns
        -------
        Iterator[DepthMap]
            One depth map per image, in input order.

        Raises
        ------
        ValueError
            If the prompt depths break the rules of the backend; raised at the call. Images
            ``check_image`` refuses and streams of different lengths raise while iterating.
        """
        self._validate_prompt_depth_use(prompt_depths is not None)
        return self._iter_mini_batches(self._iter_checked(images), prompt_depths)

    def _iter_checked(self, images: Iterable[Image.Image]) -> Iterator[Image.Image]:
        # The check depends on nothing else, so the frames of a video are checked once.
        checked: set[tuple[str, tuple[int, int]]] = set()
        for image in images:
            if (image.mode, image.size) not in checked:
                self.check_image(image)
                checked.add((image.mode, image.size))
            yield image

    def _iter_mini_batches(
        self, images: Iterable[Image.Image], prompt_depths: Iterable[PromptDepth] | None
    ) -> Iterator[DepthMap]:
        requests: Iterable[tuple[Image.Image, PromptDepth | None]] = (
            ((image, None) for image in images) if prompt_depths is None else zip(images, prompt_depths, strict=True)
        )
        for mini_batch in batched(requests, self.settings.execution.batch_size):
            yield from self._estimate_mini_batch(
                [self._to_rgb(image) for image, _ in mini_batch],
                [prompt_depth for _, prompt_depth in mini_batch],
            )

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        return PILImageContainer.from_pil(image, high_bit_depth=HighBitDepth.RAISE).value

    def _validate_prompt_depth_use(self, is_prompt_depth_given: bool) -> None:
        is_required: bool = self.settings.backend.is_prompt_depth_required
        if is_required and not is_prompt_depth_given:
            raise ValueError(f"{self.settings.backend} needs a prompt depth for every image.")
        if is_prompt_depth_given and not is_required:
            raise ValueError(f"{self.settings.backend} does not accept a prompt depth.")

    def _estimate_mini_batch(
        self, images: Sequence[Image.Image], prompt_depths: Sequence[PromptDepth | None]
    ) -> list[DepthMap]:
        prompts: list[PromptDepth] = [prompt_depth for prompt_depth in prompt_depths if prompt_depth is not None]
        prompt_arguments: dict[str, object] = {}
        if prompts:
            # The model normalizes the prompt and scales its output back in its own precision, where the distances of a
            # nearly flat scene round to one value and every pixel becomes NaN. Normalized prompts pass it unchanged,
            # and _estimate_group scales the output in float32. The processor must not scale them from millimeters.
            prompt_arguments = {
                "prompt_depth": [prompt.normalized() for prompt in prompts],
                "prompt_scale_to_meter": 1.0,
            }
        inputs: Mapping[str, Sequence[torch.Tensor]] = self.processor(images=list(images), **prompt_arguments)
        groups: defaultdict[tuple[torch.Size, ...], list[int]] = defaultdict(list)
        for index in range(len(images)):
            groups[tuple(tensors[index].shape for tensors in inputs.values())].append(index)
        depth_maps: dict[int, DepthMap] = {}
        for indices in groups.values():
            group: list[DepthMap] = self._estimate_group(
                inputs,
                indices,
                [images[index] for index in indices],
                [prompts[index] for index in indices] if prompts else [],
            )
            depth_maps |= zip(indices, group, strict=True)
        return [depth_maps[index] for index in range(len(images))]

    def _estimate_group(
        self,
        inputs: Mapping[str, Sequence[torch.Tensor]],
        indices: Sequence[int],
        images: Sequence[Image.Image],
        prompts: Sequence[PromptDepth],
    ) -> list[DepthMap]:
        tensors: dict[str, torch.Tensor] = self.model.run_tensors(
            {name: torch.stack([values[index] for index in indices]) for name, values in inputs.items()}
        )
        # Interpolation of the post-processing does not support half precision on every device.
        outputs: DepthEstimatorOutput = DepthEstimatorOutput()
        for name, tensor in tensors.items():
            outputs[name] = tensor.float()
        if prompts:
            depth: torch.Tensor = tensors["predicted_depth"].float()
            scales: torch.Tensor = torch.tensor([[prompt.extent, prompt.lowest] for prompt in prompts])
            extents, lowest = scales.to(depth.device)[:, :, None, None].unbind(dim=1)
            outputs["predicted_depth"] = depth * extents + lowest
        image_sizes: list[tuple[int, int]] = [(image.height, image.width) for image in images]
        # The processor of ZoeDepth pads images against boundary artifacts and cuts the padding by their sizes.
        padding_arguments: dict[str, object] = (
            {"source_sizes": image_sizes} if self.settings.backend is DepthBackend.ZOEDEPTH else {}
        )
        predictions: list[Prediction] = self.processor.post_process_depth_estimation(
            outputs, target_sizes=image_sizes, **padding_arguments
        )
        return [self._to_depth_map(prediction, image) for prediction, image in zip(predictions, images, strict=True)]

    def _to_depth_map(self, prediction: Prediction, image: Image.Image) -> DepthMap:
        field_of_view: torch.Tensor | None = prediction.get("field_of_view")
        focal_length: torch.Tensor | None = prediction.get("focal_length")
        return DepthMap(
            values=prediction["predicted_depth"].reshape(image.height, image.width).float().cpu().numpy(),
            kind=self.settings.depth_kind,
            focal_length_pixels=None if focal_length is None else float(focal_length),
            field_of_view_degrees=None if field_of_view is None else float(field_of_view),
        )
