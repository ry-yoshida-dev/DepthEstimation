from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, cast

import torch
from array_type import Float32Array
from inference_engine import ModelRuntime, RuntimeKind, TorchModelRuntime, TorchRuntime
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers.modeling_outputs import DepthEstimatorOutput

from ..estimator import DepthEstimator
from ..options import DepthBackend
from ..prompt import PromptDepth
from ..result import DepthMap
from ..settings import EstimatorSettings
from .checkpoint_config import CheckpointConfig
from .export import DepthExportManifest
from .graph import DepthGraph
from .prediction import Prediction
from .processor import DepthProcessor


class TransformersDepthEstimator(DepthEstimator):
    """
    Depth estimator backed by a ``transformers`` depth estimation model, or its export, and its image processor.

    The processor prepares the images and turns raw outputs into depth, and a ``ModelRuntime`` (PyTorch, ONNX Runtime
    or Triton) runs the ``DepthGraph`` between them, so every runtime shares this path. Processors keep the aspect
    ratio, so images of one mini-batch may reach the model at different sizes. Images whose model inputs have the same
    shape share one forward pass; depth maps are returned in input order at the size of their image.

    Subclasses adapt what a family does differently: extra processor inputs and how outputs are post-processed.
    """

    BACKENDS: ClassVar[frozenset[DepthBackend]] = frozenset(
        {DepthBackend.DEPTH_ANYTHING, DepthBackend.DPT, DepthBackend.GLPN, DepthBackend.TIPSV2_DPT}
    )

    def __init__(self, settings: EstimatorSettings) -> None:
        """
        Load the image processor, and the model of the checkpoint or the graph of the export.

        Parameters
        ----------
        settings : EstimatorSettings
            Checkpoint or export, depth kind, batching and runtime.

        Raises
        ------
        ValueError
            If the checkpoint or export belongs to another backend or contradicts ``depth_kind``, the export was made
            for another runtime, or a Depth Pro checkpoint has no field of view head.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        """
        super().__init__(settings)
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            runtime: TorchRuntime = TorchRuntime(settings.execution.device, settings.execution.precision)
            loader: TransformersLoader = settings.checkpoint_loader()
            CheckpointConfig.read(loader).validate(settings)
            self._processor: DepthProcessor = cast(DepthProcessor, loader.load_image_processor())
            self._graph: ModelRuntime = TorchModelRuntime(
                DepthGraph(loader.load_model(DepthGraph.model_class(settings.backend)), settings.backend),
                runtime,
                DepthGraph.input_names(settings.backend),
                DepthGraph.output_names(settings.backend),
            )
        else:
            directory: Path = Path(settings.weights_path)
            manifest: DepthExportManifest = DepthExportManifest.read(directory)
            manifest.validate(settings)
            self._processor = cast(DepthProcessor, settings.checkpoint_loader().load_image_processor())
            self._graph = settings.execution.open_model(directory, manifest.estimator)

    def _estimate_mini_batch(
        self, images: Sequence[Image.Image], prompt_depths: Sequence[PromptDepth | None]
    ) -> list[DepthMap]:
        inputs: Mapping[str, Sequence[torch.Tensor]] = self._processor(
            images=list(images), **self._processor_arguments(prompt_depths)
        )
        groups: defaultdict[tuple[torch.Size, ...], list[int]] = defaultdict(list)
        for index in range(len(images)):
            groups[tuple(tensors[index].shape for tensors in inputs.values())].append(index)
        depth_maps: dict[int, DepthMap] = {}
        for indices in groups.values():
            depth_maps |= zip(
                indices, self._estimate_group(inputs, indices, [images[index] for index in indices]), strict=True
            )
        return [depth_maps[index] for index in range(len(images))]

    def _estimate_group(
        self, inputs: Mapping[str, Sequence[torch.Tensor]], indices: Sequence[int], images: Sequence[Image.Image]
    ) -> list[DepthMap]:
        tensors: dict[str, torch.Tensor] = self._graph.run_tensors(
            {name: torch.stack([values[index] for index in indices]) for name, values in inputs.items()}
        )
        # Interpolation of the post-processing does not support half precision on every device.
        outputs: DepthEstimatorOutput = DepthEstimatorOutput()
        for name, tensor in tensors.items():
            outputs[name] = tensor.float()
        predictions: list[Prediction] = self._post_process(outputs, [(image.height, image.width) for image in images])
        return [self._to_depth_map(prediction, image) for prediction, image in zip(predictions, images, strict=True)]

    def _processor_arguments(self, prompt_depths: Sequence[PromptDepth | None]) -> dict[str, object]:
        return {}

    def _post_process(self, outputs: DepthEstimatorOutput, image_sizes: Sequence[tuple[int, int]]) -> list[Prediction]:
        return self._processor.post_process_depth_estimation(outputs, target_sizes=list(image_sizes))

    def _to_depth_map(self, prediction: Prediction, image: Image.Image) -> DepthMap:
        return DepthMap(values=self._to_array(prediction, image), kind=self.settings.depth_kind)

    @staticmethod
    def _to_array(prediction: Prediction, image: Image.Image) -> Float32Array:
        depth: torch.Tensor = prediction["predicted_depth"]
        return depth.reshape(image.height, image.width).float().cpu().numpy()
