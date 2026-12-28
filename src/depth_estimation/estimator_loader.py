from dataclasses import replace
from pathlib import Path
from typing import cast

from inference_engine import RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader
from model_loader.transformers import TransformersLoader

from .estimator import DepthEstimator
from .export import ExportedDepthModels
from .loading import CheckpointLoader, DepthProcessor
from .settings import EstimatorSettings


class EstimatorLoader:
    """
    Loads the estimator of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @classmethod
    def load(cls, settings: EstimatorSettings, model_downloader: ModelDownloader | None = None) -> DepthEstimator:
        """
        Load an estimator.

        The intended use is checked first, before anything is downloaded, against the licensing of the weights: their
        license combined with the terms of their training datasets for pinned weights, ``weights.license`` or else
        ``license_kit.UNDECLARED_LICENSE`` for any other. For an export, the use is checked for the weights it was
        made from.

        Parameters
        ----------
        settings : EstimatorSettings
            Backend, weights, depth kind and how the estimator runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        DepthEstimator
            Loaded estimator.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If a license or revision is given for pinned weights, the checkpoint or export belongs to another backend or
            contradicts ``depth_kind``, a Depth Pro checkpoint has no field of view head, or the export was made for
            another runtime.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has only pickled weights and
            ``weights.is_pickle_allowed`` is False.
        RuntimeError
            If the device, or the provider of ONNX Runtime running on it, is not available.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                license: LicenseExpression = downloader.check_use(settings.backend.weights, settings.weights)
                placement: TorchDevicePlacement = TorchDevicePlacement(
                    settings.execution.device, settings.execution.precision
                )
                model, processor = CheckpointLoader.load(settings, downloader)
                return DepthEstimator(
                    settings=settings,
                    processor=processor,
                    model=TorchModelRuntime(model, placement, model.input_names, model.output_names),
                    license=license,
                )
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                return cls._load_export(settings, downloader)

    @staticmethod
    def _load_export(settings: EstimatorSettings, model_downloader: ModelDownloader) -> DepthEstimator:
        directory: Path = Path(settings.weights.name).expanduser()
        exported_models: ExportedDepthModels = ExportedDepthModels.read(directory)
        exported_models.check_runtime(settings.execution.runtime, directory)
        for name, exported, requested in (
            ("backend", exported_models.backend, settings.backend),
            ("depth_kind", exported_models.depth_kind, settings.depth_kind),
        ):
            if exported != requested:
                raise ValueError(f"{directory} was exported with {name} {exported}, not {requested}.")
        license: LicenseExpression = model_downloader.check_use(
            settings.backend.weights, replace(settings.weights, name=exported_models.source_weights)
        )
        # The processor was saved as in a checkpoint folder, without its model.
        loader: TransformersLoader = TransformersLoader(
            model_downloader.hub_settings.pretrained_keywords(settings.weights.name)
        )
        return DepthEstimator(
            settings=settings,
            processor=cast(DepthProcessor, loader.load_image_processor()),
            model=settings.execution.open_model(directory, exported_models.estimator),
            license=license,
        )
