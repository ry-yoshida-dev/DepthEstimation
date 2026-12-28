from collections.abc import Mapping
from typing import ClassVar, cast

from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from transformers import PreTrainedModel

from ..backend import DepthBackend
from ..results import DepthKind
from ..settings import EstimatorSettings
from .model import DepthModel
from .processor import DepthProcessor
from .zoedepth_model import ZoeDepthModel


class CheckpointLoader:
    """
    Loads the model and image processor of a checkpoint: a pinned one, a local folder, or any Hub repository.
    """

    DEPTH_ANYTHING_KINDS: ClassVar[dict[object, DepthKind]] = {
        None: DepthKind.RELATIVE_INVERSE,
        "relative": DepthKind.RELATIVE_INVERSE,
        "metric": DepthKind.METRIC,
    }
    """Depth kind by the ``depth_estimation_type`` of Depth Anything checkpoints, which older ones leave out."""

    @classmethod
    def load(cls, settings: EstimatorSettings, model_downloader: ModelDownloader) -> tuple[DepthModel, DepthProcessor]:
        """
        Load the checkpoint on the CPU, after checking its configuration.

        Parameters
        ----------
        settings : EstimatorSettings
            Settings naming the checkpoint.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        tuple[DepthModel, DepthProcessor]
            Model and image processor.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the checkpoint does not fit the settings, as ``check`` says.
        OSError
            If the checkpoint cannot be found, or has only pickled weights and ``weights.is_pickle_allowed`` is False.
        """
        location: TransformersLocation = model_downloader.locate(settings.backend.weights, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        cls.check(settings, loader.load_configuration())
        processor: DepthProcessor = cast(DepthProcessor, loader.load_image_processor())
        wrapper: type[DepthModel] = ZoeDepthModel if settings.backend is DepthBackend.ZOEDEPTH else DepthModel
        return wrapper(loader.load_model(cls._network_class(settings.backend)), settings.backend), processor

    @staticmethod
    def _network_class(backend: DepthBackend) -> type[PreTrainedModel]:
        if backend is DepthBackend.DPT:
            # Imported here, as transformers imports the module of a model when its class is accessed.
            from .dpt_network import DptNetwork

            return DptNetwork
        return backend.model_class

    @classmethod
    def check(cls, settings: EstimatorSettings, configuration: Mapping[str, object]) -> None:
        """
        Check that a checkpoint fits the settings.

        A wrong depth kind would silently invert every nearness, and only Depth Anything checkpoints state their kind,
        so other checkpoints are trusted to match the settings.

        Parameters
        ----------
        settings : EstimatorSettings
            Settings naming the checkpoint.
        configuration : Mapping[str, object]
            Its ``config.json``.

        Raises
        ------
        ValueError
            If the checkpoint has the architecture of another backend, a Depth Anything checkpoint outputs another
            depth kind, or a Depth Pro checkpoint has no field of view head, without which its output is not metric.
        """
        model_type: object = configuration.get("model_type")
        if model_type != settings.backend.value:
            raise ValueError(
                f"{settings.weights.name} has model_type {model_type!r}. {settings.backend} needs "
                + f"{settings.backend.value!r}."
            )
        if settings.backend is DepthBackend.DEPTH_PRO and configuration.get("use_fov_model") is not True:
            raise ValueError(f"{settings.weights.name} has no field of view head, so its depth is not metric.")
        if settings.backend is DepthBackend.DEPTH_ANYTHING:
            depth_estimation_type: object = configuration.get("depth_estimation_type")
            checkpoint_kind: DepthKind | None = cls.DEPTH_ANYTHING_KINDS.get(depth_estimation_type)
            if checkpoint_kind is not settings.depth_kind:
                raise ValueError(
                    f"{settings.weights.name} outputs {checkpoint_kind} depth "
                    + f"(depth_estimation_type {depth_estimation_type!r}). settings say {settings.depth_kind}."
                )
