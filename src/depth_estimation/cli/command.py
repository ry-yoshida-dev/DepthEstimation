import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np
import yaml
from inference_engine import RuntimeSettings

from ..options import DepthBackend, DepthKind, Device, Precision, RuntimeKind
from ..result import DepthMap
from ..settings import EstimatorSettings, PresetCatalog

if TYPE_CHECKING:
    from image_container import ImageIterator


class EstimateCommand:
    """
    Command line estimating the depth of image files and directories.

    Settings come from a packaged preset (``--preset depth_anything/v2_small``), a YAML file in the preset format
    (``--config``) or a backend, depth kind and weights (``--backend``, ``--depth-kind``, ``--weights``, and
    ``--runtime`` where the weights are an export); ``--batch-size``, ``--device`` and ``--precision`` override them.
    Each image gets ``<stem>.npy`` with the raw depth values and ``<stem>.png`` with the depth in the Turbo colormap in
    the output directory. Images are read one mini-batch at a time, upright as their EXIF orientation says; files that
    cannot be used are reported on the error stream and skipped. Invalid arguments are reported before the model is
    loaded.

    Prompt Depth Anything needs a prompt depth per image, so it is available through the Python API only.

    Installed as the ``depth-estimate`` script.
    """

    PRESET_SEPARATOR: ClassVar[str] = "/"

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing results to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        cls.run(sys.argv[1:] if arguments is None else arguments, sys.stdout, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, estimate the depth of every image and write the files of each one.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream one summary line per image is written to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            cls._write_presets(output)
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        try:
            images: ImageIterator = cls._images(namespace.images, namespace.recursive, warnings)
            images.check_distinct_stems(images.paths)
            settings: EstimatorSettings = cls._settings(parser, namespace)
        except (OSError, KeyError, TypeError, ValueError) as error:
            # str() of a KeyError is the repr of its message.
            parser.error(str(error.args[0] if isinstance(error, KeyError) else error))
        output_directory: Path = namespace.output_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        for depth_map in settings.build().iter_estimate_images(image.to_PIL() for image in images):
            path: Path = Path(images.pending_paths.popleft())
            np.save(output_directory / f"{path.stem}.npy", depth_map.values)
            depth_map.to_colored_image().save(output_directory / f"{path.stem}.png")
            output.write(cls._summary(path, depth_map))
            output.flush()
        if images.skipped:
            warnings.write(f"skipped {len(images.skipped)} of {len(images)} image files.\n")

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="depth-estimate", description="Estimate the depth of images with any supported model."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.npy and <stem>.png")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument("--preset", help="packaged preset as backend/name, e.g. depth_anything/v2_small")
        parser.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument(
            "--weights", help="Hugging Face Hub model id, local checkpoint or export directory; needs --backend"
        )
        parser.add_argument("--backend", type=DepthBackend, choices=list(DepthBackend))
        parser.add_argument("--depth-kind", type=DepthKind, choices=list(DepthKind), help="what --weights outputs")
        parser.add_argument(
            "--runtime",
            type=RuntimeKind,
            choices=list(RuntimeKind),
            help="framework running --weights; omitted is pytorch, and an export needs the one it was made for "
            + "(the Triton server is localhost:8000, or that of --config)",
        )
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @classmethod
    def _settings(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> EstimatorSettings:
        sources: list[object] = [namespace.preset, namespace.config, namespace.weights]
        if sum(source is not None for source in sources) != 1:
            parser.error("exactly one of --preset, --config or --weights is required.")
        weights_options: list[object] = [namespace.backend, namespace.depth_kind, namespace.runtime]
        if namespace.weights is None and any(option is not None for option in weights_options):
            parser.error("--backend, --depth-kind and --runtime only apply to --weights.")
        settings: EstimatorSettings
        if namespace.preset is not None:
            backend_name, _, preset_name = str(namespace.preset).partition(cls.PRESET_SEPARATOR)
            settings = PresetCatalog.load(DepthBackend(backend_name), preset_name)
        elif namespace.config is not None:
            try:
                settings = PresetCatalog.load_file(namespace.config)
            except (AttributeError, yaml.YAMLError) as error:
                # A field of the wrong type fails where the settings use it, before its type is checked.
                parser.error(f"{namespace.config} is malformed: {error}")
        else:
            if namespace.backend is None or namespace.depth_kind is None:
                parser.error("--weights needs --backend and --depth-kind.")
            settings = EstimatorSettings(
                backend=namespace.backend,
                weights_path=str(namespace.weights),
                depth_kind=namespace.depth_kind,
                execution=RuntimeSettings(
                    runtime=RuntimeKind.PYTORCH if namespace.runtime is None else namespace.runtime
                ),
            )
        if settings.backend.is_prompt_depth_required:
            raise ValueError(f"{settings.backend} needs a prompt depth per image; use the Python API.")
        execution: RuntimeSettings = settings.execution
        return replace(
            settings,
            execution=replace(
                execution,
                batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
                device=execution.device if namespace.device is None else namespace.device,
                precision=execution.precision if namespace.precision is None else namespace.precision,
            ),
        )

    @staticmethod
    def _images(paths: Sequence[str], is_recursive: bool, warnings: TextIO) -> "ImageIterator":
        # Imported here because it loads OpenCV and PyTorch, which --help and --list-presets do not need.
        from image_container import Extention, HighBitDepth, ImageFormat, ImageIterator

        directory_extensions: tuple[Extention, ...] = (
            Extention.JPG,
            Extention.JPEG,
            Extention.PNG,
            Extention.BMP,
            Extention.WEBP,
            Extention.GIF,
            Extention.TIFF,
        )
        return ImageIterator(
            image_format=ImageFormat.PIL,
            paths=ImageIterator.find_paths(paths, is_recursive=is_recursive, extensions=directory_extensions),
            high_bit_depth=HighBitDepth.RAISE,
            is_unreadable_skipped=True,
            warnings=warnings,
        )

    @staticmethod
    def _summary(path: Path, depth_map: DepthMap) -> str:
        return (
            f"{path}: {depth_map.width}x{depth_map.height} {depth_map.kind} "
            + f"[{depth_map.values.min():.3f}, {depth_map.values.max():.3f}]\n"
        )

    @classmethod
    def _write_presets(cls, output: TextIO) -> None:
        names: list[str] = [
            f"{backend.value}{cls.PRESET_SEPARATOR}{name}"
            for backend in DepthBackend
            for name in PresetCatalog.names(backend)
        ]
        output.write("\n".join(names) + "\n")
