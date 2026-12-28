import argparse
import os
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, TextIO

import numpy as np
import yaml
from image_container import HighBitDepth, ImageExtension, ImageFormat, ImageIterator, SkippedImageFile
from inference_engine import Device, Precision, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image

from ..backend import DepthBackend
from ..estimator import DepthEstimator
from ..estimator_loader import EstimatorLoader
from ..presets import ESTIMATOR_PRESETS
from ..results import DepthKind, DepthMap
from ..settings import EstimatorSettings


class EstimateCommand:
    """
    Command line estimating the depth of image files and directories.

    Settings come from a packaged preset (``--preset depth_anything/v2_small``), a YAML file in the preset format
    (``--config``) or a backend, depth kind and weights (``--backend``, ``--depth-kind``, ``--weights``, and
    ``--runtime`` where the weights are an export); ``--batch-size``, ``--device`` and ``--precision`` override them.
    Each image gets ``<stem>.npy`` with the raw depth values and ``<stem>.png`` with the depth in the Turbo colormap in
    the output directory. Images are read one mini-batch at a time, upright as their EXIF orientation says; files that
    cannot be read or that the model cannot take are reported on the error stream and skipped. Invalid arguments are
    reported before the model is loaded.

    Prompt Depth Anything needs a prompt depth per image, so it is available through the Python API only.

    Installed as the ``depth-estimate`` script.
    """

    IMAGE_EXTENSIONS: ClassVar[tuple[ImageExtension, ...]] = (
        ImageExtension.JPG,
        ImageExtension.JPEG,
        ImageExtension.PNG,
        ImageExtension.BMP,
        ImageExtension.WEBP,
        ImageExtension.GIF,
        ImageExtension.TIFF,
    )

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
            output.write("\n".join(ESTIMATOR_PRESETS.names()) + "\n")
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        try:
            images: ImageIterator = ImageIterator(
                image_format=ImageFormat.PIL,
                paths=ImageIterator.find_paths(
                    namespace.images, is_recursive=namespace.recursive, extensions=cls.IMAGE_EXTENSIONS
                ),
                high_bit_depth=HighBitDepth.RAISE,
                is_unreadable_skipped=True,
                warnings=warnings,
            )
            images.check_distinct_stems(images.paths)
            output_directory: Path = namespace.output_directory
            cls._check_images_are_kept(images.paths, output_directory)
            settings: EstimatorSettings = cls._settings(parser, namespace)
            output_directory.mkdir(parents=True, exist_ok=True)
            cls._check_outputs_are_distinct(images.paths, output_directory)
        except (OSError, KeyError, TypeError, ValueError) as error:
            # str() of a KeyError is the repr of its message.
            parser.error(str(error.args[0] if isinstance(error, KeyError) else error))
        estimator: DepthEstimator = EstimatorLoader.load(settings)
        for depth_map in estimator.iter_estimate_images(cls._usable_images(images, estimator, warnings)):
            path: Path = Path(images.pending_paths.popleft())
            values_path, rendering_path = cls._output_paths(path, output_directory)
            np.save(values_path, depth_map.values)
            depth_map.to_colored_image().save(rendering_path)
            output.write(cls._summary(path, depth_map))
            output.flush()
        if images.skipped:
            warnings.write(f"skipped {len(images.skipped)} of {len(images)} image files.\n")

    @staticmethod
    def _output_paths(path: Path, output_directory: Path) -> tuple[Path, Path]:
        return output_directory / f"{path.stem}.npy", output_directory / f"{path.stem}.png"

    @classmethod
    def _check_images_are_kept(cls, paths: Sequence[str], output_directory: Path) -> None:
        # Comparing the files, not their names, covers file systems that ignore case, and links.
        images: dict[tuple[int, int], str] = {}
        for path in paths:
            status: os.stat_result = Path(path).stat()
            images[status.st_dev, status.st_ino] = path
        for image_path in map(Path, paths):
            for output_path in cls._output_paths(image_path, output_directory):
                if output_path.exists():
                    replaced: os.stat_result = output_path.stat()
                    image: str | None = images.get((replaced.st_dev, replaced.st_ino))
                    if image is not None:
                        raise ValueError(
                            f"{output_path} would overwrite the image {image}; choose another --output-directory."
                        )

    @staticmethod
    def _check_outputs_are_distinct(paths: Sequence[str], output_directory: Path) -> None:
        stems: defaultdict[str, list[str]] = defaultdict(list)
        for path in map(Path, paths):
            stems[unicodedata.normalize("NFC", path.stem).casefold()].append(path.stem)
        # Whether names differing in case or Unicode form are one file depends on the file system, so it is asked.
        # Creating the directory also finds out before the model is loaded that nothing can be written.
        with TemporaryDirectory(dir=output_directory) as probe_directory:
            for similar_stems in stems.values():
                if len(similar_stems) == 1:
                    continue
                for stem in similar_stems:
                    probe: Path = Path(probe_directory, stem)
                    if probe.exists():
                        raise ValueError(
                            f"images would overwrite each other's output, sharing the names {similar_stems} in "
                            + f"{output_directory}."
                        )
                    probe.touch()

    @staticmethod
    def _usable_images(images: ImageIterator, estimator: DepthEstimator, warnings: TextIO) -> Iterator[Image.Image]:
        for container in images:
            image: Image.Image = container.to_PIL()
            try:
                estimator.check_image(image)
            except ValueError as error:
                # Reported like the files the iterator cannot read; this one is the last it queued.
                skipped: SkippedImageFile = SkippedImageFile(path=images.pending_paths.pop(), reason=str(error))
                images.skipped.append(skipped)
                warnings.write(f"skipping {skipped.path}: {skipped.reason}\n")
                continue
            yield image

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
            "--weights", help="pinned name, Hub repository id, checkpoint or export directory; needs --backend"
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
            settings = ESTIMATOR_PRESETS.load(namespace.preset)
        elif namespace.config is not None:
            try:
                settings = ESTIMATOR_PRESETS.load_file(namespace.config)
            except (AttributeError, yaml.YAMLError) as error:
                # A field of the wrong type fails where the settings use it, before its type is checked.
                parser.error(f"{namespace.config} is malformed: {error}")
        else:
            if namespace.backend is None or namespace.depth_kind is None:
                parser.error("--weights needs --backend and --depth-kind.")
            settings = EstimatorSettings(
                backend=namespace.backend,
                weights=WeightsSettings(name=str(namespace.weights)),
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
    def _summary(path: Path, depth_map: DepthMap) -> str:
        return (
            f"{path}: {depth_map.width}x{depth_map.height} {depth_map.kind} "
            + f"[{depth_map.values.min():.3f}, {depth_map.values.max():.3f}]\n"
        )
