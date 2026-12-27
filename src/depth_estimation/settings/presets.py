from pathlib import Path
from typing import ClassVar

import dictconfig_handler

from ..options import DepthBackend
from .estimator import EstimatorSettings


class PresetCatalog:
    """
    Reads the YAML presets shipped with the package, and YAML files of the same format, into ``EstimatorSettings``.

    Presets live in ``config/<backend>/<name>.yaml`` inside the package, e.g. ``depth_anything/v2_small``; each holds
    the settings in its ``estimator`` section.
    """

    PRESETS: ClassVar[dictconfig_handler.PresetCatalog[EstimatorSettings]] = dictconfig_handler.PresetCatalog(
        EstimatorSettings, package="depth_estimation", section="estimator"
    )

    @classmethod
    def names(cls, backend: DepthBackend) -> tuple[str, ...]:
        """
        Names of the presets of one backend.

        Parameters
        ----------
        backend : DepthBackend
            Backend whose presets are listed.

        Returns
        -------
        tuple[str, ...]
            Preset names in alphabetical order, e.g. ``("distill_large", ...)``.
        """
        prefix: str = f"{backend.value}/"
        return tuple(name.removeprefix(prefix) for name in cls.PRESETS.names() if name.startswith(prefix))

    @classmethod
    def load(cls, backend: DepthBackend, name: str) -> EstimatorSettings:
        """
        Read a preset shipped with the package.

        Parameters
        ----------
        backend : DepthBackend
            Backend of the preset.
        name : str
            Preset name, e.g. ``"v2_small"``.

        Returns
        -------
        EstimatorSettings
            Settings of the preset.

        Raises
        ------
        KeyError
            If the backend has no preset of that name.
        """
        return cls.PRESETS.load(f"{backend.value}/{name}")

    @classmethod
    def load_file(cls, path: Path) -> EstimatorSettings:
        """
        Read a YAML file in the preset format, e.g. a copied and edited preset.

        Parameters
        ----------
        path : Path
            YAML file with a ``estimator`` section.

        Returns
        -------
        EstimatorSettings
            Settings of the file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        KeyError
            If the file has no ``estimator`` section.
        TypeError, ValueError, AttributeError
            If the section is invalid, as ``EstimatorSettings.from_mapping`` says.
        """
        return cls.PRESETS.load_file(path)
