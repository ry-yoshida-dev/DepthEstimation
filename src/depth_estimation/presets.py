"""The packaged presets, each naming weights with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .settings import EstimatorSettings

ESTIMATOR_PRESETS: PresetCatalog[EstimatorSettings] = PresetCatalog(
    EstimatorSettings, package="depth_estimation", section="estimator"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``EstimatorLoader.load(ESTIMATOR_PRESETS.load("depth_anything/v2_small"))`` is the shortest way to an estimator, and
``load_file`` reads an edited copy of a preset.
"""
