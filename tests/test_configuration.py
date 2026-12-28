from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import yaml
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonProtocol,
)
from license_kit import UNDECLARED_LICENSE, License, UseRestrictionError
from model_downloader import ModelDownloader, ModelWeights, WeightsSettings
from use_policies import COMMERCIAL

import depth_estimation
from depth_estimation import ESTIMATOR_PRESETS, DepthBackend, DepthKind, EstimatorLoader, EstimatorSettings

PRESET_DIRECTORY: Path = Path(depth_estimation.__file__).parent / "config"
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.glob("*/*.yaml"))


def test_every_backend_has_presets() -> None:
    assert {path.parent.name for path in PRESET_PATHS} == {backend.value for backend in DepthBackend}


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_preset_loads_and_lists_every_field(path: Path) -> None:
    section: object = yaml.safe_load(path.read_text(encoding="utf-8"))["estimator"]
    assert isinstance(section, dict)
    assert set(section) == {field.name for field in fields(EstimatorSettings)}
    assert set(section["weights"]) == {field.name for field in fields(WeightsSettings)}
    settings: EstimatorSettings = ESTIMATOR_PRESETS.load(f"{path.parent.name}/{path.stem}")
    # Compared with the options nested in it, so that a new option of InferenceEngine is not left out.
    assert section["execution"] == asdict(settings.execution)
    assert settings.backend.value == path.parent.name


def test_catalog_lists_names_and_rejects_unknown() -> None:
    assert "depth_anything/v2_small" in ESTIMATOR_PRESETS.names()
    with pytest.raises(KeyError, match="no preset"):
        ESTIMATOR_PRESETS.load("dpt/missing")


def test_catalog_loads_file(tmp_path: Path) -> None:
    path: Path = tmp_path / "settings.yaml"
    path.write_text("estimator:\n  backend: glpn\n  weights: {name: local}\n  depth_kind: metric\n", encoding="utf-8")
    settings: EstimatorSettings = ESTIMATOR_PRESETS.load_file(path)
    assert settings == EstimatorSettings(
        backend=DepthBackend.GLPN, weights=WeightsSettings(name="local"), depth_kind=DepthKind.METRIC
    )
    with pytest.raises(FileNotFoundError):
        ESTIMATOR_PRESETS.load_file(tmp_path / "missing.yaml")


def test_execution_section_reads_the_runtime_options(tmp_path: Path) -> None:
    path: Path = tmp_path / "settings.yaml"
    path.write_text(
        """
estimator:
  backend: glpn
  weights: {name: exports/glpn}
  depth_kind: metric
  execution:
    runtime: onnx
    device: cuda
    onnx_runtime: {accelerator: cuda}
    triton_protocol: grpc
""",
        encoding="utf-8",
    )
    assert ESTIMATOR_PRESETS.load_file(path).execution == RuntimeSettings(
        runtime=RuntimeKind.ONNX,
        device=Device.CUDA,
        onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CUDA),
        triton_protocol=TritonProtocol.GRPC,
    )


def test_invalid_settings_raise() -> None:
    with pytest.raises(ValueError, match="cannot output"):
        EstimatorSettings(
            backend=DepthBackend.ZOEDEPTH, weights=WeightsSettings(name="x"), depth_kind=DepthKind.RELATIVE_INVERSE
        )


@pytest.mark.parametrize("backend", list(DepthBackend))
def test_float16_is_refused_where_it_overflows(backend: DepthBackend) -> None:
    def settings(precision: Precision) -> EstimatorSettings:
        return EstimatorSettings(
            backend=backend,
            weights=WeightsSettings(name="x"),
            depth_kind=DepthKind.METRIC,
            execution=RuntimeSettings(precision=precision),
        )

    settings(Precision.BFLOAT16)
    if backend in {DepthBackend.ZOEDEPTH, DepthBackend.TIPSV2_DPT}:
        with pytest.raises(ValueError, match="overflows in float16"):
            settings(Precision.FLOAT16)
    else:
        settings(Precision.FLOAT16)


def test_every_preset_but_glpn_names_a_pinned_checkpoint_of_its_backend() -> None:
    undeclared: list[str] = []
    pinned: set[str] = set()
    for name in ESTIMATOR_PRESETS.names():
        settings: EstimatorSettings = ESTIMATOR_PRESETS.load(name)
        if settings.weights.name not in settings.backend.weights:
            undeclared.append(name)
            continue
        weights: ModelWeights = settings.backend.weights.get(settings.weights.name)
        assert weights.name == settings.weights.name
        pinned.add(weights.name)
    assert undeclared == ["glpn/nyu"]
    assert pinned == {name for backend in DepthBackend for name in backend.weights.names}


@pytest.mark.parametrize(
    "name", ["depth_anything/v2_large", "depth_anything/v2_metric_indoor_base", "depth_pro/base", "glpn/nyu"]
)
def test_commercial_use_the_terms_do_not_allow_is_refused_before_download(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*arguments: object) -> None:
        raise AssertionError("downloaded")

    monkeypatch.setattr(ModelDownloader, "download", refuse)
    with pytest.raises(UseRestrictionError):
        EstimatorLoader.load(ESTIMATOR_PRESETS.load(name), ModelDownloader(use_policy=COMMERCIAL))


def test_the_license_of_a_folder_is_the_declared_one(tiny_depth_anything_directory: Path) -> None:
    settings: EstimatorSettings = EstimatorSettings(
        backend=DepthBackend.DEPTH_ANYTHING,
        weights=WeightsSettings(name=str(tiny_depth_anything_directory)),
        depth_kind=DepthKind.RELATIVE_INVERSE,
        execution=RuntimeSettings(device=Device.CPU),
    )
    assert EstimatorLoader.load(settings).license is UNDECLARED_LICENSE
    licensed: WeightsSettings = replace(settings.weights, license=License.MIT)
    downloader: ModelDownloader = ModelDownloader(use_policy=COMMERCIAL)
    assert EstimatorLoader.load(replace(settings, weights=licensed), downloader).license is License.MIT


def test_backend_capabilities() -> None:
    both_kinds: frozenset[DepthKind] = frozenset(DepthKind)
    assert DepthBackend.DEPTH_ANYTHING.supported_depth_kinds == both_kinds
    assert DepthBackend.DPT.supported_depth_kinds == both_kinds
    assert DepthBackend.DEPTH_PRO.supported_depth_kinds == frozenset({DepthKind.METRIC})
    assert [backend for backend in DepthBackend if backend.is_prompt_depth_required] == [
        DepthBackend.PROMPT_DEPTH_ANYTHING
    ]
