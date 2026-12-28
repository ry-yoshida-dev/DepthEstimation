import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from license_kit import License, UseRestrictionError
from model_downloader import ModelDownloader, WeightsSettings
from PIL import Image
from tiny_checkpoint import TinyCheckpoint
from transformers import PreTrainedModel
from use_policies import COMMERCIAL

from depth_estimation import (
    DepthBackend,
    DepthEstimator,
    DepthExporter,
    DepthKind,
    DepthMap,
    EstimatorLoader,
    EstimatorSettings,
    PromptDepth,
)
from depth_estimation.export import ExportedDepthModels
from depth_estimation.export.onnx.size_cast_patcher import SizeCastPatcher

URL: str = "localhost:8000"
EXPORTABLE: list[TinyCheckpoint] = [
    checkpoint for checkpoint in TinyCheckpoint if checkpoint.backend in DepthExporter.EXPORTABLE_BACKENDS
]
RANDOM: np.random.Generator = np.random.default_rng(1)
# With a batch size of 3, the models run on batches of 1, 2 and 3 images; most also see several input shapes.
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (height, width, 3), dtype=np.uint8))
    for height, width in ((60, 80), (90, 40), (60, 80), (100, 100), (100, 100), (100, 100), (40, 130))
]
PROMPT_DEPTHS: list[PromptDepth] = [
    PromptDepth(RANDOM.uniform(1.0, 4.0, shape).astype(np.float32))
    for shape in ((6, 8), (9, 4), (6, 8), (30, 20), (30, 20), (30, 20), (3, 5))
]


def estimate(settings: EstimatorSettings) -> list[DepthMap]:
    return EstimatorLoader.load(settings).estimate_images(
        IMAGES, PROMPT_DEPTHS if settings.backend.is_prompt_depth_required else None
    )


def assert_same_depth(depth_maps: Sequence[DepthMap], expected: Sequence[DepthMap]) -> None:
    for depth_map, expected_map in zip(depth_maps, expected, strict=True):
        assert depth_map.kind is expected_map.kind
        assert expected_map.values.std() > 0.0
        scale: float = float(np.abs(expected_map.values).max())
        np.testing.assert_allclose(depth_map.values, expected_map.values, rtol=0.0, atol=1e-4 * scale)


def test_the_cast_of_transformers_is_replaced_during_the_trace_only() -> None:
    names: list[str] = ["int", "torch_int"]
    for checkpoint in (TinyCheckpoint.DEPTH_ANYTHING, TinyCheckpoint.PROMPT_DEPTH_ANYTHING):
        model: PreTrainedModel = checkpoint.model()
        module: ModuleType = sys.modules[type(model).__module__]
        before: list[object] = [vars(module).get(name) for name in names]
        with SizeCastPatcher.patched(model, checkpoint.backend):
            assert [vars(module).get(name) for name in names] != before
        assert [vars(module).get(name) for name in names] == before


def onnx_settings(settings: EstimatorSettings, directory: Path) -> EstimatorSettings:
    return dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(directory)),
        execution=dataclasses.replace(
            settings.execution,
            runtime=RuntimeKind.ONNX,
            onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
        ),
    )


@pytest.mark.parametrize("checkpoint", EXPORTABLE)
def test_onnx_estimator_matches_the_pytorch_estimator(tmp_path: Path, checkpoint: TinyCheckpoint) -> None:
    settings: EstimatorSettings = checkpoint.settings(tmp_path / "checkpoint")
    directory: Path = tmp_path / "export"
    exported_models: ExportedDepthModels = DepthExporter().export(settings, directory)
    assert exported_models == ExportedDepthModels.read(directory)
    assert exported_models == ExportedDepthModels(
        backend=settings.backend,
        depth_kind=settings.depth_kind,
        source_weights=settings.weights.name,
        runtime=RuntimeKind.ONNX,
        estimator="estimator.onnx",
    )
    assert_same_depth(estimate(onnx_settings(settings, directory)), estimate(settings))


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_estimator_matches_the_pytorch_estimator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, protocol: TritonProtocol
) -> None:
    settings: EstimatorSettings = TinyCheckpoint.PROMPT_DEPTH_ANYTHING.settings(tmp_path / "checkpoint")
    directory: Path = tmp_path / "export"
    DepthExporter().export(
        settings, directory, OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="prompt")
    )
    server: InProcessTritonServer = InProcessTritonServer(
        directory / ExportedDepthModels.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    triton_settings: EstimatorSettings = dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(directory)),
        execution=dataclasses.replace(
            settings.execution, runtime=RuntimeKind.TRITON, triton_url=URL, triton_protocol=protocol
        ),
    )
    assert_same_depth(estimate(triton_settings), estimate(settings))
    assert set(server.requests) == {"prompt_estimator"}


@pytest.fixture
def onnx_export(tmp_path: Path) -> EstimatorSettings:
    ExportedDepthModels(
        backend=DepthBackend.DPT,
        depth_kind=DepthKind.RELATIVE_INVERSE,
        source_weights="Intel/dpt-large",
        runtime=RuntimeKind.ONNX,
        estimator="estimator.onnx",
    ).write(tmp_path)
    return EstimatorSettings(
        backend=DepthBackend.DPT,
        weights=WeightsSettings(name=str(tmp_path)),
        depth_kind=DepthKind.RELATIVE_INVERSE,
        execution=RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX),
    )


def test_export_loads_only_with_the_settings_it_was_made_for(onnx_export: EstimatorSettings) -> None:
    with pytest.raises(ValueError, match="exported for runtime onnx"):
        EstimatorLoader.load(dataclasses.replace(onnx_export, execution=RuntimeSettings(runtime=RuntimeKind.TRITON)))
    with pytest.raises(ValueError, match="depth_kind relative_inverse, not metric"):
        EstimatorLoader.load(dataclasses.replace(onnx_export, depth_kind=DepthKind.METRIC))
    with pytest.raises(ValueError, match="backend dpt, not depth_anything"):
        EstimatorLoader.load(dataclasses.replace(onnx_export, backend=DepthBackend.DEPTH_ANYTHING))


@pytest.mark.parametrize("source_weights", ["dpt-large", "Intel/dpt-large"])
def test_the_use_of_an_export_is_checked_for_the_weights_it_was_made_from(
    tmp_path: Path, onnx_export: EstimatorSettings, source_weights: str
) -> None:
    dataclasses.replace(ExportedDepthModels.read(tmp_path), source_weights=source_weights).write(tmp_path)
    with pytest.raises(UseRestrictionError, match=source_weights):
        EstimatorLoader.load(onnx_export, ModelDownloader(use_policy=COMMERCIAL))
    licensed: WeightsSettings = dataclasses.replace(onnx_export.weights, license=License.MIT)
    with pytest.raises(ValueError, match="declare their own license"):
        EstimatorLoader.load(dataclasses.replace(onnx_export, weights=licensed))


def test_the_license_of_the_weights_reaches_the_estimator_of_an_export(tmp_path: Path) -> None:
    settings: EstimatorSettings = TinyCheckpoint.GLPN.settings(tmp_path / "checkpoint")
    DepthExporter().export(settings, tmp_path / "export")
    exported: EstimatorSettings = onnx_settings(settings, tmp_path / "export")
    licensed: WeightsSettings = dataclasses.replace(exported.weights, license=License.MIT)
    assert EstimatorLoader.load(dataclasses.replace(exported, weights=licensed)).license is License.MIT


def test_an_export_below_the_home_directory_is_written_and_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings: EstimatorSettings = TinyCheckpoint.GLPN.settings(tmp_path / "checkpoint")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    DepthExporter().export(settings, Path("~/export"))
    assert not (tmp_path / "~").exists()
    estimator: DepthEstimator = EstimatorLoader.load(onnx_settings(settings, Path("~/export")))
    assert estimator.settings.weights.name == "~/export"


def test_the_use_policy_is_checked_before_an_export(tmp_path: Path) -> None:
    settings: EstimatorSettings = TinyCheckpoint.GLPN.settings(tmp_path / "checkpoint")
    with pytest.raises(UseRestrictionError):
        DepthExporter().export(settings, tmp_path / "export", model_downloader=ModelDownloader(use_policy=COMMERCIAL))
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("backend", sorted(set(DepthBackend) - DepthExporter.EXPORTABLE_BACKENDS))
def test_unverified_backends_are_not_exported(tmp_path: Path, backend: DepthBackend) -> None:
    settings: EstimatorSettings = EstimatorSettings(
        backend=backend, weights=WeightsSettings(name="stub"), depth_kind=DepthKind.METRIC
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        DepthExporter().export(settings, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_an_export_is_not_exported_again(tmp_path: Path, onnx_export: EstimatorSettings) -> None:
    with pytest.raises(ValueError, match="export from a checkpoint"):
        DepthExporter().export(onnx_export, tmp_path / "again")


def test_checkpoint_of_another_backend_is_not_exported(tiny_depth_anything_directory: Path, tmp_path: Path) -> None:
    settings: EstimatorSettings = EstimatorSettings(
        backend=DepthBackend.DPT,
        weights=WeightsSettings(name=str(tiny_depth_anything_directory)),
        depth_kind=DepthKind.RELATIVE_INVERSE,
    )
    with pytest.raises(ValueError, match="model_type"):
        DepthExporter().export(settings, tmp_path / "export")
