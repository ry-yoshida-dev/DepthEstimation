from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from array_type import UInt8Array
from inference_engine import Device, ModelRuntime, Precision, RuntimeSettings, TorchDevicePlacement, TorchModelRuntime
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from PIL import Image
from safetensors.torch import load_file, save_file
from tiny_checkpoint import TinyCheckpoint
from transformers import (
    AutoImageProcessor,
    DepthProImageProcessor,
    DPTImageProcessor,
    PreTrainedModel,
    PromptDepthAnythingImageProcessor,
    ZoeDepthForDepthEstimation,
    ZoeDepthImageProcessor,
)
from transformers.modeling_outputs import DepthEstimatorOutput
from transformers.models.auto.modeling_auto import MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES

from depth_estimation import (
    DepthBackend,
    DepthEstimator,
    DepthKind,
    DepthMap,
    EstimatorLoader,
    EstimatorSettings,
    PromptDepth,
)
from depth_estimation.loading import CheckpointLoader, DepthModel, DepthProcessor


class BrightnessDepthModel(torch.nn.Module):
    """Outputs each image's mean brightness as its depth, recording the shape of every forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_shapes: list[torch.Size] = []
        self.received_inputs: list[dict[str, torch.Tensor]] = []
        self.field_of_view: float | None = None

    def forward(self, pixel_values: torch.Tensor, **inputs: torch.Tensor) -> DepthEstimatorOutput:
        self.batch_shapes.append(pixel_values.shape)
        self.received_inputs.append(inputs)
        batch_size, _, height, width = pixel_values.shape
        brightness: torch.Tensor = pixel_values.mean(dim=(1, 2, 3)).view(batch_size, 1, 1) + 10.0
        output: DepthEstimatorOutput = DepthEstimatorOutput(
            predicted_depth=cast(torch.FloatTensor, brightness.expand(-1, height, width))
        )
        if self.field_of_view is not None:
            output["field_of_view"] = torch.full((batch_size,), self.field_of_view, dtype=pixel_values.dtype)
        return output


def build_estimator(
    backend: DepthBackend,
    processor: object,
    precision: Precision = Precision.FLOAT32,
) -> tuple[DepthEstimator, BrightnessDepthModel]:
    settings: EstimatorSettings = EstimatorSettings(
        backend=backend,
        weights=WeightsSettings(name="stub"),
        depth_kind=DepthKind.METRIC,
        execution=RuntimeSettings(device=Device.CPU, precision=precision),
    )
    model: BrightnessDepthModel = BrightnessDepthModel()
    depth_model: DepthModel = DepthModel(cast(PreTrainedModel, model), backend)
    runtime: TorchModelRuntime = TorchModelRuntime(
        depth_model, TorchDevicePlacement(Device.CPU, precision), depth_model.input_names, depth_model.output_names
    )
    estimator: DepthEstimator = DepthEstimator(
        settings=settings, processor=cast(DepthProcessor, processor), model=runtime, license=UNDECLARED_LICENSE
    )
    return estimator, model


def aspect_preserving_processor() -> DPTImageProcessor:
    return DPTImageProcessor(size={"height": 28, "width": 28}, keep_aspect_ratio=True, ensure_multiple_of=14)


def test_images_of_one_input_shape_share_a_forward_pass_and_order_is_kept() -> None:
    estimator, model = build_estimator(DepthBackend.DPT, aspect_preserving_processor())
    images: list[Image.Image] = [
        Image.new("RGB", (40, 40), (10, 10, 10)),
        Image.new("RGB", (80, 40), (90, 90, 90)),
        Image.new("RGB", (40, 40), (200, 200, 200)),
    ]
    depth_maps: list[DepthMap] = estimator._estimate_mini_batch(images, [None, None, None])
    assert sorted(shape[0] for shape in model.batch_shapes) == [1, 2]
    assert [depth_map.values.shape for depth_map in depth_maps] == [(40, 40), (40, 80), (40, 40)]
    means: list[float] = [float(depth_map.values.mean()) for depth_map in depth_maps]
    assert means[0] < means[1] < means[2]
    assert all(depth_map.values.dtype == np.float32 for depth_map in depth_maps)


def test_half_precision_output_becomes_float32() -> None:
    estimator, _ = build_estimator(DepthBackend.DPT, aspect_preserving_processor(), Precision.BFLOAT16)
    depth_map: DepthMap = estimator._estimate_mini_batch([Image.new("RGB", (30, 20))], [None])[0]
    assert depth_map.values.dtype == np.float32
    assert depth_map.values.shape == (20, 30)


def test_zoedepth_removes_its_padding_and_returns_the_image_size() -> None:
    estimator, _ = build_estimator(DepthBackend.ZOEDEPTH, ZoeDepthImageProcessor())
    depth_map: DepthMap = estimator._estimate_mini_batch([Image.new("RGB", (64, 48), (50, 50, 50))], [None])[0]
    assert depth_map.values.shape == (48, 64)


def test_depth_pro_scales_by_focal_length_and_reports_camera() -> None:
    estimator, model = build_estimator(DepthBackend.DEPTH_PRO, DepthProImageProcessor())
    model.field_of_view = 90.0
    depth_map: DepthMap = estimator._estimate_mini_batch([Image.new("RGB", (64, 48))], [None])[0]
    assert depth_map.values.shape == (48, 64)
    assert depth_map.field_of_view_degrees == pytest.approx(90.0)
    assert depth_map.focal_length_pixels == pytest.approx(32.0)


def test_prompt_depth_reaches_the_model_normalized_and_scales_its_output() -> None:
    estimator, model = build_estimator(DepthBackend.PROMPT_DEPTH_ANYTHING, PromptDepthAnythingImageProcessor())
    image: Image.Image = Image.new("RGB", (28, 28))
    prompts: list[PromptDepth | None] = [
        PromptDepth(np.array([[0.0, 1.0]], dtype=np.float32)),
        PromptDepth(np.array([[1.5, 3.5]], dtype=np.float32)),
    ]
    unscaled, scaled = estimator._estimate_mini_batch([image, image], prompts)
    prompt_tensor: torch.Tensor = model.received_inputs[0]["prompt_depth"]
    assert prompt_tensor.shape == (2, 1, 1, 2)
    assert prompt_tensor.flatten().tolist() == pytest.approx([0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(scaled.values, unscaled.values * 2.0 + 1.5, rtol=1e-6)


@pytest.mark.parametrize(("nearest", "farthest"), [(2.0, 2.003), (10.0, 10.02), (1.0, 4.0)])
def test_a_nearly_flat_prompt_depth_gives_finite_depth_in_half_precision(
    tmp_path: Path, nearest: float, farthest: float
) -> None:
    settings: EstimatorSettings = TinyCheckpoint.PROMPT_DEPTH_ANYTHING.settings(tmp_path)
    prompt_depth: PromptDepth = PromptDepth(np.linspace(nearest, farthest, 48, dtype=np.float32).reshape(6, 8))
    image: Image.Image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (60, 80, 3), dtype=np.uint8))
    expected: DepthMap = EstimatorLoader.load(settings).estimate(image, prompt_depth)
    half: RuntimeSettings = replace(settings.execution, precision=Precision.BFLOAT16)
    depth_map: DepthMap = EstimatorLoader.load(replace(settings, execution=half)).estimate(image, prompt_depth)
    np.testing.assert_allclose(depth_map.values, expected.values, rtol=0.0, atol=0.02 * (farthest - nearest))


def test_images_with_differently_sized_prompts_do_not_share_a_forward_pass() -> None:
    estimator, model = build_estimator(DepthBackend.PROMPT_DEPTH_ANYTHING, PromptDepthAnythingImageProcessor())
    prompts: list[PromptDepth | None] = [
        PromptDepth(np.array([[1.0, 2.0]], dtype=np.float32)),
        PromptDepth(np.array([[1.0, 2.0, 3.0]], dtype=np.float32)),
    ]
    estimator._estimate_mini_batch([Image.new("RGB", (28, 28)), Image.new("RGB", (28, 28))], prompts)
    assert len(model.batch_shapes) == 2


def test_every_image_of_a_mini_batch_is_scaled_by_its_own_prompt(tmp_path: Path) -> None:
    estimator: DepthEstimator = EstimatorLoader.load(TinyCheckpoint.PROMPT_DEPTH_ANYTHING.settings(tmp_path))
    random: np.random.Generator = np.random.default_rng(0)
    images: list[Image.Image] = [
        Image.fromarray(random.integers(0, 256, (*size, 3), dtype=np.uint8)) for size in ((40, 50), (60, 40), (40, 50))
    ]
    prompts: list[PromptDepth] = [
        PromptDepth(np.array([[scale, 3.0 * scale]], dtype=np.float32)) for scale in (1.0, 5.0, 20.0)
    ]
    for depth_map, image, prompt in zip(estimator.estimate_images(images, prompts), images, prompts, strict=True):
        np.testing.assert_allclose(depth_map.values, estimator.estimate(image, prompt).values, rtol=1e-4)


def tiny_settings(directory: Path, backend: DepthBackend, depth_kind: DepthKind) -> EstimatorSettings:
    return EstimatorSettings(
        backend=backend,
        weights=WeightsSettings(name=str(directory)),
        depth_kind=depth_kind,
        execution=RuntimeSettings(device=Device.CPU),
    )


def test_real_checkpoint_loads_and_estimates_images_of_different_sizes(tiny_depth_anything_directory: Path) -> None:
    settings: EstimatorSettings = tiny_settings(
        tiny_depth_anything_directory, DepthBackend.DEPTH_ANYTHING, DepthKind.RELATIVE_INVERSE
    )
    depth_maps: list[DepthMap] = EstimatorLoader.load(settings).estimate_images(
        [Image.new("RGB", (50, 30)), Image.new("L", (20, 60))]
    )
    assert [depth_map.values.shape for depth_map in depth_maps] == [(30, 50), (60, 20)]
    assert all(np.isfinite(depth_map.values).all() for depth_map in depth_maps)
    assert all(depth_map.kind is DepthKind.RELATIVE_INVERSE for depth_map in depth_maps)


def test_dpt_checkpoint_without_the_weights_its_first_fusion_layer_never_uses_loads(tmp_path: Path) -> None:
    # Intel/dpt-large and its relatives were published without them.
    settings: EstimatorSettings = TinyCheckpoint.DPT_VIT.settings(tmp_path)
    image: Image.Image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8))
    expected: DepthMap = EstimatorLoader.load(settings).estimate(image)
    weights_path: Path = tmp_path / "model.safetensors"
    weights: dict[str, torch.Tensor] = load_file(weights_path)
    kept: dict[str, torch.Tensor] = {
        name: value for name, value in weights.items() if "fusion_stage.layers.0.residual_layer1" not in name
    }
    assert len(kept) == len(weights) - 4
    save_file(kept, weights_path, metadata={"format": "pt"})
    np.testing.assert_array_equal(EstimatorLoader.load(settings).estimate(image).values, expected.values)


@pytest.mark.parametrize("checkpoint", list(TinyCheckpoint))
def test_every_architecture_estimates_images_of_different_sizes(tmp_path: Path, checkpoint: TinyCheckpoint) -> None:
    settings: EstimatorSettings = checkpoint.settings(tmp_path)
    random: np.random.Generator = np.random.default_rng(0)
    landscape: Image.Image = Image.fromarray(random.integers(0, 256, (40, 50, 3), dtype=np.uint8))
    portrait: Image.Image = Image.fromarray(random.integers(0, 256, (60, 40, 3), dtype=np.uint8))
    images: list[Image.Image] = [landscape, portrait, landscape]
    prompt_depths: list[PromptDepth] = [PromptDepth(np.array([[1.0, 2.0]], dtype=np.float32)) for _ in images]
    depth_maps: list[DepthMap] = EstimatorLoader.load(settings).estimate_images(
        images, prompt_depths if checkpoint.backend.is_prompt_depth_required else None
    )
    assert [depth_map.values.shape for depth_map in depth_maps] == [(40, 50), (60, 40), (40, 50)]
    assert all(np.isfinite(depth_map.values).all() for depth_map in depth_maps)
    assert all(depth_map.values.std() > 0.0 for depth_map in depth_maps)
    np.testing.assert_allclose(depth_maps[0].values, depth_maps[2].values, rtol=1e-4, atol=1e-6)


def test_zoedepth_chooses_the_depth_range_of_each_image_not_of_the_batch(tmp_path: Path) -> None:
    settings: EstimatorSettings = TinyCheckpoint.ZOEDEPTH_TWO_DOMAINS.settings(tmp_path)
    images: list[Image.Image] = [Image.new("RGB", (64, 48), (level,) * 3) for level in (0, 255, 20)]
    model: ZoeDepthForDepthEstimation = ZoeDepthForDepthEstimation.from_pretrained(tmp_path)
    pixels: torch.Tensor = ZoeDepthImageProcessor.from_pretrained(tmp_path)(images=images[:2], return_tensors="pt")[
        "pixel_values"
    ]
    # Put the decision between the two images: dark ones get the first range, up to 10 m, bright ones up to 80 m.
    with torch.no_grad():
        logits: torch.Tensor = model(pixels).domain_logits
        margins: torch.Tensor = logits[:, 1] - logits[:, 0]
        assert margins[0] != margins[1]
        classifier: torch.nn.Module = model.get_submodule("metric_head.mlp_classifier.linear2")
        assert isinstance(classifier, torch.nn.Linear)
        if margins[0] > margins[1]:
            classifier.weight.neg_()
            classifier.bias.neg_()
            margins = -margins
        classifier.bias[1] -= margins.mean()
        # Random heads agree, whatever their range; bins further away tell them apart.
        regressor: torch.nn.Module = model.get_submodule("metric_head.seed_bin_regressors.kitti.conv2")
        assert isinstance(regressor, torch.nn.Conv2d)
        assert regressor.bias is not None
        regressor.bias += 5.0
    model.save_pretrained(tmp_path)
    estimator: DepthEstimator = EstimatorLoader.load(settings)
    alone: list[DepthMap] = [estimator.estimate(image) for image in images]
    assert alone[1].values.mean() > 2.0 * alone[0].values.mean()
    assert not np.allclose(alone[0].values, alone[2].values, rtol=1e-3)
    for depth_map, expected in zip(estimator.estimate_images(images), alone, strict=True):
        np.testing.assert_allclose(depth_map.values, expected.values, rtol=1e-4)


@pytest.mark.parametrize(
    ("checkpoint", "size"),
    [
        (TinyCheckpoint.DEPTH_ANYTHING, (900, 3)),
        (TinyCheckpoint.PROMPT_DEPTH_ANYTHING, (3, 900)),
        (TinyCheckpoint.GLPN, (64, 31)),
        (TinyCheckpoint.ZOEDEPTH, (4, 4)),
        (TinyCheckpoint.ZOEDEPTH, (4000, 12)),
        (TinyCheckpoint.DPT_VIT, (0, 5)),
    ],
)
def test_images_the_processor_cannot_prepare_are_refused_before_any_estimation(
    tmp_path: Path, checkpoint: TinyCheckpoint, size: tuple[int, int]
) -> None:
    estimator: DepthEstimator = EstimatorLoader.load(checkpoint.settings(tmp_path))
    usable: Image.Image = Image.new("RGB", (64, 64))
    estimator.check_image(usable)
    with pytest.raises(ValueError, match=f"{size[0]}x{size[1]}"):
        estimator.check_image(Image.new("RGB", size))
    model: Mock = Mock(spec=ModelRuntime)
    prompt_depths: list[PromptDepth] = [PromptDepth(np.array([[1.0, 2.0]], dtype=np.float32))] * 5
    with pytest.raises(ValueError, match=f"{size[0]}x{size[1]}"):
        replace(estimator, model=model).estimate_images(
            [usable] * 4 + [Image.new("RGB", size)],
            prompt_depths if checkpoint.backend.is_prompt_depth_required else None,
        )
    assert model.mock_calls == []


@pytest.mark.parametrize("size", [(1, 1), (3, 900), (640, 480)])
def test_images_a_processor_of_one_input_size_can_prepare_pass_the_check(tmp_path: Path, size: tuple[int, int]) -> None:
    EstimatorLoader.load(TinyCheckpoint.DPT_VIT.settings(tmp_path)).check_image(Image.new("RGB", size))


@pytest.mark.parametrize("checkpoint", list(TinyCheckpoint))
def test_every_architecture_agrees_with_transformers(tmp_path: Path, checkpoint: TinyCheckpoint) -> None:
    settings: EstimatorSettings = checkpoint.settings(tmp_path)
    pixels: UInt8Array = np.random.default_rng(0).integers(0, 256, (45, 70, 3), dtype=np.uint8)
    image: Image.Image = Image.fromarray(pixels)
    prompt_depth: PromptDepth | None = None
    prompt_arguments: dict[str, object] = {}
    if checkpoint.backend.is_prompt_depth_required:
        prompt_depth = PromptDepth(np.array([[1.0, 2.0], [3.0, 5.0]], dtype=np.float32))
        prompt_arguments = {"prompt_depth": [prompt_depth.meters], "prompt_scale_to_meter": 1.0}
    processor: DepthProcessor = AutoImageProcessor.from_pretrained(tmp_path)
    model: PreTrainedModel = settings.backend.model_class.from_pretrained(tmp_path)
    with torch.inference_mode():
        outputs: DepthEstimatorOutput = model(**processor(images=[image], return_tensors="pt", **prompt_arguments))
    sizes: list[tuple[int, int]] = [(45, 70)]
    padding_arguments: dict[str, object] = (
        {"source_sizes": sizes} if checkpoint.backend is DepthBackend.ZOEDEPTH else {}
    )
    expected: torch.Tensor = processor.post_process_depth_estimation(outputs, target_sizes=sizes, **padding_arguments)[
        0
    ]["predicted_depth"]
    assert expected.std() > 0.0
    depth_map: DepthMap = EstimatorLoader.load(settings).estimate(image, prompt_depth)
    np.testing.assert_allclose(depth_map.values, expected.numpy(), rtol=1e-4, atol=1e-6)


def test_checkpoint_of_another_backend_is_rejected(tiny_depth_anything_directory: Path) -> None:
    settings: EstimatorSettings = tiny_settings(tiny_depth_anything_directory, DepthBackend.DPT, DepthKind.METRIC)
    with pytest.raises(ValueError, match="model_type"):
        EstimatorLoader.load(settings)


def test_depth_anything_checkpoint_of_another_kind_is_rejected(tiny_depth_anything_directory: Path) -> None:
    settings: EstimatorSettings = tiny_settings(
        tiny_depth_anything_directory, DepthBackend.DEPTH_ANYTHING, DepthKind.METRIC
    )
    with pytest.raises(ValueError, match="outputs relative_inverse"):
        EstimatorLoader.load(settings)


@pytest.mark.parametrize(
    ("depth_estimation_type", "depth_kind", "is_valid"),
    [
        (None, DepthKind.RELATIVE_INVERSE, True),
        ("relative", DepthKind.RELATIVE_INVERSE, True),
        ("metric", DepthKind.METRIC, True),
        ("metric", DepthKind.RELATIVE_INVERSE, False),
        ("unknown", DepthKind.METRIC, False),
    ],
)
def test_depth_anything_kinds(depth_estimation_type: str | None, depth_kind: DepthKind, is_valid: bool) -> None:
    values: dict[str, object] = {"model_type": "depth_anything"}
    if depth_estimation_type is not None:
        values["depth_estimation_type"] = depth_estimation_type
    settings: EstimatorSettings = tiny_settings(Path("stub"), DepthBackend.DEPTH_ANYTHING, depth_kind)
    if is_valid:
        CheckpointLoader.check(settings, values)
    else:
        with pytest.raises(ValueError, match="outputs"):
            CheckpointLoader.check(settings, values)


@pytest.mark.parametrize("is_field_of_view_estimated", [True, False])
def test_depth_pro_needs_the_field_of_view_head(is_field_of_view_estimated: bool) -> None:
    values: dict[str, object] = {"model_type": "depth_pro", "use_fov_model": is_field_of_view_estimated}
    settings: EstimatorSettings = tiny_settings(Path("stub"), DepthBackend.DEPTH_PRO, DepthKind.METRIC)
    if is_field_of_view_estimated:
        CheckpointLoader.check(settings, values)
    else:
        with pytest.raises(ValueError, match="no field of view head"):
            CheckpointLoader.check(settings, values)


@pytest.mark.parametrize("backend", list(DepthBackend))
def test_model_class_is_the_one_transformers_picks_for_the_model_type(backend: DepthBackend) -> None:
    assert backend.model_class.__name__ == MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES[backend.value]


def test_pickle_only_checkpoint_is_refused(tiny_depth_anything_directory: Path, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text((tiny_depth_anything_directory / "config.json").read_text(), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(
        (tiny_depth_anything_directory / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    (tmp_path / "pytorch_model.bin").write_bytes(b"must never be unpickled")
    settings: EstimatorSettings = tiny_settings(tmp_path, DepthBackend.DEPTH_ANYTHING, DepthKind.RELATIVE_INVERSE)
    with pytest.raises(OSError, match="safetensors"):
        EstimatorLoader.load(settings)
