import io
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import pytest
from inference_engine import Device, ModelRuntime, Precision, RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from PIL import Image
from transformers import GLPNImageProcessor

from depth_estimation import (
    DepthBackend,
    DepthEstimator,
    DepthKind,
    DepthMap,
    EstimatorLoader,
    EstimatorSettings,
    PromptDepth,
)
from depth_estimation.cli import EstimateCommand
from depth_estimation.loading import DepthProcessor


class StubEstimator(DepthEstimator):
    received_settings: ClassVar[list[EstimatorSettings]] = []

    def _estimate_mini_batch(
        self, images: Sequence[Image.Image], prompt_depths: Sequence[PromptDepth | None]
    ) -> list[DepthMap]:
        return [
            DepthMap(
                values=np.arange(image.height * image.width, dtype=np.float32).reshape(image.height, image.width) + 1.0,
                kind=self.settings.depth_kind,
            )
            for image in images
        ]


@pytest.fixture(autouse=True)
def stub_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(settings: EstimatorSettings) -> DepthEstimator:
        StubEstimator.received_settings.append(settings)
        return StubEstimator(
            settings=settings,
            processor=cast(DepthProcessor, GLPNImageProcessor()),
            model=cast(ModelRuntime, None),
            license=UNDECLARED_LICENSE,
        )

    StubEstimator.received_settings.clear()
    monkeypatch.setattr(EstimatorLoader, "load", load)


def write_images(directory: Path, names: Iterable[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (64, 32)).save(directory / name)


def run(*arguments: str | Path) -> tuple[str, str]:
    output: io.StringIO = io.StringIO()
    warnings: io.StringIO = io.StringIO()
    EstimateCommand.run([str(argument) for argument in arguments], output, warnings)
    return output.getvalue(), warnings.getvalue()


def test_list_presets() -> None:
    output, _ = run("--list-presets")
    assert "depth_anything/v2_small" in output.splitlines()
    assert "depth_pro/base" in output.splitlines()


def test_writes_values_and_image_of_every_file(tmp_path: Path) -> None:
    write_images(tmp_path / "in", ["a.png", "b.jpg"])
    output, warnings = run(
        tmp_path / "in", "--preset", "depth_anything/v2_small", "--output-directory", tmp_path / "out"
    )
    assert warnings == ""
    assert len(output.splitlines()) == 2
    assert "relative_inverse [1.000, 2048.000]" in output.splitlines()[0]
    assert np.load(tmp_path / "out" / "a.npy").shape == (32, 64)
    with Image.open(tmp_path / "out" / "b.png") as image:
        assert (image.mode, image.size) == ("RGB", (64, 32))


def test_corrupt_and_high_bit_depth_files_are_skipped(tmp_path: Path) -> None:
    write_images(tmp_path, ["good.png"])
    (tmp_path / "broken.png").write_bytes(b"not an image")
    Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(tmp_path / "deep.png")
    output, warnings = run(tmp_path, "--preset", "dpt/vit_large", "--output-directory", tmp_path / "out")
    assert "good.png" in output
    assert len(output.splitlines()) == 1
    assert "skipped 2 of 3" in warnings
    assert (tmp_path / "out" / "good.npy").exists()
    assert not (tmp_path / "out" / "deep.npy").exists()


def test_overrides_reach_the_settings(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--weights",
        "some/model",
        "--backend",
        "dpt",
        "--depth-kind",
        "metric",
        "--batch-size",
        "3",
        "--device",
        "cpu",
        "--precision",
        "bfloat16",
        "--output-directory",
        tmp_path / "out",
    )
    settings: EstimatorSettings = StubEstimator.received_settings[0]
    assert settings == EstimatorSettings(
        backend=DepthBackend.DPT,
        weights=WeightsSettings(name="some/model"),
        depth_kind=DepthKind.METRIC,
        execution=RuntimeSettings(batch_size=3, device=Device.CPU, precision=Precision.BFLOAT16),
    )


def test_runtime_names_an_export(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    export: list[str] = ["--weights", "exports/glpn", "--backend", "glpn", "--depth-kind", "metric"]
    run(tmp_path / "a.png", *export, "--runtime", "onnx", "--output-directory", tmp_path / "out")
    assert StubEstimator.received_settings[0].execution.runtime is RuntimeKind.ONNX


def test_config_file_is_read(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    config: Path = tmp_path / "settings.yaml"
    config.write_text("estimator:\n  backend: glpn\n  weights: {name: local}\n  depth_kind: metric\n", encoding="utf-8")
    run(tmp_path / "a.png", "--config", config, "--output-directory", tmp_path / "out")
    assert StubEstimator.received_settings[0].backend is DepthBackend.GLPN


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("estimator: {backend: 1, weights: {name: x}, depth_kind: metric}", "is malformed"),
        ("estimator: {backend: null, weights: {name: x}, depth_kind: metric}", "is malformed"),
        ("estimator: {backend: dpt, weights: {name: 1}, depth_kind: metric}", "is malformed"),
        ("estimator: {backend: dpt", "is malformed"),
        ("estimator: {backend: dpt, weights: {name: x}}", "Missing value for field depth_kind"),
        ("estimator: {backend: dpt, weights: {name: x}, depth_kind: metric, typo: 1}", "Unexpected keys"),
        ("other: {}", "'estimator' not found"),
        ("[1]", "must hold a mapping"),
    ],
)
def test_malformed_config_files_are_argument_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], document: str, message: str
) -> None:
    write_images(tmp_path, ["a.png"])
    config: Path = tmp_path / "settings.yaml"
    config.write_text(document, encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        run(tmp_path / "a.png", "--config", config, "--output-directory", tmp_path / "out")
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
    assert StubEstimator.received_settings == []


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--preset", "dpt/vit_large"], "required"),
        (["IMAGE", "--output-directory", "OUT"], "exactly one"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "dpt/missing"], "no preset"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "unknown/x"], "no preset"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "dpt/vit_large", "--backend", "dpt"], "only apply"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "dpt/vit_large", "--runtime", "onnx"], "only apply"),
        (["IMAGE", "--output-directory", "OUT", "--weights", "x"], "needs --backend"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "dpt/vit_large", "--batch-size", "0"], "batch_size"),
        (["IMAGE", "--output-directory", "OUT", "--preset", "prompt_depth_anything/small"], "Python API"),
        (["MISSING", "--output-directory", "OUT", "--preset", "dpt/vit_large"], "no image file"),
        (
            ["IMAGE", "--output-directory", "OUT", "--config", "missing.yaml"],
            "No such file or directory: 'missing.yaml'",
        ),
    ],
)
def test_invalid_arguments_stop_before_loading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    write_images(tmp_path, ["image.png"])
    replaced: dict[str, str] = {
        "IMAGE": str(tmp_path / "image.png"),
        "OUT": str(tmp_path / "out"),
        "MISSING": str(tmp_path / "missing.png"),
    }
    with pytest.raises(SystemExit):
        run(*[replaced.get(argument, argument) for argument in arguments])
    assert message in capsys.readouterr().err
    assert StubEstimator.received_settings == []


def test_images_sharing_an_output_name_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_images(tmp_path, ["a.png", "a.jpg"])
    with pytest.raises(SystemExit):
        run(tmp_path, "--preset", "dpt/vit_large", "--output-directory", tmp_path / "out")
    assert "overwrite" in capsys.readouterr().err


def test_images_the_model_cannot_take_are_skipped(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png", "c.png"])
    Image.new("RGB", (64, 31)).save(tmp_path / "b.png")
    output, warnings = run(tmp_path, "--preset", "glpn/nyu", "--output-directory", tmp_path / "out")
    assert [Path(line.split(":")[0]).name for line in output.splitlines()] == ["a.png", "c.png"]
    assert f"skipping {tmp_path / 'b.png'}" in warnings
    assert "skipped 1 of 3" in warnings
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["a.npy", "a.png", "c.npy", "c.png"]


@pytest.mark.parametrize("name", ["a.png", "a.PNG"])
def test_images_are_never_overwritten_by_their_depth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    write_images(tmp_path, [name])
    before: bytes = (tmp_path / name).read_bytes()
    is_overwriting: bool = (tmp_path / "a.png").exists()
    if is_overwriting:
        with pytest.raises(SystemExit):
            run(tmp_path, "--preset", "dpt/vit_large", "--output-directory", tmp_path)
        assert "would overwrite the image" in capsys.readouterr().err
        assert StubEstimator.received_settings == []
    else:
        run(tmp_path, "--preset", "dpt/vit_large", "--output-directory", tmp_path)
    assert (tmp_path / name).read_bytes() == before


@pytest.mark.parametrize("output_name", ["a.png", "a.npy"])
def test_no_image_is_overwritten_by_the_depth_of_another(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], output_name: str
) -> None:
    write_images(tmp_path / "in", ["a.jpg", "b.png"])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / output_name).symlink_to(tmp_path / "in" / "b.png")
    before: bytes = (tmp_path / "in" / "b.png").read_bytes()
    with pytest.raises(SystemExit):
        run(tmp_path / "in", "--preset", "dpt/vit_large", "--output-directory", tmp_path / "out")
    assert "would overwrite the image" in capsys.readouterr().err
    assert (tmp_path / "in" / "b.png").read_bytes() == before
    assert StubEstimator.received_settings == []


@pytest.mark.parametrize(("first", "second"), [("IMG", "img"), ("\u00e9", "e\u0301")])
def test_names_the_file_system_takes_for_one_never_lose_a_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], first: str, second: str
) -> None:
    write_images(tmp_path / "x", [f"{first}.png"])
    write_images(tmp_path / "y", [f"{second}.png"])
    is_one_file: bool = (tmp_path / "x" / f"{second}.png").exists()
    arguments: list[str | Path] = [tmp_path / "x", tmp_path / "y", "--preset", "dpt/vit_large"]
    if is_one_file:
        with pytest.raises(SystemExit):
            run(*arguments, "--output-directory", tmp_path / "out")
        assert "overwrite each other" in capsys.readouterr().err
        assert StubEstimator.received_settings == []
        assert list((tmp_path / "out").iterdir()) == []
    else:
        run(*arguments, "--output-directory", tmp_path / "out")
        assert len(list((tmp_path / "out").iterdir())) == 4


def test_an_unwritable_output_directory_stops_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(prefix: str | None = None, *, dir: Path) -> None:
        raise PermissionError(13, "Permission denied", str(dir))

    write_images(tmp_path, ["a.png"])
    monkeypatch.setattr("depth_estimation.cli.command.TemporaryDirectory", refuse)
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", "dpt/vit_large", "--output-directory", tmp_path / "out")
    assert "Permission denied" in capsys.readouterr().err
    assert StubEstimator.received_settings == []


def test_an_output_directory_that_is_a_file_is_an_argument_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_images(tmp_path, ["a.png"])
    (tmp_path / "out").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", "dpt/vit_large", "--output-directory", tmp_path / "out")
    assert "out" in capsys.readouterr().err
    assert StubEstimator.received_settings == []
