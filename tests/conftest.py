from pathlib import Path

import pytest
from tiny_checkpoint import TinyCheckpoint


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-pretrained", action="store_true", help="run tests downloading real model weights (marker pretrained)"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip_pretrained: pytest.MarkDecorator = pytest.mark.skip(reason="needs --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip_pretrained)


@pytest.fixture(scope="session")
def tiny_depth_anything_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("tiny_depth_anything")
    TinyCheckpoint.DEPTH_ANYTHING.settings(directory)
    return directory
