"""
Prompt Depth Anything checkpoints.

Every model card declares ``license: apache-2.0``. Training starts from the metric models of Depth Anything V2 (Lin et
al., 2024, Section 3.4), so ViT-L carries the CC-BY-NC-4.0 of its Large model too, and all of them the terms of its
datasets, which ``depth_anything.py`` names.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Haotong Lin et al.",
    project_url="https://github.com/DepthAnything/PromptDA",
    paper_url="https://arxiv.org/abs/2412.14015",
)
_SMALL: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="depth-anything",
    origin=_ORIGIN,
    weights_license=License.APACHE_2_0,
)
_LARGE: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="depth-anything",
    origin=_ORIGIN,
    weights_license=LicenseCombination(parts=(License.APACHE_2_0, License.CC_BY_NC_4_0)),
)

PROMPT_DEPTH_ANYTHING_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _SMALL.weights(
            "prompt-depth-anything-vits-hf",
            "6f3768a5383d95a904ec00d2a7ca3bd186f8797e",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="b8dcec4ab96b47771addbfec2b7b410d801f472366b52fb5f20e2599e8d8c015",
                    size_bytes=100368820,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="2aef1ceef354f6149f1cf6c3a50abb00ad94ba3118fc88d65923b82643a34261",
                    size_bytes=1053,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="e66d3972962427b98fa91bc51dc37b7946e3807e68998fb571fb6ffad4196164",
                    size_bytes=487,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _SMALL.weights(
            "prompt-depth-anything-vits-transparent-hf",
            "c073b2e19d73979242c91fbcc714255ae33a7783",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="23ab980bea622bd5e922fb048e43148ef80f001766258d1a85193912b011c31f",
                    size_bytes=100368820,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="2aef1ceef354f6149f1cf6c3a50abb00ad94ba3118fc88d65923b82643a34261",
                    size_bytes=1053,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="e66d3972962427b98fa91bc51dc37b7946e3807e68998fb571fb6ffad4196164",
                    size_bytes=487,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _LARGE.weights(
            "prompt-depth-anything-vitl-hf",
            "abfaa0958bbe7382633e90ffb6373cfee61239ed",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="310a5a399691a1f56d1bc994a7463d626aef33d99d0949b954858434d0de3160",
                    size_bytes=1360249740,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="b63450bf142e9170988051293a29b89c4bc6950123e5c37df7ba12c8d4c825ec",
                    size_bytes=1534,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="e66d3972962427b98fa91bc51dc37b7946e3807e68998fb571fb6ffad4196164",
                    size_bytes=487,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
    )
)
