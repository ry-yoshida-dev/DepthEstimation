"""
Depth Pro checkpoint published by Apple.

The model card declares ``license: apple-amlr``, and the original weights (``apple/DepthPro``) come with the text of the
Apple Machine Learning Research Model license, which permits research only. The encoders start from DINOv2
(Bochkovskii et al., 2024, Appendix B), which was trained on ImageNet-21K and ImageNet-1K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_DEPTH_PRO: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="apple",
    origin=WorkOrigin(
        authors="Aleksei Bochkovskii et al., Apple",
        project_url="https://github.com/apple/ml-depth-pro",
        paper_url="https://arxiv.org/abs/2410.02073",
    ),
    weights_license=License.APPLE_MACHINE_LEARNING_RESEARCH_MODEL,
)

DEPTH_PRO_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _DEPTH_PRO.weights(
            "DepthPro-hf",
            "de816c8ce7168afcb231f96d501d72b869d0beda",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="9c6811e3165485b9a94a204329860cb333a79877e757eb795a179a4ea34bbcf7",
                    size_bytes=1904185492,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="995993be477aefdf41468ca51e171afd26b59aeee4b0afc4ef16957f0b622222",
                    size_bytes=2916,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="88c3e95c10d3780840674bfd52581de03c547cf0a4976b9c4779dd8e2fc5af05",
                    size_bytes=280,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
    )
)
