"""
ZoeDepth checkpoints published by Intel.

Every model card declares ``license: mit``. The BEiT encoder starts from ImageNet weights (Bhat et al., 2023, Section
4.2). The paper does not say which ImageNet, so ImageNet-1K stands for both, whose terms are the same.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_ZOEDEPTH: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="Intel",
    origin=WorkOrigin(
        authors="Shariq Farooq Bhat et al., Intel Labs",
        project_url="https://github.com/isl-org/ZoeDepth",
        paper_url="https://arxiv.org/abs/2302.12288",
    ),
    weights_license=License.MIT,
)

ZOEDEPTH_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _ZOEDEPTH.weights(
            "zoedepth-nyu",
            "52ae69caf7896c927909b3ceab4249c235e16dc1",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="b616e347efc30e64822be28d2464c2fcd0b665b5fdbc9a135d53d168c31c77ab",
                    size_bytes=1375227168,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="498057a87e44bd4bc8bb75ee1f152a190752768bc82b4c95f81111cf58d20ead",
                    size_bytes=2126,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="0b64d8edc980d7b7abb819085650c43da8b8183acbd4336ab5a9e0e9caf4648e",
                    size_bytes=723,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _ZOEDEPTH.weights(
            "zoedepth-kitti",
            "0347db85b019f309d5544c70ad2ac998ad570899",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="8427d1e398736f909cc7432276981417b2e7ec698b4d70786022142def78fe38",
                    size_bytes=1375242140,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="922e136e3b1a85b591ba8d891e02be987847b30642b65ec5ae5b9e9b7c8914f3",
                    size_bytes=2124,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="0b64d8edc980d7b7abb819085650c43da8b8183acbd4336ab5a9e0e9caf4648e",
                    size_bytes=723,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _ZOEDEPTH.weights(
            "zoedepth-nyu-kitti",
            "f364d4c7936e91f465abba182208dd68142bf0ca",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="c5494fa0938f18d71e215e245472470c3aefebd7b434abd89750e5ae4008e2dc",
                    size_bytes=1380374404,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="58494c160c520023c4d5bdeebb3b2d035e37e48cc81225580f49fcb06e175913",
                    size_bytes=2225,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="0b64d8edc980d7b7abb819085650c43da8b8183acbd4336ab5a9e0e9caf4648e",
                    size_bytes=723,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
    )
)
