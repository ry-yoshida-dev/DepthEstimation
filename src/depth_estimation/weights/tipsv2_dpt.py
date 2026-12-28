"""
TIPSv2 checkpoints with DPT heads published by Google.

Every model card declares ``license: apache-2.0``.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_TIPSV2: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="google",
    origin=WorkOrigin(
        authors="Bingyi Cao et al., Google DeepMind",
        project_url="https://github.com/google-deepmind/tips",
        paper_url="https://arxiv.org/abs/2604.12012",
    ),
    weights_license=License.APACHE_2_0,
)

TIPSV2_DPT_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _TIPSV2.weights(
            "tipsv2-b14-dpt",
            "da81b552538c453432e7a1efea39737c89580424",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="718757c7c816630bbe2a9ac9bdce4ee3ec22f2e1ddbb32c838ff569dc15f88a9",
                    size_bytes=632066716,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="4727780d704da533f4caa36405d96af9fb8a602154ac248dcfe4afc8a8756883",
                    size_bytes=7622,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="783a0628906c4f65d330022e42f61cd6cfd5ed32c9222b9e16cc79cff61107be",
                    size_bytes=261,
                ),
            ),
        ),
        _TIPSV2.weights(
            "tipsv2-l14-dpt",
            "eaca790d7d78a4aae1e94c885846d03e81f909df",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="38362aae91092ca0a6f2fe7f7ed29ec2e7042e3b920b7217d9317ad4c13abdfa",
                    size_bytes=1622839292,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="b82fdb1ab97b51dc94be97c5d30ecdbd46b859ae5bd8a71f999d8d6aa887de61",
                    size_bytes=7811,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="783a0628906c4f65d330022e42f61cd6cfd5ed32c9222b9e16cc79cff61107be",
                    size_bytes=261,
                ),
            ),
        ),
        _TIPSV2.weights(
            "tipsv2-g14-dpt",
            "997dbf2d57f2035cc7d6e0abaa625a6e34fbd51f",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="8ad9e99d69b6bc3a6c046f3b34532ddf04373adb56e71dd1ebb572f52075dc5e",
                    size_bytes=5281937548,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="59ee084d79814cac11394c0dc9c66ead0facaf7fee0215b10540fd8aefb35616",
                    size_bytes=8084,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="783a0628906c4f65d330022e42f61cd6cfd5ed32c9222b9e16cc79cff61107be",
                    size_bytes=261,
                ),
            ),
        ),
    )
)
