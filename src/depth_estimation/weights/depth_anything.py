"""
Depth Anything, Depth Anything V2 and Distill-Any-Depth checkpoints.

- Depth Anything: every model card declares ``license: apache-2.0``.
- Depth Anything V2: the model cards declare ``license: apache-2.0`` for Small and ``license: cc-by-nc-4.0`` for Base
  and Large.
- Its metric checkpoints: only the card of Outdoor-Large declares a license, but the original repositories they were
  converted from (``Depth-Anything-V2-Metric-{Hypersim,VKITTI}-*``) all declare ``license: apache-2.0``. They are
  fine-tuned from Depth Anything V2 of the same size, so Base and Large carry its CC-BY-NC-4.0 too.
- Distill-Any-Depth: the model cards declare ``license: mit``. Small and Large start from Depth Anything V2 of the same
  size (He et al., 2025, and the project page), so they carry its license too.

Depth Anything learned from pseudo-labeled images of ImageNet-21K and Objects365 among others (Yang et al., 2024a, Table
1, and 2024b, Table 7), with encoders of DINOv2, which was trained on ImageNet-21K and ImageNet-1K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_V2_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Lihe Yang et al.",
    project_url="https://github.com/DepthAnything/Depth-Anything-V2",
    paper_url="https://arxiv.org/abs/2406.09414",
)
_DISTILL_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Xiankang He et al.",
    project_url="https://github.com/Westlake-AGI-Lab/Distill-Any-Depth",
    paper_url="https://arxiv.org/abs/2502.19204",
)
_V1: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="LiheYoung",
    origin=WorkOrigin(
        authors="Lihe Yang et al.",
        project_url="https://github.com/LiheYoung/Depth-Anything",
        paper_url="https://arxiv.org/abs/2401.10891",
    ),
    weights_license=License.APACHE_2_0,
)
_V2_SMALL: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="depth-anything",
    origin=_V2_ORIGIN,
    weights_license=License.APACHE_2_0,
)
_V2: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="depth-anything",
    origin=_V2_ORIGIN,
    weights_license=License.CC_BY_NC_4_0,
)
_V2_METRIC: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="depth-anything",
    origin=_V2_ORIGIN,
    weights_license=LicenseCombination(parts=(License.APACHE_2_0, License.CC_BY_NC_4_0)),
)
_DISTILL_SMALL: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="xingyang1",
    origin=_DISTILL_ORIGIN,
    weights_license=LicenseCombination(parts=(License.MIT, License.APACHE_2_0)),
)
_DISTILL_LARGE: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="xingyang1",
    origin=_DISTILL_ORIGIN,
    weights_license=LicenseCombination(parts=(License.MIT, License.CC_BY_NC_4_0)),
)

DEPTH_ANYTHING_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _V1.weights(
            "depth-anything-small-hf",
            "25216a913fa218ccb7d58cce818d52b728b6c1f6",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="7997c812d8964a741eec21e6816ec2db1e442b5109ea2e7db26dcb03c9060ef0",
                    size_bytes=99173660,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="5f6dc7e8173d30d32c9e033e8e7c67236416d69b6e35b1bad374a1a4fa78fef5",
                    size_bytes=954,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V1.weights(
            "depth-anything-base-hf",
            "fbce2ff06a429af8a3fdb9296c6a922a37e43482",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="91a6561491e7cca06cec2522f2353037f59a8d8ec8e3436a7520883d1cf99d65",
                    size_bytes=389916980,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="a41aeed04a6a39adeebf8652e75b0952c44bf1c6495eb4715b304514786f6b49",
                    size_bytes=957,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V1.weights(
            "depth-anything-large-hf",
            "27ccb0920352c0c37b3a96441873c8d37bd52fb6",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="bc27360a3e6906e5ddd8f618e2dcde11362327361918b8f76793e42e25de31b3",
                    size_bytes=1341322868,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="0e06ef1e45848a429717772dae0a27877781ae413dc03682138f145fd1c46364",
                    size_bytes=1433,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_SMALL.weights(
            "Depth-Anything-V2-Small-hf",
            "5426e4f0f36572d16453bbda7a8389317b1bef99",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
                    size_bytes=99173660,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
                    size_bytes=950,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
                    size_bytes=775,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_SMALL.weights(
            "Depth-Anything-V2-Metric-Indoor-Small-hf",
            "8078d68a9c75a972131914f6afd0c1723be0da7f",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3",
                    size_bytes=99173660,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="0b1d9fc591693d16b864249a9cfcf5264c8c00be999c1643fa1c64dc105d55f8",
                    size_bytes=1063,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_SMALL.weights(
            "Depth-Anything-V2-Metric-Outdoor-Small-hf",
            "fd2c22027eaf20374204f14099b8341e1925ad39",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
                    size_bytes=99173660,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="3417ccb9df6fafe7e03c46583db7185d15e8ad4f5bbbdd28295bb06cfb132b48",
                    size_bytes=1063,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2.weights(
            "Depth-Anything-V2-Base-hf",
            "b1958afc87fb45a9e3746cb387596094de553ed8",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="9996d15c334d264cfcc29f4318d7d3789a006ecc444782c2fb82f7eaa1acb8bf",
                    size_bytes=389916980,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="1f616484953fbbddcc14da69ab81ef834fd58c11be04fa2f2eecf5696b2f7389",
                    size_bytes=953,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
                    size_bytes=775,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2.weights(
            "Depth-Anything-V2-Large-hf",
            "7581137eff8d4e94f6e796d3baea0e9fa79b22d2",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9",
                    size_bytes=1341322868,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="0ceca59ffa2350fb7c19e4565e2e5d28e2d491ec296ba91ab8c779474f9a7458",
                    size_bytes=1431,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
                    size_bytes=775,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_METRIC.weights(
            "Depth-Anything-V2-Metric-Indoor-Base-hf",
            "c6d9784685727bfc6d0a7b5452ce94afaee1e7f5",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="8b902f5d9a8c8a9520f3a8c6a00afe442b464eff5aaf0cb405d1da721cd9f79f",
                    size_bytes=389916980,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="a4866557c087110f817d0f95f1e6f14abdaad22ac446a79450bb4dfe6fbf4128",
                    size_bytes=1066,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_METRIC.weights(
            "Depth-Anything-V2-Metric-Indoor-Large-hf",
            "d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="04d3295ff4f9cbee72b8998a85930fe870b45ba4431e7af47415fbded02388ca",
                    size_bytes=1341322868,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="7f11f0b5807ab40d7adf08bc90761492a871dec28589b7bdb79e88e81fb53c54",
                    size_bytes=1544,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_METRIC.weights(
            "Depth-Anything-V2-Metric-Outdoor-Base-hf",
            "5b575fded0346068343a6d96d0ce3ab6dbc9fb49",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="1f2e9ed13ee39126686994669f8d1bfd9cd8f093a4d2a0891e5a0e5263b480c9",
                    size_bytes=389916980,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="a66c77f68ff03d657084ef60305984ed576909b6df3d648da9ff03edfbfe12fb",
                    size_bytes=1066,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _V2_METRIC.weights(
            "Depth-Anything-V2-Metric-Outdoor-Large-hf",
            "4eab4cf1983c2801c515804005214de56a4b67cc",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="15f7de4b22f1b1194847ea694ee9ed6395563ba5cd52b70b87901f183c232c9a",
                    size_bytes=1341322868,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="8d5ce15225f452825f3fb84647554d11fa597acf4cde8ffd5c49d699322ae9a1",
                    size_bytes=1544,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DISTILL_SMALL.weights(
            "Distill-Any-Depth-Small-hf",
            "19549fd5fe035af695a10fdcfea28c29662f3446",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="6e8233b90eb00ebe71ee6ebba3a7dc1cfe5b5ac0fe11d45069d19bcb4e4ff660",
                    size_bytes=99173660,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="100fc230b8f3475f25d9fd61eb4639ff5b11f8e57ae5ed3676f27f8fd7e76add",
                    size_bytes=1041,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
                    size_bytes=437,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DISTILL_LARGE.weights(
            "Distill-Any-Depth-Large-hf",
            "22c685bb9cd0d99520f2438644d2a9ad2cea41dc",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="d42d36e631fefa566f1be9f395cc20b8768b5b91a6408f56cc25e238004c7aa6",
                    size_bytes=1341322868,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="238ed5703a1ce99178b92bf655c4a4d5eccd3ec1ec86b946170214509b592abb",
                    size_bytes=1523,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="b7106e3822a52ce1fdabceea7c0e013009f5709d609a5b744c90e6599fcf4b3b",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
    )
)
