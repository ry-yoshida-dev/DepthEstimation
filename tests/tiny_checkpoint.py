from enum import StrEnum
from pathlib import Path

import torch
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from transformers import (
    AutoConfig,
    BeitConfig,
    DepthAnythingConfig,
    DepthAnythingForDepthEstimation,
    DepthProConfig,
    DepthProForDepthEstimation,
    DepthProImageProcessor,
    Dinov2Config,
    DPTConfig,
    DPTForDepthEstimation,
    DPTImageProcessor,
    GLPNConfig,
    GLPNForDepthEstimation,
    GLPNImageProcessor,
    PreTrainedConfig,
    PreTrainedModel,
    PromptDepthAnythingConfig,
    PromptDepthAnythingForDepthEstimation,
    PromptDepthAnythingImageProcessor,
    Swinv2Config,
    Tipsv2DptConfig,
    Tipsv2DptForDepthEstimation,
    Tipsv2DptImageProcessor,
    ZoeDepthConfig,
    ZoeDepthForDepthEstimation,
    ZoeDepthImageProcessor,
)
from transformers.image_processing_utils import BaseImageProcessor

from depth_estimation import DepthBackend, DepthKind, EstimatorSettings

STAGES: list[str] = ["stage1", "stage2", "stage3", "stage4"]


class TinyCheckpoint(StrEnum):
    """
    Randomly initialised checkpoints, one per architecture the presets use, with the processor settings that decide the
    size of the model input as published.
    """

    DEPTH_ANYTHING = "depth_anything"
    DPT_VIT = "dpt_vit"
    DPT_BEIT = "dpt_beit"
    DPT_SWINV2 = "dpt_swinv2"
    ZOEDEPTH = "zoedepth"
    ZOEDEPTH_TWO_DOMAINS = "zoedepth_two_domains"
    DEPTH_PRO = "depth_pro"
    GLPN = "glpn"
    PROMPT_DEPTH_ANYTHING = "prompt_depth_anything"
    TIPSV2_DPT = "tipsv2_dpt"

    @property
    def backend(self) -> DepthBackend:
        match self:
            case TinyCheckpoint.DPT_VIT | TinyCheckpoint.DPT_BEIT | TinyCheckpoint.DPT_SWINV2:
                return DepthBackend.DPT
            case TinyCheckpoint.ZOEDEPTH | TinyCheckpoint.ZOEDEPTH_TWO_DOMAINS:
                return DepthBackend.ZOEDEPTH
            case _:
                return DepthBackend(self.value)

    def settings(self, directory: Path) -> EstimatorSettings:
        """Save the checkpoint into ``directory`` and name it in settings for the CPU."""
        torch.manual_seed(0)
        model: PreTrainedModel = self.model()
        # The default initialisation of models this small gives depths near zero, which would agree by accident.
        for parameter in model.parameters():
            if parameter.dim() > 1:
                torch.nn.init.normal_(parameter, std=0.15)
        if self is TinyCheckpoint.DEPTH_PRO:
            self._open_depth_pro_heads(model)
        model.save_pretrained(directory)
        self._processor().save_pretrained(directory)
        is_relative: bool = DepthKind.RELATIVE_INVERSE in self.backend.supported_depth_kinds
        return EstimatorSettings(
            backend=self.backend,
            weights=WeightsSettings(name=str(directory)),
            depth_kind=DepthKind.RELATIVE_INVERSE if is_relative else DepthKind.METRIC,
            execution=RuntimeSettings(device=Device.CPU, batch_size=3),
        )

    def model(self) -> PreTrainedModel:
        """Build the randomly initialised model."""
        match self:
            case TinyCheckpoint.DEPTH_ANYTHING:
                return DepthAnythingForDepthEstimation(
                    DepthAnythingConfig(
                        backbone_config=self._dinov2(),
                        reassemble_hidden_size=16,
                        neck_hidden_sizes=[4, 4, 4, 4],
                        fusion_hidden_size=4,
                        head_hidden_size=4,
                    )
                )
            case TinyCheckpoint.PROMPT_DEPTH_ANYTHING:
                return PromptDepthAnythingForDepthEstimation(
                    PromptDepthAnythingConfig(
                        backbone_config=self._dinov2(),
                        reassemble_hidden_size=16,
                        neck_hidden_sizes=[4, 4, 4, 4],
                        fusion_hidden_size=4,
                        head_hidden_size=4,
                        depth_estimation_type="metric",
                    )
                )
            case TinyCheckpoint.DPT_VIT:
                return DPTForDepthEstimation(
                    DPTConfig(
                        hidden_size=16,
                        num_hidden_layers=4,
                        num_attention_heads=2,
                        intermediate_size=32,
                        image_size=64,
                        patch_size=16,
                        backbone_out_indices=[0, 1, 2, 3],
                        neck_hidden_sizes=[4, 4, 4, 4],
                        fusion_hidden_size=4,
                    )
                )
            case TinyCheckpoint.DPT_BEIT:
                return DPTForDepthEstimation(
                    DPTConfig(
                        backbone_config=self._beit(),
                        hidden_size=16,
                        neck_hidden_sizes=[4, 4, 4, 4],
                        fusion_hidden_size=4,
                    )
                )
            case TinyCheckpoint.DPT_SWINV2:
                return DPTForDepthEstimation(
                    DPTConfig(
                        backbone_config=self._swinv2(),
                        hidden_size=64,
                        neck_hidden_sizes=[8, 16, 32, 64],
                        fusion_hidden_size=4,
                    )
                )
            case TinyCheckpoint.ZOEDEPTH:
                return ZoeDepthForDepthEstimation(self._zoedepth([self._bins("nyu", 10.0)]))
            case TinyCheckpoint.ZOEDEPTH_TWO_DOMAINS:
                return ZoeDepthForDepthEstimation(self._zoedepth([self._bins("nyu", 10.0), self._bins("kitti", 80.0)]))
            case TinyCheckpoint.DEPTH_PRO:
                encoder: dict[str, object] = self._dinov2(image_size=16, patch_size=4).to_dict()
                return DepthProForDepthEstimation(
                    DepthProConfig(
                        fusion_hidden_size=16,
                        patch_size=16,
                        intermediate_hook_ids=[1, 0],
                        intermediate_feature_dims=[8, 8],
                        scaled_images_feature_dims=[8, 8, 8],
                        use_fov_model=True,
                        image_model_config=encoder,
                        patch_model_config=encoder,
                        fov_model_config=encoder,
                    )
                )
            case TinyCheckpoint.GLPN:
                return GLPNForDepthEstimation(
                    GLPNConfig(
                        depths=[1, 1, 1, 1],
                        hidden_sizes=[8, 8, 16, 16],
                        num_attention_heads=[1, 2, 2, 4],
                        decoder_hidden_size=8,
                    )
                )
            case TinyCheckpoint.TIPSV2_DPT:
                return Tipsv2DptForDepthEstimation(
                    Tipsv2DptConfig(
                        backbone_config=self._tipsv2(),
                        neck_hidden_sizes=[4, 4, 4, 4],
                        fusion_hidden_size=8,
                        num_depth_bins=8,
                    )
                )

    @staticmethod
    def _open_depth_pro_heads(model: PreTrainedModel) -> None:
        # Depth Pro ends in a ReLU, which random weights leave at zero: every pixel would be the same clamped depth.
        depth_output: torch.nn.Module = model.get_submodule("head.layers.4")
        assert isinstance(depth_output, torch.nn.Conv2d)
        assert depth_output.bias is not None
        field_of_view_output: torch.nn.Module = list(model.get_submodule("fov_model.head.layers").children())[-1]
        assert isinstance(field_of_view_output, torch.nn.Conv2d)
        assert field_of_view_output.bias is not None
        with torch.no_grad():
            depth_output.weight.abs_()
            depth_output.bias.fill_(0.01)
            field_of_view_output.bias.fill_(60.0)

    def _processor(self) -> BaseImageProcessor:
        match self:
            case TinyCheckpoint.DEPTH_ANYTHING:
                return DPTImageProcessor(
                    size={"height": 56, "width": 56}, keep_aspect_ratio=True, ensure_multiple_of=14
                )
            case TinyCheckpoint.PROMPT_DEPTH_ANYTHING:
                return PromptDepthAnythingImageProcessor(
                    size={"height": 56, "width": 56}, keep_aspect_ratio=True, ensure_multiple_of=14
                )
            case TinyCheckpoint.DPT_VIT | TinyCheckpoint.DPT_BEIT | TinyCheckpoint.DPT_SWINV2:
                return DPTImageProcessor(size={"height": 64, "width": 64})
            case TinyCheckpoint.ZOEDEPTH | TinyCheckpoint.ZOEDEPTH_TWO_DOMAINS:
                return ZoeDepthImageProcessor(
                    size={"height": 64, "width": 96}, keep_aspect_ratio=True, ensure_multiple_of=32
                )
            case TinyCheckpoint.DEPTH_PRO:
                return DepthProImageProcessor(size={"height": 64, "width": 64})
            case TinyCheckpoint.GLPN:
                return GLPNImageProcessor()
            case TinyCheckpoint.TIPSV2_DPT:
                return Tipsv2DptImageProcessor(size={"height": 56, "width": 56})

    @staticmethod
    def _dinov2(image_size: int = 28, patch_size: int = 14) -> Dinov2Config:
        config: Dinov2Config = Dinov2Config(
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            mlp_ratio=2,
            reshape_hidden_states=False,
        )
        config.out_features = STAGES
        return config

    @staticmethod
    def _beit() -> BeitConfig:
        config: BeitConfig = BeitConfig(
            hidden_size=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=32,
            image_size=64,
            patch_size=16,
            reshape_hidden_states=False,
            use_relative_position_bias=True,
        )
        config.out_features = STAGES
        return config

    @staticmethod
    def _swinv2() -> Swinv2Config:
        config: Swinv2Config = Swinv2Config(
            image_size=64, patch_size=4, embed_dim=8, depths=[2, 2, 2, 2], num_heads=[1, 2, 2, 4], window_size=4
        )
        config.out_features = STAGES
        return config

    @staticmethod
    def _tipsv2() -> PreTrainedConfig:
        return AutoConfig.for_model(
            "tipsv2_vision_model",
            hidden_size=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            mlp_ratio=2,
            image_size=56,
            patch_size=14,
            out_features=STAGES,
            apply_layernorm=True,
            reshape_hidden_states=False,
        )

    @staticmethod
    def _bins(name: str, max_depth: float) -> dict[str, object]:
        return {"name": name, "n_bins": 8, "min_depth": 0.001, "max_depth": max_depth}

    @classmethod
    def _zoedepth(cls, bin_configurations: list[dict[str, object]]) -> ZoeDepthConfig:
        return ZoeDepthConfig(
            backbone_config=cls._beit(),
            neck_hidden_sizes=[4, 4, 4, 4],
            fusion_hidden_size=16,
            bottleneck_features=16,
            num_relative_features=8,
            bin_embedding_dim=8,
            num_attractors=[4, 2, 2, 1],
            bin_configurations=bin_configurations,
            # transformers runs four layers and classifies 128 features whatever the configuration says.
            num_patch_transformer_layers=4,
            patch_transformer_hidden_size=128,
            patch_transformer_intermediate_size=16,
            patch_transformer_num_attention_heads=2,
        )
