"""从超声图像预测二值心肌区域的分割网络。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from maskecho.utils.experiment import ROOT


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )


class GeometryPredictor(nn.Module):
    """images: float [B,1,H,W]，已除以 255；返回同分辨率 logits。"""

    def __init__(self, channels=(32, 64, 128, 256, 512), *, architecture="unet"):
        super().__init__()
        self.architecture = architecture
        if architecture == "smp_unet_resnet34":
            import segmentation_models_pytorch as smp

            # 预训练编码器在 from_config 中显式加载；推理绝不隐式下载权重。
            self.network = smp.Unet(
                encoder_name="resnet34",
                encoder_depth=5,
                encoder_weights=None,
                in_channels=3,
                classes=1,
                activation=None,
                decoder_channels=(256, 128, 64, 32, 16),
                decoder_use_norm="batchnorm",
                decoder_interpolation="nearest",
                decoder_attention_type=None,
            )
            self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
            return
        if architecture != "unet":
            raise ValueError(f"Unknown geometry architecture: {architecture}")
        self.encoders = nn.ModuleList(
            [ConvBlock(1 if i == 0 else channels[i - 1], c) for i, c in enumerate(channels)]
        )
        self.decoders = nn.ModuleList(
            [ConvBlock(channels[i + 1] + channels[i], channels[i]) for i in range(len(channels) - 2, -1, -1)]
        )
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, images):
        if self.architecture == "smp_unet_resnet34":
            # 保持外部灰度 [0,1] 接口；仅在编码器入口复制通道并标准化。
            return self.network((images.expand(-1, 3, -1, -1) - self.input_mean) / self.input_std)
        skips = []
        value = images
        for i, block in enumerate(self.encoders):
            if i:
                value = F.max_pool2d(value, 2)
            value = block(value)
            skips.append(value)
        for block, skip in zip(self.decoders, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = block(torch.cat((value, skip), dim=1))
        return self.head(value)

    @torch.inference_mode()
    def predict(self, images, sector):
        sector = sector.bool().expand_as(images)
        probability = self(images).float().sigmoid() * sector
        return dict(probability=probability, mask=(probability >= 0.5) & sector, sector=sector)

    @classmethod
    def from_config(cls, config, *, initialize_encoder=False):
        model = cls(
            config.get("channels", (32, 64, 128, 256, 512)), architecture=config.get("architecture", "unet")
        )
        if initialize_encoder and model.architecture == "smp_unet_resnet34":
            state = torch.load(ROOT / config["encoder_checkpoint"], map_location="cpu", weights_only=True)
            model.network.encoder.load_state_dict(state, strict=True)
        return model

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = cls.from_config(checkpoint["config"])
        model.load_state_dict(checkpoint["model"])
        return model.to(device).eval().requires_grad_(False)
