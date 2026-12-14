"""DINOv2 骨干的 Q/V 低秩适配和局部纹理编码。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from maskecho.utils.experiment import ROOT


class LoRAQKV(nn.Module):
    """冻结原始 QKV，仅在 Q 和 V 添加低秩更新；K 保持不变。"""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        dim = base.in_features
        self.q_a, self.q_b = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        self.v_a, self.v_b = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.q_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat(
            (q + self.scale * self.q_b(self.q_a(x)), k, v + self.scale * self.v_b(self.v_a(x))), dim=-1
        )


def build_backbone(cfg):
    backbone = torch.hub.load(
        str(ROOT / cfg["backbone_repo"]), "dinov2_vitb14", source="local", pretrained=False, verbose=False
    )
    backbone.load_state_dict(
        torch.load(ROOT / cfg["backbone_weights"], map_location="cpu", weights_only=True)
    )
    backbone.requires_grad_(False)
    for block in backbone.blocks:
        block.attn.qkv = LoRAQKV(block.attn.qkv, cfg["lora_rank"], cfg["lora_alpha"])
    return backbone


def build_local_encoder():
    layers, before = [], 1
    for channels in (32, 64, 128):
        layers.extend(
            [
                nn.Conv2d(before, channels, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, channels),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.GroupNorm(8, channels),
                nn.GELU(),
            ]
        )
        before = channels
    return nn.Sequential(*layers)


def encode_descriptors(backbone, value, *, checkpoint_blocks):
    tokens = backbone.prepare_tokens_with_masks(value)
    for block in backbone.blocks:
        if checkpoint_blocks:
            tokens = checkpoint(block, tokens, use_reentrant=False)
        else:
            tokens = block(tokens)
    descriptors = backbone.norm(tokens)[:, 1:]
    return F.normalize(descriptors, dim=-1)
