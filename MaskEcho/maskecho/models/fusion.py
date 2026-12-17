"""用一组全局系数融合两种位移场。所有项都来自视频，不使用查询点间的邻接关系。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from maskecho.geometry.speckle import motion_fit_config
from maskecho.utils.experiment import sha256

FEATURES = tuple(
    f"{source}_{component}"
    for source in ("texture", "network")
    for component in ("field", "local", "regional", "divergence_gradient")
)


def load_fusion(path, checkpoint):
    calibration = json.loads(Path(path).read_text())
    if calibration["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Motion fusion was fitted with a different network checkpoint")
    if calibration["features"] != list(FEATURES):
        raise ValueError("Motion fusion features do not match the current solver")
    coefficients = calibration["coefficients"]
    if len(coefficients) != len(FEATURES) or not all(math.isfinite(v) for v in coefficients):
        raise ValueError("Invalid motion fusion coefficients")
    fit = motion_fit_config(**calibration["motion_fit"])
    if not fit or fit["mode"] != "texture":
        raise ValueError("Motion fusion requires a texture fit")
    return dict(motion_fit=fit, fusion_coefficients=coefficients, fusion_sha256=sha256(path))


def _blur(value, sigma):
    radius = 3 * sigma
    offsets = torch.arange(-radius, radius + 1, device=value.device, dtype=value.dtype)
    weights = torch.softmax(-0.5 * (offsets / sigma).square(), dim=0)
    x = value.reshape(-1, 1, *value.shape[-2:])
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), weights.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), weights.view(1, 1, -1, 1))
    return x.reshape_as(value)


def _components(value, scale):
    local = _blur(value, scale)
    regional = _blur(value, 2 * scale)
    dy, dx = torch.gradient(local, dim=(-2, -1))
    divergence = dx[:, 0] + dy[:, 1]
    gy, gx = torch.gradient(divergence, dim=(-2, -1))
    # 分别表示原运动、两种尺度的空间细节以及局部膨胀量的变化。
    return value, local - value, regional - local, torch.stack((gx, gy), dim=1) * scale**2


def fusion_basis(texture, network):
    """[帧数, 系数数, 2, 高, 宽]。首帧恒等，所有分量保持相同的物理坐标尺度。"""
    scale = (texture.shape[-1] - 1) // (network.shape[-1] - 1)
    if scale not in (1, 2) or any(
        (a - 1) != (b - 1) * scale for a, b in zip(texture.shape[-2:], network.shape[-2:])
    ):
        raise ValueError("Incompatible motion grids for fusion")
    if scale != 1:
        network = F.interpolate(network, size=texture.shape[-2:], mode="bilinear", align_corners=True)
    return torch.stack((*_components(texture, scale), *_components(network, scale)), dim=1)


def fuse_motion(texture, network, coefficients):
    if len(coefficients) != len(FEATURES):
        raise ValueError("Motion fusion coefficient count mismatch")
    weights = texture.new_tensor(coefficients)
    return texture + torch.einsum("k,tkchw->tchw", weights, fusion_basis(texture, network))
