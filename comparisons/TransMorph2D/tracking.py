"""把 TransMorph 的二维图像配准结果读取为以首帧为基准的点轨迹。"""

import torch
from torch.nn import functional as F

from .vendor.config import get_2DTransMorph_config
from .vendor.network import TransMorph


def build_model():
    """使用上游 RaFD 二维基础结构。此函数不提供已训练权重。"""
    return TransMorph(get_2DTransMorph_config())


@torch.inference_mode()
def track(model, frames, xy):
    """uint8 灰度视频 [T,256,256] 与首帧像素坐标 [N,2] 转为 [T,N,2]。"""
    if model.training:
        raise ValueError("TransMorph2D requires eval mode")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    images = frames.float() / 255
    origin = xy.float()
    grid = (origin * (2 / 255) - 1)[None, None]
    positions = [origin]
    for current in images[1:]:
        # SpatialTransformer 把第一个通道采样到第二个通道的网格上。
        pair = torch.stack((current, images[0]))[None]
        _, field = model(pair)
        if field.shape != (1, 2, 256, 256):
            raise ValueError("Expected full-resolution TransMorph (dy,dx) displacement")
        dy_dx = F.grid_sample(field, grid, align_corners=True)[0, :, 0].T
        positions.append(origin + dy_dx.flip(-1))
    tracks = torch.stack(positions)
    if not torch.isfinite(tracks).all():
        raise ValueError("Non-finite TransMorph trajectory")
    return tracks
