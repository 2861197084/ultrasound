"""将二维 VoxelMorph 的采样场转为从首帧出发的点轨迹。"""

import torch
from torch.nn import functional as F
from voxelmorph.nn.models import VxmPairwise


def build_model():
    """官方 PyTorch 网络，直接预测位移。此函数不提供已训练权重。"""
    return VxmPairwise(ndim=2, source_channels=1, target_channels=1, integration_steps=0)


@torch.inference_mode()
def track(model, frames, xy):
    """uint8 灰度视频 [T,256,256] 与首帧像素坐标 [N,2] 转为 [T,N,2]。"""
    if model.training:
        raise ValueError("VoxelMorph requires eval mode")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    images = frames[:, None].float() / 255
    origin = xy.float()
    grid = (origin * (2 / 255) - 1)[None, None]
    positions = [origin]
    for t in range(1, len(images)):
        # VoxelMorph 在 target 网格上从 source 取样。首帧是网格，当前帧是采样来源。
        field = model(source=images[t : t + 1], target=images[:1], return_field_type="displacement")
        if field.shape != (1, 2, 256, 256):
            raise ValueError("Expected full-resolution VoxelMorph (dy,dx) displacement")
        dy_dx = F.grid_sample(field, grid, align_corners=True)[0, :, 0].T
        positions.append(origin + dy_dx.flip(-1))
    tracks = torch.stack(positions)
    if not torch.isfinite(tracks).all():
        raise ValueError("Non-finite VoxelMorph trajectory")
    return tracks
