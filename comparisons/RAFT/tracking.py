"""将 RAFT 的相邻帧正向光流沿预测位置逐步累积。"""

from argparse import Namespace

import torch
from torch.nn import functional as F

from .vendor.raft import RAFT


def load_model(checkpoint, device="cpu"):
    """加载 Princeton 发布的完整尺寸 RAFT 参数，兼容原版 DataParallel 前缀。"""
    model = RAFT(Namespace(small=False, mixed_precision=False, alternate_corr=False))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def track(model, frames, xy, *, iters=20):
    """uint8 灰度视频 [T,256,256] 与首帧像素坐标 [N,2] 转为 [T,N,2]。"""
    if model.training or iters < 1:
        raise ValueError("RAFT requires eval mode and at least one update")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    rgb = frames[:, None].expand(-1, 3, -1, -1).float()
    points = [xy.float()]
    for t in range(1, len(rgb)):
        _, flow = model(rgb[t - 1 : t], rgb[t : t + 1], iters=iters, test_mode=True)
        if flow.shape != (1, 2, 256, 256):
            raise ValueError("Expected RAFT full-resolution (dx,dy) flow")
        # 越界时延拓边界的速度，保留实际预测坐标，不把点裁回图内。
        grid = (points[-1] * (2 / 255) - 1)[None, None]
        step = F.grid_sample(flow, grid, padding_mode="border", align_corners=True)
        points.append(points[-1] + step[0, :, 0].T)
    tracks = torch.stack(points)
    if not torch.isfinite(tracks).all():
        raise ValueError("Non-finite RAFT trajectory")
    return tracks
