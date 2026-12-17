"""PIPsUS 在线推理。只给首帧坐标，后续历史全部由模型自己产生。"""

import torch

from .vendor.network import PipsUS


def load_model(checkpoint, device="cpu"):
    """加载作者 EchoNet 普通版在线头的完整权重，拒绝缺键或其他变体。"""
    model = PipsUS(stride=8)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def track(model, frames, xy, *, iters=6):
    """给定 uint8 灰度视频 [T,256,256] 和首帧像素坐标 [N,2]，返回 [T,N,2]。"""
    if model.training or iters < 1:
        raise ValueError("PIPsUS requires eval mode and at least one update")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    rgb = frames[:, None].expand(-1, 3, -1, -1).float()
    points = [xy.float()]
    for t in range(1, len(rgb)):
        # 与作者 keep-first 策略相同。模型再取首帧、倒数第四和倒数第二帧的特征。
        history = [0, *(max(0, i) for i in range(t - 4, t))]
        past_xy = torch.stack([points[i] for i in history])
        updates = model(past_xy[None], rgb[history][None], rgb[t : t + 1], iters=iters, beautify=True)
        points.append(updates[-1][0])
    tracks = torch.stack(points)
    if not torch.isfinite(tracks).all():
        raise ValueError("Non-finite PIPsUS trajectory")
    return tracks
