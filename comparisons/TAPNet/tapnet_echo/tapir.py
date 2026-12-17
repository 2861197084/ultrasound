"""DeepMind 官方离线 TAPIR 与 BootsTAPIR 的首帧查询接口。"""

import torch
from tapnet.torch.tapir_model import TAPIR


def load_model(checkpoint, *, variant, device="cpu"):
    if variant not in ("tapir", "bootstapir"):
        raise ValueError("Expected tapir or bootstapir")
    boots = variant == "bootstapir"
    model = TAPIR(pyramid_level=int(boots), extra_convs=boots)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def track(model, frames, xy):
    """uint8 灰度视频 [T,256,256] 与首帧像素坐标 [N,2] 转为 [T,N,2]。"""
    if model.training:
        raise ValueError("TAPIR requires eval mode")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    # TAPIR 查询使用 (t,y,x) 和以图像角为零的连续坐标。时间是离散帧号。
    video = (frames.float() / 255 * 2 - 1)[None, ..., None].expand(-1, -1, -1, -1, 3)
    yx = xy.float().flip(-1) + 0.5
    queries = torch.cat((torch.zeros_like(yx[:, :1]), yx), dim=1)
    prediction = model(video=video, query_points=queries[None])
    tracks = prediction["tracks"][0].transpose(0, 1) - 0.5
    if tracks.shape != (len(frames), len(xy), 2) or not torch.isfinite(tracks).all():
        raise ValueError("Invalid TAPIR trajectories")
    # 查询时刻直接使用给定坐标。其余位置一律保留，不能按预测遮挡挑选计分点。
    tracks[0] = xy
    return tracks
