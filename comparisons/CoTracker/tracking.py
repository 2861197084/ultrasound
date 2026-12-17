"""Meta 的通用 CoTracker2、CoTracker3 离线与在线追踪，使用本地发布权重。"""

from pathlib import Path

import torch


def load_model(checkpoint, *, variant, device="cpu"):
    """按官方 hubconf 构建推理器，不自动下载源码和参数。"""
    if variant not in {"cotracker2", "cotracker3_offline", "cotracker3_online"}:
        raise ValueError("Expected cotracker2, cotracker3_offline or cotracker3_online")
    repo = Path(__file__).resolve().parent / "vendor/co-tracker"
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"Install the pinned Meta CoTracker source under {repo}")
    model = torch.hub.load(str(repo), variant, source="local", pretrained=False)
    # hubconf 使用顶层导入。之前载入的同名包可能来自另一个提交。
    import cotracker

    if Path(cotracker.__file__).resolve().parent != repo / "cotracker":
        raise ImportError(f"Use a fresh process with the pinned CoTracker source under {repo}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def track(model, frames, xy):
    """输入 uint8 灰度视频 [T,256,256] 和首帧像素坐标 [N,2]，返回 [T,N,2]。"""
    if model.training:
        raise ValueError("CoTracker requires eval mode")
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")
    if frames.device != xy.device:
        raise ValueError("Video and query points must be on the same device")

    video = frames[None, :, None].float().expand(-1, -1, 3, -1, -1)
    queries = torch.cat((torch.zeros_like(xy[:, :1]), xy), dim=-1).float()[None]
    if hasattr(model, "step"):
        # 在线预测每段视频需重新初始化。返回值已合并所有窗口，最后一个窗口可不足 16 帧。
        model(video_chunk=video[:, :1], is_first_step=True, queries=queries)
        step = model.step
        for start in range(0, max(1, len(frames) - step), step):
            tracks, _ = model(video_chunk=video[:, start : start + 2 * step])
    else:
        # 官方 CoTracker2 的八帧窗口在 T <= 4 时会跳过全部更新，返回零坐标。
        if model.v2 and len(frames) <= model.model.window_len // 2:
            raise ValueError("CoTracker2 requires at least five frames")
        tracks, _ = model(video=video, queries=queries)
    if tracks.shape != (1, len(frames), len(xy), 2) or not torch.isfinite(tracks).all():
        raise ValueError("Incomplete or non-finite CoTracker trajectories")
    positions = tracks[0].clone()
    positions[0] = xy
    return positions
