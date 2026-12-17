"""以给定点比较心超 GMA 和论文中的 Farnebäck 光流，不执行分割或应变校正。"""

from argparse import Namespace
from importlib.util import find_spec
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F


def load_model(checkpoint, device="cpu"):
    """按作者 strain.py 的推理配置加载普通或增强版 GMA。"""
    core = Path(__file__).resolve().parent / "vendor/echo-gma/GMA model and GLS index/core"
    # 作者用 network、update 等顶层导入。避免同名的其他光流项目被误加载。
    for name in ("network", "update", "extractor", "gma", "corr", "utils"):
        spec = find_spec(name)
        expected = core / ("utils/__init__.py" if name == "utils" else f"{name}.py")
        if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
            raise ImportError(f"Run EchoGMA in a separate process with PYTHONPATH={core}")
    from network import RAFTGMA

    args = Namespace(num_heads=1, mixed_precision=False, position_only=False, position_and_content=False)
    model = RAFTGMA(args)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not all(key.startswith("module.") for key in state):
        raise ValueError("Expected a published DataParallel EchoGMA checkpoint")
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def _accumulate(frames, xy, pair_flow):
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")
    if frames.device != xy.device:
        raise ValueError("Video and query points must be on the same device")

    positions = [xy.float()]
    for t in range(1, len(frames)):
        flow = pair_flow(frames[t - 1], frames[t])
        if flow.shape != (1, 2, 256, 256):
            raise ValueError("Expected a full-resolution (dx,dy) flow field")
        grid = (positions[-1] * (2 / 255) - 1)[None, None]
        delta = F.grid_sample(flow, grid, padding_mode="border", align_corners=True)
        positions.append(positions[-1] + delta[0, :, 0].T)
    tracks = torch.stack(positions)
    if not torch.isfinite(tracks).all():
        raise ValueError("Non-finite trajectory")
    return tracks


def track(model, frames, xy):
    """输入 uint8 灰度视频 [T,256,256] 和首帧像素坐标 [N,2]，返回 [T,N,2]。"""
    if model.training:
        raise ValueError("EchoGMA requires eval mode")

    def pair_flow(first, second):
        rgb = torch.stack((first, second))[:, None].expand(-1, 3, -1, -1).float()
        _, flow = model(rgb[:1], rgb[1:], iters=12, test_mode=True)
        return flow

    return _accumulate(frames, xy, pair_flow)


def track_farneback(frames, xy):
    """同一查询协议，复用论文 strain.py 中的 Farnebäck 参数。只使用 CPU。"""
    if frames.device.type != "cpu":
        raise ValueError("Farnebäck requires CPU tensors")

    def pair_flow(first, second):
        flow = cv2.calcOpticalFlowFarneback(first.numpy(), second.numpy(), None, 0.5, 3, 69, 5, 5, 1.1, 0)
        return torch.from_numpy(flow).permute(2, 0, 1)[None]

    return _accumulate(frames, xy, pair_flow)
