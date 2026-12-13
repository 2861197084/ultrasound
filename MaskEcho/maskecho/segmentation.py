"""三帧 mask 分割、冻结推理及预测几何转换；不读取软件参考轨迹。"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import find_contours
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .dataset import ThreeMaskDataset
from .experiment import ROOT


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU())


class GeometryPredictor(nn.Module):
    """images: float [B,1,H,W]，已除以 255；返回同分辨率 logits。"""
    def __init__(self, channels=(32, 64, 128, 256, 512), *, architecture="unet"):
        super().__init__()
        self.architecture = architecture
        if architecture == "smp_unet_resnet34":
            import segmentation_models_pytorch as smp
            # 预训练编码器在 from_config 中显式加载；推理绝不隐式下载权重。
            self.network = smp.Unet(encoder_name="resnet34", encoder_depth=5,
                encoder_weights=None, in_channels=3, classes=1, activation=None,
                decoder_channels=(256, 128, 64, 32, 16), decoder_use_norm="batchnorm",
                decoder_interpolation="nearest", decoder_attention_type=None)
            self.register_buffer("input_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer("input_std", torch.tensor([.229, .224, .225])[None, :, None, None])
            return
        if architecture != "unet":
            raise ValueError(f"Unknown geometry architecture: {architecture}")
        self.encoders = nn.ModuleList([
            ConvBlock(1 if i == 0 else channels[i-1], c)
            for i, c in enumerate(channels)])
        self.decoders = nn.ModuleList([
            ConvBlock(channels[i+1] + channels[i], channels[i])
            for i in range(len(channels)-2, -1, -1)])
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, images):
        if self.architecture == "smp_unet_resnet34":
            # 保持外部灰度 [0,1] 接口；仅在编码器入口复制通道并标准化。
            return self.network((images.expand(-1, 3, -1, -1)-self.input_mean)/self.input_std)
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
        model = cls(config.get("channels", (32, 64, 128, 256, 512)),
                    architecture=config.get("architecture", "unet"))
        if initialize_encoder and model.architecture == "smp_unet_resnet34":
            state = torch.load(ROOT/config["encoder_checkpoint"], map_location="cpu", weights_only=True)
            model.network.encoder.load_state_dict(state, strict=True)
        return model

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = cls.from_config(checkpoint["config"])
        model.load_state_dict(checkpoint["model"])
        return model.to(device).eval().requires_grad_(False)


class LabeledFrames(Dataset):
    """只保留 ThreeMaskDataset 的三个选定图像和 mask；元数据不含轨迹。"""
    def __init__(self, root, split):
        if split not in ("train", "validation"):
            raise ValueError("几何训练入口只允许 train / validation")
        source = ThreeMaskDataset(root, split)
        self.frames, self.masks, self.sectors, self.metadata = [], [], [], []
        for sample in source:
            sector = torch.from_numpy(sample["sector_mask"][None])
            for label_index, frame_index in enumerate(sample["mask_frame_indices"]):
                mask = sample["masks"][label_index]
                if np.any(mask & ~sample["sector_mask"][None]) or not mask.any():
                    raise ValueError(f'{sample["id"]}: empty or out-of-sector supervision')
                self.frames.append(torch.from_numpy(sample["images"][frame_index].copy()))
                self.masks.append(torch.from_numpy(mask.copy()))
                self.sectors.append(sector)
                self.metadata.append(dict(id=sample["id"], exam_id=sample["exam_id"],
                    frame_index=int(frame_index), raw_frame_index=int(sample["raw_frame_indices"][frame_index]),
                    timestamp=float(sample["timestamps"][frame_index]),
                    pixel_to_mm=sample["pixel_to_mm"].tolist()))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return dict(image=self.frames[index], mask=self.masks[index],
                    sector=self.sectors[index], index=index)


def augment_batch(images, masks, sectors, cfg):
    """随机正向变换再求逆采样；三者共用坐标，mask / 扇区最近邻。"""
    batch = len(images)
    angle = (torch.rand(batch, device=images.device) * 2 - 1) * np.deg2rad(cfg["rotation_degrees"])
    low, high = cfg["scale_range"]
    scale = low + torch.rand(batch, device=images.device) * (high - low)
    translation = (torch.rand(batch, 2, device=images.device) * 2 - 1) * (2 * cfg["translation_fraction"])
    inverse = torch.stack((angle.cos(), angle.sin(), -angle.sin(), angle.cos()), dim=1).reshape(batch, 2, 2)
    inverse = inverse / scale[:, None, None]
    theta = torch.cat((inverse, -(inverse @ translation[..., None])), dim=2)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", align_corners=False)
    masks = F.grid_sample(masks, grid, mode="nearest", align_corners=False)
    sectors = F.grid_sample(sectors, grid, mode="nearest", align_corners=False)
    if "gain_range" in cfg:
        low, high = cfg["gain_range"]
        gain = low + torch.rand(batch, 1, 1, 1, device=images.device) * (high-low)
        low, high = cfg["gamma_range"]
        gamma = low + torch.rand(batch, 1, 1, 1, device=images.device) * (high-low)
        images = (gain * images.clamp(0, 1).pow(gamma)).clamp(0, 1) * sectors
    return images, masks * sectors, sectors


def segmentation_loss(logits, masks, sectors):
    logits = logits.float()
    axes = (1, 2, 3)
    count = sectors.sum(axes).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits, masks, reduction="none") * sectors).sum(axes) / count
    probability = logits.sigmoid() * sectors
    target = masks * sectors
    dice_loss = 1 - (2 * (probability * target).sum(axes) + 1e-6) / (
        probability.sum(axes) + target.sum(axes) + 1e-6)
    return (bce + dice_loss).mean(), bce.mean(), dice_loss.mean()


def signed_distance(mask):
    """像素单位，心肌内部为负；空 / 全前景没有可用零水平集。"""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        raise ValueError("Cannot construct a boundary from an empty or full mask")
    return (distance_transform_edt(~mask) - distance_transform_edt(mask)).astype(np.float32)


def sample_boundary(distance, max_points=512):
    """各连通零水平线按弧长分配预算；返回亚像素 (x,y)，不建立材料对应。"""
    contours = [c[:, ::-1].copy() for c in find_contours(distance, 0)]
    contours = [c for c in contours if len(c) >= 2]
    if not contours:
        return np.empty((0, 2), np.float32)
    arcs = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))] for c in contours]
    lengths = np.array([a[-1] for a in arcs])
    quotas = max_points * lengths / lengths.sum()
    counts = np.floor(quotas).astype(int)
    counts[np.argsort(-(quotas-counts))[:max_points-counts.sum()]] += 1
    points = []
    for contour, arc, count in zip(contours, arcs, counts):
        if count:
            positions = (np.arange(count) + 0.5) * arc[-1] / count
            points.append(np.stack([np.interp(positions, arc, contour[:, k]) for k in (0, 1)], axis=-1))
    return np.concatenate(points).astype(np.float32)


def mask_geometry(mask, sector=None, max_points=512):
    """识别扇区裁切；真实预测 mask 的人工基底封口仍需调用者提供标记。"""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        return dict(distance=None, boundary=np.empty((0, 2), np.float32),
                    valid=np.empty(0, bool), status="empty" if not mask.any() else "full")
    distance = signed_distance(mask)
    boundary = sample_boundary(distance, max_points)
    h, w = mask.shape
    valid = ((boundary[:, 0] > 1) & (boundary[:, 0] < w-2)
             & (boundary[:, 1] > 1) & (boundary[:, 1] < h-2))
    if sector is not None:
        margin = distance_transform_edt(np.pad(np.asarray(sector, bool), 1))[1:-1, 1:-1]
        valid &= map_coordinates(margin, boundary.T[::-1], order=1, mode="constant", cval=0) > 2
    return dict(distance=distance, boundary=boundary, valid=valid, status="ok")


def boundary_metrics_mm(prediction, target, pixel_to_mm):
    """对称平均表面距离与 HD95；空预测显式返回 null 并计数。"""
    if not prediction.any():
        return dict(assd_mm=None, hd95_mm=None, empty_prediction=True)
    if not target.any():
        raise ValueError("Validation target is empty")
    transform = np.asarray(pixel_to_mm)
    curves = []
    for mask in (prediction, target):
        xy = sample_boundary(signed_distance(mask), 1024)
        curves.append(xy @ transform[:2, :2].T + transform[:2, 2])
    distances = [cKDTree(curves[1]).query(curves[0])[0], cKDTree(curves[0]).query(curves[1])[0]]
    return dict(assd_mm=float((distances[0].mean()+distances[1].mean()) / 2),
                hd95_mm=float(np.percentile(np.concatenate(distances), 95)), empty_prediction=False)
