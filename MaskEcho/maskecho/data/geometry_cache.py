"""冻结分割器的按图像几何缓存与帧对实验采样。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from maskecho.data.datasets import ThreeMaskDataset
from maskecho.geometry.boundaries import mask_geometry
from maskecho.geometry.observations import wall_observation
from maskecho.models.segmentation import GeometryPredictor
from maskecho.utils.experiment import ROOT, module_hashes, sha256, write_json


def select_exams(records, split, count, seed):
    """按检查固定抽样，检查内视频全部纳入；与核查标记和结果无关。"""
    candidates = [r for r in records if r["split"] == split]
    exams = sorted({r["exam_id"] for r in candidates})
    selected = set(np.random.default_rng(seed).choice(exams, count, replace=False).tolist())
    return [r for r in candidates if r["exam_id"] in selected]


def prototype_samples(data_root, split, count, seed):
    dataset = ThreeMaskDataset(data_root, split)
    selected = select_exams(dataset.records, split, count, seed)
    dataset.records = selected
    return [dataset[i] for i in range(len(dataset))], selected


def training_targets(sample, epoch, seed):
    anchors = sample["mask_frame_indices"][1:].tolist()
    available = np.array([i for i in range(1, len(sample["images"])) if i not in anchors])
    stable_id = int(hashlib.sha256(sample["id"].encode()).hexdigest()[:8], 16)
    order = np.random.default_rng(seed + stable_id).permutation(available)
    return anchors + [int(order[(epoch * 2 + j) % len(order)]) for j in range(2)]


class GeometryCache:
    """仅由图像和冻结模型产生；内容哈希不符明确报错，缓存原子写入。"""

    def __init__(self, cfg, data_root):
        self.cfg, self.data_root = cfg, Path(data_root)
        manifest = json.loads((self.data_root / "manifest.json").read_text())
        signature = dict(
            geometry_sha256=sha256(ROOT / cfg["geometry_checkpoint"]),
            source_sha256=module_hashes(GeometryCache, wall_observation, GeometryPredictor, mask_geometry),
            data_fingerprint=manifest["fingerprint"],
            precision="bfloat16",
            threshold=0.5,
            boundary_points=512,
        )
        self.fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.directory = ROOT / "cache" / "geometry" / self.fingerprint[:16]
        self.directory.mkdir(parents=True, exist_ok=True)
        metadata = self.directory / "metadata.json"
        if metadata.exists():
            if json.loads(metadata.read_text()) != signature:
                raise ValueError("Geometry cache metadata mismatch")
        else:
            write_json(metadata, signature)

    @torch.inference_mode()
    def prepare(self, samples, device):
        model = None
        for sample in samples:
            path = self.directory / f"{sample['id']}.npz"
            input_sha = sha256(self.data_root / "training" / f"{sample['id']}.npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    if str(data["input_sha256"]) != input_sha or str(data["fingerprint"]) != self.fingerprint:
                        raise ValueError(f"Geometry cache input mismatch: {sample['id']}")
                continue
            if model is None:
                model = GeometryPredictor.from_checkpoint(ROOT / self.cfg["geometry_checkpoint"], device)
            sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device)
            observations = []
            for frame in sample["images"]:
                image = torch.from_numpy(frame)[None].to(device).float() / 255
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    mask = model.predict(image, sector)["mask"][0, 0].cpu().numpy()
                observations.append(wall_observation(mask, sample["sector_mask"]))
            arrays = {key: np.stack([o[key] for o in observations]) for key in observations[0]}
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, input_sha256=input_sha, fingerprint=self.fingerprint, **arrays)
            temporary.replace(path)
            print(
                json.dumps(
                    dict(
                        geometry_cached=sample["id"],
                        frames=len(observations),
                        unavailable=sum(o["status"] != "ok" for o in observations),
                    )
                ),
                flush=True,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def load(self, sample):
        with np.load(self.directory / f"{sample['id']}.npz", allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files if k not in ("input_sha256", "fingerprint")}
        return [{key: value[i] for key, value in arrays.items()} for i in range(len(sample["images"]))]
