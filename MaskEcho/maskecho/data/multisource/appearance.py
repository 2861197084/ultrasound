"""每段训练视频固定一张底图，分开控制真实图像数量和每张图的形变次数。"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from maskecho.data.datasets import load_echo_manifest
from maskecho.data.multisource.audit import check_image_isolation
from maskecho.data.multisource.cache import image_sector, resize_planes
from maskecho.data.multisource.echonet import ARCHIVE_SHA256, FILELIST_SHA256, EchoNetTrainingVideos
from maskecho.utils.experiment import sha256
from maskecho.utils.progress import Progress


def _echo_images(root, records, indices):
    for index in indices:
        row = records[index]
        if row["training_file"] != f"training/{row['id']}.npz" or row["fold"] not in (0, 1, 2):
            raise ValueError("Expected an EchoXFlow training image file from folds 0–2")
        with np.load(root / row["training_file"], allow_pickle=False) as cache:
            images = cache["images"]
        if images.shape != (row["num_frames"], 1, 448, 448) or images.dtype != np.uint8:
            raise ValueError(f"Unexpected EchoXFlow image layout: {row['id']}")
        yield dict(id=row["id"], images=images)


class AppearanceDataset:
    """相同种子的较小队列是完整队列的前缀。只将选中底图保留在内存里。"""

    def __init__(
        self, root, target_root, *, source, count, seed, workers, progress="off", progress_interval=30.0
    ):
        target = load_echo_manifest(target_root)
        if target.get("schema") != 2 or not target.get("provenance", {}).get("split_ids_sha256"):
            raise ValueError("Image pretraining requires the frozen whole-cycle EchoXFlow split")
        if source == "echonet":
            videos = EchoNetTrainingVideos(root)
            records = videos.records
            self.manifest_sha256 = FILELIST_SHA256
            self.training_file_sha256 = {videos.archive.name: ARCHIVE_SHA256}
        elif source == "echoxflow":
            if root.resolve() != target_root.resolve():
                raise ValueError("EchoXFlow image control must use the same audited target dataset")
            records = [row for row in target["records"] if row["split"] == "train"]
            heldout = [row for row in target["records"] if row["split"] in ("validation", "test")]
            for key in ("id", "exam_id", "video_sha256"):
                if {r[key] for r in records} & {r[key] for r in heldout}:
                    raise ValueError(f"EchoXFlow train/held-out overlap: {key}")
            self.manifest_sha256 = sha256(root / "manifest.json")
        else:
            raise ValueError("Image source must be echonet or echoxflow")
        if count is None:
            count = len(records)
        if (
            type(count) is not int
            or not 1 <= count <= len(records)
            or len({r["id"] for r in records}) != len(records)
        ):
            raise ValueError(f"Expected 1 to {len(records)} distinct training videos")
        # 队列排序、帧号、更新时的形变以及优化器各用独立随机流。
        indices = np.random.default_rng(seed).permutation(len(records))[:count]
        if source == "echonet":
            samples = videos.iter_selected(indices)
        else:
            samples = _echo_images(root, records, indices)
            self.training_file_sha256 = {
                records[i]["id"]: sha256(root / records[i]["training_file"]) for i in indices
            }
        self.frames, self.records = {}, []
        options = dict(mode=progress, interval=progress_interval)
        with Progress(count, f"Load {source}", **options) as display:
            for index, sample in zip(indices, samples, strict=True):
                name, images = sample["id"], sample["images"]
                if name != records[index]["id"] or not len(images):
                    raise ValueError(f"Missing or misaligned source video: {name}")
                digest = hashlib.sha256(f"{seed}:frame:{name}".encode()).digest()
                frame = int.from_bytes(digest[:8], "little") % len(images)
                pixels = resize_planes(images[frame, 0], 112)
                self.frames[name] = pixels
                self.records.append(
                    dict(
                        id=name,
                        dataset_id=source,
                        split="train",
                        frame=frame,
                        frames=len(images),
                        image_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                    )
                )
                display.update()
        self.manifest = dict(sources=[source], records=self.records, source_manifest=self.manifest_sha256)
        holdout_count = sum(row["split"] in ("validation", "test") for row in target["records"])
        with Progress(count + holdout_count, "Image audit", **options) as display:
            audit = check_image_isolation(
                self.manifest, target_root, workers, frames=self.frames, display=display
            )
        if not audit["passed"]:
            raise ValueError(f"Training image matches EchoXFlow held-out data: {audit['matches'][0]}")
        self.manifest["image_audit"] = audit
        payload = json.dumps(self.manifest, sort_keys=True, allow_nan=False).encode()
        self.manifest["fingerprint"] = hashlib.sha256(payload).hexdigest()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        pixels = self.frames[row["id"]]
        sector = image_sector(pixels[None, None])
        return dict(id=row["id"], frame=row["frame"], image=pixels, sector_mask=sector)
