"""EchoNet-Dynamic 独立图像预训练对照，仅从官方 TRAIN 读取视频。"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from collections import Counter
from pathlib import Path

import av
import numpy as np

from maskecho.utils.experiment import ROOT, sha256

ARCHIVE_SHA256 = "326939c379801daab839233a35613ca9e5d15529c758fe11e31f798b62a462b4"
FILELIST_SHA256 = "31942534b7bb3debb9f0f3de42af2fb4342f7ea918b32a4095a0b66e91fbace1"


def training_videos(source):
    """白名单只包含视频标识、路径和帧数。射血分数、容积和轮廓不进入样本。"""
    table = source.read("EchoNet-Dynamic/FileList.csv")
    if hashlib.sha256(table).hexdigest() != FILELIST_SHA256:
        raise ValueError("EchoNet-Dynamic official split table changed")
    rows = list(csv.DictReader(io.StringIO(table.decode())))
    names = [name for name in source.namelist() if name.lower().endswith(".avi")]
    videos = {Path(name).stem: name for name in names}
    if (
        len(names) != len(videos)
        or len(videos) != len(rows)
        or set(videos) != {r["FileName"] for r in rows}
        or Counter(r["Split"] for r in rows) != {"TRAIN": 7465, "VAL": 1288, "TEST": 1277}
    ):
        raise ValueError("EchoNet-Dynamic video IDs or split sizes differ from the verified release")
    return [
        dict(id=r["FileName"], raw_file=videos[r["FileName"]], frames=int(r["NumberOfFrames"]))
        for r in rows
        if r["Split"] == "TRAIN"
    ]


class EchoNetTrainingVideos:
    """返回实际解码的原生灰度视频。图像自监督任务应独立使用这个接口。"""

    def __init__(self, raw=ROOT.parent / "data/echonet_dynamic"):
        self.archive = Path(raw) / "EchoNet-Dynamic.zip"
        if sha256(self.archive) != ARCHIVE_SHA256:
            raise ValueError("Unexpected EchoNet-Dynamic archive")
        with zipfile.ZipFile(self.archive) as source:
            self.records = training_videos(source)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return next(self.iter_selected([index]))

    def iter_selected(self, indices):
        """同一次读取复用 ZIP 目录，逐视频解码，不把整个数据集解压到硬盘。"""
        with zipfile.ZipFile(self.archive) as source:
            for index in indices:
                row = self.records[index]
                with av.open(io.BytesIO(source.read(row["raw_file"]))) as video:
                    images = np.stack([frame.to_ndarray(format="gray") for frame in video.decode(video=0)])
                # 部分元数据列记录采集尺寸。发布的 AVI 均按 112×112 解码。
                if images.shape != (row["frames"], 112, 112) or images.dtype != np.uint8:
                    raise ValueError(f"EchoNet-Dynamic decoded frame layout changed: {row['id']}")
                yield dict(id=row["id"], images=images[:, None])
