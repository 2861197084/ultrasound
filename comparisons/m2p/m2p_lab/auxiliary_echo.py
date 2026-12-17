from __future__ import annotations

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat
import zarr
from numcodecs import Blosc

from . import runtime
from .echoxflow import digest
from .runtime import ROOT, atomic_json, file_sha


def camus_videos(directory):
    from pyarrow.parquet import ParquetFile

    training_ids = set((directory / "subgroup_training.txt").read_text().split())
    records = defaultdict(dict)
    for path in sorted((directory / "mirror/ed_es").glob("train-*.parquet")):
        for batch in ParquetFile(path).iter_batches(
            columns=["image", "mask", "patient_id", "view", "split", "gt_manual", "phase", "frame_index"]
        ):
            for row in batch.to_pylist():
                key = row["patient_id"], row["view"]
                phase = row["phase"]
                if (key[0] not in training_ids or key[1] not in {"2CH", "4CH"}
                        or row["split"] != "train" or not row["gt_manual"] or phase not in {"ED", "ES"}
                        or phase in records[key]):
                    raise ValueError(f"Invalid or repeated CAMUS training annotation: {key}, {phase}")
                records[key][phase] = row

    expected = {(patient, view) for patient in training_ids for view in ("2CH", "4CH")}
    if set(records) != expected:
        raise ValueError("CAMUS endpoint parquet does not cover the official training patients and views")
    for (patient, view), phases in sorted(records.items()):
        if set(phases) != {"ED", "ES"} or phases["ED"]["frame_index"] == phases["ES"]["frame_index"]:
            raise ValueError(f"CAMUS ED and ES must be two distinct labeled frames: {patient}/{view}")
        pairs = []
        for row in sorted(phases.values(), key=lambda row: row["frame_index"]):
            with Image.open(BytesIO(row["image"]["bytes"])) as image, Image.open(BytesIO(row["mask"]["bytes"])) as mask:
                if image.size != mask.size or mask.mode != "L":
                    raise ValueError(f"Invalid CAMUS image/mask geometry: {patient}/{view}")
                pairs.append((image.convert("L"), np.asarray(mask) == 2))
        yield f"camus:{patient}:{view}", f"camus_{view}", pairs


def hmcqu_videos(path):
    from openpyxl import load_workbook

    prefix = "HMC-QU Dataset-Kaggle v1.0/"
    with ZipFile(path) as archive:
        workbook = load_workbook(BytesIO(archive.read(prefix + "A4C.xlsx")), read_only=True, data_only=True)
        try:
            cycles = {name: (start - 1, stop) for name, *_, start, stop, annotated
                      in workbook.active.iter_rows(min_row=3, max_col=10, values_only=True)
                      if annotated == "\u00fc"}
        finally:
            workbook.close()
        masks = {}
        for member in archive.namelist():
            if member.startswith(prefix + "LV Ground-truth Segmentation Masks/Mask_") and member.endswith(".mat"):
                masks[Path(member).stem.removeprefix("Mask_")] = member
        if set(masks) != set(cycles) or len(masks) != 109:
            raise ValueError("HMC-QU masks do not match the 109 annotated A4C videos listed in A4C.xlsx")

        for name, member in sorted(masks.items()):
            start, stop = cycles[name]
            mask = loadmat(BytesIO(archive.read(member)), variable_names=["predicted"])["predicted"]
            if start < 0 or mask.shape != (stop - start, 224, 224) or not np.isin(mask, [0, 1]).all():
                raise ValueError(f"Invalid HMC-QU mask geometry or cycle length: {name}")
            pairs = []
            with NamedTemporaryFile(suffix=".avi") as video:
                video.write(archive.read(prefix + f"HMC-QU/A4C/{name}.avi"))
                video.flush()
                capture = cv2.VideoCapture(video.name)
                try:
                    if not capture.isOpened():
                        raise ValueError(f"Cannot open HMC-QU video: {name}")
                    # Decode from frame zero so the spreadsheet's 1-based indices
                    # can be mapped without relying on codec seek accuracy.
                    for index in range(stop):
                        ok, frame = capture.read()
                        if not ok:
                            raise ValueError(f"HMC-QU video ends before labeled frame {index + 1}: {name}")
                        if index >= start:
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            square = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
                            pairs.append((Image.fromarray(square), mask[index - start] > 0))
                finally:
                    capture.release()
            yield f"hmcqu:{name}", "hmcqu_4CH", pairs


def prepare_auxiliary_echo(cfg):
    sources = cfg["auxiliary_echo"]
    camus = (ROOT / sources["camus"]).resolve()
    hmcqu = (ROOT / sources["hmcqu"]).resolve()
    inputs = [camus / "subgroup_training.txt", *sorted((camus / "mirror/ed_es").glob("train-*.parquet")), hmcqu]
    identity = {
        "inputs": {str(path.relative_to(ROOT.parents[1]) if path.is_relative_to(ROOT.parents[1]) else path): file_sha(path)
                   for path in inputs},
        "preprocessing": {key: cfg[key] for key in ("train_size", "groups", "points_per_group", "patch_size")},
        "source_code_sha256": file_sha(Path(__file__)),
    }
    fingerprint = digest(identity)
    destination = runtime.RUN / "auxiliary_echo"
    manifest_path = destination / "manifest.json"
    if destination.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["fingerprint"] != fingerprint or digest(manifest["identity"]) != fingerprint:
            raise RuntimeError("Auxiliary echo cache does not match the configured data or preprocessing")
        for record in manifest["records"]:
            group = zarr.open_group(str(runtime.RUN / record["cache"]), mode="r")
            count = len(record["train_indices"])
            if group["frames"].shape != group["masks"].shape or group["frames"].shape[0] != count:
                raise RuntimeError(f"Incomplete auxiliary cache: {record['id']}")
        return manifest

    size = cfg["train_size"]
    minimum = cfg["groups"] * cfg["points_per_group"]
    patch = cfg["patch_size"]
    records, excluded_frames, excluded_videos = [], Counter(), []
    counts = Counter()
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    with TemporaryDirectory(dir=runtime.RUN, prefix=".auxiliary-echo-") as temp:
        staged = Path(temp) / "auxiliary_echo"
        staged.mkdir()
        for videos in (camus_videos(camus), hmcqu_videos(hmcqu)):
            for record_id, source, pairs in videos:
                frames, masks = [], []
                for image, mask in pairs:
                    mask = np.asarray(Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST))
                    if mask.sum() < minimum or not mask[patch // 2::patch, patch // 2::patch].any():
                        excluded_frames[source] += 1
                        continue
                    frames.append(np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)))
                    masks.append(mask)
                if len(frames) < 2:
                    excluded_videos.append(record_id)
                    continue
                name = f"{len(records):04d}.zarr"
                group = zarr.open_group(str(staged / name), mode="w")
                for key, values in (("frames", frames), ("masks", masks)):
                    group.create_dataset(key, data=np.asarray(values, dtype=np.uint8),
                                         chunks=(1, size, size), compressor=compressor)
                records.append(dict(id=record_id, dataset=source, split="train",
                                    cache=f"auxiliary_echo/{name}", train_indices=list(range(len(frames)))))
                counts[source] += 1
        if not all(counts[key] for key in ("camus_2CH", "camus_4CH", "hmcqu_4CH")):
            raise ValueError("An auxiliary dataset or view has no usable training videos")
        manifest = dict(records=records, counts=dict(counts), excluded_frames=dict(excluded_frames),
                        excluded_videos=excluded_videos, identity=identity, fingerprint=fingerprint)
        atomic_json(staged / "manifest.json", manifest)
        staged.rename(destination)
    return manifest
