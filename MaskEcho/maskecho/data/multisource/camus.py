"""CAMUS 来源隔离、镜像校验与两个有标注端点之间的帧选择。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from maskecho.data.multisource.cache import (
    choose_frames,
    square_stack,
    write_sample,
)
from maskecho.utils.experiment import ROOT, sha256

HOLDOUT = ROOT / "configs/data/camus_holdout.json"


def camus_cohort(raw):
    """在读影像前按官方划分和真人来源排除独立仿真病例。"""
    raw = Path(raw)
    isolation = json.loads(HOLDOUT.read_text())
    catalog = raw / "source_catalog.json"
    if sha256(catalog) != isolation["camus_catalog_sha256"]:
        raise ValueError("CAMUS catalog differs from the verified source")
    groups = {}
    for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing")):
        path = raw / f"subgroup_{filename}.txt"
        if sha256(path) != isolation["split_sha256"][filename]:
            raise ValueError(f"CAMUS official split changed: {filename}")
        groups[split] = set(path.read_text().split())
    patients = json.loads(catalog.read_text())["patients"]
    all_ids = {p["name"] for p in patients}
    if (
        len(all_ids) != len(patients)
        or all_ids != set.union(*groups.values())
        or sum(map(len, groups.values())) != len(patients)
    ):
        raise ValueError("CAMUS official splits overlap or are incomplete")

    synthetic = raw.parent / "synthetic_camus/manifest.json"
    if sha256(synthetic) != isolation["synthetic_manifest_sha256"]:
        raise ValueError("Synthetic CAMUS manifest differs from the verified holdout")
    pairs = isolation["synthetic_to_camus"]
    heldout = set(pairs.values())
    expected = {name + suffix for name in pairs for suffix in (".mat", "_with_artifacts.mat")}
    files = json.loads(synthetic.read_text())["files"]
    if (
        len(heldout) != len(pairs)
        or not heldout <= all_ids
        or len(files) != len(expected)
        or {row["name"] for row in files} != expected
    ):
        raise ValueError("Synthetic CAMUS holdout must cover both variants of each unique source")

    selected, excluded = {}, []
    for patient in patients:
        name = patient["name"]
        info = dict(line.split(":", 1) for line in patient["info"].splitlines())
        if name not in groups["train"]:
            excluded.append(dict(id=name, reason="official_validation_or_test"))
        elif name in heldout:
            excluded.append(dict(id=name, reason="synthetic_camus_source_overlap"))
        elif int(info["Age"]) < 18:
            excluded.append(dict(id=name, reason="not_adult"))
        else:
            selected[name] = (patient, info)
    if not selected:
        raise ValueError("No eligible CAMUS training patients")
    return selected, excluded, groups


def read_camus_index(raw):
    mirror = raw / "mirror"
    source = json.loads((mirror / "source.json").read_text())
    isolation = json.loads(HOLDOUT.read_text())
    if (
        source["revision"] != isolation["mirror_revision"]
        or sha256(mirror / "source.json") != isolation["mirror_source_sha256"]
        or sha256(mirror / "manifest.csv") != isolation["mirror_manifest_sha256"]
    ):
        raise ValueError("CAMUS mirror revision differs from the verified source")
    for item in source["files"]:
        path = mirror / item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["lfs"]["oid"]:
            raise ValueError(f"CAMUS mirror parquet checksum mismatch: {path}")
    with (mirror / "manifest.csv").open() as handle:
        original_files = {Path(row["relative_path"]).name: row for row in csv.DictReader(handle)}
    return mirror, source, original_files


def camus_endpoints(raw, output, workers=4):
    import pyarrow.parquet as pq

    selected, excluded, groups = camus_cohort(raw)
    mirror, source, original_files = read_camus_index(raw)

    def decode(row, key):
        # 镜像 PNG 保留 NIfTI 的 [x,y] 原始数组；两者一起转为显示用 [y,x]。
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            result = np.asarray(image)
        if result.dtype != np.uint8 or result.shape != (row["height"], row["width"]):
            raise ValueError(f"Invalid lossless CAMUS PNG layout: {row['patient_id']}/{key}")
        return result.T.copy()

    endpoints = {}
    for item in source["files"]:
        if not item["path"].startswith("ed_es/train-"):
            continue
        path = mirror / item["path"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["view"] != "4CH":
                    continue
                name, phase = row["patient_id"], row["phase"]
                if name not in groups["train"] or row["split"] != "train":
                    raise ValueError(f"Unexpected CAMUS training patient: {name}")
                if name not in selected:
                    continue
                if (
                    not row["gt_manual"]
                    or row["source"] != "endpoint"
                    or phase not in ("ED", "ES")
                    or not row["cfg_phase_reliable"]
                ):
                    raise ValueError(f"CAMUS endpoint metadata mismatch: {name}")
                if phase in endpoints.setdefault(name, {}):
                    raise ValueError(f"Duplicate CAMUS manual endpoint: {name}/{phase}")
                image, mask = decode(row, "image"), decode(row, "mask")
                if not set(np.unique(mask)) <= {0, 1, 2, 3}:
                    raise ValueError(f"Unknown CAMUS label values: {name}")
                if phase == "ED":
                    official = raw / name / f"{name}_4CH_ED.nii.gz"
                    if sha256(official) != original_files[official.name]["sha256"] or not np.array_equal(
                        np.asarray(nib.load(official).dataobj).T, image
                    ):
                        raise ValueError(f"Mirror differs from official CAMUS ED pixels: {name}")
                endpoints[name][phase] = (row, image, mask)
    if set(endpoints) != set(selected) or any(set(e) != {"ED", "ES"} for e in endpoints.values()):
        raise ValueError("CAMUS requires both manual endpoints for every eligible patient")
    endpoint_hashes = [
        hashlib.sha256(e["ED"][1].tobytes() + e["ES"][1].tobytes()).hexdigest() for e in endpoints.values()
    ]
    if len(set(endpoint_hashes)) != len(endpoints):
        raise ValueError("Duplicate CAMUS endpoint content requires patient split audit")

    cines = {name: {} for name in selected}
    for item in source["files"]:
        if not item["path"].startswith("half_sequence/train-"):
            continue
        path = mirror / item["path"]
        columns = [n for n in pq.ParquetFile(path).schema_arrow.names if n != "mask"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                name = row["patient_id"]
                if name not in selected or row["view"] != "4CH" or row["source"] != "half_sequence":
                    continue
                if row["gt_manual"] or row["split"] != "train" or row["frame_index"] in cines[name]:
                    raise ValueError(f"CAMUS cine metadata mismatch: {name}")
                cines[name][row["frame_index"]] = row

    def process(name):
        patient, info = selected[name]
        rows = cines[name]
        count = int(info["NbFrame"])
        if sorted(rows) != list(range(count)):
            raise ValueError(f"CAMUS cine frame sequence incomplete: {name}")
        ed, es = int(info["ED"]) - 1, int(info["ES"]) - 1
        indices = choose_frames(min(ed, es), max(ed, es))
        phases = ("ED", "ES") if ed < es else ("ES", "ED")
        values = np.stack([decode(rows[i], "image") for i in range(count)])
        for i, row in rows.items():
            if (
                row["n_frames"] != count
                or row["ed_index"] != ed
                or row["es_index"] != es
                or row["age"] != int(info["Age"])
                or not np.isclose(row["frame_rate"], float(info["FrameRate"]))
                or not np.isclose(row["spacing_x"], row["spacing_y"])
            ):
                raise ValueError(f"CAMUS cine differs from official configuration: {name}/{i}")
        masks = []
        for phase, frame in zip(phases, indices[[0, -1]]):
            row, image, mask = endpoints[name][phase]
            if row["frame_index"] != frame or not np.array_equal(image, values[frame]):
                raise ValueError(f"CAMUS manual image and cine frame differ: {name}/{phase}")
            masks.append(mask == 2)
        record = dict(
            id=f"camus_{name}",
            exam_id=f"camus_{name}",
            dataset_id="camus",
            split="train",
            original_split="train",
            mask_semantics="myocardium",
            source_patient=name,
            source_folder_id=patient["id"],
            source_nifti_manifest={
                kind: original_files[f"{name}_4CH_{kind}.nii.gz"]
                for kind in ("half_sequence", "ED", "ES", "ED_gt", "ES_gt")
            },
            phase_order=list(phases),
            original_shape=list(values.shape),
            pixel_spacing_mm=[rows[0]["spacing_x"], rows[0]["spacing_y"]],
            display_transform="transpose original NIfTI x/y for both image and mask",
            decoded_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        )
        return write_sample(
            output,
            record,
            square_stack(values[indices]),
            square_stack(np.stack(masks), nearest=True),
            indices,
            float(info["FrameRate"]),
            np.zeros((2, 448, 448), bool),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(process, sorted(selected)))
    if len({r["decoded_sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate CAMUS training cine content requires patient split audit")
    return records, dict(
        catalog_sha256=sha256(raw / "source_catalog.json"),
        source_isolation_sha256=sha256(HOLDOUT),
        official_counts={k: len(v) for k, v in groups.items()},
        mirror=source,
        official_ed_pixel_and_source_sha256_verified=len(selected),
        excluded=excluded,
        label_selection="Only manual ED/ES myocardium=2; interpolated cine masks are never read",
        split_sha256={
            split: sha256(raw / f"subgroup_{filename}.txt")
            for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing"))
        },
    )
