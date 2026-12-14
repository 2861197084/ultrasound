"""CAMUS 来源隔离、镜像校验与两个有标注端点之间的帧选择。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from maskecho.data.multisource.cache import (
    choose_frames,
    reused_record,
    square_stack,
    write_sample,
)
from maskecho.utils.experiment import sha256


def read_camus_index(raw, isolation_path):
    catalog = json.loads((raw / "source_catalog.json").read_text())
    isolation = json.loads(isolation_path.read_text())
    if not isolation.get("synthetic_source_isolation_confirmed"):
        raise ValueError("CAMUS requires verified SyntheticCAMUS source isolation before preparation")
    if isolation["camus_catalog_sha256"] != sha256(raw / "source_catalog.json"):
        raise ValueError("CAMUS source mapping belongs to a different catalog")
    groups = {
        split: set((raw / f"subgroup_{filename}.txt").read_text().split())
        for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing"))
    }
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("CAMUS official patient splits overlap")
    mirror = raw / "mirror"
    source = json.loads((mirror / "source.json").read_text())
    verified = isolation["camus_mirror_verification"]
    if (
        source["revision"] != verified["revision"]
        or sha256(mirror / "manifest.csv") != verified["source_manifest_sha256"]
    ):
        raise ValueError("CAMUS mirror revision differs from the verified source")
    for item in source["files"]:
        path = mirror / item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["lfs"]["oid"]:
            raise ValueError(f"CAMUS mirror parquet checksum mismatch: {path}")
    with (mirror / "manifest.csv").open() as handle:
        original_files = {Path(row["relative_path"]).name: row for row in csv.DictReader(handle)}
    return catalog, isolation, groups, mirror, source, original_files


def camus_endpoints(raw, output, workers=4):
    import pyarrow.parquet as pq

    isolation_path = output / "source_isolation.json"
    catalog, isolation, groups, mirror, source, original_files = read_camus_index(raw, isolation_path)
    overlap = set(isolation["excluded_camus_ids"])
    unknown = set(isolation.get("unresolved_camus_ids", []))

    def decode(row, key):
        # 镜像 PNG 保留 NIfTI 的 [x,y] 原始数组；两者一起转为显示用 [y,x]。
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            result = np.asarray(image)
        if result.dtype != np.uint8 or result.shape != (row["height"], row["width"]):
            raise ValueError(f"Invalid lossless CAMUS PNG layout: {row['patient_id']}/{key}")
        return result.T.copy()

    endpoints = {}
    for path in sorted((mirror / "ed_es").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["view"] != "4CH":
                    continue
                name, phase = row["patient_id"], row["phase"]
                if (
                    not row["gt_manual"]
                    or row["source"] != "endpoint"
                    or phase not in ("ED", "ES")
                    or not row["cfg_phase_reliable"]
                    or name not in groups[row["split"]]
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
    if set(endpoints) != set.union(*groups.values()) or any(
        set(e) != {"ED", "ES"} for e in endpoints.values()
    ):
        raise ValueError("CAMUS requires both manual endpoints for every official patient")
    endpoint_hashes = [
        hashlib.sha256(e["ED"][1].tobytes() + e["ES"][1].tobytes()).hexdigest() for e in endpoints.values()
    ]
    if len(set(endpoint_hashes)) != len(endpoints):
        raise ValueError("Duplicate CAMUS endpoint content requires patient split audit")

    selected, excluded = {}, []
    for patient in catalog["patients"]:
        name = patient["name"]
        info = dict(line.split(":", 1) for line in patient["info"].splitlines())
        if name not in groups["train"]:
            excluded.append(dict(id=name, reason="official_validation_or_test"))
        elif name in overlap or name in unknown:
            excluded.append(
                dict(
                    id=name,
                    reason="synthetic_camus_source_overlap" if name in overlap else "unresolved_source",
                )
            )
        elif int(info["Age"]) < 18:
            excluded.append(dict(id=name, reason="not_adult"))
        else:
            selected[name] = (patient, info)
    cines = {name: {} for name in selected}
    for path in sorted((mirror / "half_sequence").glob("train-*.parquet")):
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
        source_isolation_sha256=sha256(isolation_path),
        official_counts={k: len(v) for k, v in groups.items()},
        mirror=source,
        official_ed_pixel_and_source_sha256_verified=500,
        excluded=excluded,
        label_selection="Only manual ED/ES myocardium=2; interpolated cine masks are never read",
        split_sha256={
            split: sha256(raw / f"subgroup_{filename}.txt")
            for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing"))
        },
    )


def camus_annotated(args, previous):
    import pyarrow.parquet as pq

    raw, output = args.raw, args.output
    catalog, isolation, groups, mirror, source, original_files = read_camus_index(
        raw, args.reuse_root / "source_isolation.json"
    )
    original_split = {name: s for s, names in groups.items() for name in names}
    if len(original_split) != sum(map(len, groups.values())) or len(original_split) != 500:
        raise ValueError("CAMUS original patient splits overlap or are incomplete")
    ages = [
        int(dict(line.split(":", 1) for line in p["info"].splitlines())["Age"]) for p in catalog["patients"]
    ]
    if min(ages) < 18:
        raise ValueError("CAMUS adult-only protocol contains a patient younger than 18")
    reuse = {r["source_patient"]: r for r in previous["records"] if r["dataset_id"] == "camus"}
    source_mapping = {p["camus_id"]: p["ted_id"] for p in isolation["pairs"]}

    def decode(row, key):
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            values = np.asarray(image)
        if values.dtype != np.uint8 or values.shape != (row["height"], row["width"]):
            raise ValueError(f"Invalid CAMUS PNG layout: {row['patient_id']}")
        return values.T.copy()

    endpoints = {}
    for path in sorted((mirror / "ed_es").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["view"] != "4CH":
                    continue
                name, phase = row["patient_id"], row["phase"]
                if (
                    not row["gt_manual"]
                    or row["source"] != "endpoint"
                    or not row["cfg_phase_reliable"]
                    or phase not in ("ED", "ES")
                    or original_split.get(name) != row["split"]
                    or phase in endpoints.get(name, {})
                ):
                    raise ValueError(f"CAMUS endpoint is not a verified manual annotation: {name}")
                image, mask = decode(row, "image"), decode(row, "mask")
                if phase == "ED":
                    official = raw / name / f"{name}_4CH_ED.nii.gz"
                    if sha256(official) != original_files[official.name]["sha256"] or not np.array_equal(
                        np.asarray(nib.load(official).dataobj).T, image
                    ):
                        raise ValueError(f"CAMUS mirror differs from original ED: {name}")
                endpoints.setdefault(name, {})[phase] = (row, image, mask)
    if len(endpoints) != 500 or any(set(v) != {"ED", "ES"} for v in endpoints.values()):
        raise ValueError("All 500 CAMUS manual endpoint pairs are required")
    cines = {name: {} for name in groups["train"] if name not in reuse}
    for path in sorted((mirror / "half_sequence").glob("train-*.parquet")):
        columns = [n for n in pq.ParquetFile(path).schema_arrow.names if n != "mask"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                name = row["patient_id"]
                if name not in cines or row["view"] != "4CH" or row["source"] != "half_sequence":
                    continue
                if row["gt_manual"] or row["source"] != "half_sequence" or row["split"] != "train":
                    raise ValueError(f"Invalid CAMUS cine metadata: {name}")
                cines[name][row["frame_index"]] = row

    def process(patient):
        name = patient["name"]
        info = dict(line.split(":", 1) for line in patient["info"].splitlines())
        extras = dict(
            original_split=original_split[name],
            source_synthetic_patient=source_mapping.get(name),
            available_image_frames="full_ED_ES_cine"
            if name in groups["train"]
            else "manual_ED_ES_endpoints_only",
        )
        if name in reuse:
            record = reused_record(reuse[name], args.reuse_root, output, original_split[name])
            return dict(record, **extras), dict(id=record["id"], **extras, excluded_reason=None)
        ed, es = int(info["ED"]) - 1, int(info["ES"]) - 1
        phases = ("ED", "ES") if ed < es else ("ES", "ED")
        indices = (
            choose_frames(min(ed, es), max(ed, es)) if name in cines else np.array(sorted((ed, es)), np.int64)
        )
        masks = np.stack([endpoints[name][phase][2] == 2 for phase in phases])
        if name in cines:
            rows = cines[name]
            if sorted(rows) != list(range(int(info["NbFrame"]))):
                raise ValueError(f"Incomplete CAMUS real cine: {name}")
            values = np.stack([decode(rows[i], "image") for i in range(len(rows))])
            for phase, frame in zip(phases, indices[[0, -1]]):
                if not np.array_equal(values[frame], endpoints[name][phase][1]):
                    raise ValueError(f"CAMUS endpoint/cine pixel mismatch: {name}")
            selected = values[indices]
        else:
            values = selected = np.stack([endpoints[name][phase][1] for phase in phases])
        row = endpoints[name][phases[0]][0]
        record = dict(
            id=f"camus_{name}",
            exam_id=f"camus_{name}",
            sampling_group=f"camus_{name}",
            dataset_id="camus",
            split="train",
            mask_semantics="myocardium",
            source_patient=name,
            source_folder_id=patient["id"],
            phase_order=list(phases),
            source_nifti_manifest={
                kind: original_files[f"{name}_4CH_{kind}.nii.gz"]
                for kind in ("half_sequence", "ED", "ES", "ED_gt", "ES_gt")
            },
            original_shape=list(values.shape),
            pixel_spacing_mm=[row["spacing_x"], row["spacing_y"]],
            display_transform="transpose original NIfTI x/y for both image and mask",
            decoded_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
            **extras,
        )
        record = write_sample(
            output,
            record,
            square_stack(selected),
            square_stack(masks, nearest=True),
            indices,
            float(info["FrameRate"]),
            np.zeros((2, 448, 448), bool),
        )
        return record, dict(id=record["id"], **extras, excluded_reason=None)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, catalog["patients"]))
    return [r for r, _ in results], dict(
        catalog_sha256=sha256(raw / "source_catalog.json"),
        source_mapping_file=os.path.relpath(args.reuse_root / "source_isolation.json", output),
        source_mapping_sha256=sha256(args.reuse_root / "source_isolation.json"),
        source_mapping_policy="CAMUS/Synthetic relationship retained; neither source is excluded",
        official_counts={k: len(v) for k, v in groups.items()},
        adult_age_range=[min(ages), max(ages)],
        available_cine_cases=400,
        available_endpoint_only_cases=100,
        mirror_revision=source["revision"],
        official_ed_pixel_and_source_sha256_verified=500,
        audit=[r for _, r in results],
        label_selection="Only manual ED/ES myocardium=2; interpolated cine masks are never read",
        license_file=str((raw / "LICENSE_TERMS.md").resolve()),
        license_sha256=sha256(raw / "LICENSE_TERMS.md"),
    )
