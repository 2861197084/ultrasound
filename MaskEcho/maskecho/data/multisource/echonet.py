"""EchoNet-Dynamic 视频解码、心腔轮廓、官方划分与去重。"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from skimage.draw import polygon

from maskecho.data.multisource.cache import choose_frames, reused_record, write_sample
from maskecho.utils.experiment import sha256


def read_echonet_index(archive):
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        table_name = next(n for n in names if n.endswith("/FileList.csv") or n == "FileList.csv")
        trace_name = next(n for n in names if n.endswith("/VolumeTracings.csv") or n == "VolumeTracings.csv")
        table = list(csv.DictReader(io.StringIO(source.read(table_name).decode())))
        traces = {}
        for row in csv.DictReader(io.StringIO(source.read(trace_name).decode())):
            traces.setdefault(row["FileName"].removesuffix(".avi"), {}).setdefault(
                int(row["Frame"]), []
            ).append([float(row[key]) for key in ("X1", "Y1", "X2", "Y2")])
        videos = {Path(n).stem: n for n in names if n.endswith(".avi")}
    if len({row["FileName"] for row in table}) != len(table):
        raise ValueError("Duplicate EchoNet IDs in official split")
    return table, traces, videos


def decode_echonet(payload, indices, *, fingerprint=False):
    selected = []
    content = hashlib.sha256() if fingerprint else None
    count = 0
    with av.open(io.BytesIO(payload)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            count += 1
            if fingerprint or index in indices:
                gray = frame.to_ndarray(format="gray")
                if fingerprint:
                    content.update(np.asarray(gray.shape, np.int64).tobytes() + gray.tobytes())
                if index in indices:
                    selected.append(gray)
    return selected, count, content.hexdigest() if fingerprint else None


def echonet_contour(trace, shape):
    # 官方 EchoNet rasterization：第一行是长轴；其余行是两侧端点。
    sides = np.asarray(trace, dtype=np.float64)[1:]
    x = np.r_[sides[:, 0], sides[::-1, 2]]
    y = np.r_[sides[:, 1], sides[::-1, 3]]
    mask = np.zeros(shape, bool)
    rr, cc = polygon(np.rint(y).astype(int), np.rint(x).astype(int), shape)
    mask[rr, cc] = True
    # 开放内膜曲线包含心尖连接，排除两侧基底端点之间的人为封口。
    open_curve = list(zip(sides[::-1, 0], sides[::-1, 1])) + list(zip(sides[:, 2], sides[:, 3]))
    boundary = Image.new("L", (shape[1], shape[0]))
    draw = ImageDraw.Draw(boundary)
    draw.line(open_curve, fill=1, width=5)
    for x0, y0 in (open_curve[0], open_curve[-1]):
        draw.ellipse((x0 - 4, y0 - 4, x0 + 4, y0 + 4), fill=0)
    draw.line([tuple(sides[-1, :2]), tuple(sides[-1, 2:])], fill=0, width=5)
    # 轮廓的基底封口可能跨多个短轴截线，不能只删除最后一条连接。
    # 以官方长轴端点确定保守的基底带，只约束其心尖侧的内膜。
    axis_ends = np.asarray(trace[0], dtype=np.float64).reshape(2, 2)
    apical_midpoint = sides[0].reshape(2, 2).mean(axis=0)
    apex_index = int(np.argmin(np.linalg.norm(axis_ends - apical_midpoint, axis=1)))
    apex, base = axis_ends[apex_index], axis_ends[1 - apex_index]
    axis = base - apex
    if np.dot(axis, axis) <= 0:
        raise ValueError("EchoNet long axis must have distinct endpoints")
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    fraction = ((xx - apex[0]) * axis[0] + (yy - apex[1]) * axis[1]) / np.dot(axis, axis)
    return mask, np.asarray(boundary, dtype=bool) & (fraction < 0.85)


def echonet_endpoints(raw, output, workers=4):
    archive = raw / "EchoNet-Dynamic.zip"
    table, traces, videos = read_echonet_index(archive)

    def process(row):
        name = row["FileName"].removesuffix(".avi")
        split = row["Split"].lower()
        annotations = traces.get(name, {})
        excluded = None
        if len(annotations) != 2:
            excluded = "missing_two_distinct_traced_frames"
        frames = sorted(annotations)
        indices = choose_frames(*frames) if excluded is None else np.empty(0, dtype=np.int64)
        with zipfile.ZipFile(archive) as source:
            payload = source.read(videos[name])
        selected, count, decoded = decode_echonet(
            payload, indices if split == "train" else (), fingerprint=True
        )
        if count != int(row["NumberOfFrames"]):
            raise ValueError(f"EchoNet decoded frame count differs from metadata: {name}")
        result = dict(
            id=f"echonet_{name}",
            exam_id=f"echonet_{name}",
            dataset_id="echonet_dynamic",
            split="validation" if split == "val" else split,
            mask_semantics="lv_cavity",
            raw_file=videos[name],
            raw_sha256=hashlib.sha256(payload).hexdigest(),
            decoded_sha256=decoded,
            raw_frames=count,
            fps=float(row["FPS"]),
        )
        if split != "train" or excluded is not None:
            return result, excluded
        if len(selected) != len(indices):
            raise ValueError(f"EchoNet traced frame outside video: {name}")
        masks, valid = zip(*(echonet_contour(annotations[f], selected[0].shape) for f in frames))
        if any(m.sum() < 20 for m in masks):
            return result, "degenerate_cavity_mask"
        result = write_sample(
            output, result, np.stack(selected), np.stack(masks), indices, float(row["FPS"]), np.stack(valid)
        )
        return result, None

    records, audit, excluded = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (record, reason) in enumerate(pool.map(process, table)):
            audit.append({key: record[key] for key in ("id", "split", "decoded_sha256", "raw_sha256")})
            if reason:
                excluded.append(dict(id=record["id"], split=record["split"], reason=reason))
            elif record["split"] == "train":
                records.append(record)
            if (index + 1) % 250 == 0:
                print(f"EchoNet {index + 1}/{len(table)}; train caches {len(records)}", flush=True)
    by_content = {}
    for row in audit:
        by_content.setdefault(row["decoded_sha256"], []).append(row)
    duplicated_train = set()
    for group in by_content.values():
        if len(group) > 1:
            ordered = sorted(group, key=lambda row: (row["split"] == "train", row["id"]))
            for row in ordered[1:]:
                if row["split"] == "train":
                    duplicated_train.add(row["id"])
                    excluded.append(
                        dict(
                            id=row["id"],
                            split="train",
                            reason="duplicate_decoded_video",
                            retained=ordered[0]["id"],
                        )
                    )
    for record in records:
        if record["id"] in duplicated_train:
            (output / record["training_file"]).unlink()
    records = [r for r in records if r["id"] not in duplicated_train]
    return records, dict(
        raw_archive=str(archive.resolve()),
        sha256=sha256(archive),
        split="official TRAIN/VAL/TEST",
        official_counts={s: sum(r["Split"] == s for r in table) for s in ("TRAIN", "VAL", "TEST")},
        audit=audit,
        excluded=excluded,
        trace_ids_absent_from_filelist=sorted(set(traces) - {Path(r["FileName"]).stem for r in table}),
    )


def echonet_annotated(args, previous):
    raw, output = args.raw, args.output
    archive = raw / "EchoNet-Dynamic.zip"
    old_source = previous["sources"]["echonet_dynamic"]
    if sha256(archive) != old_source["sha256"]:
        raise ValueError("EchoNet archive differs from the verified endpoint source")
    reuse = {r["id"]: r for r in previous["records"] if r["dataset_id"] == "echonet_dynamic"}
    table, traces, videos = read_echonet_index(archive)
    audit = {r["id"]: dict(r) for r in old_source["audit"]}
    groups = {}
    for r in audit.values():
        groups.setdefault(r["decoded_sha256"], []).append(r["id"])
    duplicates = {name: min(group) for group in groups.values() for name in group if name != min(group)}

    def process(row):
        name = Path(row["FileName"]).stem
        rid = f"echonet_{name}"
        original_split = row["Split"].lower().replace("val", "validation")
        base = dict(
            id=rid,
            exam_id=rid,
            sampling_group=rid,
            dataset_id="echonet_dynamic",
            split="train",
            original_split=original_split,
            mask_semantics="lv_cavity",
            raw_file=videos[name],
            raw_sha256=audit[rid]["raw_sha256"],
            decoded_sha256=audit[rid]["decoded_sha256"],
            raw_frames=int(row["NumberOfFrames"]),
            fps=float(row["FPS"]),
        )
        if rid in duplicates:
            return None, dict(base, excluded_reason="duplicate_decoded_video", duplicate_of=duplicates[rid])
        if rid in reuse:
            result = reused_record(reuse[rid], args.reuse_root, output, original_split)
            return result, dict(base, excluded_reason=None)
        annotations = traces.get(name, {})
        if len(annotations) != 2:
            return None, dict(base, excluded_reason="missing_two_distinct_traced_frames")
        frames = sorted(annotations)
        indices = choose_frames(*frames)
        with zipfile.ZipFile(archive) as source:
            payload = source.read(videos[name])
        if hashlib.sha256(payload).hexdigest() != base["raw_sha256"]:
            raise ValueError(f"EchoNet video bytes changed: {rid}")
        selected, count, _ = decode_echonet(payload, indices)
        if count != base["raw_frames"] or len(selected) != len(indices):
            raise ValueError(f"EchoNet frame count mismatch: {rid}")
        masks, valid = zip(*(echonet_contour(annotations[f], selected[0].shape) for f in frames))
        if any(m.sum() < 20 for m in masks):
            return None, dict(base, excluded_reason="degenerate_cavity_mask")
        result = write_sample(
            output, base, np.stack(selected), np.stack(masks), indices, base["fps"], np.stack(valid)
        )
        return result, dict(base, excluded_reason=None)

    records, rows = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (record, row) in enumerate(pool.map(process, table)):
            rows.append(row)
            if record is not None:
                records.append(record)
            if (i + 1) % 250 == 0:
                print(f"EchoNet {i + 1}/{len(table)}, accepted before coverage {len(records)}", flush=True)
    return records, dict(
        raw_archive=str(archive.resolve()),
        sha256=old_source["sha256"],
        official_counts=old_source["official_counts"],
        audit=rows,
        trace_ids_absent_from_filelist=old_source["trace_ids_absent_from_filelist"],
        license="EchoNet-Dynamic Research Use Agreement; original archive retained",
    )
