"""多源成人 A4C 稀疏标注预训练缓存；保留真实帧号、来源与原划分。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import av
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, distance_transform_edt, label
from skimage.draw import polygon
from skimage.morphology import convex_hull_image

from .pretraining_data import resize_planes


ROOT = Path(__file__).resolve().parents[1]
POLICY = dict(max_frames=16, masks_per_video=2, output_size=448,
              cavity_matching_band_px=16, seed=0,
              echonet_boundary="lateral_and_apical_contour_before_85_percent_long_axis",
              image_sector="convex_hull_of_largest_opened_image_component",
              minimum_mask_sector_coverage=.95,
              point_trajectory_supervision=False)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def choose_frames(first, last):
    if first >= last:
        raise ValueError("Two distinct annotated frames are required")
    return np.rint(np.linspace(first, last, min(16, last - first + 1))).astype(np.int64)


def image_sector(images):
    support = np.max(images, axis=(0, 1)) > 5
    support = binary_opening(binary_closing(support, iterations=2))
    components, _ = label(support)
    areas = np.bincount(components.ravel())
    areas[0] = 0
    if not areas.any():
        raise ValueError("Image contains no ultrasound foreground")
    # 凸包保留与扇区外黑区相连的暗心腔；开运算移除文字和细 ECG 线。
    return convex_hull_image(components == areas.argmax())


def square_stack(array, size=448, nearest=False):
    """等距原始网格居中补方形；图像、标注与有效域共用几何。"""
    height, width = array.shape[-2:]
    side = max(height, width)
    padded = np.zeros((*array.shape[:-2], side, side), dtype=array.dtype)
    top, left = (side-height)//2, (side-width)//2
    padded[..., top:top+height, left:left+width] = array
    return resize_planes(padded, size, nearest=nearest)


def write_sample(output, record, images, masks, indices, fps, boundary_valid, sector=None,
                 mask_frame_indices=None):
    if images.ndim == 3:
        images = images[:, None]
    if masks.ndim == 3:
        masks = masks[:, None]
    sector = image_sector(images) if sector is None else sector
    positions = np.array([0, len(indices)-1], dtype=np.int64) if mask_frame_indices is None else np.asarray(mask_frame_indices, np.int64)
    if (images.dtype != np.uint8 or not 2 <= masks.shape[0] == len(positions) <= len(images) <= 16
            or positions[0] != 0 or positions[-1] != len(images)-1 or not (np.diff(positions) > 0).all()
            or images.shape[-2:] != masks.shape[-2:]
            or not all((m[0] & sector).any() for m in masks) or not np.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid image/mask alignment or frame rate: {record['id']}")
    file = Path("training") / record["dataset_id"] / f"{record['id']}.npz"
    target = output / file
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, images=images, masks=masks.astype(bool),
                        raw_frame_indices=indices, timestamps=indices.astype(np.float64)/fps,
                        mask_frame_indices=positions,
                        sector_mask=sector.astype(bool), boundary_valid_masks=boundary_valid.astype(bool))
    return dict(record, training_file=str(file), sha256=sha256(target), frames=len(images),
                annotated_frames=indices[positions].tolist(), masks=len(positions),
                mask_sector_coverage=[float((m[0] & sector).sum()/m.sum()) for m in masks],
                native_cache_shape=list(images.shape[-2:]))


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
        draw.ellipse((x0-4, y0-4, x0+4, y0+4), fill=0)
    draw.line([tuple(sides[-1, :2]), tuple(sides[-1, 2:])], fill=0, width=5)
    # 轮廓的基底封口可能跨多个短轴截线，不能只删除最后一条连接。
    # 以官方长轴端点确定保守的基底带，只约束其心尖侧的内膜。
    axis_ends = np.asarray(trace[0], dtype=np.float64).reshape(2, 2)
    apical_midpoint = sides[0].reshape(2, 2).mean(axis=0)
    apex_index = int(np.argmin(np.linalg.norm(axis_ends-apical_midpoint, axis=1)))
    apex, base = axis_ends[apex_index], axis_ends[1-apex_index]
    axis = base-apex
    if np.dot(axis, axis) <= 0:
        raise ValueError("EchoNet long axis must have distinct endpoints")
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    fraction = ((xx-apex[0])*axis[0]+(yy-apex[1])*axis[1])/np.dot(axis, axis)
    return mask, np.asarray(boundary, dtype=bool) & (fraction < .85)


def prepare_echonet(raw, output, workers=4):
    archive = raw / "EchoNet-Dynamic.zip"
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        table_name = next(n for n in names if n.endswith("/FileList.csv") or n == "FileList.csv")
        trace_name = next(n for n in names if n.endswith("/VolumeTracings.csv") or n == "VolumeTracings.csv")
        table = list(csv.DictReader(io.StringIO(source.read(table_name).decode())))
        traces = {}
        for row in csv.DictReader(io.StringIO(source.read(trace_name).decode())):
            traces.setdefault(row["FileName"].removesuffix(".avi"), {}).setdefault(int(row["Frame"]), []).append(
                [float(row[key]) for key in ("X1", "Y1", "X2", "Y2")])
        videos = {Path(n).stem: n for n in names if n.endswith(".avi")}
    if len({row["FileName"] for row in table}) != len(table):
        raise ValueError("Duplicate EchoNet IDs in official split")

    def process(row):
        name = row["FileName"].removesuffix(".avi")
        split = row["Split"].lower()
        annotations = traces.get(name, {})
        excluded = None
        if len(annotations) != 2:
            excluded = "missing_two_distinct_traced_frames"
        frames = sorted(annotations)
        indices = choose_frames(*frames) if excluded is None else np.empty(0, dtype=np.int64)
        selected, content = [], hashlib.sha256()
        # 对所有官方划分解码并哈希，检查同一视频是否以不同文件名跨划分出现。
        with zipfile.ZipFile(archive) as source:
            payload = source.read(videos[name])
        with av.open(io.BytesIO(payload)) as container:
            for count, frame in enumerate(container.decode(video=0)):
                gray = frame.to_ndarray(format="gray")
                content.update(np.asarray(gray.shape, np.int64).tobytes()+gray.tobytes())
                if split == "train" and count in indices:
                    selected.append(gray)
        if count + 1 != int(row["NumberOfFrames"]):
            raise ValueError(f"EchoNet decoded frame count differs from metadata: {name}")
        result = dict(id=f"echonet_{name}", exam_id=f"echonet_{name}", dataset_id="echonet_dynamic",
                      split="validation" if split == "val" else split, mask_semantics="lv_cavity",
                      raw_file=videos[name], raw_sha256=hashlib.sha256(payload).hexdigest(),
                      decoded_sha256=content.hexdigest(), raw_frames=count+1, fps=float(row["FPS"]))
        if split != "train" or excluded is not None:
            return result, excluded
        if len(selected) != len(indices):
            raise ValueError(f"EchoNet traced frame outside video: {name}")
        masks, valid = zip(*(echonet_contour(annotations[f], selected[0].shape) for f in frames))
        if any(m.sum() < 20 for m in masks):
            return result, "degenerate_cavity_mask"
        result = write_sample(output, result, np.stack(selected), np.stack(masks), indices,
                              float(row["FPS"]), np.stack(valid))
        return result, None

    records, audit, excluded = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (record, reason) in enumerate(pool.map(process, table)):
            audit.append({key: record[key] for key in ("id", "split", "decoded_sha256", "raw_sha256")})
            if reason:
                excluded.append(dict(id=record["id"], split=record["split"], reason=reason))
            elif record["split"] == "train":
                records.append(record)
            if (index+1) % 250 == 0:
                print(f"EchoNet {index+1}/{len(table)}; train caches {len(records)}", flush=True)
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
                    excluded.append(dict(id=row["id"], split="train", reason="duplicate_decoded_video",
                                         retained=ordered[0]["id"]))
    for record in records:
        if record["id"] in duplicated_train:
            (output/record["training_file"]).unlink()
    records = [r for r in records if r["id"] not in duplicated_train]
    return records, dict(raw_archive=str(archive.resolve()), sha256=sha256(archive),
                         split="official TRAIN/VAL/TEST", official_counts={s: sum(r["Split"] == s for r in table)
                         for s in ("TRAIN", "VAL", "TEST")}, audit=audit, excluded=excluded,
                         trace_ids_absent_from_filelist=sorted(set(traces)-{Path(r["FileName"]).stem for r in table}))


def prepare_camus(raw, output, workers=4):
    import pyarrow.parquet as pq

    catalog = json.loads((raw/"source_catalog.json").read_text())
    isolation_path = output/"source_isolation.json"
    isolation = json.loads(isolation_path.read_text())
    if not isolation.get("synthetic_source_isolation_confirmed"):
        raise ValueError("CAMUS requires verified SyntheticCAMUS source isolation before preparation")
    if isolation["camus_catalog_sha256"] != sha256(raw/"source_catalog.json"):
        raise ValueError("CAMUS source mapping belongs to a different catalog")
    overlap = set(isolation["excluded_camus_ids"])
    unknown = set(isolation.get("unresolved_camus_ids", []))
    groups = {split: set((raw/f"subgroup_{filename}.txt").read_text().split()) for split, filename in
              (("train", "training"), ("validation", "validation"), ("test", "testing"))}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("CAMUS official patient splits overlap")
    mirror = raw/"mirror"
    source = json.loads((mirror/"source.json").read_text())
    verified = isolation["camus_mirror_verification"]
    if (source["revision"] != verified["revision"]
            or sha256(mirror/"manifest.csv") != verified["source_manifest_sha256"]):
        raise ValueError("CAMUS mirror revision differs from the verified source")
    for item in source["files"]:
        path = mirror/item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["lfs"]["oid"]:
            raise ValueError(f"CAMUS mirror parquet checksum mismatch: {path}")
    original_files = {Path(row["relative_path"]).name: row for row in
                      csv.DictReader((mirror/"manifest.csv").open())}

    def decode(row, key):
        # 镜像 PNG 保留 NIfTI 的 [x,y] 原始数组；两者一起转为显示用 [y,x]。
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            result = np.asarray(image)
        if result.dtype != np.uint8 or result.shape != (row["height"], row["width"]):
            raise ValueError(f"Invalid lossless CAMUS PNG layout: {row['patient_id']}/{key}")
        return result.T.copy()

    endpoints = {}
    for path in sorted((mirror/"ed_es").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["view"] != "4CH":
                    continue
                name, phase = row["patient_id"], row["phase"]
                if (not row["gt_manual"] or row["source"] != "endpoint" or phase not in ("ED", "ES")
                        or not row["cfg_phase_reliable"] or name not in groups[row["split"]]):
                    raise ValueError(f"CAMUS endpoint metadata mismatch: {name}")
                if phase in endpoints.setdefault(name, {}):
                    raise ValueError(f"Duplicate CAMUS manual endpoint: {name}/{phase}")
                image, mask = decode(row, "image"), decode(row, "mask")
                if not set(np.unique(mask)) <= {0,1,2,3}:
                    raise ValueError(f"Unknown CAMUS label values: {name}")
                if phase == "ED":
                    official = raw/name/f"{name}_4CH_ED.nii.gz"
                    if (sha256(official) != original_files[official.name]["sha256"]
                            or not np.array_equal(np.asarray(nib.load(official).dataobj).T, image)):
                        raise ValueError(f"Mirror differs from official CAMUS ED pixels: {name}")
                endpoints[name][phase] = (row, image, mask)
    if set(endpoints) != set.union(*groups.values()) or any(set(e) != {"ED","ES"} for e in endpoints.values()):
        raise ValueError("CAMUS requires both manual endpoints for every official patient")
    endpoint_hashes = [hashlib.sha256(e["ED"][1].tobytes()+e["ES"][1].tobytes()).hexdigest()
                       for e in endpoints.values()]
    if len(set(endpoint_hashes)) != len(endpoints):
        raise ValueError("Duplicate CAMUS endpoint content requires patient split audit")

    selected, excluded = {}, []
    for patient in catalog["patients"]:
        name = patient["name"]
        info = dict(line.split(":",1) for line in patient["info"].splitlines())
        if name not in groups["train"]:
            excluded.append(dict(id=name, reason="official_validation_or_test"))
        elif name in overlap or name in unknown:
            excluded.append(dict(id=name, reason="synthetic_camus_source_overlap" if name in overlap else "unresolved_source"))
        elif int(info["Age"]) < 18:
            excluded.append(dict(id=name, reason="not_adult"))
        else:
            selected[name] = (patient, info)
    cines = {name: {} for name in selected}
    for path in sorted((mirror/"half_sequence").glob("train-*.parquet")):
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
        ed, es = int(info["ED"])-1, int(info["ES"])-1
        indices = choose_frames(min(ed,es), max(ed,es))
        phases = ("ED","ES") if ed < es else ("ES","ED")
        values = np.stack([decode(rows[i], "image") for i in range(count)])
        for i,row in rows.items():
            if (row["n_frames"] != count or row["ed_index"] != ed or row["es_index"] != es
                    or row["age"] != int(info["Age"]) or not np.isclose(row["frame_rate"], float(info["FrameRate"]))
                    or not np.isclose(row["spacing_x"], row["spacing_y"])):
                raise ValueError(f"CAMUS cine differs from official configuration: {name}/{i}")
        masks = []
        for phase, frame in zip(phases, indices[[0,-1]]):
            row,image,mask = endpoints[name][phase]
            if row["frame_index"] != frame or not np.array_equal(image, values[frame]):
                raise ValueError(f"CAMUS manual image and cine frame differ: {name}/{phase}")
            masks.append(mask == 2)
        record = dict(id=f"camus_{name}", exam_id=f"camus_{name}", dataset_id="camus", split="train",
            mask_semantics="myocardium", source_patient=name, source_folder_id=patient["id"],
            source_nifti_manifest={kind: original_files[f"{name}_4CH_{kind}.nii.gz"] for kind in
                                   ("half_sequence","ED","ES","ED_gt","ES_gt")},
            phase_order=list(phases), original_shape=list(values.shape),
            pixel_spacing_mm=[rows[0]["spacing_x"],rows[0]["spacing_y"]],
            display_transform="transpose original NIfTI x/y for both image and mask",
            decoded_sha256=hashlib.sha256(values.tobytes()).hexdigest())
        return write_sample(output, record, square_stack(values[indices]),
            square_stack(np.stack(masks), nearest=True), indices, float(info["FrameRate"]),
            np.zeros((2,448,448),bool))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(process, sorted(selected)))
    if len({r["decoded_sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate CAMUS training cine content requires patient split audit")
    return records, dict(catalog_sha256=sha256(raw/"source_catalog.json"),
        source_isolation_sha256=sha256(isolation_path), official_counts={k:len(v) for k,v in groups.items()},
        mirror=source, official_ed_pixel_and_source_sha256_verified=500,
        excluded=excluded, label_selection="Only manual ED/ES myocardium=2; interpolated cine masks are never read",
        split_sha256={split:sha256(raw/f"subgroup_{filename}.txt") for split,filename in
                      (("train","training"),("validation","validation"),("test","testing"))})

def cardiac_patient(path):
    match = re.fullmatch(r"(patient|normal)-?(\d+)-4_image.nii.gz", path.name)
    if match is None:
        raise ValueError(f"Unrecognized CardiacUDA A4C patient ID: {path}")
    site = path.parent.name.split("_")[1] if path.parent.name.startswith("Site_") else "heldout"
    # 不同批次目录中重复的站点/病例编号保守地归于同组。
    return f"cardiacudc_{site}_{match[1]}{int(match[2])}"


def prepare_cardiac(raw, output, workers=4):
    folder = raw/"cardiacUDC_dataset"
    paths = sorted(folder.rglob("*_image.nii.gz"))
    if not paths:
        raise ValueError("No released CardiacUDA A4C NIfTI videos")

    def inspect(path):
        record = dict(id="cardiacudc_"+path.parent.name+"_"+path.name.removesuffix("_image.nii.gz"),
                      exam_id=cardiac_patient(path), dataset_id="cardiacudc", mask_semantics="lv_cavity",
                      raw_file=str(path.relative_to(raw)), raw_sha256=sha256(path),
                      folder=path.parent.name, raw_mask_file=str(path.with_name(
                          path.name.replace("_image", "_label")).relative_to(raw)))
        image_object = nib.load(path)
        images = np.asarray(image_object.dataobj)
        if images.ndim != 3 or images.dtype != np.uint8:
            raise ValueError(f"Unexpected CardiacUDA image layout: {path}")
        height, width = images.shape[:2]
        central = images[height//4:3*height//4, width//4:3*width//4, [0,-1]].astype(np.int16)
        record.update(decoded_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
                      raw_shape=list(images.shape), time_basis="native_frame_index_unknown_fps",
                      display_transform="transpose x/y and rotate 180 degrees for upright acquisition")
        label_path = raw/record["raw_mask_file"]
        if not label_path.exists():
            return record, central, "missing_mask_file"
        record["raw_mask_sha256"] = sha256(label_path)
        try:
            mask_object = nib.load(label_path)
            labels = np.asarray(mask_object.dataobj)
        except (OSError, ValueError, EOFError) as error:
            record["read_error"] = str(error)
            return record, central, "unreadable_mask_file"
        if images.shape != labels.shape or not np.allclose(image_object.affine, mask_object.affine):
            return record, central, "mask_image_geometry_mismatch"
        label_values = np.unique(labels).tolist()
        record["label_values"] = label_values
        if not set(label_values) <= {0,1,2,3,4}:
            return record, central, "unexpected_label_values"
        candidates = []
        for frame in np.flatnonzero(np.any(labels == 1, axis=(0,1))):
            mask = binary_fill_holes(labels[...,frame] == 1)
            if mask.sum() >= 400 and distance_transform_edt(mask).max() >= 3:
                candidates.append(int(frame))
        record["available_lv_mask_frames"] = candidates
        if len(candidates) < 2:
            return record, central, "fewer_than_two_usable_lv_masks"
        if path.parent.name == "label_all_frame":
            return record, central, "dense_evaluation_video"
        indices = choose_frames(candidates[0], candidates[-1])
        # LV=1 由作者公开读取器定义；不使用 LA/RV/RA，也不合成心肌标签。
        masks = np.stack([binary_fill_holes(labels[...,frame] == 1).T[::-1,::-1]
                          for frame in indices[[0,-1]]])
        frames = images[...,indices].transpose(2,1,0)[:,::-1,::-1]
        record = write_sample(output, record, square_stack(frames), square_stack(masks, nearest=True),
                              indices, 1., np.zeros((2,448,448), bool))
        return record, central, None

    entries = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, entry in enumerate(pool.map(inspect, paths)):
            entries.append(entry)
            if (index+1) % 30 == 0:
                print(f"CardiacUDA {index+1}/{len(paths)}", flush=True)
    heldout = [e for e in entries if e[0]["folder"] == "label_all_frame"]
    heldout_groups, dense_duplicates = set(), []
    for record, pixels, _ in entries:
        if record["folder"] == "label_all_frame":
            continue
        for dense, target, _ in heldout:
            if pixels.shape != target.shape or record["raw_shape"] != dense["raw_shape"]:
                continue
            common = (pixels > 5) & (target > 5)
            if common.sum() > 10000 and np.abs(pixels[common]-target[common]).mean() < .01:
                heldout_groups.add(record["exam_id"])
                dense_duplicates.append(dict(heldout=dense["id"], duplicate=record["id"],
                                             evidence="matching first/last central tissue pixels"))
    # 官方发布物未附固定患者 split 列表；全帧标注材料及其同病例先保留在外侧。
    # 其余病例按站点、seed0 随机分成 80/10/10，任何批次同号病例不跨集合。
    groups = sorted({r["exam_id"] for r,_,reason in entries if reason is None and r["exam_id"] not in heldout_groups})
    rng = np.random.default_rng(0)
    splits = {}
    for site in ("G", "R"):
        order = sorted(g for g in groups if g.startswith(f"cardiacudc_{site}_"))
        order = [order[i] for i in rng.permutation(len(order))]
        train_end, validation_end = int(.8*len(order)), int(.9*len(order))
        for index, group in enumerate(order):
            splits[group] = "train" if index < train_end else "validation" if index < validation_end else "test"
    seen, records, audit = {}, [], []
    for record, _, reason in entries:
        split = splits.get(record["exam_id"], "heldout")
        if record["exam_id"] in heldout_groups:
            reason = "same_patient_as_dense_evaluation_video"
        if reason is None and split != "train":
            reason = "patient_group_heldout_split"
        if reason is None:
            digest = record["decoded_sha256"]
            if digest in seen:
                reason = "duplicate_decoded_training_video"
                record["duplicate_of"] = seen[digest]
            else:
                seen[digest] = record["id"]
        if reason is None:
            records.append(dict(record, split="train"))
        elif "training_file" in record:
            (output/record["training_file"]).unlink()
        audit.append(dict(record, split=split, excluded_reason=reason))
    # 相同视频哈希如果出现在随机保留集合，训练副本也必须排除。
    heldout_content = {r["decoded_sha256"] for r in audit if r["split"] != "train"}
    accepted = []
    for record in records:
        if record["decoded_sha256"] in heldout_content:
            (output/record["training_file"]).unlink()
            next(r for r in audit if r["id"] == record["id"])["excluded_reason"] = "duplicate_video_across_split"
        else:
            accepted.append(record)
    for row in audit:
        if row["excluded_reason"] is not None:
            for key in ("training_file", "sha256"):
                row.pop(key, None)
    return accepted, dict(raw_metadata_sha256=sha256(raw/"source_metadata.json"),
        archive_sha256={p.name: sha256(p) for p in sorted(raw.glob("cardiacUDC_dataset.z*"))},
        label_definition="A4C LV=1 from xmed-lab/GraphEcho datasets/cardiac_uda.py",
        label_budget="First/last usable real LV mask; exactly two per training video",
        split_rule="Exclude dense evaluation groups; conservative site/patient grouping; seed0 80/10/10",
        dense_duplicates=dense_duplicates, patient_splits=splits, audit=audit)


def update_manifest(output, source, records, provenance):
    path = output / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else dict(
        schema="multisource_sparse_masks_v1", policy=POLICY, records=[], sources={})
    if manifest["policy"] != POLICY or source in manifest["sources"]:
        raise ValueError("Preparation policy differs or source already prepared")
    rejected = [r for r in records if min(r["mask_sector_coverage"]) < POLICY["minimum_mask_sector_coverage"]]
    provenance["insufficient_image_support"] = [dict(id=r["id"], coverage=r["mask_sector_coverage"])
                                                 for r in rejected]
    for record in rejected:
        (output/record["training_file"]).unlink()
    rejected_ids = {r["id"] for r in rejected}
    for row in provenance.get("audit", []):
        if row["id"] in rejected_ids:
            row["excluded_reason"] = "insufficient_image_support"
            row.pop("training_file", None)
            row.pop("sha256", None)
    records = [r for r in records if r["id"] not in rejected_ids]
    manifest["records"].extend(records)
    manifest["records"].sort(key=lambda record: record["id"])
    manifest["sources"][source] = provenance
    manifest.pop("fingerprint", None)
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    temporary.replace(path)
    print(f"{source}: {len(records)} training videos, manifest {manifest['fingerprint']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("echonet_dynamic", "camus", "cardiacudc", "synthetic_camus", "segrwma", "hmcqu", "audit"), required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"data/multidata_a4c")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--reuse-root", type=Path, default=ROOT/"data/multidata_a4c")
    parser.add_argument("--echoxflow-root", type=Path, default=ROOT/"data/echoxflow_a4c_cycle5")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.version == 2:
        from .pretraining_v2 import prepare_source
        prepare_source(args)
        return
    if args.source == "hmcqu":
        raise ValueError("HMC-QU preparation requires --version 2")
    if (args.output/"manifest.json").exists():
        manifest = json.loads((args.output/"manifest.json").read_text())
        if args.source in manifest["sources"]:
            raise ValueError("Source already prepared; use a separate output for a changed policy")
    prepare = {"echonet_dynamic": prepare_echonet, "camus": prepare_camus, "cardiacudc": prepare_cardiac}[args.source]
    records, provenance = prepare(args.raw, args.output, args.workers)
    update_manifest(args.output, args.source, records, provenance)


if __name__ == "__main__":
    main()
