"""本项目独立的 EchoXFlow 原始数据准备与全轨迹训练数据。"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent

def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)

def checked_array(group, spec):
    value = np.asarray(group[spec["arrays/array_path"]][:])
    declaration = next(a for a in group.attrs["arrays"] if a["name"] == spec["arrays/array_path"])
    digest = hashlib.sha256(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    actual = digest.hexdigest()
    if (list(value.shape) != spec["arrays/shape"] or str(value.dtype) != spec["arrays/dtype"]
            or actual != declaration["data_sha256"]
            or (spec["arrays/data_sha256"] and actual != spec["arrays/data_sha256"])):
        raise ValueError(f"Official array verification failed: {spec['arrays/array_id']}")
    return value, actual


def prepare(config):
    import zarr
    sys.path.insert(0, str(ROOT / config["scan_source"]))
    from echoxflow.scan.geometry import CartesianGrid, physical_points_to_pixels, sector_geometry_from_mapping
    from echoxflow.scan.conversion import sector_to_cartesian
    raw = (ROOT / config["raw_root"]).resolve()
    destination = ROOT / config["prepared"]
    protocol_path = ROOT / config["cycle_protocol"]
    protocol = json.loads(protocol_path.read_text())
    identity = dict(data_revision=config["data_revision"], scan_revision=config["scan_revision"],
        protocol_sha256=sha_file(protocol_path), image_size=config["image_size"],
        preparation_code_sha256=sha_file(__file__), raw_files=protocol["source_files_sha256"])
    for name, expected in protocol["source_files_sha256"].items():
        if sha_file(raw / name) != expected:
            raise ValueError(f"Raw metadata checksum mismatch: {name}")
    if protocol["data_revision"] != config["data_revision"]:
        raise ValueError("Data revision differs from frozen protocol")
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Preparation identity changed; choose a fresh cache")
        for record in previous["records"]:
            if sha_file(destination / record["path"]) != record["sha256"]:
                raise ValueError(f"Prepared data checksum mismatch: {record['id']}")
        return previous
    sets = {s["@id"]: s["data"] for s in json.loads((raw / "croissant.json").read_text())["recordSet"]}
    arrays = {(a["arrays/recording_zarr_path"], a["arrays/array_path"]): a for a in sets["arrays"]}
    with (raw / "splits.csv").open() as f:
        folds = {r["exam_id"]: int(r["five_fold_split"]) for r in csv.DictReader(f)}
    records = []
    size = config["image_size"]
    for number, item in enumerate(protocol["records"], 1):
        if item["fold"] not in protocol["folds"][item["split"]]:
            raise ValueError(f"Split does not match official fold: {item['id']}")
        for key in ("source", "video"):
            if sha_file(raw / item[key] / ".zattrs") != item[key + "_attrs_sha256"]:
                raise ValueError(f"EchoXFlow {key} metadata differs: {item['id']}")
        ag, vg = (zarr.open_group(str(raw / item[k]), mode="r") for k in ("source", "video"))
        source_arrays = {}
        def read(group, path, name):
            result, digest = checked_array(group, arrays[(path, name)])
            source_arrays[path + "/" + name] = digest
            return result
        contours = read(ag, item["source"], item["contour_path"])
        ct = read(ag, item["source"], item["contour_timestamps_path"])
        beamspace = read(vg, item["video"], item["frame_path"])
        bt = read(vg, item["video"], item["video_timestamps_path"])
        if source_arrays[item["video"] + "/" + item["frame_path"]] != item["video_sha256"]:
            raise ValueError("Frozen video checksum differs from source")
        if folds[item["exam_id"]] != item["fold"]:
            raise ValueError("Frozen split differs from official fold")
        phase = item["phase"]["video_indices"]
        phase_contours = item["phase"]["contour_indices"]
        frame_indices = np.arange(phase[0], phase[2] + 1, dtype=np.int64)
        contour_indices = np.full(len(frame_indices), -1, dtype=np.int64)
        ref_c = np.asarray(item["reference_contour_indices"], dtype=np.int64)
        ref_v = np.asarray(item["reference_video_indices"], dtype=np.int64)
        if (ref_c.shape != ref_v.shape or ref_c.ndim != 1 or not len(ref_c)
                or ref_v[0] != phase[0] or ref_v[-1] != phase[-1] or ref_c[0] < 0
                or (np.diff(ref_c) <= 0).any() or (np.diff(ref_v) <= 0).any()):
            raise ValueError(f"Invalid reference frame mapping: {item['id']}")
        contour_indices[ref_v - phase[0]] = ref_c
        tolerance = np.median(np.diff(bt)) * 0.5 + 1e-6
        if (not (np.abs(ct[ref_c] - bt[ref_v]) <= tolerance).all()
                or not np.array_equal(contour_indices[np.asarray(phase) - phase[0]], item["phase"]["contour_indices"])):
            raise ValueError(f"Reference times or cycle anchors disagree: {item['id']}")
        meta = item["grid"]
        geometry = sector_geometry_from_mapping(vg.attrs["recording_manifest"]["metadata"]["bmode_geometry"], grid_shape=beamspace.shape[1:])
        x, y = meta["origin_m"]
        side = meta["side_m"]
        grid = CartesianGrid(shape=(size,size), x_range_m=(x,x+side), y_range_m=(y,y+side))
        images = np.stack([sector_to_cartesian(beamspace[i], geometry, grid=grid).data for i in frame_indices])
        point_indices = np.arange(contours.shape[1], dtype=np.int64)
        xy = np.zeros((len(images), len(point_indices), 2), np.float32)
        points_m = np.zeros(xy.shape, np.float64)
        valid = np.zeros(xy.shape[:-1], bool)
        for local, ci in enumerate(contour_indices):
            if ci < 0:
                continue
            physical = contours[ci]
            points_m[local] = physical
            xy[local] = physical_points_to_pixels(physical, grid)
            radius, angle = np.linalg.norm(physical, axis=-1), np.arctan2(physical[:,0],physical[:,1])
            valid[local] = (np.isfinite(physical).all(-1) & (radius>=meta["depth_start_m"])
                & (radius<=meta["depth_end_m"]) & (angle>=meta["angle_start_rad"])
                & (angle<=meta["angle_end_rad"]))
        if not valid[0,2::5].any() or not valid[1:,2::5].any():
            raise ValueError(f"No middle-wall cycle queries: {item['id']}")
        # 与五锚点方案相同：真实时间中点、有效匹配、平局取较早帧。
        anchors = list(phase)
        for left, right in ((0,1),(1,2)):
            candidates = [(int(c),int(v)) for c,v in zip(item["reference_contour_indices"],item["reference_video_indices"])
                if phase_contours[left] < c < phase_contours[right] and phase[left] < v < phase[right]]
            target = (bt[phase[left]] + bt[phase[right]]) / 2
            errors = np.asarray([abs(bt[v]-target) for _,v in candidates])
            tied = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-9, rtol=0))
            _, midpoint = min((candidates[i] for i in tied), key=lambda pair: bt[pair[1]])
            anchors.append(midpoint)
        path = destination / "sequences" / (item["id"] + ".npz")
        save_npz(path, frames=images, trajs=xy, points_m=points_m, valid=valid,
            point_indices=point_indices, frame_indices=frame_indices, contour_indices=contour_indices,
            timestamps=bt[frame_indices])
        record = dict(id=item["id"], exam_id=item["exam_id"], fold=item["fold"], split=item["split"],
            video_sha256=item["video_sha256"], source_arrays=source_arrays,
            path=str(path.relative_to(destination)), sha256=sha_file(path), frames=len(images),
            points=len(point_indices), grid=meta, es_index=phase[1]-phase[0],
            mask_frame_indices=[v-phase[0] for v in phase],
            common_anchor_indices=sorted(v-phase[0] for v in anchors))
        records.append(record)
        if number % 10 == 0 or number == len(protocol["records"]):
            print(json.dumps(dict(prepared=number,total=len(protocol["records"])),ensure_ascii=False), flush=True)
    for split, expected in protocol["split_ids_sha256"].items():
        ids = [r["id"] for r in records if r["split"] == split]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f"Frozen EchoXFlow video list changed: {split}")
    for key in ("exam_id", "video_sha256"):
        seen = {}
        for item in records:
            if item[key] in seen and seen[item[key]] != item["split"]:
                raise ValueError(f"Cycle cohort leaks {key} across splits")
            seen[item[key]] = item["split"]
    counts = dict(Counter(r["split"] for r in records))
    exams = {s:len({r["exam_id"] for r in records if r["split"]==s}) for s in counts}
    cohort = {k: dict(videos=counts[k], exams=exams[k]) for k in counts}
    if cohort != protocol["counts"]:
        raise ValueError("Frozen cohort counts differ from the comparison protocol")
    manifest = dict(complete=True, identity=identity, records=records, counts=counts, examinations=exams,
        reference_kind="All five software contour layers; all available valid times supervise training")
    save_json(manifest_path, manifest)
    return manifest


def load_manifest(config):
    manifest = json.loads((ROOT / config["prepared"] / "manifest.json").read_text())
    if not manifest["complete"] or manifest["identity"]["protocol_sha256"] != sha_file(ROOT/config["cycle_protocol"]):
        raise ValueError("Prepared cohort does not match protocol")
    return manifest


def load_sequence(record, config):
    with np.load(ROOT / config["prepared"] / record["path"], allow_pickle=False) as file:
        return {key:file[key] for key in file.files}


class TrainingDataset:
    def __init__(self, records, config):
        self.records, self.config, self.epoch = records, config, 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample = load_sequence(self.records[index], self.config)
        frames, xy, valid = sample["frames"],sample["trajs"],sample["valid"]
        rng = np.random.default_rng(np.random.SeedSequence([self.config["seed"],self.epoch,index]))
        length = min(self.config["clip_frames"],len(frames))
        starts = [t for t in range(len(frames)-length+1) if valid[t].any() and valid[t+1:t+length].any()]
        start = int(rng.choice(starts))
        frames,xy,valid = (a[start:start+length].copy() for a in (frames,xy,valid))
        if rng.random() < .5 and valid[-1].any():
            frames,xy,valid = (a[::-1].copy() for a in (frames,xy,valid))
        eligible = np.flatnonzero(valid[0] & valid[1:].any(0))
        selected = rng.choice(eligible, min(len(eligible),self.config["train_points"]), replace=False)
        xy,valid = xy[:,selected],valid[:,selected]
        if rng.random() < .5:
            frames = frames[:,:,::-1].copy()
            xy[...,0] = self.config["image_size"]-1-xy[...,0]
        return dict(rgbs=np.repeat(frames[:,None],3,axis=1).astype(np.float32),
            trajs=xy, valid=valid.astype(np.float32), id=self.records[index]["id"])
