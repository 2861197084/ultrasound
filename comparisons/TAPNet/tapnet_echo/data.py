"""从共享原始数据准备本项目独立的整周期 256 网格。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCAN_REVISION = "b782e0a4e3dbaadf3c88fa572710bf4254d86143"
DATA_REVISION = "6e2d58e5d465578306fd2d52882395705bbdadad"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def checked_array(group, specification):
    value = np.asarray(group[specification["arrays/array_path"]][:])
    declaration = next(a for a in group.attrs["arrays"] if a["name"] == specification["arrays/array_path"])
    digest = hashlib.sha256(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    actual = digest.hexdigest()
    if (list(value.shape) != specification["arrays/shape"] or str(value.dtype) != specification["arrays/dtype"]
            or actual != declaration["data_sha256"]
            or (specification["arrays/data_sha256"] and actual != specification["arrays/data_sha256"])):
        raise ValueError(f"Official source checksum mismatch: {specification['arrays/array_id']}")
    return value, actual


def five_anchors(item, timestamps):
    phases = item["phase"]["video_indices"]
    contours = item["phase"]["contour_indices"]
    result = [phases[0]]
    for left, right in ((0, 1), (1, 2)):
        target = (timestamps[phases[left]] + timestamps[phases[right]]) / 2
        candidates = [int(v) for c, v in zip(item["reference_contour_indices"], item["reference_video_indices"])
                      if contours[left] < c < contours[right] and phases[left] < v < phases[right]]
        errors = np.abs(timestamps[candidates] - target)
        tied = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-9, rtol=0))
        result.extend([min(candidates[i] for i in tied), phases[right]])
    return np.asarray(result, np.int64) - phases[0]


def prepare(raw_root=ROOT.parents[1] / "data/echoxflow/raw", output=ROOT / "data/echoxflow_cycle"):
    import zarr
    scan_source = ROOT / "vendor" / ("EchoXFlow-" + SCAN_REVISION) / "src"
    sys.path.insert(0, str(scan_source))
    from echoxflow.scan.geometry import CartesianGrid, physical_points_to_pixels, sector_geometry_from_mapping
    from echoxflow.scan.conversion import sector_to_cartesian

    raw_root, output = Path(raw_root), Path(output)
    protocol_path = ROOT / "configs/echoxflow_cycle3_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    identity = dict(data_revision=DATA_REVISION, scan_revision=SCAN_REVISION,
                    protocol_sha256=sha256(protocol_path), preparation_sha256=sha256(__file__),
                    resolution=256, coordinates="native pixel centers 0..255; square physical FOV",
                    source_files_sha256={name: sha256(raw_root/name) for name in ("croissant.json", "splits.csv", "view_classifier_probabilities.csv")})
    if protocol["data_revision"] != DATA_REVISION or identity["source_files_sha256"] != protocol["source_files_sha256"]:
        raise ValueError("Raw EchoXFlow metadata differs from the frozen revision")
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Preparation identity changed; choose another cache directory")
        for record in previous["records"]:
            if sha256(output/record["path"]) != record["sha256"]:
                raise ValueError(f"Changed prepared sample: {record['id']}")
        return previous
    sets = {s["@id"]: s["data"] for s in json.loads((raw_root/"croissant.json").read_text())["recordSet"]}
    arrays = {(a["arrays/recording_zarr_path"], a["arrays/array_path"]): a for a in sets["arrays"]}
    with (raw_root/"splits.csv").open() as stream:
        folds = {r["exam_id"]: int(r["five_fold_split"]) for r in csv.DictReader(stream)}
    records = []
    for number, item in enumerate(protocol["records"], 1):
        if item["fold"] not in protocol["folds"][item["split"]]:
            raise ValueError(f"Split does not match official fold: {item['id']}")
        for key in ("source", "video"):
            if sha256(raw_root / item[key] / ".zattrs") != item[key + "_attrs_sha256"]:
                raise ValueError(f"EchoXFlow {key} metadata differs: {item['id']}")
        groups = {key: zarr.open_group(str(raw_root/item[key]), mode="r") for key in ("source", "video")}
        source_arrays = {}
        def read(key, name):
            result, digest = checked_array(groups[key], arrays[(item[key], name)])
            source_arrays[item[key] + "/" + name] = digest
            return result
        contours = read("source", item["contour_path"])
        contour_times = read("source", item["contour_timestamps_path"])
        beamspace = read("video", item["frame_path"])
        timestamps = read("video", item["video_timestamps_path"])
        if arrays[(item["video"], item["frame_path"])]["arrays/data_sha256"] != item["video_sha256"]:
            raise ValueError("Video content differs from frozen protocol")
        if folds[item["exam_id"]] != item["fold"]:
            raise ValueError("Official fold differs from protocol")
        phase = item["phase"]["video_indices"]
        raw_frames = np.arange(phase[0], phase[2]+1, dtype=np.int64)
        contour_indices = np.full(len(raw_frames), -1, np.int64)
        ref_c = np.asarray(item["reference_contour_indices"], dtype=np.int64)
        ref_v = np.asarray(item["reference_video_indices"], dtype=np.int64)
        if (ref_c.shape != ref_v.shape or ref_c.ndim != 1 or not len(ref_c)
                or ref_v[0] != phase[0] or ref_v[-1] != phase[-1] or ref_c[0] < 0
                or (np.diff(ref_c) <= 0).any() or (np.diff(ref_v) <= 0).any()):
            raise ValueError(f"Invalid reference frame mapping: {item['id']}")
        contour_indices[ref_v - phase[0]] = ref_c
        tolerance = np.median(np.diff(timestamps)) * 0.5 + 1e-6
        if (not (np.abs(contour_times[ref_c] - timestamps[ref_v]) <= tolerance).all()
                or not np.array_equal(contour_indices[np.asarray(phase) - phase[0]], item["phase"]["contour_indices"])):
            raise ValueError(f"Reference times or cycle anchors disagree: {item['id']}")
        geometry = sector_geometry_from_mapping(groups["video"].attrs["recording_manifest"]["metadata"]["bmode_geometry"],
                                                grid_shape=beamspace.shape[1:])
        meta = item["grid"]
        x, y = meta["origin_m"]
        side = meta["side_m"]
        grid = CartesianGrid(shape=(256, 256), x_range_m=(x, x+side), y_range_m=(y, y+side))
        images = np.stack([sector_to_cartesian(beamspace[i], geometry, grid=grid).data for i in raw_frames])
        if images.dtype != np.uint8:
            raise ValueError("Expected source grayscale uint8 images")
        points = np.zeros((len(images), contours.shape[1], 2), np.float64)
        pixels = np.zeros_like(points, dtype=np.float32)
        valid = np.zeros(points.shape[:2], bool)
        for local, ci in enumerate(contour_indices):
            if ci < 0:
                continue
            physical = contours[ci]
            points[local] = physical * 1000
            pixels[local] = physical_points_to_pixels(physical, grid)
            radius, angle = np.linalg.norm(physical, axis=-1), np.arctan2(physical[:, 0], physical[:, 1])
            valid[local] = (np.isfinite(physical).all(-1) & (radius >= meta["depth_start_m"])
                           & (radius <= meta["depth_end_m"]) & (angle >= meta["angle_start_rad"])
                           & (angle <= meta["angle_end_rad"]))
        if not valid[0, 2::5].any() or not valid[1:, 2::5].any():
            raise ValueError(f"No valid ED middle-wall queries: {item['id']}")
        path = output/"sequences"/(item["id"]+".npz")
        anchors = five_anchors(item, timestamps)
        spacing = side*1000/255
        transform = np.asarray([[spacing, 0, x*1000], [0, spacing, y*1000], [0, 0, 1]], np.float64)
        save_npz(path, frames=images, tracks=pixels, reference_mm=points, valid=valid,
                 raw_frame_indices=raw_frames, contour_indices=contour_indices, timestamps=timestamps[raw_frames],
                 wall_layer=np.arange(contours.shape[1]) % 5, pixel_to_mm=transform,
                 phase_indices=np.asarray(phase)-phase[0], five_anchor_indices=anchors)
        records.append(dict(id=item["id"], exam_id=item["exam_id"], split=item["split"], fold=item["fold"],
                            path=str(path.relative_to(output)), sha256=sha256(path), frames=len(images), points=contours.shape[1],
                            grid=meta, es_index=phase[1]-phase[0], five_anchor_indices=anchors.tolist(),
                            source_arrays=source_arrays, video_sha256=item["video_sha256"]))
        if number % 10 == 0 or number == len(protocol["records"]):
            print(json.dumps(dict(prepared=number, total=len(protocol["records"])), ensure_ascii=False), flush=True)
    for split, expected in protocol["split_ids_sha256"].items():
        ids = [r["id"] for r in records if r["split"] == split]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f"Frozen EchoXFlow video list changed: {split}")
    for key in ("exam_id", "video_sha256"):
        seen = {}
        for item in records:
            if item[key] in seen and seen[item[key]] != item["split"]:
                raise ValueError(f"Split leakage: {key}")
            seen[item[key]] = item["split"]
    counts = dict(Counter(r["split"] for r in records))
    exams = {s: len({r["exam_id"] for r in records if r["split"] == s}) for s in counts}
    cohort = {k: dict(videos=counts[k], exams=exams[k]) for k in counts}
    if cohort != protocol["counts"]:
        raise ValueError("Unexpected frozen cohort size")
    manifest = dict(complete=True, identity=identity, records=records, counts=counts, examinations=exams)
    save_json(manifest_path, manifest)
    return manifest


class CycleDataset:
    def __init__(self, split, root=ROOT/"data/echoxflow_cycle"):
        self.root = Path(root)
        self.manifest = json.loads((self.root/"manifest.json").read_text())
        digest = sha256(ROOT / "configs/echoxflow_cycle3_protocol.json")
        if not self.manifest["complete"] or self.manifest["identity"]["protocol_sha256"] != digest:
            raise ValueError("Incomplete preparation or different EchoXFlow cohort")
        self.records = sorted((r for r in self.manifest["records"] if r["split"] == split), key=lambda r: r["id"])
        self.split = split

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root/record["path"]) as data:
            result = {key: data[key] for key in data.files}
        result.update(id=record["id"], exam_id=record["exam_id"], record=record)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=ROOT.parents[1] / "data/echoxflow/raw")
    parser.add_argument("--output", type=Path, default=ROOT/"data/echoxflow_cycle")
    arguments = parser.parse_args()
    print(json.dumps({k: v for k, v in prepare(arguments.raw_root, arguments.output).items() if k != "records"}, ensure_ascii=False))
