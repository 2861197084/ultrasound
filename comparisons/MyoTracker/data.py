"""MyoTracker 独立的 EchoXFlow 原始读取、物理栅格与全轨迹训练采样。"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def config(path):
    value = json.loads(Path(path).read_text())
    for key in ("raw_root", "protocol", "prepared"):
        value[key] = str((ROOT / value[key]).resolve())
    return value


def read_checked(group, key):
    array = np.asarray(group[key][:])
    expected = next(a for a in group.attrs["arrays"] if a["name"] == key)
    digest = hashlib.sha256(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    actual = digest.hexdigest()
    if actual != expected["data_sha256"]:
        raise ValueError(f"Raw array content hash differs: {key}")
    return array, actual


def scan_convert(frames, grid, size=256):
    """官方线性扫描转换的最小独立实现；float32双线性权重，uint8四舍五入。"""
    x, y = grid["origin_m"]
    side = grid["side_m"]
    xx, yy = np.meshgrid(np.linspace(x, x + side, size), np.linspace(y, y + side, size))
    radius, angle = np.sqrt(xx**2 + yy**2), np.arctan2(xx, yy)
    sector = ((radius >= grid["depth_start_m"]) & (radius <= grid["depth_end_m"])
              & (angle >= grid["angle_start_rad"]) & (angle <= grid["angle_end_rad"]))
    row = (radius - grid["depth_start_m"]) / (grid["depth_end_m"] - grid["depth_start_m"]) * (frames.shape[1] - 1)
    col = (angle - grid["angle_start_rad"]) / (grid["angle_end_rad"] - grid["angle_start_rad"]) * (frames.shape[2] - 1)
    r0, c0 = np.floor(row).astype(int), np.floor(col).astype(int)
    wr, wc = (row - r0).astype(np.float32), (col - c0).astype(np.float32)
    r1, c1 = np.clip(r0 + 1, 0, frames.shape[1] - 1), np.clip(c0 + 1, 0, frames.shape[2] - 1)
    r0, c0 = np.clip(r0, 0, frames.shape[1] - 1), np.clip(c0, 0, frames.shape[2] - 1)
    output = np.empty((len(frames), size, size), dtype=frames.dtype)
    for t, frame in enumerate(frames):
        top = frame[r0, c0].astype(np.float32) * (1 - wc) + frame[r0, c1].astype(np.float32) * wc
        bottom = frame[r1, c0].astype(np.float32) * (1 - wc) + frame[r1, c1].astype(np.float32) * wc
        image = top * (1 - wr) + bottom * wr
        image[~sector] = 0
        output[t] = np.rint(image).clip(0, 255).astype(np.uint8)
    return output, sector


def five_anchors(item, times):
    anchors = item["phase"]["video_indices"]
    contour_anchors = item["phase"]["contour_indices"]
    extra = []
    for left, right in ((0, 1), (1, 2)):
        target = (times[anchors[left]] + times[anchors[right]]) / 2
        pairs = [(int(c), int(v)) for c, v in zip(item["reference_contour_indices"], item["reference_video_indices"])
                 if contour_anchors[left] < c < contour_anchors[right] and anchors[left] < v < anchors[right]]
        if not pairs:
            raise ValueError(f"No aligned phase midpoint: {item['id']}")
        errors = np.array([abs(times[v] - target) for _, v in pairs])
        tied = np.flatnonzero(np.isclose(errors, errors.min(), atol=1e-9, rtol=0))
        extra.append(min(pairs[i][1] for i in tied))
    return np.array([anchors[0], extra[0], anchors[1], extra[1], anchors[2]]) - anchors[0]


def prepare(cfg):
    import zarr
    root, dest = Path(cfg["raw_root"]), Path(cfg["prepared"])
    protocol = json.loads(Path(cfg["protocol"]).read_text())
    if protocol["data_revision"] != cfg["data_revision"]:
        raise ValueError("Data revision mismatch")
    for name, expected in protocol["source_files_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Raw metadata differs: {name}")
    with (root / "splits.csv").open() as handle:
        folds = {row["exam_id"]: int(row["five_fold_split"]) for row in csv.DictReader(handle)}
    identity = dict(protocol_sha256=sha256(cfg["protocol"]), data_revision=cfg["data_revision"],
                    image_size=cfg["image_size"], preparation_version=2,
                    source_files_sha256=protocol["source_files_sha256"])
    manifest_path = dest / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Prepared cache identity differs")
        for row in manifest["records"]:
            if sha256(dest / row["path"]) != row["sha256"]:
                raise ValueError(f"Prepared file differs: {row['id']}")
        return manifest
    (dest / "sequences").mkdir(parents=True, exist_ok=True)
    records = []
    for index, item in enumerate(protocol["records"], 1):
        if item["fold"] not in protocol["folds"][item["split"]]:
            raise ValueError(f"Split does not match official fold: {item['id']}")
        for key in ("source", "video"):
            if sha256(root / item[key] / ".zattrs") != item[key + "_attrs_sha256"]:
                raise ValueError(f"EchoXFlow {key} metadata differs: {item['id']}")
        if folds[item["exam_id"]] != item["fold"]:
            raise ValueError("Official fold differs")
        ag, vg = [zarr.open_group(str(root / item[key]), mode="r") for key in ("source", "video")]
        points, ph = read_checked(ag, item["contour_path"])
        contour_times, ch = read_checked(ag, item["contour_timestamps_path"])
        beamspace, vh = read_checked(vg, item["frame_path"])
        times, th = read_checked(vg, item["video_timestamps_path"])
        if vh != item["video_sha256"]:
            raise ValueError("Protocol video hash differs")
        phase = np.array(item["phase"]["video_indices"], dtype=np.int64)
        raw_frames = np.arange(phase[0], phase[-1] + 1)
        ci = np.full(len(raw_frames), -1, np.int64)
        ref_c = np.asarray(item["reference_contour_indices"], dtype=np.int64)
        ref_v = np.asarray(item["reference_video_indices"], dtype=np.int64)
        if (ref_c.shape != ref_v.shape or ref_c.ndim != 1 or not len(ref_c)
                or ref_v[0] != phase[0] or ref_v[-1] != phase[-1] or ref_c[0] < 0
                or (np.diff(ref_c) <= 0).any() or (np.diff(ref_v) <= 0).any()):
            raise ValueError(f"Invalid reference frame mapping: {item['id']}")
        ci[ref_v - phase[0]] = ref_c
        tolerance = np.median(np.diff(times)) * 0.5 + 1e-6
        if (not (np.abs(contour_times[ref_c] - times[ref_v]) <= tolerance).all()
                or not np.array_equal(ci[np.asarray(phase) - phase[0]], item["phase"]["contour_indices"])):
            raise ValueError(f"Reference times or cycle anchors disagree: {item['id']}")
        have = ci >= 0
        grid = item["grid"]
        images, sector = scan_convert(beamspace[raw_frames], grid, cfg["image_size"])
        xy_m = np.zeros((len(images), points.shape[1], 2), np.float64)
        xy_m[have] = points[ci[have]]
        radius, angle = np.linalg.norm(xy_m, axis=-1), np.arctan2(xy_m[..., 0], xy_m[..., 1])
        valid = (have[:, None] & np.isfinite(xy_m).all(-1)
                 & (radius >= grid["depth_start_m"]) & (radius <= grid["depth_end_m"])
                 & (angle >= grid["angle_start_rad"]) & (angle <= grid["angle_end_rad"]))
        origin = np.array(grid["origin_m"])
        xy = ((xy_m - origin) / grid["side_m"] * (cfg["image_size"] - 1)).astype(np.float32)
        path = dest / "sequences" / f"{item['id']}.npz"
        np.savez_compressed(path, images=images, points_px=xy, points_mm=xy_m * 1000,
                            valid=valid, raw_frame_indices=raw_frames, timestamps=times[raw_frames],
                            contour_indices=ci, phase_frame_indices=phase - phase[0],
                            mask_frame_indices=five_anchors(item, times), sector_mask=sector,
                            layers=np.arange(points.shape[1]) % 5)
        record = dict(id=item["id"], exam_id=item["exam_id"], fold=item["fold"], split=item["split"],
                      grid=grid, video_sha256=vh, source_arrays_sha256=[ph, ch, vh, th],
                      path=str(path.relative_to(dest)), sha256=sha256(path), frames=len(images), points=points.shape[1])
        records.append(record)
        if index % 10 == 0 or index == len(protocol["records"]):
            print(json.dumps(dict(prepared=index, total=len(protocol["records"]))), flush=True)
    counts = {split: dict(videos=sum(r["split"] == split for r in records),
                         exams=len({r["exam_id"] for r in records if r["split"] == split}))
              for split in ("train", "validation", "test")}
    if counts != protocol["counts"]:
        raise ValueError(f"Unexpected cohort: {counts}")
    for split, expected in protocol["split_ids_sha256"].items():
        ids = [r["id"] for r in records if r["split"] == split]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f"Frozen EchoXFlow video list changed: {split}")
    for field in ("exam_id", "video_sha256"):
        seen = {}
        for record in records:
            if record[field] in seen and seen[record[field]] != record["split"]:
                raise ValueError(f"Cross-split leakage: {field}")
            seen[record[field]] = record["split"]
    manifest = dict(identity=identity, counts=counts, records=records)
    save_json(manifest_path, manifest)
    return manifest


def load_sample(root, record):
    with np.load(Path(root) / record["path"], allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    return dict(result, id=record["id"], exam_id=record["exam_id"], grid=record["grid"])


class TrainingDataset:
    """每个索引由seed确定；缺失参考不插值，损失只用有效轨迹。"""
    def __init__(self, cfg, records):
        self.cfg, self.records = cfg, records
        self.samples = [load_sample(cfg["prepared"], r) for r in records]

    def __len__(self):
        return self.cfg["steps"] * self.cfg["batch_size"]

    def __getitem__(self, index):
        import cv2
        cv2.setNumThreads(0)
        rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], int(index)]))
        epoch, offset = divmod(index, len(self.samples))
        order = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], epoch])).permutation(len(self.samples))
        source = self.samples[int(order[offset])]
        indices = np.arange(len(source["images"]))
        target = self.cfg["frames"]
        # 长序列随机跳帧/截取，短序列以反转连接补齐，与官方固定T采样相同。
        if len(indices) > target:
            if rng.random() < .5:
                keep = int(rng.integers(target, len(indices) + 1))
                indices = np.sort(rng.choice(indices, keep, replace=False))
            start = int(rng.integers(len(indices) - target + 1))
            indices = indices[start:start + target]
        while len(indices) < target:
            indices = np.concatenate((indices, indices[-2::-1]))
        indices = indices[:target]
        if rng.random() < .5:
            indices = indices[::-1]
        # 查询必须对应真实参考；从首个有参考的帧开始，尾部反转补齐。
        query_frames = np.flatnonzero(source["valid"][indices].any(1))
        if not len(query_frames):
            raise ValueError("No observed reference in sampled training clip")
        indices = indices[int(query_frames[0]):]
        if len(indices) < 2:
            raise ValueError("Insufficient observed frames in training clip")
        while len(indices) < target:
            indices = np.concatenate((indices, indices[-2::-1]))
        indices = indices[:target]
        valid = source["valid"][indices].copy()
        available = np.flatnonzero(valid[0] & valid[1:].any(0))
        if not len(available):
            raise ValueError("No valid training query")
        n = self.cfg["points"]
        if len(available) >= n:
            selected = rng.choice(available, n, replace=False)
        else:
            selected = np.concatenate((available, rng.choice(available, n - len(available), replace=True)))
            rng.shuffle(selected)
        original_frames = source["images"][indices]
        original_tracks = source["points_px"][indices][:, selected]
        original_valid = valid[:, selected]
        a = self.cfg["augmentation"]
        probability = a["probability"]
        while True:
            angle = rng.uniform(-a["rotation_degrees"], a["rotation_degrees"]) if rng.random() < probability else 0
            sx, sy = (rng.uniform(*a["scale_x"]), rng.uniform(*a["scale_y"])) if rng.random() < probability else (1, 1)
            dx, dy = rng.uniform(-a["translation_fraction"], a["translation_fraction"], 2) * 256 if rng.random() < probability else (0, 0)
            theta = np.deg2rad(angle)
            matrix = np.array([[np.cos(theta) * sx, -np.sin(theta) * sy], [np.sin(theta) * sx, np.cos(theta) * sy]])
            translation = np.array([127.5, 127.5]) - matrix @ np.array([127.5, 127.5]) + [dx, dy]
            affine = np.column_stack((matrix, translation))
            tracks = original_tracks @ matrix.T + translation
            valid = original_valid & (tracks >= 0).all(-1) & (tracks <= 255).all(-1)
            keep = np.flatnonzero(valid[0] & valid[1:].any(0))
            if len(keep):
                break
        frames = np.stack([cv2.warpAffine(frame, affine, (256, 256), flags=cv2.INTER_LINEAR) for frame in original_frames])
        selected2 = rng.choice(keep, n, replace=len(keep) < n)
        tracks, valid = tracks[:, selected2], valid[:, selected2]
        if rng.random() < probability:
            sigma = rng.uniform(.1, 2)
            frames = np.stack([cv2.GaussianBlur(f, (3, 3), sigma) for f in frames])
        if rng.random() < probability:
            for _ in range(int(rng.integers(1, a["block_count"] + 1))):
                h, w = rng.integers(a["block_side"][0], a["block_side"][1] + 1, 2)
                y, x = rng.integers(0, 256 - h), rng.integers(0, 256 - w)
                frames[:, y:y+h, x:x+w] = 0
        if rng.random() < probability:
            for _ in range(int(rng.integers(1, a["block_count"] + 1))):
                h, w = rng.integers(a["block_side"][0], a["block_side"][1] + 1, 2)
                y, x, yy, xx = rng.integers(0, 256 - max(h, w), 4)
                saved = frames[:, y:y+h, x:x+w].copy()
                frames[:, y:y+h, x:x+w] = frames[:, yy:yy+h, xx:xx+w]
                frames[:, yy:yy+h, xx:xx+w] = saved
        if rng.random() < probability:
            count = int(rng.uniform(0, a["blackout_fraction"]) * target)
            frames[rng.choice(target, count, replace=False)] = 0
        frames = frames.astype(np.float32) / 255
        if rng.random() < probability:
            frames = np.clip(frames * rng.uniform(.7, 1.3) + rng.uniform(-.1, .1), 0, 1)
        if rng.random() < probability:
            frames = np.clip(frames + rng.normal(0, a["noise_std"], frames.shape).astype(np.float32), 0, 1)
        return frames[:, None], tracks.astype(np.float32), valid
