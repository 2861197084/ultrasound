"""Synthetic CAMUS 独立物理读取；clean/artifact 只作外部测试。"""
from pathlib import Path
import json
import re
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt, map_coordinates
from data import sha256 as file_sha


class SyntheticCAMUS:
    """按物理坐标重采样，五个连续 36 点层，保留原始时间长度。"""

    def __init__(self, root, variant, size=256):
        if variant not in ("clean", "artifact") or size < 2:
            raise ValueError("Expected clean/artifact and image size >= 2")
        self.root, self.variant, self.size = Path(root).resolve(), variant, size
        manifest = self.root / "manifest.json"
        self.manifest_sha256 = file_sha(manifest)
        source = json.loads(manifest.read_text())
        if not source["complete"]:
            raise ValueError("Synthetic CAMUS download is incomplete")
        groups = {"clean": {}, "artifact": {}}
        for entry in source["files"]:
            match = re.fullmatch(r"(patient\d{3})(_with_artifacts)?\.mat", entry["name"])
            if match is None:
                raise ValueError(f"Unexpected MAT filename: {entry['name']}")
            kind = "artifact" if match[2] else "clean"
            if match[1] in groups[kind]:
                raise ValueError(f"Duplicate case: {entry['name']}")
            groups[kind][match[1]] = dict(entry, id=match[1])
        if not groups["clean"] or groups["clean"].keys() != groups["artifact"].keys():
            raise ValueError("Clean and artifact cases must pair exactly")
        self.records = [groups[variant][sid] for sid in sorted(groups[variant])]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.root / record["name"]
        if path.stat().st_size != record["bytes"] or file_sha(path) != record["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        bmode = loadmat(path, simplify_cells=True)["bmode"]
        frames, mesh = np.asarray(bmode["imgs"], float), np.asarray(bmode["meshes"], float)
        if frames.ndim != 3 or frames.shape[-1] < 2 or mesh.shape != (180, 3, frames.shape[-1]):
            raise ValueError(f"Unexpected image or mesh layout: {path}")
        if not np.isfinite(mesh).all() or np.any(mesh[:, 1] != 0):
            raise ValueError(f"Expected finite two-dimensional x/z mesh: {path}")
        length = frames.shape[-1]
        ed, es = int(bmode["id_ED"]) - 1, int(bmode["id_ES"]) - 1
        if ed != 0 or not 0 < es < length - 1:
            raise ValueError(f"Expected initial ED, subsequent ES and post-ES frames: {path}")
        x, z = (np.asarray(bmode["grid"][key], float) for key in ("x", "z"))
        if x.shape != (frames.shape[1],) or z.shape != (frames.shape[0],):
            raise ValueError(f"Grid and image dimensions disagree: {path}")
        for axis in (x, z):
            if (len(axis) < 2 or not np.isfinite(axis).all() or not (np.diff(axis) > 0).all()
                    or not np.allclose(np.diff(axis), axis[1] - axis[0], rtol=0, atol=1e-12)):
                raise ValueError(f"Expected uniform increasing Cartesian axes: {path}")
        lower, upper = np.array([x[0], z[0]]), np.array([x[-1], z[-1]])
        side = float((upper - lower).max())
        origin, spacing = (lower + upper - side) / 2, side / (self.size - 1)
        yy, xx = np.mgrid[:self.size, :self.size]
        physical = np.stack((xx, yy), axis=-1) * spacing + origin
        support = ((physical >= lower - 1e-12) & (physical <= upper + 1e-12)).all(-1)
        coordinates = np.stack(((physical[..., 1] - z[0]) / (z[1] - z[0]),
                                (physical[..., 0] - x[0]) / (x[1] - x[0])))
        images = np.empty((length, self.size, self.size), np.uint8)
        replacements, clipped = [], 0
        for t in range(length):
            frame = frames[..., t]
            invalid = ~np.isfinite(frame)
            if invalid.all():
                raise ValueError(f"Frame {t} contains no finite pixels: {path}")
            finite = frame[~invalid]
            if finite.min() < -1e-12 or finite.max() > 1 + 1e-12:
                raise ValueError(f"Intensity outside normalized [0,1] range: {path}")
            clipped += int(((finite < 0) | (finite > 1)).sum())
            if invalid.any():
                nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
                frame = frame.copy()
                frame[invalid] = frame[nearest[0][invalid], nearest[1][invalid]]
                replacements.append(dict(frame_index=t, row_column=np.argwhere(invalid).tolist()))
            sampled = map_coordinates(np.clip(frame, 0, 1), coordinates, order=1, mode="nearest")
            images[t] = np.where(support, np.rint(sampled * 255), 0).astype(np.uint8)
        points_m = mesh[:, [0, 2], :].transpose(2, 0, 1)
        valid = ((points_m >= lower) & (points_m <= upper)).all(-1)
        transform = np.array([[spacing * 1000, 0, origin[0] * 1000],
                              [0, spacing * 1000, origin[1] * 1000], [0, 0, 1]])
        preprocessing = dict(source_file=str(path), source_sha256=record["sha256"],
            manifest_sha256=self.manifest_sha256, variant=self.variant,
            native_image_shape=list(frames.shape), native_extent_m=[lower.tolist(), upper.tolist()],
            image_size=self.size, origin_m=origin.tolist(), spacing_m=spacing, side_m=side,
            image_support="native_cartesian_rectangle_with_square_zero_padding",
            interpolation="bilinear_in_physical_coordinates",
            nonfinite_policy="nearest_finite_spatial_pixel_per_frame", nonfinite_pixels=replacements,
            nonfinite_pixel_count=sum(len(r["row_column"]) for r in replacements),
            rounding_clipped_pixel_count=clipped, intensity_policy="clip_0_1_then_round_255",
            query_frame_index=ed, es_index=es, ed2_index=None, fps=None,
            time_axis="normalized_frame_index_0_1_not_seconds",
            point_layout="five_contiguous_layers_of_36_points; coordinates_x_z_in_metres")
        return dict(id=record["id"], exam_id=record["id"], images=images, reference_m=points_m,
            points_px=((points_m - origin) / spacing).astype(np.float32), valid=valid,
            layers=np.repeat(np.arange(5), 36), es_index=es, side_m=side, origin_m=origin,
            pixel_to_mm=transform, time=np.linspace(0, 1, length), preprocessing=preprocessing)
