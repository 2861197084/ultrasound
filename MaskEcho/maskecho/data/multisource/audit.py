"""比对多源影像与保留的验证、测试队列，冻结隔离证据。"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from maskecho.data.multisource.cache import BASE_SOURCES
from maskecho.data.multisource.dataset import FIELDS, resize_planes
from maskecho.data.multisource.manifest import load_manifest, save_manifest
from maskecho.utils.experiment import sha256


def audit_images(args):
    """核查所有缓存字段和已选真实帧的跨来源/目标保留集影像重复。"""
    from collections import Counter

    from scipy.fft import dctn

    manifest = load_manifest(args.output)
    required = set(manifest["sources"])
    if required not in (BASE_SOURCES, BASE_SOURCES | {"hmcqu"}):
        raise ValueError("Image audit requires the original five prepared sources, optionally with HMC-QU")
    target = json.loads((args.echoxflow_root / "manifest.json").read_text())
    heldout = [r for r in target["records"] if r["split"] in ("validation", "test")]
    jobs = [(r, args.output, r["dataset_id"]) for r in manifest["records"]]
    jobs += [(r, args.echoxflow_root, "echoxflow_" + r["split"]) for r in heldout]
    # 分来源建索引，避免同一cine内部相邻真实帧成为重复候选。
    jobs.sort(key=lambda item: (item[2], item[0]["id"]))

    def inspect(job):
        record, root, source = job
        file = root / record["training_file"]
        if source in required and sha256(file) != record["sha256"]:
            raise ValueError(f"Training cache checksum changed: {record['id']}")
        with np.load(file, allow_pickle=False) as cache:
            images = cache["images"]
            if source in required:
                if set(cache.files) != FIELDS:
                    raise ValueError(f"Forbidden or missing cache fields: {record['id']}")
                masks, positions, sector = cache["masks"], cache["mask_frame_indices"], cache["sector_mask"]
                if (
                    not 2 <= len(masks) <= len(images) <= 16
                    or len(positions) != len(masks)
                    or positions[0] != 0
                    or positions[-1] != len(images) - 1
                    or not (np.diff(positions) > 0).all()
                    or images.dtype != np.uint8
                    or masks.dtype != bool
                    or not (np.diff(cache["raw_frame_indices"]) > 0).all()
                    or not (np.diff(cache["timestamps"]) > 0).all()
                    or cache["boundary_valid_masks"].shape != (len(masks), *sector.shape)
                    or any(not m.any() or (m[0] & sector).sum() / m.sum() < 0.95 for m in masks)
                ):
                    raise ValueError(f"Invalid sparse annotation contract: {record['id']}")
            raw_indices = cache["raw_frame_indices"].copy()
        small = resize_planes(images[:, 0], 64)
        coarse = resize_planes(images[:, 0], 32).astype(np.float32)
        coefficients = dctn(coarse, axes=(-2, -1), norm="ortho")[:, :8, :8].reshape(len(coarse), -1)
        signs = coefficients[:, 1:] > np.median(coefficients[:, 1:], axis=1)[:, None]
        hashes = [int.from_bytes(np.packbits(row).tobytes(), "big") for row in signs]
        return record, source, raw_indices, small, hashes

    indices = {}
    signatures, thumbnails, metadata = [], [], []
    exact_index, matches = {}, {}
    counts = Counter()
    shifts = (0, 13, 26, 39, 52)
    seen_records, current_source, pending = 0, None, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record, source, raw_indices, small, hashes in pool.map(inspect, jobs):
            if source != current_source:
                for item, signature, digest in pending:
                    exact_index.setdefault(digest, []).append(item)
                    for shift in shifts:
                        indices.setdefault((shift, (signature >> shift) & 8191), []).append(item)
                pending = []
                current_source = source
            seen_records += 1
            counts[source] += len(small)
            if source in required:
                record["selected_image_sha256_64px"] = hashlib.sha256(small.tobytes()).hexdigest()
            for frame, thumbnail, signature in zip(raw_indices, small, hashes):
                digest = hashlib.sha256(thumbnail.tobytes()).hexdigest()
                candidates = set(exact_index.get(digest, []))
                for shift in shifts:
                    candidates.update(indices.get((shift, (signature >> shift) & 8191), []))
                for other in candidates:
                    other_source, other_id, other_frame = metadata[other]
                    if other_source == source or (
                        other_source.startswith("echoxflow_") and source.startswith("echoxflow_")
                    ):
                        continue
                    if (signature ^ signatures[other]).bit_count() > 4:
                        continue
                    a, b = thumbnail.astype(np.float32).ravel(), thumbnails[other].astype(np.float32).ravel()
                    ac, bc = a - a.mean(), b - b.mean()
                    denominator = float(np.linalg.norm(ac) * np.linalg.norm(bc))
                    correlation = float(ac @ bc / denominator) if denominator else 0.0
                    mae = float(np.abs(a - b).mean())
                    if correlation >= 0.995 and mae <= 2.0:
                        key = (other_id, record["id"])
                        result = matches.setdefault(
                            key,
                            dict(
                                left_source=other_source,
                                left_id=other_id,
                                right_source=source,
                                right_id=record["id"],
                                frame_matches=[],
                            ),
                        )
                        result["frame_matches"].append(
                            dict(
                                left_frame=int(other_frame),
                                right_frame=int(frame),
                                correlation=correlation,
                                mean_absolute_8bit_difference=mae,
                                exact_64px_pixels=digest in exact_index and other in exact_index[digest],
                            )
                        )
                item = len(signatures)
                signatures.append(signature)
                thumbnails.append(thumbnail)
                metadata.append((source, record["id"], int(frame)))
                pending.append((item, signature, digest))
            if seen_records % 500 == 0:
                print(
                    f"Image/cache audit {seen_records}/{len(jobs)}, frame candidates confirmed={sum(len(v['frame_matches']) for v in matches.values())}",
                    flush=True,
                )
    confirmed = list(matches.values())
    manifest["image_audit"] = dict(
        passed=not confirmed,
        cache_records_checked=len(manifest["records"]),
        echoxflow_manifest_fingerprint=target["fingerprint"],
        echoxflow_heldout_records=len(heldout),
        inspected_real_frames=dict(counts),
        matches=confirmed,
        method="All selected real frames; square grayscale64 exact pixel check and DCT63 pHash Hamming<=4 shortlist; confirm correlation>=0.995 and 8bit MAE<=2; no target labels read",
        cross_source_identity_mapping="98 CAMUS/Synthetic source relationships recorded separately; not treated as identical image acquisitions",
    )
    save_manifest(args.output, manifest)
    print(
        f"Image/cache audit: {len(manifest['records'])} pretraining caches, {len(heldout)} EchoXFlow heldout videos, {len(confirmed)} matching video pairs; fingerprint={manifest['fingerprint']}",
        flush=True,
    )
    if confirmed:
        raise ValueError(
            "Potential cross-source or EchoXFlow heldout image duplicates require review before training"
        )
