"""按来源登记样本、校验复用条件并冻结多源清单。"""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy

from maskecho.data.multisource.cache import (
    ANNOTATED_POLICY,
    BASE_SOURCES,
    ENDPOINT_POLICY,
)
from maskecho.data.multisource.camus import camus_annotated, camus_endpoints
from maskecho.data.multisource.cardiacudc import cardiac_annotated, cardiac_endpoints
from maskecho.data.multisource.dataset import ANNOTATED_SCHEMA, ENDPOINT_SCHEMA
from maskecho.data.multisource.echonet import echonet_annotated, echonet_endpoints
from maskecho.data.multisource.hmcqu import prepare_hmcqu
from maskecho.data.multisource.segrwma import prepare_segrwma
from maskecho.data.multisource.synthetic import prepare_synthetic
from maskecho.utils.experiment import sha256, write_json


def extend_source_manifest(args, previous):
    """新数据根引用旧五来源缓存，保留病例分组、变体、原划分和来源元数据。"""
    if (
        args.output.resolve() == args.reuse_root.resolve()
        or previous["schema"] != ANNOTATED_SCHEMA
        or previous["policy"] != ANNOTATED_POLICY
        or set(previous["sources"]) != BASE_SOURCES
    ):
        raise ValueError(
            "HMC-QU requires a separate output and the complete five-source annotated reuse root"
        )
    manifest = deepcopy(previous)
    manifest.pop("image_audit", None)
    for record in manifest["records"]:
        for key in ("training_file", "cache_reused_from"):
            if key in record:
                record[key] = os.path.relpath(args.reuse_root / record[key], args.output)
    for source in manifest["sources"].values():
        if "source_mapping_file" in source:
            source["source_mapping_file"] = os.path.relpath(
                args.reuse_root / source["source_mapping_file"], args.output
            )
    manifest["reused_manifest"] = dict(
        path=os.path.relpath(args.reuse_root / "manifest.json", args.output),
        sha256=sha256(args.reuse_root / "manifest.json"),
        fingerprint=previous["fingerprint"],
    )
    return manifest


def _fingerprint(manifest):
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_manifest(root):
    """复用或扩展来源之前先核对清单，避免把不一致的缓存重新认证。"""
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("fingerprint") != _fingerprint(manifest):
        raise ValueError(f"Multisource manifest fingerprint mismatch: {root}")
    return manifest


def save_manifest(output, manifest):
    manifest["fingerprint"] = _fingerprint(manifest)
    write_json(output / "manifest.json", manifest)


def register_samples(output, manifest, source, records, provenance, annotated):
    """只清理本次新写入且支持不足的样本，绝不删除被其他清单引用的缓存。"""
    accepted, rejected = [], []
    threshold = manifest["policy"]["minimum_mask_sector_coverage"]
    for record in records:
        if min(record["mask_sector_coverage"]) >= threshold:
            accepted.append(record)
            continue
        reason = dict(id=record["id"], coverage=record["mask_sector_coverage"])
        if annotated:
            reason["reason"] = "insufficient_image_support"
        rejected.append(reason)
        if "cache_reused_from" not in record:
            path = output / record["training_file"]
            if not path.resolve().is_relative_to(output.resolve()):
                raise ValueError(f"Training cache outside the new output: {path}")
            path.unlink()
    rejected_ids = {r["id"] for r in rejected}
    for row in provenance.get("audit", []):
        if row["id"] in rejected_ids:
            row["excluded_reason"] = "insufficient_image_support"
            if not annotated:
                row.pop("training_file", None)
                row.pop("sha256", None)
    provenance["insufficient_image_support"] = rejected
    if annotated:
        provenance.update(
            accepted_records=len(accepted),
            accepted_sampling_groups=len({r["sampling_group"] for r in accepted}),
            accepted_annotations=sum(r["masks"] for r in accepted),
        )
        manifest.pop("image_audit", None)
    manifest["records"].extend(accepted)
    manifest["records"].sort(key=lambda r: r["id"])
    manifest["sources"][source] = provenance
    save_manifest(output, manifest)
    print(f"{source}: records={len(accepted)}, fingerprint={manifest['fingerprint']}", flush=True)


def prepare_source(args):
    """同一来源按端点或优先标注帧策略取样。两种清单不能混用。"""
    endpoint_readers = {
        "echonet_dynamic": echonet_endpoints,
        "camus": camus_endpoints,
        "cardiacudc": cardiac_endpoints,
    }
    annotated_readers = {
        "echonet_dynamic": echonet_annotated,
        "camus": camus_annotated,
        "cardiacudc": cardiac_annotated,
        "synthetic_camus": prepare_synthetic,
        "segrwma": prepare_segrwma,
        "hmcqu": prepare_hmcqu,
    }
    if args.sampling not in ("endpoints", "annotated"):
        raise ValueError("Unknown source sampling policy")
    annotated = args.sampling == "annotated"
    if annotated != (args.reuse_root is not None):
        raise ValueError("Only annotated sampling requires --reuse-root")
    readers = annotated_readers if annotated else endpoint_readers
    if args.source not in readers:
        raise ValueError(f"Unsupported source {args.source} for sampling policy {args.sampling}")
    if annotated:
        if args.output.resolve() == args.reuse_root.resolve():
            raise ValueError("Reused caches and new annotated output must be separate")
        previous = load_manifest(args.reuse_root)
        if args.source != "hmcqu" and (
            previous["schema"] != ENDPOINT_SCHEMA or previous["policy"] != ENDPOINT_POLICY
        ):
            raise ValueError("Annotated sources require the endpoint cache as their input")
    schema, policy = (ANNOTATED_SCHEMA, ANNOTATED_POLICY) if annotated else (ENDPOINT_SCHEMA, ENDPOINT_POLICY)
    path = args.output / "manifest.json"
    if path.exists():
        manifest = load_manifest(args.output)
    elif args.source == "hmcqu":
        manifest = extend_source_manifest(args, previous)
    else:
        manifest = dict(schema=schema, policy=policy, records=[], sources={})
    if manifest["schema"] != schema or manifest["policy"] != policy or args.source in manifest["sources"]:
        raise ValueError("Source already prepared or preparation policy differs")
    if args.source == "hmcqu":
        reuse = manifest.get("reused_manifest", {})
        if reuse.get("sha256") != sha256(args.reuse_root / "manifest.json"):
            raise ValueError("HMC-QU requires the same verified five-source input")
    args.output.mkdir(parents=True, exist_ok=True)
    prepare = readers[args.source]
    if annotated:
        records, provenance = prepare(args, previous)
    else:
        records, provenance = prepare(args.raw, args.output, args.workers)
    register_samples(args.output, manifest, args.source, records, provenance, annotated)
