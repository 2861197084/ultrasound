"""冻结 CAMUS 训练清单，准备和重新读取时均核对原始划分与仿真来源。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from maskecho.data.multisource.cache import ENDPOINT_POLICY
from maskecho.data.multisource.camus import HOLDOUT, camus_cohort, camus_endpoints
from maskecho.utils.experiment import sha256, write_json

SCHEMA = "camus_manual_endpoints"


def _fingerprint(manifest):
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _coverage(values):
    if len(values) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Expected finite image coverage for both manual endpoints")
    return min(values) >= ENDPOINT_POLICY["minimum_mask_sector_coverage"]


def validate_cohort(root, manifest):
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("policy") != ENDPOINT_POLICY
        or set(manifest.get("sources", {})) != {"camus"}
    ):
        raise ValueError("Mask pretraining requires a CAMUS-only endpoint manifest")
    source = manifest["sources"]["camus"]
    if source["source_isolation_sha256"] != sha256(HOLDOUT):
        raise ValueError("CAMUS holdout mapping changed after preparation")
    selected, excluded, _ = camus_cohort(Path(source["raw_root"]))
    if excluded != source["excluded"]:
        raise ValueError("CAMUS exclusion list differs from the official split and holdout")
    remaining = {f"camus_{patient}" for patient in selected}
    for row in source["insufficient_image_support"]:
        if row["id"] not in remaining or _coverage(row["coverage"]):
            raise ValueError("Invalid CAMUS image coverage exclusion")
        remaining.remove(row["id"])
    if not manifest["records"]:
        raise ValueError("No CAMUS patients passed image coverage checks")
    for record in manifest["records"]:
        identifier = record["id"]
        path = Path("training/camus") / (identifier + ".npz")
        if (
            identifier not in remaining
            or identifier != "camus_" + record["source_patient"]
            or record["dataset_id"] != "camus"
            or record["original_split"] != "train"
            or record["split"] != "train"
            or record["mask_semantics"] != "myocardium"
            or record["masks"] != 2
            or set(record["phase_order"]) != {"ED", "ES"}
            or not _coverage(record["mask_sector_coverage"])
            or record["training_file"] != str(path)
            or not (root / path).resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Invalid, duplicate or held-out CAMUS patient: {identifier}")
        remaining.remove(identifier)
    if remaining:
        raise ValueError(f"Unaccounted CAMUS training patients: {len(remaining)}")


def load_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("fingerprint") != _fingerprint(manifest):
        raise ValueError(f"CAMUS manifest fingerprint mismatch: {root}")
    validate_cohort(root, manifest)
    return manifest


def save_manifest(output, manifest):
    manifest["fingerprint"] = _fingerprint(manifest)
    write_json(output / "manifest.json", manifest)


def prepare_camus(raw, output, workers):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"CAMUS output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    records, source = camus_endpoints(raw, output, workers)
    accepted, rejected = [], []
    for record in records:
        if _coverage(record["mask_sector_coverage"]):
            accepted.append(record)
        else:
            rejected.append(dict(id=record["id"], coverage=record["mask_sector_coverage"]))
    source.update(raw_root=str(raw.resolve()), insufficient_image_support=rejected)
    manifest = dict(schema=SCHEMA, policy=ENDPOINT_POLICY, records=accepted, sources={"camus": source})
    validate_cohort(output, manifest)
    for row in rejected:
        (output / "training/camus" / (row["id"] + ".npz")).unlink()
    save_manifest(output, manifest)
    print(f"CAMUS: eligible={len(records)}, accepted={len(accepted)}, insufficient_support={len(rejected)}")
