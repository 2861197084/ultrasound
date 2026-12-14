"""按检查汇总轨迹、验证成对可比性并计算重采样区间。"""

from __future__ import annotations

import numpy as np


def aggregate_videos(videos, *, bootstrap_replicates=0, seed=0):
    """视频→检查→总体；不让视频多的检查或点多的病例得到额外权重。"""
    if not videos or len({v["id"] for v in videos}) != len(videos):
        raise ValueError("Expected nonempty, distinct video results")
    strata = sorted(videos[0]["strata"])
    if any(sorted(v["strata"]) != strata for v in videos):
        raise ValueError("Inconsistent metric strata")
    exams = {}
    for exam in sorted({v["exam_id"] for v in videos}):
        members = [v for v in videos if v["exam_id"] == exam]
        exams[exam] = {}
        for name in strata:
            available = [v["strata"][name] for v in members if v["strata"][name] is not None]
            exams[exam][name] = (
                {
                    key: float(np.mean([r[key] for r in available]))
                    for key in available[0]
                    if key != "positions"
                }
                if available
                else None
            )
    summary = {}
    for name in strata:
        available = [r[name] for r in exams.values() if r[name] is not None]
        summary[name] = (
            {key: float(np.mean([r[key] for r in available])) for key in available[0]} if available else None
        )
    result = dict(
        summary=summary, per_exam=exams, videos=videos, video_count=len(videos), exam_count=len(exams)
    )
    if bootstrap_replicates:
        intervals, counts = {}, {}
        for name in strata:
            available = [r[name] for r in exams.values() if r[name] is not None]
            counts[name] = len(available)
            if not available:
                intervals[name] = None
                continue
            keys = list(summary[name])
            values = np.array([[row[key] for key in keys] for row in available])
            sampled = np.random.default_rng(seed).integers(
                len(values), size=(bootstrap_replicates, len(values))
            )
            bounds = np.quantile(values[sampled].mean(axis=1), [0.025, 0.975], axis=0)
            intervals[name] = {key: bounds[:, index].tolist() for index, key in enumerate(keys)}
        result.update(
            ci95=intervals,
            bootstrap=dict(
                unit="examination",
                replicates=bootstrap_replicates,
                seed=seed,
                interval="percentile 95%",
                available_exams=counts,
            ),
        )
    for block in ("deformation", "directional"):
        if any(block in video for video in videos):
            if not all(block in video for video in videos):
                raise ValueError(f"{block} metrics must be present for all videos")
            rows = [
                {
                    **{
                        key: value
                        for key, value in video.items()
                        if key not in ("deformation", "directional")
                    },
                    "strata": video[block],
                }
                for video in videos
            ]
            result[block] = aggregate_videos(rows, bootstrap_replicates=bootstrap_replicates, seed=seed)
    return result


def _require_three_masks(video):
    masks = np.asarray(video["mask_frame_indices"])
    if masks.shape != (3,) or masks.dtype.kind not in "iu" or masks[0] != 0 or not (np.diff(masks) > 0).all():
        raise ValueError(
            "Label-position and factorial comparisons require exactly three distinct masks beginning at ED"
        )


def _validate_comparison(left, right, label_position_comparison=False, label_budget_comparison=False):
    if label_position_comparison and label_budget_comparison:
        raise ValueError("Choose either a fixed-budget label-position or a label-budget comparison")
    changed_labels = label_position_comparison or label_budget_comparison
    left_ids, right_ids = ({v["id"]: v for v in result["videos"]} for result in (left, right))
    if (
        left_ids.keys() != right_ids.keys()
        or len(left_ids) != len(left["videos"])
        or len(right_ids) != len(right["videos"])
    ):
        raise ValueError("Paired statistics require identical distinct videos")
    for key, a in left_ids.items():
        b = right_ids[key]
        if a["exam_id"] != b["exam_id"] or a["reference_frames"] != b["reference_frames"]:
            raise ValueError("Paired statistics require identical exams and reference frames")
        if label_position_comparison:
            _require_three_masks(a)
            _require_three_masks(b)
        elif label_budget_comparison:
            masks = [np.asarray(video["mask_frame_indices"]) for video in (a, b)]
            if any(
                m.ndim != 1
                or m.dtype.kind not in "iu"
                or len(m) not in (3, 5)
                or m[0] != 0
                or not (np.diff(m) > 0).all()
                for m in masks
            ):
                raise ValueError("Label-budget comparison requires fixed three- and five-mask sets")
            small, large = sorted(masks, key=len)
            if len(small) != 3 or len(large) != 5 or not np.isin(small, large).all():
                raise ValueError("Five-mask comparison must retain all three original label positions")
        elif a["mask_frame_indices"] != b["mask_frame_indices"]:
            raise ValueError(
                "Paired statistics require identical label positions; enable the appropriate label comparison explicitly"
            )
        for field in (
            "phase_frame_indices",
            "physical_side_mm",
            "evaluation_identity",
            "common_unlabeled_frame_indices",
            "deformation_support",
        ):
            if changed_labels and field != "deformation_support" and (field not in a or field not in b):
                raise ValueError(
                    f"Label comparison requires {field}; re-evaluate with a common unlabeled set"
                )
            # 旧结果没有新增指纹时保留原普通配对接口；显式选帧比较必须有完整身份。
            if field in a and field in b and a[field] != b[field]:
                raise ValueError(f"Paired statistics require identical {field}")
        # 方向分解另排除了切线不可用的位置。即使两组视频、时间戳与点数相同，也需核对这些位置。
        if "directional_support" in a or "directional_support" in b:
            if "directional_support" not in a or "directional_support" not in b:
                raise ValueError("Missing directional_support in paired results")
            supports = [
                {
                    k: v
                    for k, v in row["directional_support"].items()
                    if not (changed_labels and k.startswith("unlabeled/"))
                }
                for row in (a, b)
            ]
            if supports[0] != supports[1]:
                raise ValueError("Paired statistics require identical directional_support")
        if changed_labels:
            for video in (a, b):
                identity = video["evaluation_identity"]
                if (
                    not isinstance(identity, dict)
                    or not {"reference_sha256", "physical_grid_sha256", "video_frames"} <= identity.keys()
                ):
                    raise ValueError("Label-position comparison requires complete evaluation_identity")
            common = a["common_unlabeled_frame_indices"]
            if np.isin(common, a["mask_frame_indices"] + b["mask_frame_indices"]).any():
                raise ValueError("Common unlabeled frames overlap a compared label position")
    exams = sorted(left["per_exam"])
    if exams != sorted(right["per_exam"]):
        raise ValueError("Paired statistics require identical exams")
    if left["summary"].keys() != right["summary"].keys():
        raise ValueError("Paired statistics require identical metric strata")
    if changed_labels and not any(name.startswith("common_unlabeled/") for name in left["summary"]):
        raise ValueError("Label comparison requires common_unlabeled metrics")
    return exams


def paired_intervals(
    left, right, seed=0, replicates=5000, *, label_position_comparison=False, label_budget_comparison=False
):
    """检查配对bootstrap，right-left；标注位置/数量比较使用共同未标注帧。"""
    exams = _validate_comparison(left, right, label_position_comparison, label_budget_comparison)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(exams), size=(replicates, len(exams)))
    results, skipped = {}, {}
    for name in left["summary"]:
        if (label_position_comparison or label_budget_comparison) and name.startswith("unlabeled/"):
            skipped[name] = (
                "Configuration-specific unlabeled positions are not paired; use common_unlabeled instead."
            )
            continue
        pairs = [(left["per_exam"][e][name], right["per_exam"][e][name]) for e in exams]
        if any(a is None or b is None for a, b in pairs):
            results[name] = None
            continue
        results[name] = {}
        for metric in left["summary"][name]:
            difference = np.array([b[metric] - a[metric] for a, b in pairs])
            bootstrap = difference[sampled].mean(1)
            results[name][metric] = dict(
                difference=float(difference.mean()), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist()
            )
    result = dict(
        direction="right_minus_left", exams=len(exams), seed=seed, replicates=replicates, strata=results
    )
    if "directional" in left and "directional" in right:
        result["directional"] = paired_intervals(
            left["directional"],
            right["directional"],
            seed,
            replicates,
            label_position_comparison=label_position_comparison,
            label_budget_comparison=label_budget_comparison,
        )
    if label_position_comparison:
        result.update(label_position_comparison=True, skipped_strata=skipped)
    if label_budget_comparison:
        result.update(label_budget_comparison=True, skipped_strata=skipped)
    return result


def factorial_interaction(
    mask_off_time_off, mask_on_time_off, mask_off_time_on, mask_on_time_on, seed=0, replicates=5000
):
    """检查内先算(E11−E01)−(E10−E00)，再bootstrap；只报告EPE交互项。"""
    conditions = (mask_off_time_off, mask_on_time_off, mask_off_time_on, mask_on_time_on)
    for result in conditions:
        for video in result["videos"]:
            _require_three_masks(video)
        exams = _validate_comparison(mask_off_time_off, result)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(exams), size=(replicates, len(exams)))
    strata = {}
    for name in mask_off_time_off["summary"]:
        values = [[result["per_exam"][exam][name] for result in conditions] for exam in exams]
        if any(value is None for row in values for value in row):
            strata[name] = None
            continue
        if any("epe_mm" not in value for row in values for value in row):
            raise ValueError("Factorial interaction requires epe_mm in each stratum")
        errors = np.array([[value["epe_mm"] for value in row] for row in values])
        difference = (errors[:, 3] - errors[:, 2]) - (errors[:, 1] - errors[:, 0])
        bootstrap = difference[sampled].mean(1)
        strata[name] = dict(
            epe_mm=dict(
                difference=float(difference.mean()), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist()
            )
        )
    return dict(
        direction="(mask_on_time_on - mask_off_time_on) - (mask_on_time_off - mask_off_time_off)",
        interpretation="negative_means_the_mask_effect_on_EPE_is_more_favorable_with_time_links",
        exams=len(exams),
        seed=seed,
        replicates=replicates,
        strata=strata,
    )
