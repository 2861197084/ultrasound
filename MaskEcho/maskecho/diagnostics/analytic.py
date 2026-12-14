"""解析形变下检查边界几何校正与数值求解器。"""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from maskecho.geometry.boundaries import mask_geometry
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import bilinear_sample, control_coordinates, track_points
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    source_files,
    write_json,
)


class AnalyticMotion:
    """解析二维材料映射；capped / clipped 的观测截断边不是材料边界。"""

    def __init__(self, case, time, cfg):
        self.case, self.time, self.cfg = case, time, cfg
        self.size = cfg["image_size"]
        self.center = (self.size - 1) / 2
        self.inner, self.outer = cfg["inner_radius_px"], cfg["outer_radius_px"]
        self.matrix, self.shift = np.eye(2), np.zeros(2)
        if case in ("rotation", "capped"):
            angle = (np.pi if case == "rotation" else np.pi / 6) * time
            self.matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        elif case == "shortening_shear":
            self.matrix = np.array([[1 - 0.15 * time, 0.10 * time], [0.0, 1 - 0.25 * time]])
        elif case == "clipped":
            self.shift = np.array([12.0, -5.0]) * time
        elif case not in ("static", "wall_thickening"):
            raise ValueError(case)

    def map(self, points):
        p = np.asarray(points) - self.center
        if self.case == "wall_thickening":
            radius_squared = (p * p).sum(axis=-1, keepdims=True)
            return self.center + p * (1 + self.time * (-0.4 + 0.3 * radius_squared / self.outer**2))
        return self.center + p @ self.matrix.T + self.shift

    def normal(self, source):
        p = np.asarray(source) - self.center
        # 径向映射仍以径向为法向；仿射变换用逆转置作用于法向。
        normal = p @ np.linalg.inv(self.matrix)
        return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)

    def visible(self, points, margin=0.0):
        points = np.asarray(points)
        inside = ((points >= margin) & (points <= self.size - 1 - margin)).all(axis=-1)
        if self.case == "capped":
            p = points - self.center
            # 顶部为 0°，保留 ±120° 的 U 形壁；两条径向封口仅是观测截断。
            angle = np.abs(np.arctan2(p[..., 0], -p[..., 1]))
            radius = np.maximum(np.linalg.norm(p, axis=-1), 1e-12)
            inside &= angle < 2 * np.pi / 3 - margin / radius
        elif self.case == "clipped":
            inside &= points[..., 0] < 270 - margin
        return inside

    def mask(self):
        y, x = np.mgrid[: self.size, : self.size]
        points = np.stack((x, y), axis=-1)
        if self.case == "wall_thickening":
            radius = np.linalg.norm(points - self.center, axis=-1)
            low = self.inner * (1 + self.time * (-0.4 + 0.3 * (self.inner / self.outer) ** 2))
            high = self.outer * (1 + self.time * (-0.4 + 0.3))
            ring = (radius >= low) & (radius <= high)
        else:
            original = (points - self.center - self.shift) @ np.linalg.inv(self.matrix).T
            radius = np.linalg.norm(original, axis=-1)
            ring = (radius >= self.inner) & (radius <= self.outer)
        return ring & self.visible(points)

    def valid_region(self):
        y, x = np.mgrid[: self.size, : self.size]
        visible = self.visible(np.stack((x, y), axis=-1))
        return distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1] > 3


def diagnostic_points(motion, cfg):
    start = AnalyticMotion(motion.case, 0.0, cfg)
    shape = mask_geometry(start.mask(), max_points=cfg["boundary_points"])
    boundary = shape["boundary"].astype(np.float64)
    source_valid = shape["valid"] & start.visible(boundary, margin=3)
    target_valid = motion.valid_region()
    truth = motion.map(boundary)
    eval_valid = source_valid & motion.visible(truth, margin=3)
    radii = np.linspace(motion.inner + 2, motion.outer - 2, 7)
    angles = np.linspace(0, 2 * np.pi, 192, endpoint=False)
    p = np.stack((np.cos(angles), np.sin(angles)), axis=1)[None] * radii[:, None, None]
    interior = p.reshape(-1, 2) + motion.center
    keep = start.visible(interior, margin=3) & motion.visible(motion.map(interior), margin=3)
    return shape, boundary, source_valid, target_valid, eval_valid, interior[keep]


def fold_fraction(grid, source_mask, size):
    dense = F.interpolate(grid[None], size=(size, size), mode="bilinear", align_corners=True)[0]
    dy, dx = torch.gradient(dense, dim=(1, 2))
    determinant = (1 + dx[0]) * (1 + dy[1]) - dy[0] * dx[1]
    return float((determinant[torch.as_tensor(source_mask)] <= 0).double().mean())


def measurements(grid, motion, boundary, eval_valid, interior, target_distance, source_mask):
    query = torch.from_numpy(boundary)
    predicted = track_points(grid, query, motion.size).detach().numpy()
    error = predicted - motion.map(boundary)
    normal = motion.normal(boundary)
    tangent = np.stack((-normal[:, 1], normal[:, 0]), axis=-1)
    internal = track_points(grid, torch.from_numpy(interior), motion.size).detach().numpy()
    residual = bilinear_sample(target_distance[None], torch.from_numpy(predicted))[:, 0].numpy()
    values = dict(
        boundary_epe_px=float(np.linalg.norm(error[eval_valid], axis=-1).mean()),
        normal_error_px=float(np.abs((error * normal).sum(-1)[eval_valid]).mean()),
        tangential_error_px=float(np.abs((error * tangent).sum(-1)[eval_valid]).mean()),
        interior_epe_px=float(np.linalg.norm(internal - motion.map(interior), axis=-1).mean()),
        residual_rms_px=float(np.sqrt(np.mean(residual[eval_valid] ** 2))),
        folding_fraction=fold_fraction(grid, source_mask, motion.size),
        predicted_outside_fraction=float((~motion.visible(predicted[eval_valid])).mean()),
    )
    return values


def plot_results(rows, examples, ambiguity, run):
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["font.family"] = font.get_name()
    keys = [
        ("boundary_epe_px", "边界点 EPE / px"),
        ("interior_epe_px", "壁内点 EPE / px"),
        ("normal_error_px", "边界法向误差 / px"),
        ("tangential_error_px", "边界切向误差 / px"),
        ("residual_rms_px", "边界残差 RMS / px"),
        ("folding_fraction", "心肌内折叠率"),
    ]
    selected = [row for row in rows if row["boundary_mode"] == "valid"]
    colors = {"none": "#888888", "normal": "#2171b5", "tangential": "#d95f02", "mixed": "#1b9e77"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (key, label) in zip(axes.flat, keys):
        extent = 0.01
        for mode, color in colors.items():
            subset = [r for r in selected if r["perturbation"] == mode]
            x = [r["before"][key] for r in subset]
            y = [r["after"][key] for r in subset]
            ax.scatter(x, y, color=color, alpha=0.65, s=22, label=mode)
            extent = max(extent, max(x + y))
        ax.plot([0, extent * 1.05], [0, extent * 1.05], "k--", linewidth=0.8)
        ax.set(xlabel="校正前", ylabel="校正后", title=label)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("固定默认参数：虚线下方表示该指标下降；保留无扰动与恶化案例")
    fig.tight_layout()
    fig.savefig(run / "metrics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(len(examples), 2, figsize=(10, 5 * len(examples)))
    for row, example in enumerate(examples):
        for col, key in enumerate(("initial", "corrected")):
            ax = axes[row, col]
            ax.imshow(example["target"], cmap="gray", vmin=0, vmax=1)
            points = example["interior"][::12]
            expected = example["motion"].map(points)
            predicted = track_points(example[key], torch.from_numpy(points)).numpy()
            ax.scatter(expected[:, 0], expected[:, 1], s=8, color="#31c7dc", label="材料参考")
            ax.quiver(
                expected[:, 0],
                expected[:, 1],
                predicted[:, 0] - expected[:, 0],
                predicted[:, 1] - expected[:, 1],
                color="#f47b41",
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.004,
                label="误差向量（真实比例）",
            )
            ax.set(
                xlim=(100, 345),
                ylim=(345, 100),
                title=example["name"] + (" · 校正前" if col == 0 else " · 校正后"),
            )
            ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "motion_components.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, item in zip(axes, ambiguity):
        ax.imshow(item["mask"], cmap="gray")
        source, truth, proposed = item["source"], item["truth"], item["predicted"]
        ax.scatter(source[:, 0], source[:, 1], c=np.arange(len(source)), cmap="hsv", s=32, marker="o")
        ax.scatter(truth[:, 0], truth[:, 1], c=np.arange(len(source)), cmap="hsv", s=45, marker="x")
        ax.scatter(proposed[:, 0], proposed[:, 1], facecolors="none", edgecolors="white", s=60)
        ax.set(
            xlim=(100, 345),
            ylim=(345, 100),
            title=f"{item['degrees']}° 真运动；静止提议校正后 EPE={item['epe']:.1f} px",
        )
    fig.suptitle("相同 mask 无法决定组织点身份：圆点为起点，叉号为旋转参考，白圈为校正结果")
    fig.tight_layout()
    fig.savefig(run / "ambiguity.png", dpi=150)
    plt.close(fig)


def analytic_diagnostic(args):
    cfg = json.loads((ROOT / args.config).read_text())
    for key in ("cg_steps", "cg_rtol", "run_dir"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    run = ROOT / cfg["run_dir"]
    run.mkdir(parents=True, exist_ok=False)
    info = provenance(cfg, source_files())
    info["geometry_source"] = "解析形状栅格化 mask → EDT 有符号距离；亚像素源边界；无真实数据或训练"
    info["mapping"] = dict(
        shortening_shear="A(t)=[[1-.15t,.10t],[0,1-.25t]]",
        wall_thickening="p(t)=[1+t*(-.4+.3*||p||²/100²)]*p",
        capped="完整圆环旋转 30t 度，观测固定 ±120 度 U 形窗口",
        clipped="平移 (12t,-5t) px，观测固定 x<270 窗口",
    )
    save_run(run, info)
    corrector = GeometryCorrector(
        **{k: cfg[k] for k in ("gn_steps", "cg_steps", "cg_rtol", "lambda_s", "lambda_d", "max_update_px")}
    )
    template = torch.zeros(2, cfg["grid_size"], cfg["grid_size"], dtype=torch.float64)
    nodes = control_coordinates(template, cfg["image_size"]).numpy()
    rows, fields, examples = [], {}, []
    for case in cfg["cases"]:
        for time in cfg["times"][1:]:
            motion = AnalyticMotion(case, time, cfg)
            shape, boundary, valid, target_valid, eval_valid, interior = diagnostic_points(motion, cfg)
            target = motion.mask()
            sdf = torch.from_numpy(mask_geometry(target)["distance"].astype(np.float64))
            source = AnalyticMotion(case, 0.0, cfg).mask()
            base = motion.map(nodes) - nodes
            normal = motion.normal(nodes)
            tangent = np.stack((-normal[..., 1], normal[..., 0]), axis=-1)
            perturbations = [("none", 0.0)] + [
                (name, amplitude) for name in cfg["perturbations"] for amplitude in cfg["perturbation_px"]
            ]
            for perturbation, amplitude in perturbations:
                direction = {
                    "none": normal * 0,
                    "normal": normal,
                    "tangential": tangent,
                    "mixed": (normal + tangent) / np.sqrt(2),
                }[perturbation]
                initial = torch.from_numpy((base + amplitude * direction).transpose(2, 0, 1).copy())
                for boundary_mode in ["valid", "all"] if case in ("capped", "clipped") else ["valid"]:
                    result = corrector(
                        initial,
                        torch.from_numpy(boundary),
                        sdf,
                        torch.from_numpy(valid) if boundary_mode == "valid" else None,
                        torch.from_numpy(target_valid) if boundary_mode == "valid" else None,
                    )
                    before = measurements(initial, motion, boundary, eval_valid, interior, sdf, source)
                    after = measurements(
                        result.corrected, motion, boundary, eval_valid, interior, sdf, source
                    )
                    delta = result.corrected - initial
                    row = dict(
                        case=case,
                        time=time,
                        perturbation=perturbation,
                        amplitude_px=amplitude,
                        boundary_mode=boundary_mode,
                        before=before,
                        after=after,
                        solver=result.steps,
                        source_points=len(boundary),
                        source_valid_points=int(valid.sum()),
                        active_before=int(result.valid_before.sum()),
                        active_after=int(result.valid_after.sum()),
                        evaluation_boundary_points=int(eval_valid.sum()),
                        evaluation_interior_points=len(interior),
                        correction_rms_px=float(delta.square().sum(0).mean().sqrt()),
                        correction_max_px=float(delta.square().sum(0).sqrt().max()),
                    )
                    rows.append(row)
                    key = f"{case}_{time}_{perturbation}_{amplitude}_{boundary_mode}"
                    fields[key] = np.stack((initial.numpy(), result.corrected.numpy())).astype(np.float32)
                    if (
                        time == 1
                        and amplitude == 4
                        and boundary_mode == "valid"
                        and (case, perturbation)
                        in (("static", "normal"), ("static", "tangential"), ("wall_thickening", "mixed"))
                    ):
                        examples.append(
                            dict(
                                name=key,
                                initial=initial,
                                corrected=result.corrected,
                                interior=interior,
                                motion=motion,
                                target=target,
                            )
                        )
            print(json.dumps(dict(case=case, time=time, completed=len(rows))), flush=True)
    ambiguity, ambiguity_rows = [], []
    for time in cfg["times"][1:]:
        motion = AnalyticMotion("rotation", time, cfg)
        shape, boundary, valid, target_valid, eval_valid, interior = diagnostic_points(motion, cfg)
        sdf = torch.from_numpy(shape["distance"].astype(np.float64))
        for proposal in ("static", "true_rotation"):
            initial = (
                template.clone()
                if proposal == "static"
                else torch.from_numpy((motion.map(nodes) - nodes).transpose(2, 0, 1).copy())
            )
            result = corrector(initial, torch.from_numpy(boundary), sdf, torch.from_numpy(valid))
            after = measurements(result.corrected, motion, boundary, eval_valid, interior, sdf, motion.mask())
            ambiguity_rows.append(dict(time=time, proposal=proposal, after=after))
            if proposal == "static":
                selected = interior[np.linspace(0, len(interior) - 1, 12).astype(int)]
                ambiguity.append(
                    dict(
                        mask=motion.mask(),
                        source=selected,
                        truth=motion.map(selected),
                        predicted=track_points(result.corrected, torch.from_numpy(selected)).numpy(),
                        degrees=int(180 * time),
                        epe=after["interior_epe_px"],
                    )
                )
    valid_rows = [r for r in rows if r["boundary_mode"] == "valid"]
    failure_counts = {
        key: sum(r["after"][key] > r["before"][key] + 1e-4 for r in valid_rows)
        for key in ("boundary_epe_px", "interior_epe_px", "tangential_error_px", "folding_fraction")
    }
    summary = dict(
        cases=len(rows),
        valid_boundary_cases=len(valid_rows),
        failure_counts=failure_counts,
        solver_iteration_limits=sum(s["status"] == "iteration_limit" for r in rows for s in r["solver"]),
        maximum_folding_fraction=max(r["after"]["folding_fraction"] for r in rows),
        note="无扰动行单列表示误差；像素化几何也可牵引原本正确的场。所有未改善和 CG 达上限案例均保留。",
    )
    write_json(run / "metrics.json", dict(summary=summary, cases=rows, ambiguity=ambiguity_rows))
    with (run / "metrics.csv").open("w") as handle:
        flattened = []
        for r in rows:
            flat = {k: v for k, v in r.items() if k not in ("before", "after", "solver")}
            flat.update(
                {f"{when}_{key}": value for when in ("before", "after") for key, value in r[when].items()}
            )
            flattened.append(flat)
        writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    np.savez_compressed(run / "control_grids.npz", **fields)
    plot_results(rows, examples, ambiguity, run)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
