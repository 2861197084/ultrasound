"""读取单层模型配置引用，保留检查点所需的扁平参数。"""

from __future__ import annotations

import json

from maskecho.utils.experiment import ROOT


def load_training_config(path):
    """相对配置文件定位模型参数。相同参数只能在一处声明。"""
    path = ROOT / path
    cfg = json.loads(path.read_text())
    reference = cfg.pop("model_config", None)
    if reference is None:
        return cfg
    model = json.loads((path.parent / reference).read_text())
    conflicts = model.keys() & cfg.keys()
    if conflicts or "model_config" in model:
        raise ValueError(f"Conflicting or nested model configuration: {sorted(conflicts)}")
    return {**cfg, **model}


def add_motion_fit_arguments(sub):
    sub.add_argument("--motion-fit", choices=("smooth", "texture"), help="仅平滑或联合短时纹理校正")
    sub.add_argument("--motion-anchor", type=float, help="网络位移约束权重")
    sub.add_argument("--motion-temporal", type=float, help="加速度正则权重")
    sub.add_argument("--motion-spatial", type=float, help="速度的空间平滑权重")
    sub.add_argument("--motion-velocity-curvature", type=float, help="速度的空间二阶差分权重，保留仿射运动")
    sub.add_argument(
        "--motion-refit-scale",
        nargs="?",
        const="before",
        choices=("before", "after", "regional"),
        help="用图像残差重估幅度。默认在局部拟合前，after 在拟合后，regional 在拟合后逐邻域估计",
    )
    sub.add_argument("--motion-local-fit", choices=("mean", "affine"), help="在首帧邻域拟合平移或仿射运动")
    sub.add_argument("--motion-static-fraction", type=float, help="从匹配纹理中减去时间均值的比例，0 至 1")
    sub.add_argument("--motion-static-compensated", action="store_true", help="先剔除随组织运动的纹理")
    sub.add_argument("--motion-bending", type=float, help="累计位移的拉普拉斯平方惩罚权重")
    sub.add_argument(
        "--motion-grid-scale", type=int, choices=(1, 2), default=1, help="纹理校正的网格加密倍数"
    )
    sub.add_argument(
        "--motion-zero-start",
        action="store_true",
        help="纹理校正从零位移开始，锚点权重为零时不使用网络预测",
    )

    sub.add_argument("--motion-passes", type=int, default=1, help="每层纹理匹配迭代次数的倍数")
    sub.add_argument("--motion-lags", type=int, nargs="+", help="匹配的帧间隔，默认 1 2 4")


def parse_motion_fit(args):
    from maskecho.geometry.speckle import motion_fit_config

    return motion_fit_config(
        args.motion_fit,
        args.motion_anchor,
        args.motion_temporal,
        args.motion_spatial,
        zero_start=args.motion_zero_start,
        grid_scale=args.motion_grid_scale,
        bending=args.motion_bending,
        velocity_curvature=args.motion_velocity_curvature,
        refit_scale=True if args.motion_refit_scale == "before" else args.motion_refit_scale or False,
        local_fit=args.motion_local_fit,
        static_fraction=args.motion_static_fraction,
        static_compensated=args.motion_static_compensated,
        passes=args.motion_passes,
        lags=args.motion_lags,
    )
