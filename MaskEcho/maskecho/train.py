"""训练整周期追踪器、预训练模型、分割器或帧对原型。"""

from __future__ import annotations

import argparse

from maskecho.utils.config import add_motion_fit_arguments, load_training_config
from maskecho.utils.progress import add_progress_arguments


def add_runtime(parser, default_config=None):
    parser.add_argument("--config", default=default_config, required=default_config is None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true", help="恢复完整优化器和随机状态")


def add_motion_arguments(parser):
    add_progress_arguments(parser)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--data-root", help="已冻结的数据目录。EchoNet 纯图像组指定原始 ZIP 所在目录")
    parser.add_argument("--gpu-memory-fraction", type=float, help="仅限制本进程分配器，不改变批量或模型")
    parser.add_argument("--lora-learning-rate", type=float)
    parser.add_argument("--head-learning-rate", type=float)
    parser.add_argument(
        "--refinement-steps",
        type=int,
        choices=(1, 2, 3),
        help="共享参数的局部匹配细化次数，每次按更新位移重新取样",
    )
    parser.add_argument(
        "--refinement-features",
        choices=("stride8", "stride4_residual"),
        help="第二次细化可叠加零初始化的stride4局部特征残差",
    )
    parser.add_argument(
        "--refinement-context",
        choices=("ed", "ed_adjacent"),
        help="第二次细化的ED参照，或额外沿初步轨迹读取前后邻帧相关性",
    )
    parser.add_argument(
        "--refinement-matching",
        choices=("point", "deformed_patch"),
        help="中心匹配，或在两次细化中加入随预测位移场形变的九点邻域匹配",
    )
    parser.add_argument(
        "--refinement-resampling",
        choices=("updated", "initial"),
        help="每步按新位移重新匹配，或两次更新复用初始粗位移处的图像匹配信息",
    )


def add_temporal_arguments(parser, *, pretraining=False):
    parser.add_argument("--data-seed", type=int, help="队列与样本顺序的随机种子，独立于模型初始化")
    parser.add_argument("--variant", choices=("P0", "P1") if pretraining else ("P0", "P1", "P2", "P3", "P4"))
    parser.add_argument(
        "--temporal-head",
        choices=("none", "patch_correlation")
        if pretraining
        else ("none", "bidirectional_gru", "patch_correlation"),
        help="patch_correlation 沿初步轨迹比较首帧与邻帧纹理",
    )
    parser.add_argument(
        "--temporal-sampling",
        choices=("fixed", "trajectory"),
        help="时序特征读取固定ED坐标或停止坐标梯度的运动提议位置",
    )
    parser.add_argument("--patch-pyramid", action="store_true", help="先粗搜 ±12 px，再重新定位细搜 ±6 px")
    parser.add_argument("--patch-smoothing", action="store_true", help="仅在有纹理证据的相邻节点间平滑修正量")
    parser.add_argument(
        "--train-frame-batch", type=int, help="同一视频内并行编码与匹配的帧数，不改变每次更新的视频数"
    )


def add_cycle_arguments(parser):
    parser.add_argument("--wall-arc-weight", type=float, help="从心肌区域估计相对弧长的沿壁软约束权重")
    add_temporal_arguments(parser)
    parser.add_argument(
        "--train-exams",
        type=int,
        help="学习曲线对照。按训练折分层取 N 次检查，每轮更新次数保持为全训练集视频数",
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--warm-start", help="整周期新阶段：加载完整轮次检查点权重，重置优化器并延续样本顺序"
    )
    initialization.add_argument(
        "--pretrained-checkpoint", help="加载已完成预训练的权重，重置优化器与样本随机流"
    )
    parser.add_argument("--epochs", type=int, help="本次训练阶段的轮数，每轮按完整训练集视频数更新")
    parser.add_argument(
        "--learning-rate-schedule",
        choices=("cosine", "validation_plateau"),
        help="整周期训练的学习率日程；固定预算比较使用 cosine",
    )
    parser.add_argument(
        "--synthetic-correspondence-weight",
        type=float,
        help="已知合成形变的对应监督权重；0为关闭，推理结构不变",
    )
    parser.add_argument(
        "--synthetic-correspondence-mode",
        choices=("features", "final", "stages"),
        help="监督局部特征、最终位移，或粗预测和全部细化阶段；默认features",
    )
    parser.add_argument(
        "--paired-warp",
        choices=("none", "random", "interior_random", "tangent"),
        help="五张心肌标注的续训对照，默认关闭。普通、内部随机、内部沿壁形变",
    )
    parser.add_argument("--paired-warp-weight", type=float, help="双向扰动位移差损失的固定权重")
    parser.add_argument(
        "--temporal-deformation-weight", type=float, help="整周期心肌形变时间加速度损失权重；0为关闭"
    )
    parser.add_argument(
        "--temporal-deformation-mode",
        choices=("strain", "coordinates"),
        help="心肌内材料边相对长度，或相同节点的视野归一化坐标平滑对照",
    )
    parser.add_argument(
        "--training-image-range",
        choices=("full_cycle", "ed_es"),
        help="整周期协议中的训练图像访问对照；验证始终保留完整周期",
    )
    parser.add_argument("--pairwise-aux-weight", type=float, help="帧对分支辅助目标，主辅损失按1+w归一化")
    parser.add_argument(
        "--image-adjacent-weight",
        type=float,
        help="整周期图像目标中相邻帧LNCC的比例，剩余权重用于ED到各帧LNCC",
    )
    parser.add_argument(
        "--endpoint-geometry-weight",
        type=float,
        help="五张mask几何目标中原ES/ED2均值的权重，剩余权重用于两中点；总权重为1",
    )
    parser.add_argument("--temporal-learning-rate", type=float, help="可选独立时序头学习率")
    parser.add_argument("--correction-device", choices=("cpu",), help="P2几何损失或P3/P4校准独立在CPU计算")
    parser.add_argument(
        "--calibration-mode",
        choices=(
            "independent",
            "block_diagonal",
            "joint",
            "cardiac_basis",
            "anchor_interpolation",
            "anchor_only",
        ),
        help="P3/P4求解方式；anchor_only只校准标注帧，anchor_interpolation向其余帧传播校正",
    )
    parser.add_argument(
        "--calibration-cg-steps", type=int, help="P3/P4每次CG求解的迭代上限，收敛容差保持配置值"
    )
    parser.add_argument("--constraint-weight", type=float, help="P2约束目标的整体权重")
    parser.add_argument("--distillation-weight", type=float, help="P3/P4校准轨迹学习目标的整体权重")
    parser.add_argument(
        "--distillation-scope",
        choices=("sector", "myocardial_neighborhood"),
        help="P3/P4蒸馏作用范围；心肌邻域沿用原扇区分母",
    )
    parser.add_argument("--temporal-constraint-weight", type=float, help="P2/P3/P4相邻帧图像对应约束的权重")
    parser.add_argument("--remove-component", choices=("structure", "region", "boundary"))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cycle = commands.add_parser("cycle", help="整周期稀疏 mask 训练与续训")
    add_runtime(cycle, "configs/training/cycle5.json")
    add_motion_arguments(cycle)
    add_cycle_arguments(cycle)
    fusion = commands.add_parser("fusion", help="用同一训练折的五张区域拟合冻结网络和纹理解的融合系数")
    fusion.add_argument("--checkpoint", required=True)
    fusion.add_argument("--run-dir", required=True)
    fusion.add_argument("--device", default="cuda:0")
    fusion.add_argument("--ridge", type=float, default=0.05)
    fusion.add_argument(
        "--texture-only", action="store_true", help="只校正纹理解，不在最终融合时再次加入原网络位移"
    )
    add_progress_arguments(fusion)
    add_motion_fit_arguments(fusion)
    pretrain = commands.add_parser("pretrain", help="CAMUS 心肌区域预训练或单来源纯图像预训练")
    add_runtime(pretrain)
    add_motion_arguments(pretrain)
    add_temporal_arguments(pretrain, pretraining=True)
    pretrain.add_argument(
        "--image-source", choices=("echonet", "echoxflow"), help="只从训练集取底图，使用已知合成运动"
    )
    pretrain.add_argument(
        "--image-videos", type=int, help="固定随机顺序取前 N 段，每段一张图。省略时使用全部训练视频"
    )
    pretrain.set_defaults(warm_start=None, pretrained_checkpoint=None)
    pairs = commands.add_parser("pairs", help="指定非整周期帧对配置进行原型训练")
    add_runtime(pairs)
    add_motion_arguments(pairs)
    pairs.add_argument("--train-exams", type=int)
    pairs.add_argument("--train-correction", action=argparse.BooleanOptionalAction, default=None)

    geometry = commands.add_parser("segmentation", help="训练独立心肌分割器")
    add_runtime(geometry, "configs/training/segmentation_unet.json")
    add_progress_arguments(geometry)
    geometry.add_argument("--data-root", help="按已冻结的区域标注清单读取帧")
    geometry.add_argument("--run-dir")
    geometry.add_argument("--epochs", type=int)
    geometry.add_argument("--seed", type=int)
    return parser


def motion_config(args):
    cfg = load_training_config(args.config)
    pretraining = cfg.pop("pretraining", None)
    image_pretraining = cfg.pop("image_pretraining", None)
    if args.command == "pretrain" and args.image_source:
        if not image_pretraining:
            raise ValueError("Image pretraining requires an image_pretraining configuration section")
        cfg["heldout_data_root"] = cfg["data_root"]
        cfg.update(image_pretraining)
        cfg.update(
            image_source=args.image_source,
            image_videos=args.image_videos,
            sources=[args.image_source],
            data_root=cfg.pop("data_roots")[args.image_source],
        )
    elif args.command == "pretrain":
        if args.image_videos is not None:
            raise ValueError("--image-videos requires --image-source")
        if pretraining is None:
            raise ValueError("CAMUS pretraining requires a pretraining configuration section")
        cfg.update(pretraining)
    if args.command == "cycle" and not cfg.get("sequence_mode"):
        raise ValueError("Cycle training requires a sequence_mode config")
    if args.command != "cycle" and (
        cfg.get("paired_warp", "none") != "none" or cfg.get("paired_warp_weight", 0.0)
    ):
        raise ValueError("Paired warp requires whole-cycle target training")
    if args.command == "cycle" and args.learning_rate_schedule is not None:
        cfg["learning_rate_schedule"] = args.learning_rate_schedule
        if args.learning_rate_schedule == "cosine":
            cfg.pop("validation_schedule", None)
        elif "validation_schedule" not in cfg:
            raise ValueError("validation_plateau requires validation_schedule settings")
    for key in (
        "seed",
        "data_seed",
        "train_exams",
        "train_correction",
        "epochs",
        "lora_learning_rate",
        "head_learning_rate",
        "refinement_steps",
        "refinement_features",
        "refinement_context",
        "refinement_matching",
        "refinement_resampling",
        "synthetic_correspondence_weight",
        "data_root",
        "synthetic_correspondence_mode",
        "paired_warp",
        "paired_warp_weight",
        "temporal_deformation_weight",
        "temporal_deformation_mode",
    ):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    component = getattr(args, "remove_component", None)
    variant = getattr(args, "variant", None) or cfg.get("variant", "P0")
    cfg["run_dir"] = args.run_dir or cfg["run_dir"].format(
        seed=cfg["seed"],
        variant=variant.lower(),
        ablation=f"_without_{component}" if component else "",
        image_source=cfg.get("image_source"),
        image_videos=cfg.get("image_videos") or "all",
    )
    return cfg


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "fusion":
        from maskecho.training.fusion import run_fusion

        return run_fusion(args)
    if args.command == "segmentation":
        from maskecho.training.segmentation import run_segmentation

        return run_segmentation(args)
    cfg = motion_config(args)
    if args.command == "pretrain":
        from maskecho.training.pretraining import run_pretraining

        return run_pretraining(cfg, args)
    if args.command == "cycle":
        from maskecho.training.sequence import run_sequence

        return run_sequence(cfg, args)
    from maskecho.training.pairwise import run_pairwise

    return run_pairwise(cfg, args)


if __name__ == "__main__":
    main()
