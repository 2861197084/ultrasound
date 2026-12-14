# MaskEcho 稀疏心肌标注下的整周期点追踪

给定心尖四腔切面视频和第一次舒张末期的一组心肌起点，预测到下次舒张末期的逐帧坐标。训练只在指定帧使用二值心肌区域（mask），推理无需真实 mask。研究问题与评测依据见[研究设计](research_plan.md)，已有对照见[报告索引](#实验报告索引)。

## 从哪里读代码

从 [MaskEchoTracker](maskecho/models/tracker.py) 看一次推理。输入为 `uint8[T,1,448,448]` 图像、`float[N,2]` 起点、`bool[448,448]` 成像扇区和时间戳。DINOv2 与局部 CNN 提取特征，先预测起始帧到各帧的粗位移，再在当前估计附近反复匹配。每帧输出 29×29 的位移网格，按起点双线性插值得到 `points[T,N,2]`。坐标顺序为 `(x,y)`，首帧严格保留起点。

| 想了解或修改什么 | 代码入口 |
| --- | --- |
| 数据如何选帧，点参考是否隔离 | [时相](maskecho/data/phases.py)、[EchoXFlow 转换](maskecho/data/echoxflow.py)、[训练与参考读取器](maskecho/data/datasets.py)、[多源转换](maskecho/data/multisource/) |
| 运动如何估计 | [骨干与 LoRA](maskecho/models/backbone.py)、[粗匹配](maskecho/models/matching.py)、[细化与可靠性聚合](maskecho/models/refinement.py)、[可选时序头](maskecho/models/temporal.py) |
| 坐标、边界和校准如何处理 | [物理坐标](maskecho/geometry/coordinates.py)、[网格插值](maskecho/geometry/grid.py)、[轮廓观测](maskecho/geometry/observations.py)、[轨迹约束](maskecho/geometry/trajectory.py) |
| 怎样生成训练信号 | [合成对应与双向扰动](maskecho/augmentation/)、[各项损失](maskecho/losses/)、[单次更新](maskecho/training/step.py) |
| 怎样训练、选模和恢复 | [整周期](maskecho/training/sequence.py)、[多源预训练](maskecho/training/pretraining.py)、[参数约束](maskecho/training/settings.py)、[断点](maskecho/training/checkpoints.py)、[源码快照](maskecho/utils/experiment.py) |
| 怎样计分与定位误差 | [整周期推理](maskecho/evaluation/cycle.py)、[指标](maskecho/evaluation/metrics.py)、[配对统计](maskecho/evaluation/statistics.py)、[机制诊断](maskecho/diagnostics/) |

四个命令入口分别是 [prepare](maskecho/prepare.py)、[train](maskecho/train.py)、[evaluate](maskecho/evaluate.py) 和 [diagnose](maskecho/diagnose.py)。每个子命令支持 `--help`。配置分为[数据协议](configs/data/)、[模型结构](configs/model/)和[训练方案](configs/training/)。训练配置中的 `model_config` 相对该文件解析，参数只声明一次。`pretraining` 段只在预训练阶段覆盖对应参数。

## 准备环境与数据

以下命令在 `MaskEcho/` 执行。使用 Python 3.11。已有环境可略过安装。训练环境包含数据依赖，单独转换 EchoXFlow 也可用仅安装 [requirements-data.txt](requirements-data.txt) 的环境。

```bash
uv venv --python python3.11 .venv-train
uv pip install --index-strategy unsafe-best-match --python .venv-train/bin/python -r requirements-train.txt
py=.venv-train/bin/python
"$py" -B -m unittest discover -s tests
```

按[骨干配置](configs/model/tracker.json)放置 [DINOv2 固定源码](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) 与 `dinov2_vitb14_pretrain.pth`。检查[五张标注协议](configs/data/echoxflow_a4c_cycle5.json)的 `raw_root` 指向[公共原始数据](../data/echoxflow/README_zh.md)。正式运行按[协作规则](../AGENTS.md)选择设备与 tmux 窗口。

```bash
cycle=data/echoxflow/cycle5
"$py" -B -m maskecho.prepare echoxflow --config configs/data/echoxflow_a4c_cycle5.json --output "$cycle"
```

- 使用[官方患者划分](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/blob/7a36922880061791519a8f01553c15cad5df564f/README.md#splits)的 0–2 折训练、3 折验证、4 折测试。由完整轮廓面积曲线和相邻 QRS 确定 ED₁、ES、ED₂。五张方案另取收缩和舒张时间中点最近的有效标注，等距取较早者。
- `training/` 只有视频、固定标注和时间几何信息。`evaluation/` 单独保存五层点参考。`phase_indices.json` 标出三个时相，真正参与监督的帧看 `mask_frame_indices`。需要单独导出时运行 `maskecho.prepare phases --data-root "$cycle"`。
- 新建缓存用未占用的目录。已有完整缓存可跳过转换，令 `cycle=data/echoxflow_a4c_cycle5_pair` 使用五张标注的冻结数据。只有清单和审计文件的目录无法训练。不同协议各用独立目录。

## 整周期训练与验证

[默认配置](configs/training/cycle5.json)使用 P0、三次共享细化和可靠性聚合。图像项使用非起始帧，区域和边界项只用有标注的目标帧，各自按帧数归一化。按验证集整周期中层平均位置误差最低选 `best.pt`。

```bash
run=runs/cycle5/p0_seed0
"$py" -B -u -m maskecho.train cycle --data-root "$cycle" --run-dir "$run" --seed 0 --device cuda:0
"$py" -B -m maskecho.evaluate cycle --checkpoint "$run/best.pt" \
  --split validation --complete-metrics --output-dir "$run/eval_validation" --device cuda:0
```

| 目的 | 参数与约束 |
| --- | --- |
| 中断恢复 | 原命令加 `--resume`。核对配置、源码、输入与初始化，从 `last.pt` 恢复优化器、调度、采样和随机状态 |
| 另起续训阶段 | 使用新 `--run-dir` 和 `--warm-start "$run/last.pt"`，延续完整轮次后的样本顺序，重建优化器。可指定 `--epochs 10 --lora-learning-rate 1e-5 --head-learning-rate 3e-5` |
| 双向扰动 | 先用 `maskecho.diagnose paired-warp --checkpoint "$run/last.pt" --output-dir "$run/calibration"` 在训练划分标定。续训时指定 `--paired-warp random`、`interior_random` 或 `tangent`，用 `--paired-warp-weight` 传入 `diagnostics.json` 的共同权重。无扰动组省略两项 |
| 时序与几何 | `--variant P1` 引入时序头，P2 直接加入几何约束，P3/P4 学习校准后的轨迹。诊断入口包括 `temporal`、`aggregation`、`mechanism` 和 `analytic` |
| 辅助模型 | `train segmentation` 训练分割器。`train pairs`、`evaluate pairs` 和 `diagnose pairs` 服务早期帧对原型，需独立的帧对配置与几何缓存 |

主指标为去掉起始帧后、检查等权的心肌中层点欧氏误差（毫米）。`proposal` 是正常预测，`identity` 固定起点。`--complete-metrics` 另报沿壁和垂直方向分量、局部形变及检查级区间。使用真实 mask 的校准诊断单列。

- `--compare` 指向另一份评测 JSON，差值取当前减对照。跨标注预算或位置时两边都用 `--common-label-roots` 列出全部数据根，排除标注并集，配对时加 `--label-budget-comparison` 或 `--label-position-comparison`。
- `evaluate benchmark` 独立计时。`evaluate synthetic --variant clean` 或 `artifact` 分别使用仿真数据，均需 `--checkpoint` 和 `--output-dir`。独立外测须先排查训练病例重叠。

## 多源预训练

用训练环境执行 `maskecho.prepare multisource`，按来源逐次指定 `--source`、`--raw`、`--output`。不同标注语义分别处理，保留原始病例划分与来源映射。

1. `--sampling endpoints` 处理 `echonet_dynamic`、`camus`、`cardiacudc`。准备 CAMUS 前在输出根放置与原始目录匹配的 [source_isolation.json](data/multidata_a4c/source_isolation.json)。
2. `--sampling annotated --reuse-root <端点缓存>` 在新目录准备上述三源及 `synthetic_camus`、`segrwma`。需要 HMC-QU 时另建目录，指定 `--source hmcqu --reuse-root <五源缓存>` 并沿用 `annotated`。前置缓存仍被引用，需保留。
3. 对五源、六源缓存分别执行 `maskecho.prepare audit --output <缓存> --echoxflow-root "$cycle"`。在[多源配置](configs/training/multisource_reliability.json)中核对数据根、预训练根、`heldout_data_root` 和 `validation_data_root`，后两者须对应审计队列。
4. 用 `train pretrain --config <配置> --run-dir <预训练目录>` 运行预训练。再用 `train cycle --config <配置> --pretrained-checkpoint <权重>` 在新目录微调。固定预算用 `final.pt`，验证选模用 `best.pt`。

## 历史复现

以对应运行的 `run.json`、`source/`、数据指纹与 `selection.json` 为准，按原目录结构使用当时的命令。重构前的五张标注代码基线为 `6d20550`。旧清单中的格式编号与缓存路径保留原意。历史报告列出当时产物，部分早期权重和逐帧预测已不在本地。

## 实验报告索引

各报告链接对应的原始指标、配置和运行记录。多种子或多配置对照以主运行的报告为入口。

| 主题 | 报告 |
| --- | --- |
| 沿壁点追踪 | [五帧标注与双向纹理扰动对照](runs/cycle5_pair_seed0/experiment_report.md) |
| 辅助数据 | [HMC-QU 三组](runs/hmcqu_all_sources_seed0/experiment_report.md) · [五来源与可靠性聚合](runs/multidata_a4c_v3_seed0/experiment_report.md) · [三来源](runs/multidata_three_sources_seed0/experiment_report.md) · [优先取标注帧](runs/multidata_a4c_v2_seed0/experiment_report.md) · [端点取样](runs/multidata_cycle5_seed0/experiment_report.md) |
| 三张与五张 | [固定预算与细化训练](runs/cycle5_p0_refine2_native_warm_seed0/experiment_report.md) · [三张原生续训](runs/cycle3_p0_refine2_native_warm_seed0/experiment_report.md) · [五张起点](runs/cycle5_p0_seed0/experiment_report.md) · [五张续训](runs/cycle5_p0_refine2_warm_seed0/experiment_report.md) |
| 续训前的基础阶段 | [三张两次细化](runs/cycle3_p0_refine2_native_seed0/experiment_report.md) · [五张两次细化](runs/cycle5_p0_refine2_native_seed0/experiment_report.md) · [形变邻域](runs/cycle5_p0_refine2_deformed_patch_native_seed0/experiment_report.md) · [端点加权](runs/cycle5_p0_refine2_native_ep075_seed0/experiment_report.md) |
| 对应与细化 | [候选排序](runs/cycle5_correspondence_diagnostic_seed0/experiment_report.md) · [重匹配与三次细化](runs/cycle5_p0_refine2_initial_native_warm_seed0/experiment_report.md) · [形变邻域](runs/cycle5_p0_refine2_deformed_patch_native_warm_seed0/experiment_report.md) |
| 五张下的几何与时间 | [校准学习](runs/cycle5_p4_refine2_native_interp_t0_warm_seed0/experiment_report.md) · [锚点插值](runs/cycle5_p4_warm_interp_t0_refine2_seed0/experiment_report.md) · [锚点诊断](runs/cycle5_anchor_diagnostic_seed0/experiment_report.md) · [权重分配](runs/cycle5_p0_refine2_native_ep075_warm_seed0/experiment_report.md) · [梯度诊断](runs/cycle5_native_diagnostics_seed0/experiment_report.md) · [平衡诊断](runs/cycle5_native_balance_diagnostic_seed0/experiment_report.md) |
| 其他监督信号 | [合成特征](runs/cycle5_p0_refine2_synthetic_correspondence_native_warm_seed0/experiment_report.md) · [监督位置](runs/cycle5_p0_refine2_synth_final_matched_warm_seed0/experiment_report.md) · [形变时间连续性](runs/cycle5_p0_refine2_temporal_strain_warm_seed0/experiment_report.md) |

### 三张标注与早期诊断

| 三张标注及早期诊断 | 报告 |
| --- | --- |
| 基础及选帧 | [P0 多种子](runs/cycle3_p0_seed0/experiment_report.md) · [取帧位置和图像范围](runs/cycle3_p0_systolemid_full_seed0/experiment_report.md) |
| 时序 | [P1](runs/cycle3_p1_seed0/experiment_report.md) · [帧对辅助](runs/cycle3_p1_pair_aux_seed0/experiment_report.md) · [续训与时序采样](runs/cycle3_p0_extend_seed0/experiment_report.md) · [时间连接](runs/cycle3_p1_seed0/calibration_time_ablation/experiment_report.md) |
| 细化 | [两次细化](runs/cycle3_p0_refine2_warm_seed0/experiment_report.md) · [细尺度](runs/cycle3_p0_refine2_fine_warm_seed0/experiment_report.md) · [相邻帧](runs/cycle3_p0_refine2_adjmatch_warm_seed0/experiment_report.md) |
| P2–P4 | [直接约束](runs/cycle3_p2_no_gru_seed0/experiment_report.md) · [强度匹配](runs/cycle3_p2_warm_scaled_t0_refine2_seed0/experiment_report.md) · [分块和联合求解](runs/cycle3_p4_no_gru_seed0/experiment_report.md) · [锚点传播](runs/cycle3_p4_warm_interp_t0_refine2_seed0/experiment_report.md) · [固定提议四格](runs/cycle3_p0_seed0/calibration_factorial_initial/experiment_report.md) |
| P3 独立求解 | [逐帧](runs/cycle3_p3_warm_independent_t0_refine2_seed0/experiment_report.md) · [强度匹配](runs/cycle3_p3_warm_independent_scaled_t0_refine2_seed0/experiment_report.md) · [仅锚点](runs/cycle3_p3_warm_anchor_only_t0_refine2_seed0/experiment_report.md) |

### 合成形变

[合成形变与边界校正](runs/correction_diagnostic/experiment_report.md) · [CG 求解精度](runs/correction_repair_cg128/experiment_report.md)
