# MaskEcho 稀疏心肌标注下的整周期点追踪

给定二维心尖四腔切面（A4C）的完整心动周期，以及第一帧上的查询点，MaskEcho 预测每一帧的点坐标。训练时用少数帧的二值心肌区域（mask）约束运动，正常推理无需 mask。

- 研究动机、近期文献与验证方案见[论文选题与研究设计](research_plan.md)。
- 从[准备数据](#3-准备数据)开始复现，用[训练与恢复](#4-训练与恢复)和[独立评测](#5-独立评测)运行。具体实验见[报告索引](#8-实验报告索引)。

## 1. 模型与输入

[运动网络](maskecho/motion.py)用 DINOv2-B/14 加 LoRA 提取图像特征，局部 CNN 提供纹理。它先预测从起始帧到各目标帧的粗位移，再在当前估计附近匹配并细化。每帧输出一个 29×29 的共享位移网格，任意查询点通过双线性插值得到轨迹。起始帧严格保留输入坐标。

```mermaid
flowchart LR
    V[完整周期图像] --> E[DINOv2 与局部 CNN]
    E --> P[起始帧与目标帧匹配]
    P --> R[共享更新头反复细化]
    R --> G[逐帧位移网格]
    G --> Q[按起始查询点插值]
    Q --> T[逐帧轨迹]
    M[训练时的稀疏心肌标注] --> L[区域与边界损失]
    G --> L
```

- `MaskEchoTracker.forward` 接收 `uint8[T,1,448,448]` 视频、`float[N,2]` 起始查询点、`bool[448,448]` 成像扇区和时间戳。输出 `points` 为 `T×N×2` 的 `(x,y)` 坐标，按每段视频的成像几何换算为毫米。
- 基础 P0 逐帧匹配起始帧，完整周期均参与训练。v3 与 HMC-QU 配置使用 P0、三次共享细化和空间可靠性聚合，推理时不使用循环时序头或轮廓校准器。
- [训练损失](maskecho/train_sequence.py)在所有非起始帧计算局部图像相关、弯曲和越界项，仅在标注的目标帧计算区域和边界项。两部分各自按实际帧数归一化。[几何观测](maskecho/observations.py)排除人工基底封口和裁切边缘。不强制周期末回到原坐标。

## 2. 环境

命令均在 `MaskEcho/` 下执行。项目仅共享读取 [原始数据](../data/)，在本目录维护配置、依赖、派生数据和运行结果。已有环境可直接使用。新环境用 Python 3.11 分开安装数据与训练依赖。

```bash
uv venv --python python3.11 .venv-data
uv pip install --python .venv-data/bin/python -r requirements-data.txt
uv venv --python python3.11 .venv-train
uv pip install --index-strategy unsafe-best-match --python .venv-train/bin/python -r requirements-train.txt
```

训练需要 CUDA 和本地 [DINOv2 固定版本](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)。按[基础配置](configs/motion_cycle3.json)的 `backbone_repo` 和 `backbone_weights` 放置源码及 `dinov2_vitb14_pretrain.pth`。正式实验按[协作规则](../AGENTS.md)先创建独立 tmux 窗口，选用空闲 GPU。下文的 `cuda:0` 为进程可见设备编号。

## 3. 准备数据

[EchoXFlow 原始数据](../data/echoxflow/README_zh.md)使用版本 `d907c536cae16750b9e46f269a27befd4979ebdd`。[官方划分](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/blob/7a36922880061791519a8f01553c15cad5df564f/README.md#splits)按患者分组。共同周期选择 0–2 折训练、3 折验证、4 折测试，对应 157/58/63 段视频和 156/57/62 次检查。本地以检查为统计单位。

一次心跳从舒张末期 ED₁ 开始，经收缩末期 ES 到下一次舒张末期 ED₂。用完整软件轮廓的内膜面积曲线经三帧中值滤波取峰、谷，相邻心电 QRS 核对两个端点。具体容差、入选依据与排除原因见[准备代码](maskecho/prepare.py)和各数据根的 `audit.json`。中点取实际时间戳最近的有效标注帧，平局取较早者。

| 配置 | 每段固定用于训练的帧 |
| --- | --- |
| [A，三张](configs/echoxflow_a4c_cycle3.json) | ED₁、ES、ED₂ |
| [B，三张](configs/echoxflow_a4c_cycle3_systolemid.json) | ED₁、收缩中点、ES |
| [C，三张](configs/echoxflow_a4c_cycle3_diastolemid.json) | ED₁、ES、舒张中点 |
| [D，五张](configs/echoxflow_a4c_cycle5.json) | ED₁、收缩中点、ES、舒张中点、ED₂ |

三张或五张只计目标域运动训练的标注。时相信息、辅助预训练数据和验证选模用的点参考单独列示。[训练读取器](maskecho/dataset.py)只取 `training/` 的视频、固定 mask、帧号、时间及几何字段。五层软件轨迹单独放在 `evaluation/`，缺失参考不插值。`phase_indices.json` 始终保存三个时相，实际标注位置见 `mask_frame_indices`。

**先核对缓存内容。** 只有 `manifest.json` 和审计记录的目录不能用于训练。`prepare` 对同指纹目录走复用分支，不会补齐丢失的样本。新建数据时使用未占用的项目内目录，保留原清单和配置。下例用 Bash 和 jq 从五张配置生成临时配置，三张时替换输入配置及输出目录。

```bash
cycle=data/echoxflow_a4c_cycle5_new
prep_cfg=$(mktemp)
jq --arg dst "$cycle" '.output_dir = $dst' configs/echoxflow_a4c_cycle5.json > "$prep_cfg"
.venv-data/bin/python -B -m maskecho.prepare --config "$prep_cfg"
rm -f "$prep_cfg"
```

若默认输出目录尚不存在，可直接传 `--config configs/echoxflow_a4c_cycle5.json`，后续令 `cycle=data/echoxflow_a4c_cycle5`。若仓库位置改变，同步设置配置中的 `raw_root`。已有完整缓存应逐条核对清单的 `training_file` 和对应的 `evaluation/<id>.npz`。

## 4. 训练与恢复

以下为五张标注、两次细化的单数据源示例，沿用上一节的 `cycle`。配置名中的 `cycle3` 表示默认数据根，实际预算由 `--data-root` 对应清单决定。用新目录区分配置及种子。

```bash
run=runs/cycle5_refine2_seed0_new
.venv-train/bin/python -B -u -m maskecho.train_motion \
  --config configs/motion_cycle3.json --data-root "$cycle" --run-dir "$run" \
  --variant P0 --refinement-steps 2 --seed 0 --device cuda:0
```

默认 30 轮，按验证集整周期中层 EPE 最低选 `best.pt`。`run.json` 记录实际命令、配置、数据、骨干与源码指纹，`history.jsonl` 记录更新，`selection.json` 记录选模及实际预算。使用 `--progress auto|bar|log|off` 控制显示。常用训练方式如下。

| 目的 | 用法 |
| --- | --- |
| 中断恢复 | 同一命令加 `--resume`，需要原目录的 `last.pt`、匹配的源码、配置和数据，恢复优化器、调度、采样和随机状态 |
| 另起续训阶段 | 新 `--run-dir` 加 `--warm-start "$run/last.pt"`，要求父轮次完整，继承样本顺序并重建优化器。常用追加 `--epochs 10 --lora-learning-rate 1e-5 --head-learning-rate 3e-5` |
| 多源预训练后转入目标域 | 另用 `--pretrained-checkpoint`，校验预训练已完成并导入匹配权重，重建优化器和随机流，见第 6 节 |
| 比较选帧与标注预算 | 改用相应数据根，从共同公开初始化分别训练。B 可加 `--training-image-range ed_es` 仅截取训练图像前缀 |

跨种子对照用 `--seed 0`、`1`、`2` 分开运行。`data_seed=0` 固定数据顺序。历史报告中的权重路径记录当时的运行，恢复前另查对应文件是否留存。

### 4.1 同一目标帧的双向扰动

[成对形变](maskecho/paired_warp.py)只用于五帧标注的整周期 P0 续训。每次在同一局部区域生成方向相反的两张图，要求同一个起始点的两次预测之差符合人工位移。冻结的共同起点决定查询位置。推理时只用原模型。

1. 设 `study=runs/cycle5_pair_seed0`、`run=$study/common`。共同起点沿用第 4 节训练入口，将配置换为 `configs/motion_multidata_v3.json`，显式指定 `--data-root`、`--run-dir`、`--epochs 30 --learning-rate-schedule cosine`。该配置自带三次细化，不传 `--refinement-steps 2`、`--pretrain` 或任何外部检查点。
2. 用 `.venv-train/bin/python -B -m maskecho.diagnose_motion --protocol paired_warp --scope train --checkpoint "$run/last.pt" --output-dir "$study/calibration"` 测量续训顺序前 16 段的梯度，不更新模型。读取 `diagnostics.json` 的 `paired_warp_weight`。
3. 各组使用相同配置、数据、种子和余弦日程，以 `--warm-start "$run/last.pt"` 另起目录，预算和学习率见上表的 10 轮续训示例。原训练保持默认关闭。三种增强分别传 `--paired-warp random`（普通）、`interior_random`（心肌内随机）或 `tangent`（心肌内沿壁），同时传相同的 `--paired-warp-weight`。恢复时保留共同起点和全部参数。

## 5. 独立评测

```bash
.venv-train/bin/python -B -m maskecho.evaluate_motion \
  --checkpoint "$run/best.pt" --split validation --complete-metrics \
  --output-dir "$run/eval_validation" --device cuda:0
```

固定方案后将 `--split` 改为 `test` 并另设输出目录。入口见[推理与评测](maskecho/evaluate_motion.py)，公式、有效位置与统计见[整周期指标](maskecho/cycle_metrics.py)。`proposal` 为正常预测，`identity` 为起点保持不动。评测程序读取真实 mask 计算重合度和折叠率，模型前向不使用它们。

- 主指标是心肌中层的平均欧氏位置误差（EPE，毫米）。排除起始帧，只统计起始和目标时刻均有效的参考，预测越界仍计分。另报五层、边界、内部三层，以及收缩期、舒张期和未标注时刻。先在视频内汇总，再对检查内视频平均，最后检查等权。
- 公共尺度将方形物理视野映射到 256，原生像素误差乘 `256/447`。L1 δ 用 1/2/4，L2 δ 用 1/2/4/8/16，均严格小于阈值。MTE 先取每点时间中位数再平均，SDR 用小于等于 2/3/4 毫米。无真实遮挡标注时不报 AJ/OA。
- `--complete-metrics` 增加每视频参考位移最高四分位组、形变和 5,000 次检查级重采样区间。EchoXFlow 另有 `proposal.directional`，按各层当前参考轮廓的局部切线分解误差，排除无效邻点。`proposal.deformation` 记录纵向与径向材料边的相对长度变化、峰值、时间二阶差分和运动幅度。
- 配对时加 `--compare <另一评测JSON>`，差值为本次减另一次。两边都有方向指标时，`comparison.directional` 给出配对区间。同一标注方案用 `unlabeled/interior`。跨预算时两边都加 `--common-label-roots <三张根> <五张根>`，配对时再加 `--label-budget-comparison`。跨 A/B/C 位置时列全三个根，配对用 `--label-position-comparison`。跨方案用排除标注并集的 `common_unlabeled/*`。
- 三点副表单独用 `--landmark-initialization <本项目内的检测预测副本>`，只用同种子检测器的 ED 初值，在 ED 到 ES 的十个真实帧上评价。计时另用 `--benchmark`，预热三段后全划分三遍，计入设备传输，不含磁盘读取与指标计算。两项均不与 `--complete-metrics` 合用。
- [Synthetic CAMUS](maskecho/synthetic_camus.py) 用 `--external-synthetic clean` 或 `artifact` 分别输出。98 个病例各两版，五层各 36 点，时间按提供序列归一化，末帧不视为 ED₂。只有训练未使用相关仿真和真实来源病例时，才作独立外测。

## 6. 可选的多源预训练

数据准备使用训练环境的 [prepare_pretraining](maskecho/prepare_pretraining.py)。同一输出目录的每个来源只能准备一次。只保留最多 16 个真实帧，按实际标注类型计算损失。心室腔、心肌区域和开放内膜轮廓不能混用。SegRWMA 只计算有效边界项，HMC-QU 使用模型辅助、专家核验的心肌标注。来源转换、排除条件和审计见 [pretraining_v2.py](maskecho/pretraining_v2.py)。

1. v1 依次准备 `echonet_dynamic`、`camus`、`cardiacudc`。示例为 `.venv-train/bin/python -B -m maskecho.prepare_pretraining --source camus --raw ../data/camus --output data/multidata_a4c`。准备 CAMUS 前输出根需有与原始目录匹配的 [source_isolation.json](data/multidata_a4c/source_isolation.json)，用于排除仿真来源和无法确认的病例。
2. v2 需要完整的 v1 来源数据及清单。为上述三源及 `synthetic_camus`、`segrwma` 逐个指定 `--version 2 --source <来源> --raw ../data/<来源> --reuse-root <v1根> --output <v2根>`。五源准备完毕后运行同一入口并传 `--version 2 --source audit --raw ../data --output <v2根> --echoxflow-root "$cycle"`。
3. 六源清单在独立目录使用 `--version 2 --source hmcqu --raw ../data/hmcqu --reuse-root <v2根> --output <六源根>`，随后对六源根执行同一审计。v2 与六源清单引用前置缓存，需保留引用文件。审计通过后用 `pretraining.sources` 选择训练来源。

| 训练配置 | 预训练权重与选择方式 |
| --- | --- |
| [v1](configs/motion_multidata.json)、[v2](configs/motion_multidata_v2.json) | 固定更新数后导入 `final.pt`。v1 后训练为两次细化，可再续训为三次 |
| [三来源](configs/motion_multidata_three_sources.json)、[五来源 v3](configs/motion_multidata_v3.json) | 完成预训练后导入按验证误差选出的 `best.pt`。v3 要求先完整覆盖训练记录 |
| [HMC-QU A](configs/motion_hmcqu_myocardium.json)、[B](configs/motion_hmcqu_myocardium_segrwma.json)、[C](configs/motion_hmcqu_all_sources.json) | 共用六源清单，按配置筛选来源。每 100 步验证选模，每 500 步调度学习率和早停。完整覆盖后开始选模，最低阶段预算另计 |

以下用 A 组演示两个阶段。命令假定配置所指的所有缓存完整。若重建在新目录，需同步调整 `data_root`、`pretraining.data_root`、`pretraining.heldout_data_root` 及 `pretraining.validation_data_root`。按验证选择的配置使用目标域验证点作选模或调度，点参考不参与反向传播。

```bash
cfg=configs/motion_hmcqu_myocardium.json
base=runs/hmcqu_myocardium_seed0_new
.venv-train/bin/python -B -u -m maskecho.train_motion --config "$cfg" \
  --pretrain --run-dir "$base/pretrain" --device cuda:0
.venv-train/bin/python -B -u -m maskecho.train_motion --config "$cfg" \
  --pretrained-checkpoint "$base/pretrain/best.pt" --run-dir "$base/finetune" --device cuda:0
```

## 7. 模型变体与诊断

[训练参数](maskecho/train_motion.py)控制实验分支。不同变体使用独立运行目录。未显式指定时 P1–P4 默认启用双向 GRU，比较纯几何机制时给 P2–P4 传 `--temporal-head none`。

| 分支 | 关键设置 |
| --- | --- |
| P0 图像匹配 | `--refinement-steps` 可设 1、2、3，共享更新头，局部 9×9 搜索，步长 4 像素。两次细化可分别比较 `--refinement-resampling initial`、`--refinement-matching deformed_patch`、`--refinement-context ed_adjacent` 或 `--refinement-features stride4_residual` |
| 可靠性聚合 | 配置 `refinement_statistics=moments` 提取偏移均值、协方差、熵和有效比例。`refinement_aggregation=reliability_attention` 按距离和停止梯度的 `(1−熵)×有效比例` 聚合网格运动特征 |
| P1 时序 | `--temporal-sampling fixed` 或 `trajectory`，分别在固定位置或预测位置采样。`--pairwise-aux-weight 1` 等权加入帧对分支目标 |
| P2–P4 几何 | [局部结构、区域、边界及相对距离约束](maskecho/trajectory.py)在 P2 直接入损失，P3/P4 先求解再用停止梯度的校准目标监督网络。P3 的 `--calibration-mode block_diagonal` 删除跨帧方程块，P4 的 `joint` 保留，均可加 `--correction-device cpu` |
| 锚点传播 | `--calibration-mode anchor_interpolation` 按实际时间戳插值标注帧的校正量，起点校正为零，末张标注后保持末值。`anchor_only` 只校准标注帧，需加 `--temporal-constraint-weight 0` |
| 附加损失 | [合成对应](maskecho/correspondence.py)用 `--synthetic-correspondence-weight` 和 `--synthetic-correspondence-mode` 选择特征、末层或各阶段。[时序正则](maskecho/motion_loss.py)用 `--temporal-deformation-weight` 和 `--temporal-deformation-mode` 选择材料边相对长度或坐标的时间平滑 |

五张时 `--endpoint-geometry-weight` 指定 ES 与 ED₂ 合计几何权重，剩余权重给中点。`--image-adjacent-weight` 调整相邻帧图像损失比例。P4 的 `--remove-component boundary` 同时关闭边界和近边界相对距离。

验证集固定提议诊断在独立评测命令中去掉 `--complete-metrics`，加 `--calibration-diagnostic --calibration-factorial --calibration-normalization initial --calibration-device cpu`。真实 mask 校准输出带 `mask_diagnostic` 后缀，不能当作正常推理。[diagnose_motion](maskecho/diagnose_motion.py) 的 `--protocol aggregation --scope validation` 需要当前和对照两个检查点。

## 8. 实验报告索引

各报告链接对应的原始指标、配置和运行记录。多种子或多配置对照以主运行的报告为入口。

| 主题 | 报告 |
| --- | --- |
| 沿壁点追踪 | [五帧标注与双向纹理扰动对照](runs/cycle5_pair_seed0/experiment_report.md) |
| 辅助数据 | [HMC-QU 三组](runs/hmcqu_all_sources_seed0/experiment_report.md) · [五来源 v3 与可靠性聚合](runs/multidata_a4c_v3_seed0/experiment_report.md) · [三来源](runs/multidata_three_sources_seed0/experiment_report.md) · [v2](runs/multidata_a4c_v2_seed0/experiment_report.md) · [v1](runs/multidata_cycle5_seed0/experiment_report.md) |
| 三张与五张 | [固定预算与细化训练](runs/cycle5_p0_refine2_native_warm_seed0/experiment_report.md) · [三张原生续训](runs/cycle3_p0_refine2_native_warm_seed0/experiment_report.md) · [五张起点](runs/cycle5_p0_seed0/experiment_report.md) · [五张续训](runs/cycle5_p0_refine2_warm_seed0/experiment_report.md) |
| 续训前的基础阶段 | [三张两次细化](runs/cycle3_p0_refine2_native_seed0/experiment_report.md) · [五张两次细化](runs/cycle5_p0_refine2_native_seed0/experiment_report.md) · [形变邻域](runs/cycle5_p0_refine2_deformed_patch_native_seed0/experiment_report.md) · [端点加权](runs/cycle5_p0_refine2_native_ep075_seed0/experiment_report.md) |
| 对应与细化 | [候选排序](runs/cycle5_correspondence_diagnostic_seed0/experiment_report.md) · [重匹配与三次细化](runs/cycle5_p0_refine2_initial_native_warm_seed0/experiment_report.md) · [形变邻域](runs/cycle5_p0_refine2_deformed_patch_native_warm_seed0/experiment_report.md) |
| 五张下的几何与时间 | [校准学习](runs/cycle5_p4_refine2_native_interp_t0_warm_seed0/experiment_report.md) · [锚点插值](runs/cycle5_p4_warm_interp_t0_refine2_seed0/experiment_report.md) · [锚点诊断](runs/cycle5_anchor_diagnostic_seed0/experiment_report.md) · [权重分配](runs/cycle5_p0_refine2_native_ep075_warm_seed0/experiment_report.md) · [梯度诊断](runs/cycle5_native_diagnostics_seed0/experiment_report.md) · [平衡诊断](runs/cycle5_native_balance_diagnostic_seed0/experiment_report.md) |
| 其他监督信号 | [合成特征](runs/cycle5_p0_refine2_synthetic_correspondence_native_warm_seed0/experiment_report.md) · [监督位置](runs/cycle5_p0_refine2_synth_final_matched_warm_seed0/experiment_report.md) · [形变时间连续性](runs/cycle5_p0_refine2_temporal_strain_warm_seed0/experiment_report.md) |

### 8.1 整周期实验报告

| 三张标注及早期诊断 | 报告 |
| --- | --- |
| 基础及选帧 | [P0 多种子](runs/cycle3_p0_seed0/experiment_report.md) · [取帧位置和图像范围](runs/cycle3_p0_systolemid_full_seed0/experiment_report.md) · [三点定位](runs/cycle3_p0_seed0/landmarks_validation/experiment_report.md) |
| 时序 | [P1](runs/cycle3_p1_seed0/experiment_report.md) · [帧对辅助](runs/cycle3_p1_pair_aux_seed0/experiment_report.md) · [续训与时序采样](runs/cycle3_p0_extend_seed0/experiment_report.md) · [时间连接](runs/cycle3_p1_seed0/calibration_time_ablation/experiment_report.md) |
| 细化 | [两次细化](runs/cycle3_p0_refine2_warm_seed0/experiment_report.md) · [细尺度](runs/cycle3_p0_refine2_fine_warm_seed0/experiment_report.md) · [相邻帧](runs/cycle3_p0_refine2_adjmatch_warm_seed0/experiment_report.md) |
| P2–P4 | [直接约束](runs/cycle3_p2_no_gru_seed0/experiment_report.md) · [强度匹配](runs/cycle3_p2_warm_scaled_t0_refine2_seed0/experiment_report.md) · [分块和联合求解](runs/cycle3_p4_no_gru_seed0/experiment_report.md) · [锚点传播](runs/cycle3_p4_warm_interp_t0_refine2_seed0/experiment_report.md) · [固定提议四格](runs/cycle3_p0_seed0/calibration_factorial_initial/experiment_report.md) |
| P3 独立求解 | [逐帧](runs/cycle3_p3_warm_independent_t0_refine2_seed0/experiment_report.md) · [强度匹配](runs/cycle3_p3_warm_independent_scaled_t0_refine2_seed0/experiment_report.md) · [仅锚点](runs/cycle3_p3_warm_anchor_only_t0_refine2_seed0/experiment_report.md) |

### 8.2 合成实验报告

[合成形变与边界校正](runs/correction_diagnostic/experiment_report.md) · [CG 求解精度](runs/correction_repair_cg128/experiment_report.md)
