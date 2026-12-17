# MaskEcho 稀疏心肌标注下的整周期点追踪

给定心尖四腔切面视频和第一次舒张末期的一组心肌起点，预测到下次舒张末期的逐帧坐标。训练只在指定帧使用二值心肌区域（mask），推理无需真实 mask。研究问题、数据用途和比较条件见[研究设计](research_plan.md)。

## 从哪里读代码

从 [MaskEchoTracker](maskecho/models/tracker.py) 看一次推理。输入为 `uint8[T,1,448,448]` 图像、`float[N,2]` 起点、`bool[448,448]` 成像扇区和时间戳。DINOv2 与局部 CNN 提取特征，先预测起始帧到各帧的粗位移，再在当前估计附近反复匹配。每帧输出 29×29 的位移网格，按起点双线性插值得到 `points[T,N,2]`。坐标顺序为 `(x,y)`，首帧严格保留起点。

| 想了解或修改什么 | 代码入口 |
| --- | --- |
| 数据如何选帧，点参考是否隔离 | [时相](maskecho/data/phases.py)、[EchoXFlow 转换](maskecho/data/echoxflow.py)、[训练与参考读取器](maskecho/data/datasets.py)、[外部训练数据](maskecho/data/multisource/) |
| 运动如何估计 | [骨干与 LoRA](maskecho/models/backbone.py)、[粗匹配](maskecho/models/matching.py)、[细化与可靠性聚合](maskecho/models/refinement.py)、[沿轨迹纹理匹配与时序头](maskecho/models/temporal.py) |
| 怎样用图像校正轨迹 | [纹理与时空联合求解](maskecho/geometry/speckle.py)、[心肌概率预测](maskecho/models/segmentation.py)、[双向坐标对齐](maskecho/geometry/grid.py)、[可选融合系数](maskecho/models/fusion.py) |
| 坐标、边界和校准如何处理 | [物理坐标](maskecho/geometry/coordinates.py)、[网格插值](maskecho/geometry/grid.py)、[轮廓观测](maskecho/geometry/observations.py)、[轨迹约束](maskecho/geometry/trajectory.py) |
| 怎样生成训练信号 | [合成对应与双向扰动](maskecho/augmentation/)、[各项损失](maskecho/losses/)、[单次更新](maskecho/training/step.py) |
| 怎样训练、选模和恢复 | [整周期](maskecho/training/sequence.py)、[可选预训练](maskecho/training/pretraining.py)、[参数约束](maskecho/training/settings.py)、[断点](maskecho/training/checkpoints.py)、[源码快照](maskecho/utils/experiment.py) |
| 怎样计分与定位误差 | [整周期推理](maskecho/evaluation/cycle.py)、[指标](maskecho/evaluation/metrics.py)、[配对统计](maskecho/evaluation/statistics.py)、[机制诊断](maskecho/diagnostics/) |

四个命令入口分别是 [prepare](maskecho/prepare.py)、[train](maskecho/train.py)、[evaluate](maskecho/evaluate.py) 和 [diagnose](maskecho/diagnose.py)。每个子命令支持 `--help`。配置分为[数据协议](configs/data/)、[模型结构](configs/model/)和[训练方案](configs/training/)。`model_config` 相对训练配置文件解析。`pretraining` 和 `image_pretraining` 段分别用于 CAMUS 区域预训练和纯图像预训练，不改变整周期训练参数。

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

- 使用[整周期名单](configs/data/echoxflow_cycle_protocol.json)。从 EchoXFlow 1.0.0 中选取 EchoPrime 和 EchoFine 都判断为四腔心的单平面视频。按官方 0–2 折训练、3 折验证、4 折测试。用完整轮廓面积曲线和相邻心电触发核对 ED₁、ES、ED₂。五张方案另取收缩和舒张时间中点最近的有效标注，等距取较早者。
- `training/` 只有视频、固定标注和时间几何信息。`evaluation/` 单独保存五层点参考。`phase_indices.json` 标出三个时相，真正参与监督的帧看 `mask_frame_indices`。需要单独导出时运行 `maskecho.prepare phases --data-root "$cycle"`。
- 各标注方案使用独立目录。再次准备时会检查配置、版本、名单、帧对应和文件完整性。更换输入后改用未占用的目录。

## 查看进度与训练效果

在 `MaskEcho/` 下另开一个终端就能查看已有训练，不需要 GPU。第一条默认列出最近更新训练历史的三组，第二条可接一个或多个运行目录。加 `--watch` 每两秒刷新，全部导出后自动结束，按 Ctrl+C 只退出查看。

```bash
py=.venv-train/bin/python
"$py" -B -m maskecho.diagnose progress
"$py" -B -m maskecho.diagnose progress runs/cycle5/patch_seed0 --watch
```

查看器读取 `run.json`、`history.jsonl` 和选模记录。整周期和预训练逐步更新，分割按轮、帧对按实际写入的训练区间更新。时间是最近记录时间，不能据此判断进程是否存活。小图从左到右显示该行指标的变化，每段取均值，越高代表数值越大。

- 训练时看 `loss`、最近至多 20 步均值 `avg20` 和学习率 `lr`（多组参数显示运动头）。训练条的剩余时间不含验证。提前停止保留实际步数。
- 验证时看整周期中层位置误差 `EPE`（毫米，越低越好）或分割重合度 `Dice`（越高越好）。`delta` 表示相对上次验证的变化，`best` 标出选中的轮次或步数。纯图像预训练的合成误差以像素计，固定预算使用最后一步权重。
- 训练和评测默认 `--progress auto`，在终端和 tmux 中动态刷新，重定向标准错误流后每 30 秒写一行。可用 `--progress log --progress-interval 10` 改成每 10 秒，阶段切换和验证结果立即输出。经 `tee` 查看时可加 `--progress bar`，找不到终端时自动写逐行日志。`--progress off` 关闭进度显示，保留原始训练记录。

## 整周期训练与验证

[默认配置](configs/training/cycle5.json)使用 P0、三次共享细化和可靠性聚合。图像项使用非起始帧，区域和边界项只用有标注的目标帧，各自按帧数归一化。按验证集整周期中层平均位置误差最低选 `best.pt`。

P1 的 [PatchCorrelationHead](maskecho/models/temporal.py) 沿初步轨迹比较首帧、上一帧和下一帧的局部灰度块。默认在目标帧的预测位置附近每轴搜索 ±6 像素。排除超出成像范围、纹理不足和缺少参考的候选。修正从零初始化，首帧恒等，无有效候选时保持原预测。该方法需要整段视频。

```bash
run=runs/cycle5/patch_seed0
"$py" -B -u -m maskecho.train cycle --data-root "$cycle" --run-dir "$run" --seed 0 --device cuda:0 \
  --variant P1 --temporal-head patch_correlation --temporal-sampling trajectory
"$py" -B -m maskecho.evaluate cycle --checkpoint "$run/best.pt" \
  --split validation --complete-metrics --output-dir "$run/eval_validation" --device cuda:0
```

| 目的 | 参数与约束 |
| --- | --- |
| 同预算原模型 | 训练命令省略最后一行的三项时序参数，改用 `--run-dir runs/cycle5/ed_seed0`。两组都从公开通用骨干初始化 |
| 扩大局部搜索 | P1 纹理头加 `--patch-pyramid`，先低通并以双倍间距搜索 ±12 像素，移动中心后重新细搜 ±6 像素。两次共享参数 |
| 减少局部跳变 | P1 纹理头加 `--patch-smoothing`。仅对同帧有证据的 3×3 相邻控制点的修正量加权平均。可与粗搜独立开关 |
| 沿壁约束 | `--wall-arc-weight 0.12` 在训练时从每张二值区域提取心肌中心线，按相对弧长采样，只惩罚切向残差。默认关闭 |
| 帧并行 | `--train-frame-batch 6` 在同一段视频内并行编码和匹配。每步仍更新一段视频，验证按原设置处理。混合精度下可能有数值差异，对照组保持相同帧并行数 |
| 样本量对照 | `--train-exams 40 --data-seed 0` 按训练折分层选取整次检查。每轮更新数等于完整训练集的视频数，小队列打乱后重复遍历。省略检查数使用全集，`--seed` 控制模型种子 |
| 中断恢复 | 原命令加 `--resume`。核对配置、源码、输入与初始化，从 `last.pt` 恢复优化器、调度、采样和随机状态 |
| 另起续训阶段 | 使用新 `--run-dir` 和 `--warm-start "$run/last.pt"`，延续完整轮次后的样本顺序，重建优化器。可指定 `--epochs 10 --lora-learning-rate 1e-5 --head-learning-rate 3e-5` |
| 双向扰动 | 先用 `maskecho.diagnose paired-warp --checkpoint "$run/last.pt" --output-dir "$run/calibration"` 在训练划分标定。续训时指定 `--paired-warp random`、`interior_random` 或 `tangent`，用 `--paired-warp-weight` 传入 `diagnostics.json` 的共同权重。无扰动组省略两项 |
| 时序与几何 | `--variant P1` 单独使用时为双向 GRU，P2 直接加入几何约束，P3/P4 学习校准后的轨迹。`diagnose temporal` 的梯度探针适用于三张标注的 GRU 模型 |
| 辅助模型 | `train segmentation` 训练分割器。`train pairs`、`evaluate pairs` 和 `diagnose pairs` 服务早期帧对原型，需独立的帧对配置与几何缓存 |

各组使用独立的 `--run-dir`。主指标为去掉起始帧后、检查等权的心肌中层点欧氏误差（毫米）。`proposal` 是正常预测，`identity` 固定起点。`--complete-metrics` 另报沿壁和垂直方向分量、局部形变及检查级区间。纹理头在验证折还输出 `patch_stages`，分别检查修正前、可选粗搜后和最终位置。使用真实 mask 的校准诊断单列。

- `--compare` 指向另一份评测 JSON，差值取当前减对照。跨标注预算或位置时两边都用 `--common-label-roots` 列出全部数据根，排除标注并集，配对时加 `--label-budget-comparison` 或 `--label-position-comparison`。
- `evaluate benchmark` 独立计时。测试使用 `evaluate cycle --split test`，保持验证集选出的检查点不变。

### 只用视频校正轨迹

可在整周期、外测和计时命令中添加 `--motion-fit smooth`（只做时空平滑）或 `--motion-fit texture`（再使用短跨帧纹理）。[求解器](maskecho/geometry/speckle.py)固定首帧位置，不强制末帧回到起点。默认关闭，与真实区域校准诊断互斥。

```bash
"$py" -B -m maskecho.evaluate cycle --checkpoint "$run/best.pt" --split validation --complete-metrics \
  --motion-fit texture --motion-anchor 0.0012 --compare "$run/eval_validation/validation.json" \
  --output-dir "$run/fit_anchor12e4_validation" --device cuda:0
```

`--motion-anchor` 控制贴近网络预测的程度。`--motion-temporal`、`--motion-spatial` 和 `--motion-bending` 分别约束加速度、速度的空间差分和累计位移的弯曲。`--motion-velocity-curvature` 约束速度的空间二阶差分，允许局部匀速伸缩或剪切。`--motion-grid-scale 2` 把控制网格从 29×29 加密到 57×57。`--motion-passes 2` 将纹理校正从 5 次增至 10 次。默认跨 1、2、4 帧匹配，`--motion-lags 2 4 8` 改为跨 2、4、8 帧。

纹理模式下，锚点权重设为 0 时仅用网络初始化。再加 `--motion-zero-start` 就只用图像求解，网络结果仅供对照。各组使用独立目录，测试及外测沿用冻结的校正参数。

`--motion-static-fraction` 在粗匹配后减去局部标准化灰度的时间均值，比例 0 至 1，默认 0。直接减去均值可能损伤小幅运动。加 `--motion-static-compensated` 时，先沿粗轨迹估计随组织移动的纹理，映回各帧再对剩余信号取时间均值。

`--motion-refit-scale` 用最后一次纹理匹配的图像残差，给整段位移重估一个共同的倍率。默认在局部拟合前估计。配合 `--motion-local-fit` 时可改用 `--motion-refit-scale after` 在局部拟合后估计，或用 `--motion-refit-scale regional` 在拟合后为每个邻域估计一个跨时间共享的倍率。变化不超过 25%，任一点的额外移动不超过 6 像素。该选项不读取参考点，也不跨视频拟合。

`--motion-local-fit mean` 对邻近控制点的轨迹取高斯加权平均。`--motion-local-fit affine` 在同一邻域内拟合局部仿射运动，允许不同位置有不同位移。配合首帧分割时，心肌概率高的点在拟合中占更大权重。

`--motion-bidirectional` 复用编码特征，从视频两端分别匹配，再把逆向结果对齐到首帧坐标。逆映射误差越大，逆向轨迹所占权重越小。与分割器配合时，每个方向使用各自起始图像的心肌概率。无需提供末帧查询点或标注。

### 用首帧预测区域引导纹理匹配

用同一份五张区域标注训练独立分割器，按验证折的检查平均 Dice 选择权重。每个追踪方向只用该方向的起始图像预测心肌概率，调节各匹配窗口内的采样权重。加载时会核对分割器与追踪器的数据清单、训练及验证样本、分割检查点摘要。

再加 `--motion-wall-normal` 时，由概率图的局部梯度估计心肌壁朝向。保留垂直壁面的网络约束，沿壁方向让相邻帧纹理主导。朝向不明确时，两个方向的约束趋于一致。

默认在纹理匹配和已启用的局部轨迹拟合中都使用预测概率。要分开检验两项作用，搭配 `--motion-local-fit`，用 `--motion-wall-stage texture` 只加权纹理匹配，或用 `--motion-wall-stage local` 只加权局部拟合。分阶段对照不同时启用法向约束。

以下命令组合双向匹配、半量静止纹理抑制、幅度重估和心肌区域加权。分割器对同一训练名单只需训练一次。后续整周期或外测命令可以复用同一组 Bash 参数 `"${fit[@]}"`，分别指定新输出目录。

```bash
wall=runs/cycle5/wall_seed0
"$py" -B -m maskecho.train segmentation --data-root "$cycle" --run-dir "$wall" --epochs 48 --seed 0 --device cuda:0
fit=(--motion-fit texture --motion-anchor 0.00012 --motion-wall-checkpoint "$wall/best.pt"
     --motion-refit-scale --motion-local-fit mean --motion-static-fraction 0.5 --motion-bidirectional)
"$py" -B -m maskecho.evaluate cycle --checkpoint "$run/best.pt" --split validation --complete-metrics \
  "${fit[@]}" --compare "$run/eval_validation/validation.json" --output-dir "$run/fit_validation" --device cuda:0
```

### 从训练区域估计融合系数

可选的 [fusion](maskecho/training/fusion.py) 固定网络，再遍历一次原训练集，利用五张区域的边界距离和相对弧长估计[八个全局系数](maskecho/models/fusion.py)。训练时加 `--texture-only` 只拟合纹理位移的四个系数，网络仍参与纹理求解。评测读取系数文件内的求解参数并核对父检查点摘要，不再接收单独的 `--motion-fit` 参数。

```bash
"$py" -B -m maskecho.train fusion --checkpoint "$run/best.pt" --run-dir "$run/fusion" \
  --motion-fit texture --motion-anchor 0.00012 --device cuda:0
"$py" -B -m maskecho.evaluate cycle --checkpoint "$run/best.pt" --split validation --complete-metrics \
  --motion-fusion "$run/fusion/fusion.json" --output-dir "$run/fusion/eval_validation" --device cuda:0
```

## 可选预训练与外部数据

直接训练组从公开 DINOv2 初始化，在 EchoXFlow 上训练。下列预训练组均需要上文的 `$cycle` 缓存。预训练和微调须使用相同模型及纹理开关。迁移时核验 `run.json`、`selection.json`、留出集指纹和 `final.pt` 摘要，重建优化器和样本顺序。旧运行缺少隔离信息时按原源码快照复现。

### 纯图像预训练

从 [EchoNet-Dynamic 训练集](maskecho/data/multisource/echonet.py)或 EchoXFlow 训练折[每视频取一帧](maskecho/data/multisource/appearance.py)，统一为 112×112。只在内存保留选中底图，直接读 ZIP，不展开视频库。先核查底图与验证、测试图像的重复，再用[已知二维形变](maskecho/augmentation/correspondence.py)生成五帧序列，监督同一批起点的后四帧位置。每组固定 7,465 次更新。以下示例使用 161 段 EchoNet 视频和 P1 单尺度纹理头。

```bash
pre=runs/pretraining/echonet_161_p1_seed0
run=runs/cycle5/echonet_161_p1_seed0
"$py" -B -u -m maskecho.train pretrain --config configs/training/cycle5.json --seed 0 --device cuda:0 \
  --variant P1 --temporal-head patch_correlation --image-source echonet --image-videos 161 --run-dir "$pre"
"$py" -B -u -m maskecho.train cycle --data-root "$cycle" --seed 0 --device cuda:0 \
  --variant P1 --temporal-head patch_correlation --pretrained-checkpoint "$pre/final.pt" \
  --temporal-sampling trajectory --train-frame-batch 6 --run-dir "$run"
```

省略 `--image-videos` 使用该来源全部训练视频。保持 `--data-seed` 一致，小队列包含在大队列内。更换组别时同步修改两阶段的运行目录。

使用 **EchoXFlow 域内预训练与沿壁约束** 时，预训练改用 `--image-source echoxflow`，微调加 `--wall-arc-weight 0.12`。不加沿壁项的对照复用同一份 `final.pt`，另设微调目录。验证和外测若启用[双向纹理校正](#用首帧预测区域引导纹理匹配)，在评测命令中加相同的 `"${fit[@]}"`，与原始预测分目录保存。

### CAMUS 区域预训练

先按[同源排除表](configs/data/camus_holdout.json)准备四腔心人工标注，再核查影像重复。以下命令使用 P0。使用 P1 时两条训练命令都添加 `--variant P1 --temporal-head patch_correlation` 并另设目录。

```bash
"$py" -B -m maskecho.prepare camus
"$py" -B -m maskecho.prepare audit --echoxflow-root "$cycle"
"$py" -B -u -m maskecho.train pretrain --config configs/training/cycle5.json --seed 0 --device cuda:0
"$py" -B -u -m maskecho.train cycle --data-root "$cycle" --seed 0 --device cuda:0 \
  --pretrained-checkpoint runs/pretraining/camus_seed0/final.pt --run-dir runs/cycle5/camus_seed0
```

CAMUS 使用 `data/pretraining/camus`。每人按原始帧序取 ED、ES 两个带人工心肌标注的端点及其间的图像，最多 16 帧，先后次序见清单 `phase_order`。P1 在片段内归一化时间，两个端点代表不同心动时相，与整周期微调的时间含义不同。

### 独立外测

- [两套仿真](maskecho/data/simulations.py)只用于已知运动测试。训练配置中的 `synthetic_correspondence_weight` 控制在训练图像上施加已知形变的损失，不读取仿真测试集。
- [HMC-QU](maskecho/data/hmcqu.py) 只将首帧轮廓转成查询，[区域计分](maskecho/evaluation/region.py)使用其余帧的标注。各外测数据的分组和单位见[研究设计](research_plan.md)。

冻结检查点后分别运行以下命令。外测读取根目录 `data/` 的发布包与元数据，无需解压 HMC-QU 或 Alessandrini。

```bash
"$py" -B -m maskecho.evaluate synthetic --variant clean --checkpoint "$run/best.pt" --output-dir "$run/synthetic_clean"
"$py" -B -m maskecho.evaluate synthetic --variant artifact --checkpoint "$run/best.pt" --output-dir "$run/synthetic_artifact"
"$py" -B -m maskecho.evaluate alessandrini --checkpoint "$run/best.pt" --output-dir "$run/alessandrini"
"$py" -B -m maskecho.evaluate hmcqu --checkpoint "$run/best.pt" --output-dir "$run/hmcqu"
```
