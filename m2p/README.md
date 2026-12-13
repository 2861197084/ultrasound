# M2P：DINOv2-B/14 弱监督点跟踪复现

本目录独立实现 [M2P 论文](https://arxiv.org/abs/2603.17813)中的 DINOv2-B/14 弱监督训练，支持自然视频预训练与 TAP-Vid 评测，以及 EchoXFlow A4C 心肌点跟踪实验。训练通过掩膜约束点匹配，推理仅输入视频和查询点。

## 实现与配置

自然视频配置为 `configs/m2p_v2b14.json`；A4C 配置为 `configs/m2p_echoxflow_a4c.json`。论文未披露细节的实现假设保存在配置中。

- `model.py`：冻结 DINOv2 骨干、LoRA、匹配细化头、教师匹配与三项损失。
- `geometry.py`：K-means 与 FPS 分组采点、Procrustes 相似变换、边界距离与坐标采样。
- `data.py`、`training.py`：自然视频采样、增强、梯度累积与验证集检查点选择。
- `echoxflow.py`：独立读取 EchoXFlow、扫描转换、心肌掩膜缓存与帧对采样。
- `evaluation.py`：TAP-Vid 和 EchoXFlow 点跟踪评测；`pipeline.py` 为统一运行入口。
- `runtime.py`、`recovery.py`：必要运行记录、检查点保存及中断训练恢复。

训练每帧采样 12 组、每组 12 点，以 3 个高置信教师匹配估计局部运动。LSC、MLC、MBC 权重分别为 0.02、0.5、10；LoRA rank 为 64。自然视频训练分辨率 336×336，有效批次 16、微批次 2，AdamW 学习率 2e-5，150,000 次更新，在 110,000 步衰减至 0.1 倍。

验证使用官方 YouTube-VOS 验证图像及可用掩膜；只有初始化掩膜时使用明确记录的合成仿射配对。每 5,000 步按验证目标选择最佳检查点，TAP-Vid 不参与选择。

模型查询格式为 `N×(t,x,y)`，输出轨迹为 `T×N×(x,y)`。评测分辨率 448×448，报告可见点定位准确率；匹配分数未校准为遮挡概率，不报告 AJ/OA 的复现结果。本实现覆盖上述分支，未实现 DINOv3、M2P-Chrono、M2P-Tracker 或 TAP-Vid Kinetics。

## 数据与依赖

共享原始数据位于同级 `../data/`：

| 目录 | 用途与当前状态 |
|---|---|
| `../data/youtubevos2019/` | 尚未准备；自然视频训练需要图像、掩膜及来源与划分元数据 |
| `../data/natural/DAVIS/` | 尚未准备；自然视频训练需要图像、掩膜、官方划分和许可证 |
| `../data/benchmarks/` | 尚未准备；TAP-Vid 评测需要 DAVIS、RGB-Stacking 官方 pickle 数据 |
| `../data/echoxflow/raw/` | EchoXFlow 原始 Zarr、Croissant 关联和官方五折划分 |
| `assets/` | 官方 DINOv2-B/14 初始化权重、TAP-Vid 指标源码及许可证 |
| `vendor/` | 固定版本 DINOv2 源码与许可证 |

YouTube-VOS 镜像固定为 `yinloonga/YouTube_VOS_2019@7a0eb80c729b0dbbceaea15950e86ed606ab21ed`；DINOv2 源码为 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`；TAP-Vid 指标源码为 `730cda1c730877cfedbe01bf87fb1cadb78a565d`。

超声实验使用已准备的 EchoXFlow 数据、依赖和公开 DINOv2 权重。自然视频训练需要另行准备 YouTube-VOS 与 DAVIS 的图像、mask 及来源与划分元数据；TAP-Vid 评测需另行准备对应官方数据集。全新资源目录可使用 `.venv-train/bin/python -B scripts/prepare_m2p_assets.py` 准备上述资源；该入口不覆盖已有解压文件，不应对已准备的数据重复运行。训练入口直接检查实际资源，不自动下载。

### 多源心脏超声预训练

[多源 A4C 配置](configs/m2p_echoxflow_a4c_pretrain.json) 使用 EchoXFlow **训练折 2、3、4，验证折 1，测试折 0**。另加入 CAMUS 官方训练患者的 2CH/4CH 人工 ED、ES 掩膜和 HMC-QU 的 A4C 心肌壁掩膜。均匀采视频，每次取两个不同的有标注帧。

**本配置的训练折包含共同整周期协议的验证折 3 和测试折 4。** 该配置的权重不能用于下方整周期对照。整周期实验使用本项目独立的 `cycle` 配置和缓存，训练折为 0、1、2。

首次运行前，在训练环境中安装 `requirements-auxiliary-echo.txt`，然后执行：

```bash
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_a4c_pretrain.json --stage prepare
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_a4c_pretrain.json --stage train
```

## 运行

工作目录为 `/root/ultrasound/m2p`，使用 Python 3.11 训练环境：

```bash
cd /root/ultrasound/m2p
# 基线评测、训练、最佳检查点评测。
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_v2b14.json --stage all

# 单独训练，不读取 TAP-Vid 基准。
.venv-train/bin/python -B -u -m m2p_lab.pipeline --stage train

# 使用相同配置评测原始骨干与已保存的最佳检查点。
.venv-train/bin/python -B -u -m m2p_lab.pipeline --stage evaluate

# 中断后从最佳适配权重继续，重新建立优化器。
.venv-train/bin/python -B -u -m m2p_lab.pipeline --stage train --resume-best
```

默认输出为 `runs/m2p_reproduction/`，在实际运行时创建。保存实际配置、命令、代码与权重哈希、数据清单、训练日志、验证指标、最佳适配权重和评测预测。已有完整训练结果不会被新训练覆盖。

`--resume-best` 不恢复 AdamW 动量或随机状态，因此不等同于连续未中断训练。恢复时核对配置与验证目标，保留中断前日志并记录恢复步数。独立评测要求配置与检查点匹配。

共同周期的固定最佳权重评测可追加 `--checkpoint-only`，只评测该检查点。独立评测命令和源码保存于 `evaluation/execution/<split>/`，保留训练快照。追加 `--benchmark` 则单独测量推理：batch 1，固定视频顺序、前三段预热、整个划分三遍，从内存中的原生 CPU 输入计时至 CPU 预测输出，包含搬运、特征提取和跟踪，排除磁盘读取与指标计算。结果保存在 `evaluation/benchmark/<split>/cycle_midwall.json`；与 `--landmark-initialization` 合用时保存 `landmarks.json`，仅计跟踪器，检测器成本另测。训练期间验证不启用重复计时。

配置中的 `gpu` 选择 `nvidia-smi` 显示的物理 GPU 编号，运行时解析其 UUID 和 PCI，在进程内映射为 `cuda:0`。自然视频配置为 GPU 1，A4C 配置为 GPU 0；修改该字段即可更换设备。GPU 和运行路径不参与检查点的实验参数兼容性比较。

## 全 mask 超声训练与早停

`configs/m2p_echoxflow_cycle_all_masks.json` 从公开 DINOv2-B/14 初始化，在相同 157 段训练周期的全部可用 mask 上训练 M2P。训练均匀采视频，再随机采两个不同标注帧；保留原生帧对训练、三项损失和 LoRA，不输入点轨迹对应。`cycle_mask_policy` 默认为 `anchors3`，设置为 `all_available` 后开放全部标注；共同五位置的评测排除表独立保存，不随训练 mask 数量改变。

该配置有效批次为 16，每 500 步用完整 58 段验证视频的检查等权中层 EPE 选模，上限 150,000 步。调度以至少 0.005 mm 改善重置停滞计数：前 10,000 步保持初始学习率，随后连续 8 次无有效改善时降至 2e-6，最迟第 110,000 步降率；降率后至少运行 5,000 步，且再次连续 8 次无有效改善时早停。任何更低的验证 EPE 都保存最佳模型。未配置 `early_stopping` 的历史实验继续使用原固定步数和 MultiStepLR。

在本项目目录运行，正式训练前按实际显存锁定配置中的微批次：

```bash
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle_all_masks.json --stage prepare
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle_all_masks.json --stage train --gpu 0 --progress bar
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle_all_masks.json --stage evaluate --split validation --gpu 0
```

早停运行每次验证保存 `echoxflow/best.pt` 与 `echoxflow/last.pt`。原命令追加 `--resume-last` 可恢复优化器、学习率控制、早停计数、样本位置和随机状态。`--resume-best` 用于重置优化器的历史配置。`--progress log` 可关闭终端进度条。配置、源码快照、访问覆盖与预算见[全 mask 实验及五模型对照](runs/m2p_echoxflow/cycle_all_masks_seed0/experiment_report.md)。

## 三张 mask 的整周期公平对比

严格同 mask 比较采用下述配置，从公开初始化重新训练。

配置为 `configs/m2p_echoxflow_cycle3_shared_masks.json`，新运行的默认结果与缓存目录为 `runs/m2p_echoxflow/cycle3_shared_masks_seed0/`。本分支保留本地 M2P-DINOv2-B/14 的 LSC、MLC、MBC、LoRA 和帧对训练方式，从公开初始化重新训练；每段只能从固定 ED₁、ES₁、ED₂ 三张心肌 mask 中选择两个。训练缓存的 mask 数组长度严格为 3，读取器不读取参考点。LSC 的局部相似性、MLC 的区域归属、MBC 的相对边界距离属于几何先验。新配置通过 `cycle_mask_rasterizer: wall_strips_union` 在本项目内独立栅格化五层轮廓间的四条带状区域，并与扇区相交；不额外扣除闭合心腔多边形。448 尺度的三张 mask 与共同协议逐像素一致，之后沿用 M2P 自身的 336 尺度裁剪及增强。

冻结的 `configs/echoxflow_cycle3_protocol.json` 是本项目持有的数据协议副本，只引用共享原始 Zarr 和公共元数据，不导入其他模型项目。协议 SHA-256 为 `a5224cf2341d9a46802b57dad6e23a8c89cb53b4a1425e0d5179ead591deae89`。A4C 同一批完整 ED₁→ED₂ 视频按官方 fold 0–2 / 3 / 4 划分为 **157 / 58 / 63** 段。ED₁/ES₁/ED₂ 来自软件轮廓面积及 QRS 核查；三张 mask 指训练监督预算，时相元数据额外已知。ED₂ 依据面积峰右侧下降或轮廓对下一 QRS 的覆盖确认；末帧为最大面积本身不自动排除。

主表从 ED₁ 中层点查询，推理访问整周期全部图像，排除查询帧与无效参考；越界预测继续计分。另报五层、边界层和内部层，以及收缩期（`0<t≤ES`）、舒张期（`ES<t≤ED₂`）、未标注帧。所有方法共用物理视野，以 `物理误差 / 视野边长 × 256` 转到共同评测坐标；在本项目等价于 `像素误差 × 256/447`。

新分支的 δ 输出为 **0–1 比例**，严格使用 `<`：L1-δ@1/2/4 及平均值、L2-δ@1/2/4/8/16 及平均值；MTE 先取每点时间误差中位数，再对点平均。EPE 使用 mm。先视频汇总，再按检查等权；保存逐视频和逐检查数据供 5,000 次检查级配对 bootstrap。指标定义依据 [EchoTracker2](https://arxiv.org/html/2605.12140v1)、[TAP-Vid 官方实现](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/evaluation_datasets.py) 和 [EPE 定义](https://vision.middlebury.edu/flow/floweval-ijcv2011.pdf)。没有真实遮挡标签，不报告 AJ/OA。

训练预算为 20,000 次更新、有效批次 16、micro-batch 1，其余原生超参数沿用 A4C 配置；每 500 步记录 fold 3 的固定三 mask 帧对目标，并由独立验证读取器计算整周期中层点 EPE、按检查等权选模。验证点参考不进入训练输入或反向传播；这一选模信息条件与 MaskEcho、EchoTracker2 对齐。日志记录实际时间、显存和图像访问量；640,000 次训练图像访问对应 320,000 个帧对，教师与学生各编码一次时合计 1,280,000 帧编码，不包含验证。M2P 训练只访问所选帧对，完整时序收益由 MaskEcho 内部对照检验。

```bash
cd /root/ultrasound/m2p
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle3_shared_masks.json --stage prepare
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle3_shared_masks.json --stage train --gpu 1
.venv-train/bin/python -B -u -m m2p_lab.pipeline --config configs/m2p_echoxflow_cycle3_shared_masks.json --stage evaluate --split validation --gpu 1
```

种子 1、2 使用同一配置和相应 `--seed`、`--run-dir` 参数，重新准备该运行的缓存并从公开初始化训练。GPU 选择与 seed、输出目录参数均进入实际命令记录。

`--split validation` 仅评估 fold 3，完整指标和预测保存在 `evaluation/validation/`；配置固定后使用 `--split test` 评估 fold 4，沿用 `evaluation/` 下的测试输出路径。训练检查点和训练来源记录不因后续评测而改写。

三解剖点副表保持 ED→ES 的 10 个真实帧，点顺序为心尖代理点、图像左基底、右基底；同周期队列有 **155 / 58 / 63** 段满足要求。将已训练的公开 DINOv2 版 SemiEchoTracker 的 `predictions.npz` 作为独立输入副本保存在本项目 `runs/m2p_echoxflow/cycle3_shared_masks_seed0/inputs/`，再运行：

```bash
.venv-train/bin/python -B -u -m m2p_lab.pipeline \
  --config configs/m2p_echoxflow_cycle3_shared_masks.json --stage evaluate --split validation \
  --landmark-initialization runs/m2p_echoxflow/cycle3_shared_masks_seed0/inputs/semiecho_val_predictions.npz
```

副表只用 `pred[:,0]` 和 `input_to_mm` 提供共同检测器初值，核对相同 `patient_name`、10 个原始帧号及时间戳；不读取该文件的参考坐标。输出名称为“共同检测器初始化＋M2P-DINOv2-B/14”，报告全部帧、端点、中间帧的 MRE 和 SDR@2/3/4 mm。验证结果保存在 `evaluation/landmarks_validation/`；配置固定后使用 `--split test` 和相应测试预测副本。新运行用于严格同 mask 比较；历史实验沿用各自的数据划分和标注预算。

### Synthetic CAMUS 已知运动外部测试

`m2p_lab.evaluate_synthetic` 独立读取共享原始目录 `../data/synthetic_camus/` 中的 98 对 clean/artifact MAT，使用冻结的验证集最佳检查点；这些病例不参与训练或选模。读取器核对原始清单、文件大小和 SHA-256，不生成训练 mask 或复用 EchoXFlow 缓存。两种版本分别评测，保留配对病例 ID。

原生输入为 448×448，按 MAT 的 x/z 米制网格双线性采样到共同方形物理视野。原矩形外补零，参考有效性仅由原矩形及真实点坐标决定；初始 ED 有效且后续有参考的点发起查询，查询帧排除、预测越界继续计分。五层是每层连续 36 点，中层为索引 72–107。主表、五层、边界层和内部层沿用本项目 EPE、L1/L2 δ、MTE 及视频→病例等权指标。`whole` 指完整提供序列，另报 `systole` 与 `post_es`；MAT 没有下一 ED 或 FPS，时间保存为归一化帧索引，不报告“未标注帧”分组。少量非有限像素按同帧最近有限像素填充，实际位置写入预处理元数据。

模型和配置冻结后，在本目录运行：

```bash
.venv-train/bin/python -B -u -m m2p_lab.evaluate_synthetic \
  --config configs/m2p_echoxflow_cycle3_shared_masks.json --variant clean --gpu 1
.venv-train/bin/python -B -u -m m2p_lab.evaluate_synthetic \
  --config configs/m2p_echoxflow_cycle3_shared_masks.json --variant artifact --gpu 1
```

默认加载该运行的 `echoxflow/best.pt`；`--checkpoint` 可指定已选检查点，但其科学配置须一致。输出到运行目录的 `evaluation/synthetic_clean/` 或 `evaluation/synthetic_artifact/`，包含 `metrics.json`（模型与静止点、逐病例和分层指标）、`per_video.json`、逐视频预测、预处理记录及实际检查点/源码/环境信息。`main_tracks_mm` 为中层主表预测，`tracks_mm` 为五层诊断；δ 为 0–1 比例。已有输出不覆盖，另一次评测使用 `--output`。该入口不改写训练来源记录、检查点或原生验证结果。

## 环境与验证

在可用的 Python 3.11 环境中重建训练环境：

```bash
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv-train/bin/python -m pip install -r requirements-train.txt
```

既有测试覆盖坐标、采样、损失梯度、梯度累积、检查点与恢复，以及 EchoXFlow 的时间对齐、参考轨迹隔离、毫米指标和 GPU 配置；模型相关检查需要 GPU 和初始化权重。测试输出使用系统临时目录，可通过 `M2P_TEST_CONFIG` 指定模型检查所用配置：

```bash
M2P_TEST_CONFIG=configs/m2p_echoxflow_a4c.json PYTHONDONTWRITEBYTECODE=1 .venv-train/bin/python -B -m pytest -q -p no:cacheprovider tests
```
