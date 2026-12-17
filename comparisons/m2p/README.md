# M2P 弱监督点追踪

本目录独立实现 [M2P 论文](https://arxiv.org/html/2603.17813v1) 的 DINOv2-B/14 分支。训练输入一对图像与各自的区域标注。推理输入视频与 `N×(t,x,y)` 查询点，输出 `T×N×(x,y)` 轨迹。

## 模型与监督

- [局部匹配](m2p_lab/geometry.py)用 K-means 和最远点采样生成 12 组查询，每组 12 点。依照论文式（4）至（6）直接保留冻结教师置信度最高的 3 对匹配，用相似变换推算其余 9 点。匹配到同一位置时仍保留各点，不去重或补选。
- [训练目标](m2p_lab/model.py)按式（7）将每点两个坐标的 Huber 损失相加，对全部 144 点取平均，再对样本取平均。[分批反向传播](m2p_lab/training.py)按各批实际样本数加权。局部结构、区域归属和相对边界距离的权重依次为 0.02、0.5、10。
- 三个目标点完全重合时，拟合的尺度为零。若三个源点完全重合，论文未指定如何选择不唯一的解。本实现取零尺度，其余点映射到三个目标点的均值，原始三对匹配保持不变。
- `m2p_lab/echoxflow.py` 独立处理原始数据、时间对齐、坐标变换与抽对。`training.py`、`evaluation.py` 和 `recovery.py` 分别负责训练、指标和恢复。

[EchoXFlow 1.0.0](../../data/echoxflow/README_zh.md) 仅使用[整周期配置](configs/m2p_echoxflow_cycle_all_masks.json)。按[固定名单](configs/echoxflow_cycle3_protocol.json)划分病例。先均匀抽一个训练视频，再从全部有有效标注的帧中无放回抽两帧。心肌 mask 为五层轮廓之间四条带状区域的并集，与成像扇区相交。训练读取器不读参考点轨迹。评测排除的五个时相单独记录，不参与训练抽样限制。

## 环境与运行

以下命令在 `comparisons/m2p/` 下执行。依赖 Python 3.11、CUDA 12.1 对应的 PyTorch 和 [requirements-train.txt](requirements-train.txt)。准备好 `../../data/echoxflow/raw/`、`vendor/` 中的固定版 DINOv2 源码与 `assets/dinov2_vitb14_pretrain.pth`。初始化权重、依赖版本及复现假设见配置。`--gpu` 选择物理卡号。

```bash
cfg=configs/m2p_echoxflow_cycle_all_masks.json
.venv-train/bin/python -B -m m2p_lab.pipeline --config "$cfg" --stage prepare
.venv-train/bin/python -B -m m2p_lab.pipeline --config "$cfg" --stage train --gpu 0
.venv-train/bin/python -B -m m2p_lab.pipeline --config "$cfg" --stage evaluate --checkpoint-only --split validation --gpu 0
```

每 500 步按验证集整周期中层 EPE 选模，任何更低的值都保存最佳权重。改善至少 0.005 mm 才重置停滞计数。前 10,000 步维持初始学习率，随后连续 8 次停滞时降到十分之一，最迟第 110,000 步降率。降率后至少再训练 5,000 步且再次连续 8 次停滞才早停。150,000 步为上限。该调度是面向 EchoXFlow 的适配。

`runs/m2p_echoxflow/cycle_seed0/` 保存实际配置、缓存、日志和检查点。原训练命令追加 `--resume-last` 可恢复优化器和随机状态。独立评测从 `echoxflow/best.pt` 载入，测试使用 `--split test`，计时另用 `--benchmark`。

## 固定权重评测

EchoXFlow、Synthetic CAMUS 和 Alessandrini 均单独提交首帧中层查询，另一次调用只追踪其余四层。合并预测时恢复原始点序。计分排除首帧，只按参考坐标有效性筛选，保留越界预测。EchoXFlow 先对视频取均值，再对检查等权汇总。两套仿真使用原始物理网格，按视频等权汇总。

外部数据从 `../../data/` 下的 `synthetic_camus/`、`alessandrini/`、`hmcqu/` 读取，仅用于测试。HMC-QU 额外依赖 `av==16.0.1` 与 `scikit-image==0.24.0`，使用 `a4c_metadata.json` 核对原包及重复视频，首帧轮廓一次查询，在 224×224 标注网格逐帧重建区域，计算 Dice 与 ASSD。三套外测都保存静止参照和逐视频预测。

```bash
cfg=configs/m2p_echoxflow_cycle_all_masks.json
.venv-train/bin/python -B -m m2p_lab.pipeline --config "$cfg" --stage evaluate --checkpoint-only --split test --gpu 0
for variant in clean artifact; do
  .venv-train/bin/python -B -m m2p_lab.evaluate_synthetic --config "$cfg" --variant "$variant" --gpu 0
done
for dataset in alessandrini hmcqu; do
  .venv-train/bin/python -B -m m2p_lab.evaluate_external --config "$cfg" --dataset "$dataset" --gpu 0
done
```

结果在运行目录下的 `evaluation/`。EchoXFlow 验证和测试分别写入 `validation/m2p_best/` 和 `m2p_best/`。外部结果写入 `synthetic_clean/`、`synthetic_artifact/`、`alessandrini/` 和 `hmcqu/`，重复外测可用 `--output` 指定新目录。

## 自然视频分支

[自然视频配置](configs/m2p_v2b14.json) 单独使用 YouTube-VOS、DAVIS 和 TAP-Vid，资源准备见 `scripts/prepare_m2p_assets.py`。该分支保留原生数据与评测流程，不用于整周期心超比较。未实现 DINOv3、M2P-Chrono 或 M2P-Tracker。

## 单元测试

```bash
M2P_TEST_CONFIG=configs/m2p_echoxflow_cycle_all_masks.json .venv-train/bin/python -B -m pytest -q tests
```
