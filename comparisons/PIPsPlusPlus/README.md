# PIPs++ 全轨迹监督基线

本项目保留 [PIPs++ 官方实现](https://github.com/aharley/pips2)的完整图像编码器、三路四尺度相关体、8 层时序残差更新块和原生迭代轨迹损失，在共同 EchoXFlow 队列上使用五层有效轨迹监督微调。项目内独立维护训练环境、数据准备、缓存和评测，不读取其他模型项目的运行产物。

## 模型与监督

官方源码固定于 `8b5bd9ecb27274f76f75fcaeff0dbdf13de0b977`，`nets/pips2.py` 保持原样；模型含 17,565,410 参数。公开初始化由官方 `get_reference_model.sh` 指向的 PointOdyssey 权重提供。

`baseline.py` 调用官方 `Pips.forward`，训练采用 6 次迭代、`gamma=0.8` 的逐迭代有效位置 L1 损失及原生随机轨迹/零速度混合初始化。每段随机取连续 36 帧，全部五层有效点中无放回抽取至多 128 点；短片段使用全部真实帧。图像为共同物理正方形视野的原生 256×256 灰度复制 RGB。采用水平翻转、时间反转和官方转置增强。

正式微调为 40 轮、微批 1、梯度累计 4、AdamW 峰值学习率 `5e-5`、权重衰减 `1e-6`、梯度裁剪 5。沿用原生 OneCycleLR 线性计划和 100 步余量。训练使用 FP32。验证与推理使用原生 12 次迭代、ED₁ 零速度初始化及完整周期图像。训练集为 158 次检查的 161 段视频。每轮在验证集的 64 段视频上独立查询中层点，按 60 次检查等权计算整周期 EPE 并选模。测试集为 61 次检查的 66 段视频。点分块不改变 PIPs++ 的逐点时序模型，完整前向保留全部时间帧。

## 独立数据与评测

[整周期名单](echoxflow_cycle3_protocol.json)固定 [EchoXFlow 1.0.0](../../data/echoxflow/README_zh.md) 的单平面四腔心视频、官方分组、参考帧及物理视野。`echoxflow_data.py` 直接读取共享原始 `../../data/echoxflow/raw`，使用本项目内 EchoXFlow 扫描转换源码 `b782e0a4e3dbaadf3c88fa572710bf4254d86143`，派生数据保存到 `data/echoxflow_cycle/`。所有可用参考时刻参与训练，不插值缺失参考。

主结果对中层查询独立推理，全层查询另一次推理用于分层分析；查询帧不计分。保存毫米 EPE、SDR@2/3/4（≤）、共同 256 物理尺度的 L1 δ1/2/4 与 L2 δ1/2/4/8/16（严格 <）、逐点时间中位数后点平均的 MTE。结果含整周期、收缩、舒张、排除共同五锚点的未标注帧、内部/边界与真实位移最高四分位，先视频再检查等权。检查级 95% 区间使用 5,000 次 bootstrap。

`synthetic_camus.py` 独立读取共享原始 Synthetic CAMUS 的 98 例 clean/artifact，不使用磁盘缓存；按原始 `grid.x/z` 和五个连续 36 点层还原物理坐标。原始序列无 ED₂ 和 FPS 字段，外部结果使用归一化时间并报告完整序列与 ES 后区间。

`external.py` 使用同一冻结检查点，在另外两套外部数据上单独评测。每段只用首帧参考生成查询，跳过首帧计分，同时保存静止参照和逐视频预测。两套数据均直接读取发布包。

- HMC-QU v1.0 使用 `../../data/hmcqu/a4c_metadata.json`、`A4C.xlsx` 和原始 ZIP。按视频字节去重，比较重复标注后保留最长区间。对 107 段 A4C 的首帧心肌区域提取闭环，最长轮廓沿弧长采样 128 点，其他轮廓各 16 点，所有点一次提交。将轨迹映射回 224×224 网格，以多边形异或重建区域。对每段的非首帧计算 Dice 和平均对称表面距离（像素），再对视频等权平均。
- Alessandrini v1.0 使用 `../../data/alessandrini/manifest.json` 和原始 ZIP 中的 35 段 A4C。在原始毫米网格上居中补零为正方形，独立查询中层的零基点号 72–107。完整序列只统计查询帧和目标帧均落在原矩形的有效位置，按视频等权汇总毫米 EPE 和 SDR@2/3/4。

## 环境与运行

```bash
cd /root/ultrasound/comparisons/PIPsPlusPlus
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements-training.txt
```

公开权重放在 `weights/reference_model/model-000200000.pth`，文件 SHA-256 为 `74dd05ba7f85a34784851f50fede610a99f9acdeb20620b134596837021de3d1`。首次部署可在 `weights/` 中调用官方 `../get_reference_model.sh`。扫描转换源码取自 [EchoXFlow 固定版本归档](https://github.com/Ahus-AIM/EchoXFlow/archive/b782e0a4e3dbaadf3c88fa572710bf4254d86143.tar.gz)，解压目录为 `vendor/echoxflow-b782e0a4e3dbaadf3c88fa572710bf4254d86143/`；配置中的路径均相对本项目。

准备好扫描转换源码和共享原始数据后，生成本项目缓存：

```bash
.venv/bin/python -B baseline.py prepare
```

在 tmux 窗口运行正式实验；`--seed` 可设为 0、1、2，所有种子复用同一配置与本项目缓存：

```bash
mkdir -p runs/cycle_fullsup_seed0
tmux new-session -d -s pips_seed0 -n train "cd /root/ultrasound/comparisons/PIPsPlusPlus && CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -B -u baseline.py train --seed 0 > runs/cycle_fullsup_seed0/train.log 2>&1"
```

续跑在相同命令后加 `--resume`，恢复模型、优化器、学习率计划与随机状态。每轮保存 `last.pt`，`best.pt` 只依据验证集。训练结束立即以固定 `best.pt` 运行完整测试，随后保存完整验证、Synthetic CAMUS 两种条件的外部测试和原生效率评测。每个运行保存实际配置、源码快照及哈希、环境、日志、逐视频预测和检查级指标。

原生评测结束后，在 tmux 内执行其余两项外测。入口核对运行目录中的配置、训练源码与测试所用检查点。结果位于对应的 `hmcqu/`、`alessandrini/` 子目录，每项包含 `metrics.json`、`predictions/` 和外测源码快照。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -u external.py hmcqu --run-dir runs/cycle_fullsup_seed0
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -u external.py alessandrini --run-dir runs/cycle_fullsup_seed0
```

需要单独重算时使用原生入口：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B baseline.py evaluate --seed 0 --split test
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B baseline.py synthetic --seed 0 --variant clean
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B baseline.py synthetic --seed 0 --variant artifact
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B baseline.py benchmark --seed 0 --split test
```

效率计时从原生 CPU 图像/查询到 CPU 轨迹，包含转换、搬运、特征和传播，排除磁盘与指标计算。前三段排序视频预热，完整划分运行三遍并进行 GPU 同步；使用中层查询、batch 1、FP32 和 12 次迭代。
