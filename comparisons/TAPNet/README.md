# TAP-Net 全轨迹监督与 TAPIR 查询点推理

整周期训练、评测沿用 TAP-Net 的 JAX 环境。只调用 TAPIR 或 BootsTAPIR 时，直接看[离线点追踪接口](#离线点追踪接口)，不需要准备训练集或安装 JAX。

本项目独立使用 Google DeepMind 的 **TAP-Net 原模型**：TSM-ResNet18 特征提取、全帧成本体与位置回归头。入口直接调用官方 JAX/Haiku 实现，官方源码固定在 `vendor/tapnet` 的提交 `730cda1c730877cfedbe01bf87fb1cadb78a565d`。模型、损失与权重来源分别见[官方模型](https://github.com/google-deepmind/tapnet/blob/730cda1c730877cfedbe01bf87fb1cadb78a565d/tapnet/models/tapnet_model.py)、[官方损失](https://github.com/google-deepmind/tapnet/blob/730cda1c730877cfedbe01bf87fb1cadb78a565d/tapnet/utils/model_utils.py)和[官方 TAP-Net 权重](https://storage.googleapis.com/dm-tapnet/checkpoint.npy)。模型来自 NeurIPS 2022 的 [TAP-Vid](https://tapvid.github.io/)。

## 数据与坐标

[整周期名单](configs/echoxflow_cycle3_protocol.json)固定 [EchoXFlow 1.0.0](../../data/echoxflow/README_zh.md) 的单平面四腔心视频、官方分组、ED₁→ED₂ 时相、原始帧号和物理视野。官方扫描转换代码固定为 `b782e0a4e3dbaadf3c88fa572710bf4254d86143`，独立保存在本项目 `vendor/EchoXFlow-*`。

数据入口从原始 beamspace 与五层参考生成本项目 uint8、256×256 缓存，并核对原始数组校验和。原生像素中心为 0…255；输入 TAP-Net 时 query/target 的空间坐标加 0.5、时间坐标不变，输出减 0.5 后转换到毫米。共同 256 指标使用物理误差乘 `256/视野边长`。

首次部署时在本项目内分别获取两个固定版本，保留上游许可证。已有相同版本时可跳过下载。

```bash
cd /root/ultrasound/comparisons/TAPNet
mkdir -p vendor
git clone https://github.com/google-deepmind/tapnet.git vendor/tapnet
git -C vendor/tapnet checkout --detach 730cda1c730877cfedbe01bf87fb1cadb78a565d
scan_rev=b782e0a4e3dbaadf3c88fa572710bf4254d86143
git clone https://github.com/Ahus-AIM/EchoXFlow.git "vendor/EchoXFlow-$scan_rev"
git -C "vendor/EchoXFlow-$scan_rev" checkout --detach "$scan_rev"
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
mkdir -p weights
curl --fail --location --retry 5 https://storage.googleapis.com/dm-tapnet/checkpoint.npy -o weights/tapnet_kubric.npy
.venv/bin/python -B -u -m tapnet_echo.data
```

官方初始化文件的 SHA256 应为 `9ed157638d90d5e8b9b3338dca7f7d63c4660eafd96e42a8681fa7ebab386c31`。

## 训练与恢复

所有种子从同一官方 Kubric 预训练权重初始化，随后正常更新特征骨干和轨迹回归头。训练可读取全部五层真实轨迹，以官方 24 连续帧和 256 查询预算采样；查询时刻从该点有效参考中抽取，有限真实轨迹可在不同查询时刻重复。每个训练视频每轮产生一次更新，使用全部真实有效参考位置计算官方 `0.05 × Huber(δ=4)`。没有真实遮挡标签，因此遮挡专属参数冻结，遮挡 BCE 不参与更新；参考有效性仅用于位置损失筛选。`hk.remat` 重算成本体以控制显存，保持原结构、时间上下文与 BatchNorm 统计。

`configs/full_trajectory.json` 统一管理预算、学习率、数据增强和查询分块。初始预算 40 轮，每轮以完整验证集中层单独查询的毫米 EPE 选模，包含第 0 轮公共初始化。所有视频从 ED₁ 推理至 ED₂，主表排除查询帧。训练停止后自动用 `best.pkl` 先运行最终 test，再运行完整 validation、Synthetic CAMUS 和成本评测；测试数据不参与学习率、预算和选模。

正式运行必须先创建独立 tmux 窗口，GPU 由实验协调者分配。示例中的 UUID 应替换为已分配 GPU，`0.56` 为单张 24 GiB 卡的 JAX 分配上限比例：

```bash
tmux new-session -s tapnet -n seed0 -c /root/ultrasound/comparisons/TAPNet
CUDA_VISIBLE_DEVICES=GPU-38e464b3-e728-fc20-01b4-81898424591b \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.56 \
OMP_NUM_THREADS=4 .venv/bin/python -B -u -m tapnet_echo.train --seed 0
```

同一命令增加 `--resume` 恢复 `last.pkl` 中的优化器、学习率步数、BatchNorm、随机状态、视频顺序和轮内游标；源码、实际配置、初始化及数据指纹必须相同。`--seed 1`、`--seed 2` 使用同一入口与独立结果目录，不复制脚本。

## 评测与产物

完整结果保存在 `runs/cycle_fullsup_seedK/evaluation/complete_metrics.json`，含逐视频、逐检查与检查等权汇总及 5,000 次检查 bootstrap。对应 `predictions/*.npz` 保留原始中层/全层预测、查询索引、参考物理坐标、有效性、原始帧、时间戳和物理网格。

指标包括毫米 EPE、SDR@2/3/4（≤）、共同 256 的 L1 δ@1/2/4 和 L2 δ@1/2/4/8/16（严格 <），各自 δ 平均值及逐点时间中位数再点平均的 MTE。分层包括整周期、收缩期、舒张期、五锚点外共同未标注帧、中层/五层/边界/内部，以及每视频有效中层位移的最高四分位 Q4。中层主结果与全层诊断使用独立查询推理。

Synthetic CAMUS 从共享原始 MAT 独立读取 98 个 clean 与对应 artifact 病例，使用完整提供序列和真实物理网格；最终帧仅为提供序列终点。成本评测使用原生 CPU 输入到 CPU 轨迹，包含输入转换、H2D、特征提取、传播与 D2H，排除磁盘和指标；先预热全部输入形状，再预热前三个排序视频，整划分计时三遍。全形状预热总耗时单列，其中包含该阶段的数据读取；设置 `JAX_LOG_COMPILES=1` 可在日志中单独记录后端编译或持久缓存加载耗时。benchmark 另起进程，仅包含中层追踪所需上下文。

```bash
export CUDA_VISIBLE_DEVICES=GPU-38e464b3-e728-fc20-01b4-81898424591b
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.56 OMP_NUM_THREADS=4
.venv/bin/python -B -u -m tapnet_echo.evaluate --run runs/cycle_fullsup_seed0
JAX_LOG_COMPILES=1 .venv/bin/python -B -u -m tapnet_echo.evaluate --run runs/cycle_fullsup_seed0 --stage benchmark
```

若同卡仍有其他训练，精度评测完成后保留待计时状态，后续种子可继续运行；所有训练结束后，用第二条命令在空闲 GPU 上补独占计时。`--wait-for-gpu` 可显式等待其他 GPU 计算进程退出。

运行目录保留 `best.pkl`、可恢复的 `last.pkl`、实际命令/配置及来源哈希 `run.json`、源码快照 `source.tar.gz`、逐更新/逐轮日志 `history.jsonl`、选择结果 `selection.json` 和人工维护的 `experiment_report.md`。最终评测实际代码另由 `evaluation/identity.json` 和 `evaluation/source.tar.gz` 固定。正式结果与分析只写入对应实验文档。

## 离线点追踪接口

[PyTorch 接口](tapnet_echo/tapir.py)直接使用同一提交的 [DeepMind TAPIR](https://github.com/google-deepmind/tapnet/tree/730cda1c730877cfedbe01bf87fb1cadb78a565d/tapnet/torch)。TAPIR 取零级金字塔且关闭额外卷积，BootsTAPIR 取一级且启用额外卷积。两者都只需给定首帧查询点。这里的权重为通用预训练权重，不能当作 EchoXFlow 后训练模型。

在 `comparisons/TAPNet/` 下操作。若 `vendor/tapnet` 尚不存在，先执行上文仅获取 TAPNet 仓库和固定提交的两条 Git 命令。已有环境和权重的步骤可跳过。

```bash
uv venv --python 3.11 .venv-tapir
uv pip install --python .venv-tapir/bin/python -r requirements-tapir.txt
mkdir -p weights
curl -fL https://storage.googleapis.com/dm-tapnet/tapir_checkpoint_panning.pt -o weights/tapir_checkpoint_panning.pt
curl -fL https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt -o weights/bootstapir_checkpoint_v2.pt
export PYTHONPATH=vendor/tapnet
.venv-tapir/bin/python -B -m unittest tapnet_echo.test_tapir
```

在该环境中调用 `tapnet_echo.tapir.load_model(path, variant="tapir")` 或 `variant="bootstapir"`，再用 `track(model, frames, xy)`。输入为同设备的 `uint8[T,256,256]` 灰度图和 `[N,2]` 首帧像素中心坐标。接口把 `(x,y)` 转成 `(0,y+0.5,x+0.5)`，输出转回 `[T,N,2]` 的 `(x,y)`。计分有效域由参考和成像条件决定，不依据模型预测的遮挡筛选。

| 官方文件 | SHA-256 |
| --- | --- |
| `tapir_checkpoint_panning.pt` | `628611c656b3bd65d4a70fbf5526b62afe82d1b085ce6044685287fb78509daa` |
| `bootstapir_checkpoint_v2.pt` | `8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b` |
