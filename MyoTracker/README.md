# MyoTracker 全监督点追踪基线

本项目独立接入 [MyoTracker](https://github.com/artemcher/myotracker) 的完整原模型，在共同 EchoXFlow A4C 队列从随机初始化进行全轨迹监督训练，并评测 ED₁→ED₂ 完整周期。代码、环境、冻结协议和派生缓存都位于本目录；共享原始数据只读。

## 方法与来源

[论文](https://arxiv.org/html/2503.10431v1)提出面向超声心肌的轻量点追踪器：卷积编码器、四级相关金字塔和四层时间／点间注意力，在一次前向中估计整段轨迹。`vendor/myotracker/network` 保留官方 revision `85688e1b49258f0edf096ca2e4c3c4050ba9f98e` 的源文件原文，完整参数量为 316,450；没有改用迭代变体或删减网络。代码采用官方 [CC BY-NC 4.0 许可](vendor/LICENSE)。

官方论文使用私有 RV 资料。本项目的任务是共同 LV 轨迹监督基线，直接创建随机初始化的 `MyoTracker`，不加载官方 RV 权重。论文训练设置为 100,000 更新、batch 8、64 帧和88点。当前共同训练集157段，使用20,000次有效batch8更新，每段训练视频平均曝光约1019次；指数衰减系数为 `0.99995**5`，终学习率与论文100,000步一致。公开代码的 [TrackLoss](vendor/myotracker/network/losses.py) 为 `0.75 × 位置L1 + 0.25 × 帧间位移L1`，本项目保留该权重；论文公式没有列出权重。

## 数据与入口

- `configs/echoxflow_cycle_protocol.json`：本项目冻结协议，数据revision为 `d907c536cae16750b9e46f269a27befd4979ebdd`，官方fold0–2／3／4分别用于训练／验证／测试。
- `data.py`：直接读取原始zarr，核对内容哈希，独立扫描转换为256×256共同物理视野，保留原始帧号、时间戳及五层参考。
- `experiment.py`：训练、断点恢复、完整推理、外部验证和推理性能测量。
- `metrics.py`：毫米EPE和SDR、共同256尺度L1/L2阈值与MTE、相位和位移Q4分层、检查等权及bootstrap。
- `synthetic.py`：独立读取SyntheticCAMUS的clean／artifact各98例，仅用于外部测试。
- `runs/cycle_seed0/experiment_report.md`：正式多种子实验的结果与复现说明。

## 使用

以下命令的工作目录为 `/root/ultrasound/MyoTracker`。使用独立Python 3.11环境：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --link-mode hardlink --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiment.py prepare
mkdir -p runs/cycle_seed0
tmux new-session -d -s myotracker -n seed0
tmux send-keys -t myotracker:seed0 'cd /root/ultrasound/MyoTracker && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -u experiment.py train --seed 0 --run runs/cycle_seed0 > runs/cycle_seed0/console.log 2>&1' Enter
```

训练前需创建运行目录。更换种子时使用 `--seed 1 --run runs/cycle_seed1` 等参数，并为该轮创建tmux窗口；`--gpu`接收物理GPU UUID，`--microbatch`与`--gpu-memory-limit-gib`调整实际微批和显存上限，有效batch保持8。`--resume`从该运行的`last.pt`恢复优化器、学习率和数据顺序。训练完成后自动加载验证集中层EPE最低的`best.pt`，先完成完整test，再完成完整validation及两组合成外部测试；重新评测使用：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiment.py evaluate --seed 0 --run runs/cycle_seed0
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiment.py benchmark --seed 0 --run runs/cycle_seed0 --split test
```

## 监督与评测口径

训练从所有五层有效轨迹采样88点，采用官方64帧截取／跳帧／反向补齐策略和联合几何、外观增强。存在缺失参考的时刻不插值，位置及相邻帧位移损失分别只计入有效位置和有效帧对。AdamW、FP32训练，微批量2累积4次得到有效batch8；完整验证每200次更新执行一次，只依据验证EPE选模。

主表将中层查询单独送入网络；全层、边界和内部诊断另作一次全层前向。推理访问完整真实ED₁→ED₂帧序列，已知ED₁查询不计入误差。共同未标注集合排除ED₁、收缩时间中点、ES、舒张时间中点、ED₂五个锚点。Q4依据每段视频全部有效中层参考位移的第75百分位，保留大于或等于该值的位置。

毫米SDR使用`≤2/3/4`；共同物理视野映射到256尺度后，L1阈值为`<1/2/4`，L2阈值为`<1/2/4/8/16`。MTE先按每点取时间中位数，再对点取均值。指标先计算视频均值，再在检查内平均，最后检查等权；95%区间使用5000次检查bootstrap。保存逐视频原始预测、逐检查指标、best/last、实际配置、代码及数据哈希和训练日志。

推理性能使用FP32、batch1、中层查询，前三段视频热身后按全队列重复三遍。计时同步CUDA，从原生CPU uint8图像到CPU轨迹，包括转换、主机／设备传输、特征提取和模型前向，排除磁盘读取及指标计算。AIT为各视频三次均值的算术平均；每帧耗时为总时间除以总帧数；95%区间用5000次检查聚类bootstrap，保留检查内的视频数和帧数权重。精度评测中的`inference.main_seconds`单独记录模型GPU前向时间，正式AIT使用`benchmark.json`的完整计时。独立`benchmark`命令会核对检查点哈希，并将结果入口和性能摘要写入已有`complete_metrics.json`。GPU共享时的性能数据记录实际设备，最终对比宜在同等负载下测量。
