# EchoTracker2 整周期心肌点追踪对照

本目录基于 [PTEcho](https://github.com/riponazad/ptecho) 的 [EchoTracker2（MICCAI 2026）](https://papers.miccai.org/miccai-2026/0334-Paper3869.html)。模型以局部时空特征和迭代更新追踪查询点。共同实验从官方超声预训练权重出发，用 EchoXFlow **逐帧中层点轨迹**后训练，属于强监督参照。

- 共同队列使用 [echoxflow_cycle3.json](echoxflow_cycle3.json) 与[冻结协议](echoxflow_cycle3_protocol.json)。
- 默认使用这套整周期配置。名称中的 `cycle3` 表示 ED₁、ES、ED₂ 三个时相，训练使用逐帧中层轨迹。

## 环境与模型权重

以下命令均在 `comparisons/EchoTracker2/` 下执行。训练与演示需要 CUDA GPU、PyTorch 和系统 ffmpeg。数据准备使用独立的 Python 3.13 环境及[固定版官方扫描转换代码](https://github.com/Ahus-AIM/EchoXFlow/tree/b782e0a4e3dbaadf3c88fa572710bf4254d86143)，路径由 `scan_source` 指定。已有环境可直接使用。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.13 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt
```

仅检查或调用这些网络时也可用独立的 `.venv-compare` 环境。用 Python 3.11 安装 `requirements.txt`，指定 PyTorch 2.5.1、torchvision 0.20.1、NumPy 2.2.6 和 scikit-image 0.24.0，将下文的 `.venv/bin/python` 换成 `.venv-compare/bin/python`。

### 模型权重

[作者发布的六个网络](https://github.com/riponazad/ptecho/tree/e6e6965a5cd52445597b51352d2addb748fb50c4)使用[各自的目录](configs.py)。共同整周期训练只用第一行，其余五个可从[原生演示](demo1.py)选择。它们与本仓库在 EchoXFlow 上后训练的权重分开使用。

| 模型 | 作者权重 | 存放目录 | SHA-256 |
|---|---|---|---|
| EchoTracker2 | [`model-0.pth`](https://drive.google.com/file/d/17SiOG8MUpCxK1_MZ-LfIGrH2mDDv329l/view?usp=sharing) | `weights/echotracker2/` | `0ca84cee4e04f808547e103e2608ceae2655272aa7bdc0481ce68f7d07aebb57` |
| LocoTrack | [`model-85.pth`](https://drive.google.com/file/d/1AHYr-yHkXEku90j_2q-qNCkPYa5OnEjq/view?usp=sharing) | `weights/locotrack/` | `65c627a70f8b1e5c2c74686dc1d7c50ec73c1fd90d72c6d595d67228116b5f90` |
| CoTracker3 | [`model-0.pth`](https://drive.google.com/file/d/15ofxRu1H--nsxU6HiLqsY6lZaxgKN5uQ/view?usp=sharing) | `weights/cotracker3/` | `e4d52cede43582c0c99cde1e36d5d35a19af7e223fd480e6dca016cb4c90e911` |
| EchoTracker | [`model-0.pth`](https://drive.google.com/file/d/1e1jt2j4rTHtdwUBqmqYdMcVHU1und66d/view?usp=sharing) | `weights/echotracker/` | `9e4c75972b784c19bda55e35733323f32f0069dba5b4273e0b71f95b5ea33627` |
| PIPs++ | [`model-0.pth`](https://drive.google.com/file/d/1WmLB7s7XCefZqvp4QBqo31uVzTh82OgS/view?usp=sharing) | `weights/pips2/` | `3287deccfd0f845fd5d25bf034483c44f45beb3fe6fa2803b732c2af46cf6c62` |
| SpeckNet | [`model-0.pth`](https://drive.google.com/file/d/19QJJYJ8wKqzL_UbH4JGANn4pP1hHKSiH/view?usp=sharing) | `weights/specknet/` | `e9c87cfbaeb1020fe3729e1c1d52dfbda61208cd44f386a4520b4d3c5c4b6ac7` |

## 共同整周期实验

[echoxflow.py](echoxflow.py) 从 [EchoXFlow 1.0.0 原始数据](../../data/echoxflow/README_zh.md)生成本项目缓存。它核对完整名单、官方划分、切面识别表及每条标注和录像，通过原生时间戳关联五层参考。

在独立 tmux 窗口中使用新目录。运行前确认配置中的 GPU UUID，换卡时给训练命令加 `--gpu-uuid`。每个种子使用独立的输出目录。

```bash
seed=0
out="outputs/echoxflow_cycle3_seed${seed}"
.venv-data/bin/python -B echoxflow.py prepare --config echoxflow_cycle3.json --output "$out" --seed "$seed"
.venv/bin/python -B -u echoxflow.py train --config echoxflow_cycle3.json --output "$out" --seed "$seed"
.venv/bin/python -B echoxflow.py evaluate --config "$out/config.json" --split validation --model finetuned static
```

训练输入为 256×256、36 帧片段。单 GPU、每批一段视频，累计 4 次梯度再更新，四次细化均参与损失。共同协议训练 20 轮，以验证集整周期中层 EPE 最低选模。恢复时在原训练命令追加 `--resume "$out/checkpoints/latest.pth"`，要求配置、清单、源码一致。

| 运行目录 | 用途 |
| --- | --- |
| `prepared/` | 扫描转换缓存和清单 |
| `training/history.jsonl`、`checkpoints/` | 逐轮记录、`best.pth` 和可恢复的 `latest.pth` |
| `evaluation/<划分>/<模型>/` | 指标、`per_video.json`、`per_exam.json`、预测和独立评测记录 `execution/` |
| `config.json`、`runtime_*.json`、`source/` | 实际命令参数、环境、权重及源码身份 |

## 评测

固定配置后将验证命令改为 `--split test`。`--model` 可选 `pretrained`、`finetuned`、`static`。计时单独用 `--model finetuned --benchmark`，前三段预热后全划分三遍。从 CPU 输入计到 CPU 预测，包含设备传输，不含磁盘读取和指标统计。计时记录保存在 `benchmark.json` 和 `benchmark_execution/`。

- 主评测仅输入起始帧的中层查询点，保存 `main_tracks/main_point_indices`。空间注意力依赖查询集合，五层诊断另行推理并保存 `tracks/point_indices`。排除查询帧，缺失参考不插值，越界预测照常计分。
- 整周期、收缩期、舒张期及未标注帧分别计算毫米 EPE 和 SDR@2/3/4（≤）。共同 256 尺度用物理误差乘 `256/视野边长`，原生像素误差乘 `256/255`。L1 δ 用 1/2/4，L2 δ 用 1/2/4/8/16，均严格小于阈值并以 0–1 表示。MTE 先对每点取时间中位数再平均。先汇总视频，再对检查等权，支持 5,000 次检查级配对重采样。

### Synthetic CAMUS

[evaluate_synthetic.py](evaluate_synthetic.py) 核对原始 MAT 大小及 SHA-256，默认加载上述 `checkpoints/best.pth`。冻结权重后，在未参与本项目训练和选模的 98 对仿真上分别评测。

```bash
.venv/bin/python -B -u evaluate_synthetic.py --config "$out/config.json" --variant clean
.venv/bin/python -B -u evaluate_synthetic.py --config "$out/config.json" --variant artifact
```

按 x/z 米制网格采样到方形视野，原矩形外补零区不计有效参考，非有限值用同帧最近有限像素填补。五层各 36 点，中层索引为 72–107，单独推理。序列时间归一化，分为 `whole`、`systole`、`post_es`，不把末帧当成 ED₂。结果分别在 `evaluation/synthetic_clean/` 和 `evaluation/synthetic_artifact/`。重复评测用 `--output` 指定新目录，可用 `--checkpoint` 指定同一训练配置的权重。

### HMC-QU 与 Alessandrini

[evaluate_external.py](evaluate_external.py) 核对完整训练历史、实际配置和源码摘要，固定使用验证集整周期中层 EPE 最低的 `checkpoints/best.pth`。在上文的独立 `.venv-compare` 环境中补装 PyAV。换卡可追加 `--gpu-uuid`，重复评测用 `--output` 指定新目录。

```bash
uv pip install --python .venv-compare/bin/python av==16.0.1
.venv-compare/bin/python -B -u evaluate_external.py hmcqu --config "$out/config.json"
.venv-compare/bin/python -B -u evaluate_external.py alessandrini --config "$out/config.json"
```

- [HMC-QU](../../data/hmcqu/a4c_metadata.json) 从原始 ZIP 按一基闭区间解码。重复视频保留重叠掩码一致且覆盖最长的一条，平局取编号字典序最小者。只从首帧掩码提取闭环，最长环等弧长采样 128 点，其余各取 16 点。整幅灰度图缩放到 256×256，预测回到 224×224 标注网格后按异或填充各环。静止参照保持首帧重建区域。按视频等权汇总非首帧 Dice、ASSD（像素），空预测记 Dice 0、ASSD 为 223√2。
- [Alessandrini](../../data/alessandrini/manifest.json) 从原始 ZIP 读取 A4C 序列，按 `info.x/y` 毫米网格补零到正方形，仅用首帧中层查询点 72–107。首帧和目标帧的 `X_gt` 参考均落在原矩形内才计分，按视频等权汇总非首帧毫米 EPE 和 SDR@2/3/4。静止参照保持首帧坐标。

两个数据集仅用于外部测试。结果在 `evaluation/hmcqu/` 和 `evaluation/alessandrini/` 下，含运行记录、逐视频指标、汇总及预测。HMC-QU 的 `tracks_px` 按 `contour_lengths` 分环，逐帧指标从第 2 帧开始。Alessandrini 的 `main_tracks_mm` 按 `main_point_indices` 对齐参考。

## 上游演示与自定义数据

[交互演示](demo1.py)须提供本地视频和图形界面，选择一帧并沿心肌壁依次点击最多 40 个点。GLS 曲线只近似表示折线长度相对首帧的百分比变化。[样例评测](demo2.py)可用 `data/` 内的 `lv_sample.pkl`、`rv_sample.pkl` 或 `camus_sample.pkl`，默认查询时刻约为序列的 72%。[原始对照动图](assets/model_comparison.gif)与[上游说明](https://github.com/riponazad/ptecho#readme)提供演示细节。

```bash
.venv/bin/python demo1.py --video_path /path/to/video.mp4
.venv/bin/python demo2.py --data_path data/lv_sample.pkl --model_names='("EchoTracker2",)'
```

交互演示的 `--default_models` 和样例的 `--model_names` 都可选多个已安装模型。样例 pickle 包含带批次维度的 `frames`、`trajs`、`visibility`。自定义训练的 Dataset 每条返回 `frames[T,H,W,C]`（0–255）、归一化的 `trajs[T,N,2]`（x、y）和有效性 `visibs[T,N]`。在[模型接口](models/net.py)中微调使用 `load(path=..., eval=False)`。不指定共同协议的通用训练入口按 L1 δ 平均值选模，平局时取 MTE 更低者。

## 引用与许可

原项目请求引用以下两篇论文。额外使用其他模型时也请引用对应原作。

```bibtex
@article{azad2026echotracker2,
  title={EchoTracker2: Enhancing Myocardial Point Tracking by Modeling Local Motion},
  author={Azad, Md Abulkalam and Holmstr{\o}m, Vegard and Nyberg, John and Lovstakken, Lasse and Dalen, H{\aa}vard and Grenne, Bj{\o}rnar and {\O}stvik, Andreas},
  journal={arXiv preprint arXiv:2605.12140},
  year={2026}
}

@InProceedings{Azad_2025_ICCV,
    author    = {Azad, Md Abulkalam and Nyberg, John and Dalen, Havard and Grenne, Bj{\o}rnar and Lovstakken, Lasse and {\O}stvik, Andreas},
    title     = {Taming Modern Point Tracking for Speckle Tracking Echocardiography via Impartial Motion},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops},
    month     = {October},
    year      = {2025},
    pages     = {1115-1124}
}
```

| Model | Original paper |
|---|---|
| `EchoTracker2`, `SpeckNet` | Already covered by the two papers above |
| `EchoTracker` | Azad et al., *EchoTracker: Advancing Myocardial Point Tracking in Echocardiography*, MICCAI 2024 — [repo](https://github.com/riponazad/echotracker) |
| `LocoTrack` | Cho et al., *Local All-Pair Correspondence for Point Tracking*, ECCV 2024 — [repo](https://github.com/cvlab-kaist/locotrack) |
| `CoTracker3` | Karaev et al., *CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos*, ICCV 2025 — [repo](https://github.com/facebookresearch/co-tracker) |
| `PIPs++` | Zheng et al., *PointOdyssey: A Large-Scale Synthetic Dataset for Long-Term Point Tracking*, ICCV 2023 — [repo](https://github.com/aharley/pips2) |

### 上游许可声明

This project uses a multi-license structure due to third-party code inclusion.

| Component | License |
|---|---|
| Original code (EchoTracker, EchoTracker2, SpeckNet, demos, utils) and all model weights/checkpoints released from this repository | [CC BY-NC 4.0](LICENSE) |
| CoTracker3 integration code (`models/cotracker3.py`, `models/cotracker/`) — [source](https://github.com/facebookresearch/co-tracker) | [CC BY-NC 4.0](https://github.com/facebookresearch/co-tracker/blob/main/LICENSE.md) |
| LocoTrack integration code (`models/locotrack.py`) — [source](https://github.com/cvlab-kaist/locotrack) | Apache License 2.0 |
| PIPs++ integration code (`models/pips2.py`) — [source](https://github.com/aharley/pips2) | MIT License |

This project's original code and model weights are free to use for **noncommercial purposes only** (e.g., academic research, education, personal projects), with attribution. This covers all checkpoints released from this repository, including the fine-tuned LocoTrack, CoTracker3 and PIPs++ checkpoints produced by this project — see [模型权重](#模型权重). **Commercial use is not permitted under this license.** If you wish to use this project's code or weights for commercial purposes, you must obtain a separate commercial license agreement. Commercial licensing is handled by NTNU Technology Transfer AS (NTNU TTO) — you can reach out to them directly, or contact md.a.azad@ntnu.no or andreas.ostvik@ntnu.no, who will coordinate with NTNU TTO.

If you use other, third-party pretrained models alongside this project (e.g., a base LocoTrack, CoTracker3 or PIPs++ checkpoint from its original source), check that model's own license terms separately — they are not covered by this project's license.

When using this project, retain the respective license notices for each component. See the [`LICENSE`](LICENSE) file for full terms.
