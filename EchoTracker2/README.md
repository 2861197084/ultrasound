# EchoTracker2 整周期心肌点追踪对照

本目录基于 [PTEcho](https://github.com/riponazad/ptecho) 的 [EchoTracker2（MICCAI 2026）](https://papers.miccai.org/miccai-2026/0334-Paper3869.html)。模型以局部时空特征和迭代更新追踪查询点。共同实验从官方超声预训练权重出发，用 EchoXFlow **逐帧中层点轨迹**后训练，属于强监督参照。

- 共同队列使用 [echoxflow_cycle3.json](echoxflow_cycle3.json) 与[冻结协议](echoxflow_cycle3_protocol.json)。[实验报告](outputs/echoxflow_cycle3_seed0/experiment_report.md)汇总训练、验证、测试与计时。
- 脚本默认的 `echoxflow_a4c.json` 是另一套协议。运行共同队列时须显式指定配置。名称中的 `cycle3` 指与三张 mask 方法共用的周期和时相，训练监督仍为轨迹。

## 环境与模型权重

以下命令均在 `EchoTracker2/` 下执行。训练与演示需要 CUDA GPU、PyTorch 和系统 ffmpeg。数据准备使用独立的 Python 3.13 环境及[固定版官方扫描转换代码](https://github.com/Ahus-AIM/EchoXFlow/tree/b782e0a4e3dbaadf3c88fa572710bf4254d86143)，路径由 `scan_source` 指定。已有环境可直接使用。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.13 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt
```

### 模型权重

共同实验仅需首行权重。运行其他演示模型时再按需准备。移动文件时同步更新[演示路径](configs.py)或训练配置的 `checkpoint`。

| Model | Checkpoint | Destination |
|---|---|---|
| EchoTracker2 | [`model-0.pth`](https://drive.google.com/file/d/17SiOG8MUpCxK1_MZ-LfIGrH2mDDv329l/view?usp=sharing) | `weights/echotracker2/` |
| LocoTrack | [`model-85.pth`](https://drive.google.com/file/d/1AHYr-yHkXEku90j_2q-qNCkPYa5OnEjq/view?usp=sharing) | `weights/locotrack/` |
| CoTracker3 | [`model-0.pth`](https://drive.google.com/file/d/15ofxRu1H--nsxU6HiLqsY6lZaxgKN5uQ/view?usp=sharing) | `weights/cotracker3/` |
| EchoTracker | [`model-0.pth`](https://drive.google.com/file/d/1e1jt2j4rTHtdwUBqmqYdMcVHU1und66d/view?usp=sharing) | `weights/echotracker/` |
| PIPs++ | [`model-0.pth`](https://drive.google.com/file/d/1WmLB7s7XCefZqvp4QBqo31uVzTh82OgS/view?usp=sharing) | `weights/pips2/` |
| SpeckNet | [`model-0.pth`](https://drive.google.com/file/d/19QJJYJ8wKqzL_UbH4JGANn4pP1hHKSiH/view?usp=sharing) | `weights/specknet/` |

## 共同整周期实验

[echoxflow.py](echoxflow.py) 从只读的 `../data/echoxflow/raw/` 生成本项目缓存。协议 SHA-256 为 `a5224cf2341d9a46802b57dad6e23a8c89cb53b4a1425e0d5179ead591deae89`。基于软件轮廓面积与心电 QRS 核对 ED₁ 至 ED₂，按官方 0–2、3、4 折划分为 157、58、63 段 A4C 视频。

在独立 tmux 窗口中使用新目录。运行前确认配置中的 GPU UUID，换卡时给训练命令加 `--gpu-uuid`。更换种子时同步修改 `seed` 和 `out`。已有目录只有清单、缺少样本文件时，在新目录重新准备。

```bash
seed=0
out="outputs/echoxflow_cycle3_seed${seed}_new"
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

### 三解剖点

共同副表仅纳入 ED 到 ES 有十个真实帧的 155/58/63 段视频。把同种子公开 DINOv2 版 SemiEchoTracker 的预测文件独立复制到本运行的 `inputs/`，使用 ED 检测作为初值。例示验证命令如下。

```bash
.venv/bin/python -B echoxflow.py evaluate --config "$out/config.json" --split validation --model finetuned \
  --landmark-initialization "$out/inputs/semiecho_val_predictions.npz"
```

按病例、帧号和时间戳核对，只读取 `pred[:,0]` 及坐标转换用于初始化。全部帧、端点和中间帧的 MRE、SDR 与共同尺度指标见 `common_detector_landmarks/`。计时只含追踪器。

### Synthetic CAMUS

[evaluate_synthetic.py](evaluate_synthetic.py) 核对原始 MAT 大小及 SHA-256，默认加载上述 `checkpoints/best.pth`。冻结权重后，在未参与本项目训练和选模的 98 对仿真上分别评测。

```bash
.venv/bin/python -B -u evaluate_synthetic.py --config "$out/config.json" --variant clean
.venv/bin/python -B -u evaluate_synthetic.py --config "$out/config.json" --variant artifact
```

按 x/z 米制网格采样到方形视野，原矩形外补零区不计有效参考，非有限值用同帧最近有限像素填补。五层各 36 点，中层索引为 72–107，单独推理。序列时间归一化，分为 `whole`、`systole`、`post_es`，不把末帧当成 ED₂。结果分别在 `evaluation/synthetic_clean/` 和 `evaluation/synthetic_artifact/`。重复评测用 `--output` 指定新目录，可用 `--checkpoint` 指定同一训练配置的权重。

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
