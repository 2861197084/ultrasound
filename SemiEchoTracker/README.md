# SemiEchoTracker：EchoXFlow A4C 三点实验

本目录沿用 Wu 等人的检测器、双向跟踪器和 PAST，实现 EchoXFlow A4C 三解剖点训练与评测。入口为 `train.py`、`test.py`；各实验在 `results/echoxflow/<运行名>/` 保存配置、模型、预测、指标和实验报告。

论文：Han Wu 等，*Semi-Supervised Landmark Tracking in Echocardiography Video via Spatial-Temporal Co-Training and Perception-Aware Attention*，IEEE TMI，2026，[DOI](https://doi.org/10.1109/TMI.2026.3651389)。作者未公开 guided-DINOv2 的预训练流程，本实验使用公开 DINOv2 ViT-S/14 并冻结骨干，其余模块随机初始化，因此属于现有数据上的方法实现实验，不等同于论文原始数据集和预训练条件下的数值复现。

## 论文与实现

| 部分 | 实现 |
|---|---|
| 冻结 DINOv2 特征 | `models/dinov2.py`，显式指定源码和权重，严格加载 |
| PAST 空间与时间注意力 | `models/agent_attention.py`，`models/SemiEchoTracker.py`，3 层、Top-K 32、8 个头 |
| 逐帧检测与双向跟踪 | `models/GCN.py`；沿用 `conv_mlp_keypoint_cnn_gcn_noxy` 和分离图参数 |
| 端点监督、前后向一致性、速度及协同损失 | `train.py`；坐标项为逐点欧氏距离，前后向与协同项只使用中间帧，速度对应同一中间帧两侧的到达步 |
| 推理与评测 | `test.py`；仅运行检测器，不输入真实关键点、不平滑 |

检测器与两个跟踪方向分别计算协同距离后相加。训练只用端点标签初始化和监督跟踪器；验证依据检测器在全部 10 帧上的毫米 MRE 选择最佳检查点。

## 与整周期点追踪方法的三点副表

本轮采用**公开 DINOv2 ViT-S/14 版本**，保持检测器、双向跟踪器、PAST、10 帧 ED→ES 及端点三点监督。guided-DINOv2 预训练资源仍未由官方提供；本协议记录该初始化差异。DINOv2 固定源码 `7764ea0f912e53c92e82eb78a2a1631e92725fc8` 保存在本项目 `vendor/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8/`，训练不引用其他模型项目的源码。

`dataset/echoxflow_cycle3_protocol.json` 固定共同的 ED₁→ED₂ 队列，SHA-256 为 `a5224cf2341d9a46802b57dad6e23a8c89cb53b4a1425e0d5179ead591deae89`。队列原有 **157 / 58 / 63** 段，排除 2 段收缩期不足 10 个真实帧的训练样本后，副表为 **155 / 58 / 63** 段、**154 / 57 / 62** 个检查，仍使用官方 fold 0–2 / 3 / 4。时相是软件面积和 QRS 的代理；三点是软件轮廓中的固定索引。

ED→ES 取 `rint(linspace(raw_ED, raw_ES, 10))`，均为实际图像；各帧参考取最近轮廓，端点使用冻结的 ED/ES 轮廓。点顺序为 `[心尖代理点, ED 物理 x 较小的基底点, ED 物理 x 较大的基底点]`，心尖代理点是 ED 内膜中距两基底中点最远者。训练缓存仅存两端标签；验证和测试存 10 帧参考。各方法使用相同物理视野、病例、10 帧和三点。

```bash
cd /root/ultrasound/SemiEchoTracker
.venv-data/bin/python -B dataset/prepare_echoxflow.py \
  --cycle-protocol dataset/echoxflow_cycle3_protocol.json \
  --output data/cycle3/echoxflow --workers 2

OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
.venv-train/bin/python -B -u train.py \
  --data_dir /root/ultrasound/SemiEchoTracker/data/cycle3 --data_type echoxflow \
  --backbone_source public \
  --backbone_repo /root/ultrasound/SemiEchoTracker/vendor/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8 \
  --backbone_checkpoint /root/ultrasound/SemiEchoTracker/weights/dinov2_vits14_pretrain.pth \
  --training_mode semi --optimizer adam --lr 0.001 --weight_decay 0 \
  --warmup_epochs 0 --epochs 300 --seed 0 --precision fp32 \
  --batch_size 4 --grad_accum_steps 1 --num_workers 4 \
  --tracking_supervised 1 --tracking 0.1 --velocity 0.1 --mutual_consistency 1 \
  --agent_num 32 --attention_layers 3 --best_metric err_init --run_tag cycle3_seed0

.venv-train/bin/python -B test.py --checkpoint results/echoxflow/cycle3_seed0/best_model.pth \
  --split val --batch_size 4 --no_visuals
```

运行前用 `CUDA_VISIBLE_DEVICES` 选择空闲 GPU。种子 1、2 只更改 `--seed`、`--run_tag`，从公开初始化重新训练。验证集全部帧毫米 MRE 选模；按论文报告全部帧、端点、中间帧及各点 MRE、SDR@2/3/4 mm。训练日志记录每轮实际时间、显存和图像访问量。300 轮对应 465,000 帧训练图像访问，验证单独计算。

共同协议独立评测还输出 256 尺度的 L1/L2 δ 和逐点时间中位误差 MTE：δ 严格小于阈值，SDR 小于等于毫米阈值。`test.py` 追加 `--benchmark --batch_size 1` 可单独测量检测器推理，前三段视频预热后按固定顺序测完整划分三遍，从预处理完成的 CPU 输入到 CPU 预测输出，包含搬运与 DINO 特征，排除读取与指标计算。结果和源码保存在对应 `outputs/<split>/benchmark.json`、`benchmark_source.tar.gz`，保留原精度预测与指标。

正常推理只输入视频。上述验证命令输出 `outputs/val/predictions.npz`；配置固定后用 `--split test` 输出 `outputs/test/predictions.npz`。其中 `patient_name` 为共同周期 ID；`pred[N,10,3,2]` 为输入像素坐标，`input_to_mm[N,3,3]` 为毫米变换，`frame_indices[N,10]` 和 `timestamps_seconds[N,10]` 指定实际图像。把该文件作为独立输入副本交给各追踪器，仅用 ED 预测初始化，组合行命名为“共同检测器初始化＋MaskEcho/M2P/EchoTracker2”。这张表评价自动定位与传播，任意点三 mask 训练效果由主表承担。

三种子选模、验证指标及共同初始化结果见[共同三点协议的公开 DINOv2 三种子对照](/root/ultrasound/SemiEchoTracker/results/echoxflow/cycle3_seed0/experiment_report.md)。

## 环境

数据准备使用本项目的 Python 3.13 环境 `.venv-data/`。官方扫描转换源码固定为 `b782e0a4e3dbaadf3c88fa572710bf4254d86143`，保存在 `vendor/echoxflow-b782e0a4e3dbaadf3c88fa572710bf4254d86143/`，含原始许可证；源码缺失时从[该固定版本](https://github.com/Ahus-AIM/EchoXFlow/tree/b782e0a4e3dbaadf3c88fa572710bf4254d86143)恢复到此目录。数据环境可在本项目目录重建：

```bash
python3.13 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt
```

## 引用

```bibtex
@article{wu2026semiechotracker,
  title={Semi-Supervised Landmark Tracking in Echocardiography Video via Spatial-Temporal Co-Training and Perception-Aware Attention},
  author={Wu, Han and Chen, Haoyuan and Zhou, Lin and Xu, Qi and Cui, Zhiming and Shen, Dinggang},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  doi={10.1109/TMI.2026.3651389}
}
```
