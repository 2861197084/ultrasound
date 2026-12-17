# SemiEchoTracker 方法源码

本目录保留 [Wu 等人的半监督心超解剖标志点方法](https://doi.org/10.1109/TMI.2026.3651389)及其本地实现。模型从视频中检测预定义的解剖位置。整周期心肌点追踪则把用户给出的起点作为输入，两种任务的初始信息和误差来源不同，不能直接排名。

[作者发布的实现](https://github.com/Fitz-Fitz/SemiEchoTracker/tree/ee145d07334e784c518a787dcd41c0efd0fe4209)另见[对照方法索引](../README.md)。作者版推理也只用检测器，仓库未提供 guided-DINOv2 的预训练流程。本目录的训练、数据准备与测试不依赖作者版。

## 代码入口

- `models/dinov2.py` 加载并冻结公开 DINOv2 ViT-S/14。作者的 guided-DINOv2 预训练条件没有复现。
- `models/agent_attention.py`、`models/SemiEchoTracker.py` 和 `models/GCN.py` 实现时空注意力、检测器和双向跟踪器。
- [数据准备](dataset/prepare_echoxflow.py)读取本项目的[整周期名单](dataset/echoxflow_cycle3_protocol.json)，从 ED₁ 到 ES 取十个实际视频帧。若不足十帧则显式记录。模型只使用首尾帧的标志点监督，`test.py` 执行检测器推理。

模型权重和依赖由本目录独立管理。入口参数可通过相应模块的 `--help` 查看。
