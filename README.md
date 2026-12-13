# 超声跟踪实验项目

本仓库研究如何只给少数几帧标出心肌区域，就让模型在一次心跳中持续追踪指定位置。主方法 [MaskEcho](MaskEcho/README.md) 在训练时使用稀疏区域标注（mask），预测时根据视频、起始点和成像信息输出逐帧轨迹。

研究问题、相关文献和验证方案见[论文选题与研究设计](MaskEcho/research_plan.md)。各模型的环境、配置与运行方式见下表。

## 方法与项目目录

| 目录 | 方法与用途 |
| --- | --- |
| [MaskEcho](MaskEcho/README.md) | 从起始帧匹配到各目标帧，用稀疏轮廓和图像纹理学习位移 |
| [m2p](m2p/README.md) | DINOv2-B/14 与 mask 几何约束的弱监督点追踪对比 |
| [EchoTracker2](EchoTracker2/README.md) | 轨迹监督的超声点追踪对比 |
| [SemiEchoTracker](SemiEchoTracker/README.md) | 端点监督的三解剖点检测与跟踪对比，使用公开 DINOv2 版本 |
| [TAPNet](TAPNet/README.md) | 官方 TAP-Net 通用点追踪模型，使用本任务的完整轨迹监督训练 |
| [PIPsPlusPlus](PIPsPlusPlus/README.md) | 官方 PIPs++ 迭代点追踪模型，使用本任务的完整轨迹监督微调 |
| [MyoTracker](MyoTracker/README.md) | 轻量心肌点追踪模型，使用本任务的完整轨迹监督从头训练 |
| [data](data/) | 共享原始数据、公共元数据与许可证 |

各模型独立维护源码、配置、派生数据与结果。共同整周期协议使用 EchoXFlow 的 0–2 折训练、3 折验证、4 折测试。其他划分的权重与结果须分开使用。团队协作要求见 [AGENTS.md](AGENTS.md)。

## 实验文档

实验设置、结果和分析保存在对应项目的 `runs/`、`outputs/` 或 `results/` 内，由各运行的实验文档承载。各模型 README 提供报告入口；多种子或多模型对照集中维护一份报告并引用成员运行结果。
