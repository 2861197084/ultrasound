# 超声心肌点追踪

给定心尖四腔心视频和第一次舒张末期的心肌起点，预测到下一次舒张末期的逐帧坐标。主方法在训练时使用稀疏心肌区域标注，推理时使用视频、起点与成像信息。

| 要做的事 | 入口 |
| --- | --- |
| 确认预训练来源、病例隔离、对照条件和评测指标 | [研究设计](MaskEcho/research_plan.md) |
| 阅读主模型、准备数据或运行训练与评测 | [MaskEcho](MaskEcho/README.md) |
| 查找 M2P、EchoTracker2、MyoTracker、PIPs++、TAP-Net、SemiEchoTracker 等模型与公开权重 | [comparisons](comparisons/README.md) |
| 核对公共原始数据和 EchoXFlow 版本 | [data](data/) · [EchoXFlow 说明](data/echoxflow/README_zh.md) |

各模型独立维护源码、配置、派生数据与运行目录。公共原始数据只读。实验设置、日志、预测、检查点与实验文档保存到对应模型的运行目录。协作要求见 [AGENTS.md](AGENTS.md)。
