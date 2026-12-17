# 心肌点追踪对照方法索引

按任务查找模型、权重和可用接口。数据隔离、监督预算和可比指标见[研究设计](../MaskEcho/research_plan.md)。各方法独立维护代码、配置和依赖，只共享[原始数据](../data/)。公开权重及上游源码的获取方式见各方法说明。

## 按任务选择入口

| 目录 | 可用入口 | 监督和比较范围 |
| --- | --- | --- |
| [m2p](m2p/README.md) | `m2p_lab.pipeline` | 从有效标注帧抽取图像对，使用区域监督，单列标注预算 |
| [EchoTracker2](EchoTracker2/README.md) | `echoxflow.py` | 公开超声权重和中层轨迹监督 |
| [MyoTracker](MyoTracker/README.md) | `experiment.py` | 随机初始化，完整轨迹监督 |
| [PIPsPlusPlus](PIPsPlusPlus/README.md) | `baseline.py` | 官方 PointOdyssey 权重和完整轨迹监督 |
| [TAPNet](TAPNet/README.md) | `tapnet_echo` | TAP-Net 用轨迹监督，TAPIR 和 BootsTAPIR 提供离线推理 |
| [SemiEchoTracker](SemiEchoTracker/README.md) | `train.py`、`test.py` | 检测预定义解剖标志点，单独讨论 |
| [八个首帧查询接口](#首帧查询接口) | 各自的 `tracking.py` | 传统匹配、光流、点追踪与配准。需要按同一协议接入计分 |
| [上游实现](#仅供查阅的上游实现) | 作者仓库与固定版本 | 仅供查阅，未作为整周期任务的可运行对照 |

运行时先进入对应模型目录。六个模型各自保存一份[同一筛法](../data/echoxflow/README_zh.md)生成的 EchoXFlow 1.0.0 名单，各自从原始数据生成缓存。名单中的三处时相只定位心跳，训练允许使用的标注因方法而异。SemiEchoTracker 在相同来源视频上取收缩段做标志点检测，不进入整周期点追踪主表。八个首帧查询接口接收数组，尚无独立的数据准备或计分入口。

## 按论文定位代码

| 论文 | 本项目可以使用的部分 | 比较边界 |
| --- | --- | --- |
| [CardiacPULSE，MICCAI 2026](https://papers.miccai.org/miccai-2026/0150-Paper1789.html) 与 [CardiacPhase，MICCAI 2025](https://papers.miccai.org/miccai-2025/0478-Paper4211.html) | 两套自动选择舒张末期与收缩末期的源码见下表。可用于核查五帧监督的选帧成本 | 预测候选时相，不能输出心肌点轨迹。若用最近候选计时差，另需统计重复、漏检和完整周期选错的比例 |
| [EchoTracker2，MICCAI 2026](https://papers.miccai.org/miccai-2026/0334-Paper3869.html) 表 4 | [PTEcho 网络](EchoTracker2/models/)与[六份作者权重](EchoTracker2/README.md#模型权重)覆盖 EchoTracker2、PIPs++、SpeckNet、EchoTracker、CoTracker3 离线版、LocoTrack 基础版 | [原生演示](EchoTracker2/demo1.py)支持六者。共同队列的 EchoTracker2 训练入口只训练该模型。[PIPs++ 独立实验](PIPsPlusPlus/README.md)的初始化与这份 PTEcho 权重需分开 |
| [EchoDiST，预印本](https://arxiv.org/html/2610.11431v1) 表 2 | [VoxelMorph](VoxelMorph/tracking.py)、[TransMorph2D](TransMorph2D/tracking.py) 有二维接口。另五个原始实现见下表 | 论文说明投稿时未公开主模型。尚未取得作者的心超训练权重、二维移植细节与病例名单，不把其他实现冠以 EchoDiST 名称 |
| [PIPsUS，ASMUS](https://arxiv.org/html/2403.04969v1) 表 4 | [PIPsUS](PIPsUS/tracking.py)、[Fast NCC](NCC/tracking.py)、[RAFT](RAFT/tracking.py)，教师模型见 [PIPs++](PIPsPlusPlus/README.md) | 使用发布的在线头。去除运动历史的 PIPsUScorr 是论文内部消融。论文里的 RAFT 经超声微调，本地通用权重仅作迁移起点 |
| [心超 GMA，JMI 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12476231/) | [GMA、Shaded-GMA 与 Farnebäck](EchoGMA/tracking.py)共用相邻帧光流转点轨迹的代码 | 两份网络权重使用仿真运动监督。只使用光流分支，未移植分割和临床应变计算 |
| [TAS-Net-D，STACOM 2026](https://arxiv.org/html/2609.09577v1) 表 1 | [MyoTracker](MyoTracker/README.md)、[EchoTracker 与 CoTracker3](EchoTracker2/README.md#模型权重) | [作者仓库](https://github.com/ThierryJudge/cardiac-motion/tree/b7e566a635c3f675c1c8d438a10629df910b9363)仅有说明，未取得 TAS-Net、TAS-Net-D 和 TAS-1K。现有权重不代表论文的统一仿真训练条件 |
| [TR-net，WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Oh_Semi-supervised_Key-Point_Estimation_for_Echocardiography_Video_WACV_2026_paper.pdf#page=6) 表 1 | [KLT](KLT/tracking.py)、[TAPIR、BootsTAPIR](TAPNet/README.md#离线点追踪接口)、EchoTracker、[CoTracker2 和 CoTracker3 在线、离线版](CoTracker/tracking.py)。EchoGLAD、EchoNet-LVH 见下表 | 未取得 TR-net、SK-net 及其[高帧率散斑追踪对照](https://pubmed.ncbi.nlm.nih.gov/29733276/)的具体实现。检测四个固定解剖点与给定查询点的误差不能混排 |
| [CoTracker3，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.pdf) 表 1 | [两种训练条件、两种推理模式](CoTracker/tracking.py) | `baseline` 只用 Kubric，`scaled` 增加真实视频的教师伪标签。与上方 PTEcho 的心超权重分开 |
| [SemiEchoTracker，TMI 2026](https://doi.org/10.1109/TMI.2026.3651389) 表 I–III | [本地实现](SemiEchoTracker/README.md)和下表的作者源码、EchoGLAD、EchoGraphs、EchoSTGNet | 原文还比较 U-LanD、CeLDA、HYATT-Net、U-Net 和 HRNet 等定位方法，未取得这些方法在该文中的训练配置与权重 |
| [Track-On-R，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Aydemir_Real-World_Point_Tracking_with_Verifier-Guided_Pseudo-Labeling_CVPR_2026_paper.pdf) | 见下表的跟踪器、轨迹可信度模型及多教师接口 | 通用视频预训练，需另获 DINOv3 权限。教师输出和伪标签选择模型都要申报 |
| [M2P](https://arxiv.org/html/2603.17813v1) | [本地方法实现](m2p/README.md)按全部有效标注帧抽对 | 原生公开基准是自然视频，目标域区域标注数量与稀疏方案分列 |

## 首帧查询接口

在仓库根目录操作。以下命令在同一 Python 3.11 环境检查八个目录中的接口，单独使用时只安装相应目录的依赖。GMA 与 CoTracker 加载权重还需要下文的作者源码。TAPIR 与 PTEcho 使用各自目录的环境。

```bash
uv venv --python 3.11 comparisons/.venv
py=comparisons/.venv/bin/python
uv pip install --python "$py" -r comparisons/CoTracker/requirements.txt \
  -r comparisons/EchoGMA/requirements.txt -r comparisons/KLT/requirements.txt \
  -r comparisons/NCC/requirements.txt -r comparisons/RAFT/requirements.txt \
  -r comparisons/PIPsUS/requirements.txt -r comparisons/VoxelMorph/requirements.txt \
  -r comparisons/TransMorph2D/requirements.txt
"$py" -B -m unittest comparisons.CoTracker.test_tracking comparisons.EchoGMA.test_tracking comparisons.KLT.test_tracking \
  comparisons.NCC.test_tracking comparisons.RAFT.test_tracking \
  comparisons.PIPsUS.test_tracking comparisons.VoxelMorph.test_tracking comparisons.TransMorph2D.test_tracking
```

- 输入 `frames` 是已按同一物理视野转换的 `uint8[T,256,256]` 灰度视频，`xy` 为第 0 帧的 `[N,2]` 像素中心坐标，顺序 `(x,y)`，范围 0 到 255。输出为同一坐标系下的 `[T,N,2]`。图像、点与网络放在同一设备。KLT 和 NCC 使用 NumPy 和 CPU，其余接口使用 PyTorch。
- 这些函数不缩放原图、不选时相、不读取后续标注，也不执行训练或整队列计分。接入评测时要用该视频自己的像素到毫米变换，排除起始帧，不能删去模型跟丢的点。各模型需独立准备数据和保存配置。
- `vendor/` 保存本方法需要的作者实现和已发布的许可。模型权重与作者附带的原始清单保存在各自 `weights/` 下，不随 Git 分发。

```python
from comparisons.PIPsUS.tracking import load_model, track

model = load_model("comparisons/PIPsUS/weights/best_val-000000042.pth")
tracks = track(model, frames, xy)
```

| 方法与上游版本 | 接口与坐标约定 |
| --- | --- |
| [PIPsUS](https://github.com/aliciachenw/PIPsUS/tree/589845a9e3b9574c475029d6130a344457840604) | 取 `nets/pipsUS.py` 的在线头及其采样、位置编码，略去预训练时临时使用的教师更新头。按 `inference_pipsUS.py` 保留首帧和最近四次预测，默认六次更新。严格读取 `model_state_dict` |
| [CoTracker](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d) | `load_model(path, variant=...)` 选择 `cotracker2`、`cotracker3_offline` 或 `cotracker3_online`，再调用 `track(model, frames, xy)`。按作者的 `(t,x,y)` 查询，保留原生内部缩放和辅助点设置。CoTracker2 至少五帧，CoTracker3 在线版每段重新初始化，16 帧窗口每次前进 8 帧，保留末尾短窗 |
| [KLT](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) | `track(frames, xy)` 用 OpenCV 金字塔 Lucas–Kanade 光流，固定 21×21 窗口、最高第 3 层，沿预测位置迭代。使用给定查询，不重选角点。跟丢会报告帧号和点编号。参数沿用 OpenCV 默认值，TR-net 未给出相同细节 |
| [NCC](https://github.com/aliciachenw/PIPsUS/blob/589845a9e3b9574c475029d6130a344457840604/baseline/NCC/ncc_tracker.py) | `track(frames, xy)` 逐帧匹配。沿用整数像素中心、半径 10 模板、搜索半径参数 40 和零填充。没有有效搜索区域或纹理恒定时明确报错，须记录失败，不能改为静止或只统计成功病例 |
| [RAFT](https://github.com/princeton-vl/RAFT/tree/2888e15a51fa41140771d3f498ed8023cff098d1) | `load_model(path)` 加载完整尺寸网络。`track(model, frames, xy, iters=20)` 在前一预测点双线性采样相邻帧 `(dx,dy)` 并累加。越界只延拓边界光流，不裁回坐标。适配采用原生 PyTorch 相关层 |
| [心超 GMA](https://github.com/ArBioIIMAS/echo-gma/tree/6befd46a196746d1dd5c7445f1888b4b7d6ec254) | `load_model(path)`、`track(model, frames, xy)` 使用作者单头网络，每帧对更新 12 次。`track_farneback(frames, xy)` 用 CPU 张量和作者 `strain.py` 的 OpenCV 参数。两者按上一预测位置双线性采样，越界延拓边界光流。统一的 256 视野与首帧点任务为本地适配 |
| [VoxelMorph](https://pypi.org/project/voxelmorph/0.3.4/) | `build_model()` 调用官方 `VxmPairwise`，二维单通道，`integration_steps=0`。`source` 为当前帧，`target` 为首帧。调用 `track` 前加载相同结构的训练参数并设为 `eval()` |
| [TransMorph2D](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/tree/6357a1d7fc44c36db9b1d1ccaa372409253142cf/RaFD/TransMorph2D) | `build_model()` 使用 RaFD 的二维基础配置，保留主网络并调整包内导入。输入按当前帧、首帧拼接。与 VoxelMorph 一样，构造函数不含心超权重，不能把随机网络当作已训练基线 |

两个配准接口都在首帧网格上查“当前帧哪个位置会被采样到这里”，把返回的行列位移 `(dy,dx)` 换回 `(dx,dy)` 加到首帧查询点。每帧独立对首帧配准。调换输入顺序会改变位移方向，非刚性场一般不能直接取负求逆。

### 作者源码与权重

CoTracker 使用本地 `CoTracker/vendor/co-tracker/` 内固定提交的 `hubconf.py` 与 `cotracker/` 包，按 [Meta 发布说明](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/README.md)遵循 CC BY-NC 4.0。重建时把上表链接对应提交的源代码放在该路径，再从下表的固定版本获取权重。加载时只读本地文件。在线版仍有窗口带来的延迟，不能视作只看当前帧及过去帧。

心超 GMA 仓库未见独立许可，作者原文件仅在本地 `EchoGMA/vendor/echo-gma/` 中查阅。若需重建，按上表固定提交保留 `GMA model and GLS index/core/`，将同级 `checkpoints/` 中的两份权重放入下表目录。原网络使用顶层模块名，请在独立进程里设置导入路径，在仓库根目录运行以下检查。

```bash
core="$PWD/comparisons/EchoGMA/vendor/echo-gma/GMA model and GLS index/core"
PYTHONPATH="$core" comparisons/.venv/bin/python -B -c \
  'from comparisons.EchoGMA.tracking import load_model; load_model("comparisons/EchoGMA/weights/gma-echo.pth")'
```

| 发布入口 | 存放位置 | SHA-256 |
| --- | --- | --- |
| [作者 EchoNet 权重和清单](https://github.com/aliciachenw/PIPsUS/tree/589845a9e3b9574c475029d6130a344457840604#model-download-link) | `PIPsUS/weights/best_val-000000042.pth` | `dab918c23a38c5a21a473fe3b58fc96dce5c853c09aff834cff9310f601e0d05` |
| 同一包的划分，最后一列为用途 | `PIPsUS/weights/FileList_mini.csv` | `8ec0276a6daffa6fbb179df19d8585e77bcef84476f2f370ae85a4a7ead828a0` |
| [作者 models.zip](https://github.com/princeton-vl/RAFT/blob/2888e15a51fa41140771d3f498ed8023cff098d1/download_models.sh) | `RAFT/weights/raft-kitti.pth` | `b9d170362415e1a27bd8402ee966a3ddf0d60df9b2df2c0b4949f5ced490a9e6` |
| [CoTracker2](https://huggingface.co/facebook/cotracker/tree/60495999ebd33af25fc51d89f83d1d6de3bc18a5) | `CoTracker/weights/cotracker2.pth` | `362f5274376d610dc987b6daf2c2fefe63e06e1835f4ec1a10d0a15c5a4eef4f` |
| [CoTracker3 离线](https://huggingface.co/facebook/cotracker3/tree/bf55ea50d4390e1820a267f131cd6587240fb2c5) | `CoTracker/weights/baseline_offline.pth` | `da09bbac871f7398e5b29c4de5213652658949737bc158840b101678ba8ad1df` |
| 同一目录，离线 | `CoTracker/weights/scaled_offline.pth` | `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834` |
| 同一目录，在线 | `CoTracker/weights/baseline_online.pth` | `8b30b2f239de9987323b729d9115cc5163720a07348a97d045095cd9ebdb7b3a` |
| 同一目录，在线 | `CoTracker/weights/scaled_online.pth` | `205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218` |
| [GMA](https://github.com/ArBioIIMAS/echo-gma/tree/6befd46a196746d1dd5c7445f1888b4b7d6ec254/GMA%20model%20and%20GLS%20index/checkpoints) | `EchoGMA/weights/gma-echo.pth` | `e2dff589b82b02385fd65bff5b5d060aa5aef3cc25ec4df866d24adcffb90772` |
| 同一目录的增强版 | `EchoGMA/weights/gma-echo-aug.pth` | `028b6ce188dbe5d7ea11042048b808988a7442573a3ed282e8732a0b70b52b65` |

## 仅供查阅的上游实现

`upstream/` 是本地查阅用的独立源码目录，保留相关代码的原始布局、说明及作者发布的许可，未下载附带的病例数据和媒体示例。源码摘录和权重不随 Git 分发。下表链接固定在对应提交，重新获取时按链接下载该提交的源代码，各项目遵循自身许可。这里的包不会被上面的点追踪接口导入。

| 目录与作者实现 | 阅读入口及限制 |
| --- | --- |
| [CardiacPulse](https://github.com/xmed-lab/CardiacPulse/tree/1e063fa6edd07975973d17ef59ddcd6afb9758d6) | `models/model.py` 和 `pipeline.py` 提取心动信号。作者的 `evaluate.py` 还调用 `models/decoder.pt`，其中只有五个时序解码器，缺少主网络权重。原[训练入口第 105 行](https://github.com/xmed-lab/CardiacPulse/blob/1e063fa6edd07975973d17ef59ddcd6afb9758d6/train.py#L105)的 `print()` 多缩进两个空格，本地只修正了该缩进。CC BY-NC 4.0 |
| [CardiacPhase](https://github.com/YingyuYyy/CardiacPhase/tree/2df6a5f0dee8bb9ab50808cfd7525225555291d9) | `models/model.py` 从图像重建学习运动，`EDESextraction.ipynb` 从运动曲线找时相。未提供该配置的完整权重。CC BY-NC 4.0 |
| [DdC-AC-DLIR](https://github.com/kamruleee51/DdC-AC-DLIR/tree/4fe4957589a37976879904ffeaa7e6045e2977a2) | `Codes/Texture_Anatomic_DLIR.ipynb` 和三个 VAE 笔记本。心超配准，需单独重建训练与点坐标读取。该快照未见独立许可 |
| [Registration-NICE-Trans](https://github.com/MungoMeng/Registration-NICE-Trans/tree/f213adeac0868ac5631e354ff0357e497b8ff78b) | `NICE-Trans/networks.py`，三维联合仿射及形变配准 |
| [Registration-NICE-Net](https://github.com/MungoMeng/Registration-NICE-Net/tree/ceab4022123a9e50524c2d72f184959807fd7039) | `NICE-Net/networks.py`，Keras 三维网络 |
| [Registration-CorrMLP](https://github.com/MungoMeng/Registration-CorrMLP/tree/cc0d85d339bf6c5513e4a9c12a549ed1c25729f3) | `CorrMLP/networks.py`，三维相关性和多尺度形变 |
| [SDHNet](https://github.com/Blcony/SDHNet/tree/e7da01b9e3f1e2415d31fa5adc66372190a8ff49) | `core/networks/sdhnet.py`，三维自蒸馏配准 |
| [track_on](https://github.com/gorkaydemir/track_on/tree/04efe8a137bd76e45e07382f02748794c9b61a96) | `model/trackon_predictor.py`、`verifier/` 和 `ensemble/`，包含多种教师接口。[公开权重](https://huggingface.co/gorkaydemir/track_on_r/tree/9401fe5c9ec6e21fb4f6070f05ac9ce75e3c9845)不含[需授权的骨干](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) |
| [SemiEchoTracker](https://github.com/Fitz-Fitz/SemiEchoTracker/tree/ee145d07334e784c518a787dcd41c0efd0fe4209) | `models/SemiEchoTracker.py`，作者的标志点检测与双向跟踪器。guided-DINOv2 预训练过程未发布 |
| [echoglad](https://github.com/DSL-Lab/echoglad/tree/42cec9c8349f50fb04fd5aa9c2d3d4dbcd7774fe) | `src/core/models.py`，EchoGLAD 的层次图网络，用于心超解剖标志点定位 |
| [EchoGraphs](https://github.com/guybenyosef/EchoGraphs/tree/523e735554a50e39e93e87a453f44abc7fce5cea) | `nets/CNN3D_GCN.py` 和 `models.py`，按解剖关键点回归轮廓，可同时估计射血分数。未复制原数据划分 |
| [echo-stgnet](https://github.com/otmalom/echo-stgnet/tree/b11655ab1b1ec6f48ca3585ddf89011e2d20ee25) | `lib/model/STCNet/`，时空图卷积定位心超标志点。该快照未见独立许可，未复制附带数据 |
| [lvh](https://github.com/echonet/lvh/tree/8eb4bbd6aef6b1d8cc3b32215e62dc38caaadcc2) | `models.py` 中的 `PlaxModel` 和 `run_plax_hypertrophy_inference.py`，EchoNet-LVH 长轴测量 |
| [EchoCardMAE](https://github.com/m1dsolo/EchoCardMAE/tree/37bf429d0134461e835e8665f221b05a8ea8e457) | `pretrain.py`、`model/echocardmae_vit.py`，只用 EchoNet 训练部分的掩码重建与时间一致性预训练。需另外准备 yangdl 和 VideoMAE 初始权重。该快照未见独立许可 |
| [EchoFM](https://github.com/SekeunKim/EchoFM/tree/f5b6821211a530fe82df9c06dc74105a5d510638) | `main_pretrain.py`、`EchoFM/models_mae.py`，利用心动周期学习表征。作者在说明中标注 CC BY-NC-ND 4.0。[发布权重](https://huggingface.co/sekeun/EchoFM)与前一行均不属于点追踪器 |

NICE-Trans、NICE-Net、CorrMLP 和 SDHNet 的这些版本都使用三维卷积。把时间轴当成第三个空间维会改变配准问题。若以后移植，需明确二维相关、位移通道、插值和正则化的修改，单独标为本地二维实现。

[Track-On-R 发布文件](https://huggingface.co/gorkaydemir/track_on_r/tree/9401fe5c9ec6e21fb4f6070f05ac9ce75e3c9845)保存在 `upstream/track_on/weights/`。完整跟踪器仍需 DINOv3 和 MMCV 算子。作者的可信度模型初始化还会调用 Torch Hub 加载 CoTracker3。

| 文件 | SHA-256 |
| --- | --- |
| `track_on_r.pt` | `a77165e6e84b8c4ffe735a6da5fb8554bcd616bb522a3a911fae22abe9f2e214` |
| `verifier.pt` | `96de11d84f62bd6b874469b1d5fe51a154f1bb73af3550d86dcba3760ede11b3` |

CardiacPULSE 的[时序解码器](https://github.com/xmed-lab/CardiacPulse/blob/1e063fa6edd07975973d17ef59ddcd6afb9758d6/models/decoder.pt)随作者代码提供，SHA-256 为 `ace68c65dcd6d05adc2c94a04b9ba055dec2182662166add2d88321cbde85556`。该提交没有交代独立解码器的训练数据与标注，使用前需查清其来源。`evaluate.py` 会跳过异常样本，正式对照须保留失败分母。
