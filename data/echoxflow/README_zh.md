# EchoXFlow 左心室点追踪数据

本地使用 [EchoXFlow 1.0.0](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/tree/6e2d58e5d465578306fd2d52882395705bbdadad) 的左心室标注和原始视频，目录格式为 `EchoXFlow-2`。数据提交为 `6e2d58e5d465578306fd2d52882395705bbdadad`。只下载与本项目有关的原始记录，保留其他切面和多平面视频。下表列出本项目的整周期点追踪名单。[原论文](https://arxiv.org/html/2605.05447v2)给出患者分折，本项目固定其中一组训练、验证和测试折。

| 用途 | 官方折号 | 视频数 | 检查数 |
| --- | --- | ---: | ---: |
| 训练 | 0、1、2 | 161 | 158 |
| 验证 | 3 | 64 | 60 |
| 测试 | 4 | 66 | 61 |
| 合计 | | 291 | 279 |

同一次检查可能含多段视频。按检查聚合时，检查数不能当作独立患者数。各模型使用其目录内的固定名单，按 `split_ids_sha256` 校验每组视频身份。文件名中的 `cycle3_protocol` 指三个时相，监督帧数由各模型配置决定。用途和监督条件见[研究设计](../../MaskEcho/research_plan.md)，基线入口见[对照索引](../../comparisons/README.md)。

[SemiEchoTracker](../../comparisons/SemiEchoTracker/README.md) 的标志点检测另需十个不同的收缩段视频帧。训练折有两段完整心跳的收缩段分别只有 8、9 帧，保留在整周期名单。单独准备标志点数据时记录这两项排除，训练用 159 段，验证和测试名单不变。

## 一段视频怎样进入名单

1. **先看切面。** 按[作者的切面规则](https://github.com/Ahus-AIM/EchoXFlow/blob/e0af26af6e7b6fed17611a04966cdf18f877a23a/docs/VIEWS.md)只选单平面灰阶视频。`skip_reason` 为空、EchoPrime 首选 `A4C`，同时 EchoFine 首选以 `a4ch-` 开头。这是两套自动判断，不能当作专家复核。`seq01`、`seq02` 等只表示面板顺序。
2. **再看有没有对应标注。** 本地 296 段同时满足两套切面判断，其中 295 段有本次检查的左室轮廓。反向从 1,162 条标注关联出发，去掉 193 条多平面关联、597 条未达四腔心共识的关联，得到 372 条。按视频内容去重时，优先保留对齐帧最多的标注，平局按标注记录、文档、面板标识的字典序选取。得到同样的 295 段候选，来自 283 次检查。
3. **核对时间与空间。** 轮廓和视频时间戳须有限且严格递增。每条轮廓匹配最近的视频帧，容差为视频帧间隔中位数的一半加一微秒。冲突时取误差最小者，平局取较早者，关键时相优先。不为缺失位置插值。检查标注与视频的成像深度、角度和网格一致。
4. **检查心跳是否完整。** 对心内膜面积做三帧中值滤波，以最小值近似收缩末期 ES，前后最大值近似两次舒张末期 ED₁、ED₂。两次峰值分别与相邻的心电触发核对，时间偏差不超过该心搏长度的 20%。若末峰后没有看到面积下降，还要求轮廓覆盖到下一次触发附近（容差为半个轮廓帧间隔加一微秒）。这些是统一筛选条件，不能作为临床判定标准。295 段中有 4 段的第二次舒张峰与心电触发偏差过大，予以排除。入组的 291 段中有 67 段靠末尾覆盖条件确认第二次舒张峰。

入选的 13,545 帧均有时间戳完全相同的轮廓。仍有 24 段视频的部分中层点落在成像扇区外，涉及 481,515 个中层点位置中的 2,242 个。保留这些视频。整周期追踪要求给定起点和待核对位置均在扇区内，首帧不计分。

## 原始文件与可复现读取

- `source/` 保留发布方的完整 `croissant.json`、`splits.csv`、`view_classifier_probabilities.csv`、`package_manifest.json` 和[许可证](source/LICENSE)。完整目录的 SHA-256 应与发布清单的 `croissant_sha256` 一致。
- `raw/` 保存本地子集的同名目录、分组表、切面表、许可证以及 `exams/<exam_id>/<recording_id>.zarr`。共 336 次检查、1,321 条记录、27,934 个数组。包括 444 条标注记录和 877 条视频记录，其中 823 条单平面、54 条三平面。
- 重建子集时，先选 `recordings/content_types` 含 `2d_left_ventricular_strain` 的记录及其 `recording_links` 指向的 874 条视频。另保留 `exam_ab8f091fdd5f53c5` 下的 `recording_1df64cc0d4d72949`、`recording_3160c354c8f67d1b`、`recording_9e1adc62ac77586f`。这三段在正式版没有左室轮廓关联，均不入组。
- 重建 `raw/` 元数据时，`recording_links` 按标注来源筛选，其他记录集按 `recording_id` 筛选。两张 CSV 按 `exam_id`、存在时再按 `recording_id` 筛选。保持原有行列顺序，JSON 用 UTF-8、`indent=2, ensure_ascii=False` 和一个结尾换行，CSV 用 Python `csv` 默认格式（CRLF）。三个文件的摘要须与各模型名单的 `source_files_sha256` 一致。
- 按 `source_recording_id`、`annotation_document_id` 和 `panel_role_id` 找到标注记录的 `recording_manifest.annotations` 中对应的 `aps_contour`。从 `value.zarr_path` 与 `time.zarr_path` 读取轮廓和时间。用 `target_data` 核对目录中 `linked_frame_array_id` 与 `linked_timestamp_array_id` 的实际录像。视频的心电触发时刻由 `recording_manifest.ecg.qrs_events.times.zarr_path` 指定。
- 数组 SHA-256 根据数据类型、形状和连续字节计算，核对 Zarr 的 `.zattrs.arrays` 及目录非空校验值。原生轮廓为米制物理坐标，已完成方向规范化。每个沿壁位置按壁厚排列五点，中层为零起始的 `2::5`。软件对应点不能直接当作真人组织身份的金标准。
- 读取示例见[官方工具](https://github.com/Ahus-AIM/EchoXFlow/tree/e0af26af6e7b6fed17611a04966cdf18f877a23a)。可设 `ECHOXFLOW_DATA_ROOT` 指向 `raw/`。用到官方扫描转换的基线在各自目录固定[扫描转换源码](https://github.com/Ahus-AIM/EchoXFlow/tree/b782e0a4e3dbaadf3c88fa572710bf4254d86143)。
