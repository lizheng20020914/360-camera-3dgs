# 双鱼眼视频到 3DGS

面向 Windows 和 NVIDIA 显卡。首次使用按 [英文安装说明](README.md#install) 安装依赖，指定 FFmpeg、COLMAP 可执行文件。已有两套环境时，在重建环境运行并用 --train-python 指定训练环境的 python.exe。

[中文上手指南](Getting_started.zh-CN.md) · [English](Getting_started.md)

## 50,000 步最终模型漫游

动画由 Capstone 的最终模型渲染，模型包含 2,276,428 个高斯。

![最终模型漫游 1](assets/walk.gif)


## 技术路线

### 1. 保留双鱼眼投影

将前后镜头拼成等距柱状全景图（ERP）时，近距离物体可能因两镜头视差在接缝处错位或出现重影，ERP 展开还会拉伸极区。直接用原始双鱼眼图像训练，可以避开额外拼接，并用各镜头的投影模型解释像素位置。GoPro MAX 的 .360 已做机内处理，重新投影后仍可能保留接缝误差。

本实验使用两个高度同步拍摄的 mid.insv 和 high.insv。每个镜头按 1 fps 抽帧，得到 4 组序列、2,448 张 3840 × 3840 图像。manifest.json 保存录像、镜头、帧号与时间的对应关系。

### 2. 用 YOLO 排除人物

移动人物会让同一个空间位置在不同帧中呈现不同外观。[预处理脚本](pipeline360.py) 使用 YOLO11s-seg 检测 person 类，输入边长 1920，置信度阈值 0.20，每次处理一张图。人物区域向外膨胀 12 像素，再与半径为图像边长 0.46 倍的有效圆合并。特征提取、稠密融合和训练损失都使用对应的掩膜。

![原始照片、二值掩膜和红色排除区域](assets/mask.jpg)

示例取自 mid 的镜头 0、第 100 帧。中图白色表示保留，右图红色覆盖人物和无效边缘。掩膜控制哪些像素参与计算，遮挡区域的背景信息依赖其他视角。

### 3. 时间近邻与全库词汇树检索

拍摄者绕场多圈，同一扇门可能在几分钟后的照片里再次出现。为了找到拍到相同区域的照片，[配对脚本](vocab_pairs.py)先按拍摄时间选候选，再按画面相似度补充候选。候选只表示两张照片值得尝试匹配，相机位姿要在后续重建中根据匹配结果估计。

1. **提取可匹配的局部特征。** COLMAP 将照片的最大边长缩至 1920，用 SIFT 在门框拐角、纹理等位置找特征点。每个点有一个记录周围图案的数值向量，称为*描述子*。每张图最多提取 4096 个特征点及其描述子，留给后续照片配对使用。
2. **先配拍摄时间接近的照片。** 同一录像、同一镜头的每张图，与前 20 帧和后 20 帧分别组成候选对，因此内部帧最多有 40 张同序列邻近照片。两段同步录像之间，还会将拍摄时间相差不超过 1 秒的照片配对，覆盖两段录像的各镜头组合。
3. **建立按图案查找照片的索引。** 从本场景抽取最多 60,000 个描述子，将相似的向量聚成 1024 类，每类称为一个*视觉词*。视觉词用编号和代表向量记录一类局部图案。建树时聚类运行 1 轮，每轮调整中心 6 次。
4. **用较少特征快速查相似照片。** 检索时每张图最多使用 512 个已提取的特征，为每个描述子查找 1 个最接近的视觉词，再按画面相似度列出最多 120 张照片。512 是快速检索的用量，先前保存的更多特征仍可用于随后两张照片之间的匹配。

   相似度由局部图案的匹配累加而来。两张照片中归入同一视觉词的描述子会参与打分，局部图案越接近，贡献的分数越高。常见图案的权重较低，单张照片中重复出现的相似图案也会被降权，最后按两张照片各自的特征量调整总分，再用总分排序。[COLMAP 的打分实现](https://github.com/colmap/colmap/blob/4.1.1/src/colmap/retrieval/inverted_index.h#L228)

5. **从检索结果中补充较远的帧。** 依相似度排序，找出前 120 张照片，跳过与当前照片帧号差不超过 20 的结果，再从剩余结果中最多保留 10 张，与时间配对的候选合并，同一照片对只记一次。

本次 2,448 张照片全部参与检索。时间配对得到 55,456 对，检索另外增加 17,908 对，去重后共 73,364 对候选。COLMAP 再用更多特征匹配每对照片，并检查这些匹配能否满足几何关系，最终 **48,559 对通过几何验证**。新增候选数只统计增加的照片对，无法直接得出有效回环次数。

### 4. COLMAP 稀疏重建

上一节找到了值得尝试匹配的照片对。COLMAP 从这些照片对中找出同一处门角、墙面纹理等特征，利用它们在不同照片里的位置，逐步重建场景。这个过程称为增量式 SfM，结果包括每张已加入照片的**相机位姿**（拍摄位置和朝向），以及场景中的一批三维点。

同一个特征出现在几张照片里时，COLMAP 可以结合这些照片的拍摄方向，推算该特征在空间中的位置，这一步称为**三角化**。照片和三维点逐渐增多后，COLMAP 反复调整相机参数、位姿和三维点位置，让三维点投影回各张照片时尽量落在原来的特征点上，这一步称为**光束法平差**。

鱼眼镜头还需要描述“空间中的方向落在照片哪个像素上”的参数，称为**内参**。项目采用 `OPENCV_FISHEYE` 模型。同一段录像的同一个镜头共用一套内参，不同录像和镜头组合分别估计。程序先用图像短边除以 π 给焦距一个粗略起点，把图像中心作为主点，并将畸变参数从零开始优化。主点在重建时保持固定，其余参数由照片匹配结果继续调整。

最终，**2,448 张照片中有 2,439 张成功加入重建（99.63%）**，得到 **195,416 个稀疏点**。下图与稠密图采用相同斜俯视角、尺度和高度裁剪，隐藏天花板以展示室内结构。点数均按完整模型统计。

![COLMAP 稀疏点云斜俯视图](assets/sparse.jpg)

### 5. 稠密重建：从多张照片恢复物体表面

稀疏重建已经确定了相机拍摄每张照片时的位置和朝向，但点云主要集中在容易匹配的特征上。例如，一张桌子的四个角可能已经有了三维坐标，桌面中间仍然很空。稠密重建的目标是利用不同角度拍到的照片，尽可能补全这些物体表面，为后续 3DGS 训练提供初始点云。

#### 第一步：估计每张照片中物体的深度

项目先对鱼眼照片去畸变，并对人物掩膜做相同的变换，使掩膜与照片中的像素对齐。随后，COLMAP 依次把每张照片作为参考图，为它选择最多 8 张拍到相同区域的照片。

以桌面上的一个像素为例。PatchMatch 会尝试不同的深度和表面朝向，推算这块桌面在其他照片中应该出现的位置，再比较这些位置附近的纹理和亮度。多张照片中的局部图案越吻合，该估计就越可信。这一步称为**光度一致性检查**。

得到初步深度后，PatchMatch 还会检查其他视角估计的深度能否指向空间中的同一处桌面。这一步称为**几何一致性检查**，可以减少错误匹配。最终，每张照片得到一张深度图和一张法线图，分别记录可估计位置的深度和表面朝向。

本次实验为 **2,439 张照片**生成了深度图和法线图。排除人物和无效边缘后，平均每张照片有 **55.00%** 的可用像素获得有效深度，单张照片的比例从 2.58% 到 86.34%。这个比例按照片统计。同一块桌面在一张照片中缺少深度时，其他视角仍可能补上。

#### 第二步：把各个视角的深度合并成三维点云

有了像素深度和相机位姿，就可以算出该像素对应的三维坐标。融合时，COLMAP 按掩膜排除人物和无效区域，并把多个视角中位置和表面朝向一致的观测合并为带颜色的三维点。

一次处理全部照片耗时较长，因此项目按镜头分别将照片按时间排序，每次融合 32 张。第一段处理第 1–32 张，第二段处理第 17–48 张。相邻两段共享 16 张照片，让分段边界附近的照片也能利用前后视角。

所有分段都使用稀疏重建确定的同一坐标系，因此各段点云可以直接拼接。最终 **151 段**共得到 **16,752,632 个点**，保存为 `fused.ply`。重叠区域可能保留多个描述同一表面的点。下一阶段从中抽取 200 万点初始化高斯。

#### 本项目的运行参数

| 阶段 | 参数 | 本次设置 |
|---|---|---|
| 深度估计 | 输入分辨率 | 最长边缩放至最多 640 像素，保持宽高比 |
| 深度估计 | 用来对照的照片 | 每张参考图自动选择最多 8 张 |
| 深度估计 | 计算资源 | 使用编号为 0 的显卡、2 个 CPU 线程，PatchMatch 缓存设为 2 GB |
| 点云融合 | 分段大小与步长 | 每段最多 32 张，每次向前移动 16 张 |
| 点云融合 | 邻近视图检查 | 融合时检查的图像数参数设为 8 |

实现见[深度估计](dense360.py)和[分段融合](segmented_fusion.py)。

![融合稠密点云，与稀疏图同视角](assets/dense.jpg)

### 6. 鱼眼 3DGS 训练与按需加载

[训练入口](train.py)从融合点云初始化位置、颜色和法线方向，使用近邻距离初始化尺度。训练回到原始鱼眼图，通过 [gsplat 鱼眼投影](fisheye360.py)渲染，并在有效像素上计算 RGB L1 损失。

| 参数 | 本次实验 |
|---|---|
| 初始化 | 固定种子 360，抽取 200 万点 |
| 训练图像 | 2,439 张，每轮打乱，1920 × 1920 |
| 渲染 | fisheye，with_ut 和 with_eval3d 开启，packed 关闭，颜色与视角无关 |
| 优化 | Adam，10,000 步，有效 batch 为 4，共 40,000 次视图采样 |
| 学习率 | 位置 0.00012，四元数 0.001，对数尺度 0.003，透明度与颜色 logits 各 0.01 |
| 增密与剪枝 | 第 100 步首次执行，之后在 400 的整数倍执行至第 8,000 步。上限 250 万，最终 **2,276,637 个高斯** |

**Lazy loading（按需加载）**。训练顺序只保存视图记录。train.py 的 prefetch 使用 1 个 CPU 工作线程和最多 16 个待取任务，包含正在解码的任务。FisheyeViews.load 按需读取图像与掩膜，缩放并以 uint8 暂存 RGB。GPU 逐张处理，将每张损失除以 4 后反向传播，累计 4 张梯度再更新一次。预取上限和线程数写在 prefetch 中，命令行 --batch-size 控制梯度累计数量。

[增密与剪枝](fisheye_density.py)按累计位置梯度与最大尺度的乘积排序，从尺度不低于中位数的高斯中每次最多分裂 1%。透明度低于 0.18 且梯度不高于中位数的高斯可被剪除。每次剪除量最多为分裂数的一半，并受 200 万点下限约束。初始化不足 200 万点时，代码允许从较少点开始增长。

### 7. 同视角重建效果

![左为相机照片，右为同位姿的 3DGS 渲染](assets/comparison.jpg)

左列是相机照片，右列是第 10,000 步模型在相同位姿和内参下的渲染。两行分别取自 mid 镜头 0 的第 50、200 帧，采用相同中心裁剪。红门旁的设备和桌沿轮廓可辨，远处人物和细小纹理仍有模糊。这两张来自训练集，可用于检查拟合效果。顶部两段漫游展示后续 50,000 步模型的效果。

## 项目目录

从 run.py 启动整条流程。预处理、重建、训练、渲染和进度查看分别由以下模块负责。

~~~text
fisheye-3dgs/
├── README.md / README.zh-CN.md
├── Getting_started.md
├── Getting_started.zh-CN.md
├── assets/                  # README figures and walkthrough GIF
├── requirements.txt
├── run.py                   # End-to-end entry point
├── prepare_video.py         # Pair two streams or project GoPro EAC
├── pipeline360.py           # Extraction through rectification
├── vocab_pairs.py           # Visual retrieval and candidate pairs
├── dense360.py              # PatchMatch and fusion dispatch
├── segmented_fusion.py      # Overlapping blocks and merged PLY
├── fisheye360.py            # Camera loading, rendering and masked loss
├── fisheye_density.py       # Gaussian splitting and pruning
├── train.py                 # Optimization and model export
├── render.py                # Perspective walkthrough
├── progress360.py           # Dashboard and CLI snapshots
├── verify_360_outputs.py    # Sparse and rectification checks
└── tests/test_pipeline360.py
~~~

## 输出目录

以下以 runs/capstone 为例。每个独立重建模型都有自己的编号。默认选注册照片最多的模型做融合和训练。训练使用原始鱼眼图及对应 mask，稠密重建使用 dense_ready 下的去畸变图。模型权重缓存位于源码目录下的 models/。

~~~text
runs/capstone/
├── dual.mp4, sources.json             # Paired MP4 or GoPro input only
├── circle.png                         # GoPro projection mask only
├── sparse_reconstruction/
│   ├── manifest.json, pairs.txt
│   ├── state.json, current_stage.json
│   ├── images/lens{0,1}/<clip>/frame_000000.jpg
│   ├── yolo_mask/lens{0,1}/<clip>/frame_000000.jpg.png
│   ├── qa/, metadata/, logs/
│   └── outputs/
│       ├── database.db
│       ├── reconstruction_report.json
│       ├── verification_report.json   # Optional verification
│       ├── sparse/<id>/               # Original fisheye cameras and poses
│       ├── sparse_txt/<id>/
│       └── dense_ready/<id>/
│           ├── images/, masks/, sparse/, stereo/
│           └── camera_poses.json      # Rectified world-to-camera poses
├── dense_reconstruction/full/
│   ├── images/, sparse/, dense_state.json
│   ├── stereo/{depth_maps,normal_maps}/
│   ├── segments/                      # Block manifest and individual PLYs
│   ├── fused.ply                      # Training initialization
│   └── report.json
└── fisheye_3dgs/
    ├── current_training.json
    └── full_10000_b4/
        ├── progress.json, report.json
        ├── gaussians.ply              # SuperSplat
        ├── gaussians.pt               # Learned tensors for render.py
        ├── render.jpg                 # Sample fisheye render
        └── scene_walkthrough.mp4      # Optional perspective video
~~~



## 同路线下的高斯点数对比

每段动图长 20 秒，左右并排展示同一 Capstone 场景的两个模型。每一帧的相机位置、朝向和视场角均一致。

| 模型 | 导出时的高斯点数 | 训练步数 |
|---|---:|---:|
| 左侧 · README 开头的漫游模型 | 2,276,428 | 50,000 |
| 右侧 · 高点数模型的中间快照 | 3,240,990 | 3,659 |

两组的训练步数也不同，画面差异可能同时受到高斯点数和训练进度的影响。

**路线一 · 红门 → 长桌 → 窗边**

![红门、长桌和窗边的同步漫游，左侧约 228 万高斯点，右侧约 324 万](assets/compare_original_walk.gif)

**路线二 · 办公区 → 玻璃隔断 → 走廊**

![办公区和玻璃走廊的同步漫游，左侧约 228 万高斯点，右侧约 324 万](assets/compare_glass_corridor.gif)

## 原始分辨率 SH1 对比

两段 20 秒的漫游沿用上面的路线，左右两侧每一帧的相机位置、朝向和视场角均一致。两轮都从同一批 300 万个融合点开始训练，高斯点数上限均为 350 万。

| 模型 | 鱼眼训练分辨率 | 颜色 | 位置学习率 | 训练步数 | 高斯点数 |
|---|---:|---|---|---:|---:|
| 左侧 · 固定 RGB 基线 | 1920 × 1920 | 固定 RGB | 固定为 0.00012 | 3,659 | 3,240,990 |
| 右侧 · 原始分辨率 SH1 | 3840 × 3840 | 一阶球谐 | 自适应，导出时仍为 0.00012 | 4,600 | 3,298,058 |

SH1 训练中断后，从该轮自己第 610 步的 PLY 热启动，重新初始化了优化器和学习率调度器。两份快照在分辨率、颜色表达、训练历史和步数上都有差异，视频展示的是这些因素的综合效果。

SH1、自适应位置学习率、PLY 热启动和检查点续训的命令见[中文上手指南](Getting_started.zh-CN.md#原始分辨率-sh1-训练)。

**路线一 · 红门 → 长桌 → 窗边**

![路线一的同步漫游，左侧为固定 RGB 基线，右侧为原始分辨率 SH1](assets/compare_rgb3659_sh1_4600_red_door_to_windows.gif)

**路线二 · 办公区 → 玻璃隔间 → 走廊**

![路线二的同步漫游，左侧为固定 RGB 基线，右侧为原始分辨率 SH1](assets/compare_rgb3659_sh1_4600_office_to_glass_corridor.gif)
