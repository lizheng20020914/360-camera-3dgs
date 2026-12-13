# 双鱼眼 3DGS 上手指南

[English](Getting_started.md) · [项目结构与输出目录](README.zh-CN.md)

在仓库根目录打开 PowerShell。首次运行建议先完成环境检查，再选择[一键运行](#一键运行)或[分阶段执行](#分阶段执行)。手动执行时请在同一个终端中依次设置变量。示例路径需要替换为自己的文件路径。

## 环境准备

参考环境为 Windows、Python 3.10、NVIDIA 显卡、CUDA 版 COLMAP 4.1.1、PyTorch 2.4.1 和 gsplat 1.5.3。安装支持 v360 和 libx264 的 FFmpeg，并将 ffprobe 放在同一目录。使用与 PyTorch 和 CUDA 匹配的 gsplat 安装包。需要本机编译时，安装 CUDA Toolkit 12.4 和 Visual Studio C++ 生成工具，在开发者终端运行。

首次安装可参考以下命令。将最后两个工具路径改成本机实际位置。

~~~powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
$env:FFMPEG = 'C:\tools\ffmpeg\bin\ffmpeg.exe'
$env:COLMAP = 'C:\tools\colmap\bin\colmap.exe'
python -c "import torch; from gsplat.cuda import _backend; assert torch.cuda.is_available() and _backend._C is not None"
python -m unittest discover -s tests
~~~

每次新开终端时激活虚拟环境。如果工具已加入 PATH，可直接执行以下检查。使用自定义路径时，将命令中的 ffmpeg 和 colmap 分别换成 & $env:FFMPEG 和 & $env:COLMAP，ffprobe 使用其完整路径。

~~~powershell
ffmpeg -version
ffprobe -version
colmap help
python -m unittest discover -s tests
python run.py --help
~~~

选择支持硬链接且空间充足的磁盘。光度和几何深度图、法线图及分段点云都会占用空间。不同数据集使用不同输出目录。

~~~powershell
$project = Join-Path $PWD 'runs/capstone'
$trainPython = (Get-Command python).Source
$env:PYTHONUTF8 = '1'
~~~

若重建和训练使用两套环境，将 $trainPython 改为训练环境中 python.exe 的绝对路径，并用该解释器检查 gsplat 的 CUDA 扩展。首次分割可能下载 YOLO 权重。离线运行时可提前将 yolo11s-seg.pt 和备用的 yolo11n-seg.pt 放入仓库的 models 目录。

## 一键运行

根据输入格式选择下面的一条命令。默认完成重建和训练，加上 --preview 后还会导出漫游视频。

~~~powershell
# 两段同步双轨 INSV
python run.py mid.insv high.insv --output $project --train-python $trainPython --preview

# 前后镜头各一段同步单轨视频
python run.py --pair front.mp4 back.mp4 --output $project --train-python $trainPython --preview

# GoPro MAX 双轨 4096 × 1344 EAC
python run.py capture.360 --output $project --train-python $trainPython --preview
~~~

单个双轨 INSV 或双轨 MP4 也可直接输入。多段录像默认按相对起点同步。若录像之间不同步，可加 --independent 禁用跨录像匹配。单轨 ERP 全景视频需要先转换。GoPro 模式从指定的双轨 EAC 格式生成两路 176° 鱼眼，交界处有少量覆盖缺口。

首次可加 --extract-only 检查抽帧，确认后去掉该参数，用原命令继续。--steps 可调整训练步数。

### 查看实时进度

另开 PowerShell，进入仓库并激活重建环境。将下面的输出目录改为本轮路径。第一条打开窗口，第二条打印一次状态。

~~~powershell
python progress360.py --output runs/capstone
python progress360.py --output runs/capstone --snapshot
~~~

视频转换结束后开始统计抽帧。窗口每 5 秒刷新，关闭后任务继续。自动运行的主要日志如下。

- 稀疏阶段：sparse_reconstruction/console.log
- 稠密阶段：dense_reconstruction/full_console.log
- 默认训练：fisheye_3dgs/full_10000_b4.log

手动运行时也可在启动命令的终端查看输出。

## 分阶段执行

### 1. 选择输入

双轨 INSV 或双轨 MP4 可直接设置输入数组。只有一段录像时保留一个文件名。

~~~powershell
$videos = @('mid.insv', 'high.insv')
~~~

如果输入为前后两段单轨 MP4 或 GoPro MAX 的 .360，先从以下两条准备命令中选一条，再执行最后一行设置 $videos。准备命令会生成 dual.mp4 并完成抽帧。

~~~powershell
# 方案 A：前后双视频
python run.py --pair front.mp4 back.mp4 --output $project --extract-only
# 方案 B：GoPro MAX
python run.py capture.360 --output $project --extract-only

$videos = @(Join-Path $project 'dual.mp4')
~~~

### 2. 抽帧、人物分割、匹配和稀疏重建

先设置公共参数。以下配置与一键入口一致。独立录像需要在首次抽帧前将 --no-cross-video 加入参数数组。恢复任务时保持输入顺序和配置一致。

~~~powershell
$sparse = Join-Path $project 'sparse_reconstruction'
$options = @('--output', $project, '--decode', 'cpu', '--temporal-window', '20', '--vocab-retrieval')
~~~

每条命令会执行到指定阶段，并跳过已完成阶段。希望一次完成全部稀疏步骤时，直接执行最后一行。逐阶段运行时，先检查本步结果，再启动下一步。

~~~powershell
python pipeline360.py @videos @options --stop-after extract
python pipeline360.py @videos @options --stop-after mask
python pipeline360.py @videos @options --stop-after pairs
python pipeline360.py @videos @options --stop-after features
python pipeline360.py @videos @options --stop-after match
python pipeline360.py @videos @options --stop-after map
python pipeline360.py @videos @options --stop-after undistort
~~~

以下路径均相对于 sparse_reconstruction 目录。

| 阶段 | 检查内容 |
|---|---|
| extract | 检查 manifest.json 和两个镜头目录。每段录像每秒应产生一对同步帧。 |
| mask | 检查 qa 预览和 yolo_mask。白色区域参与计算，黑色区域被排除。 |
| pairs | pairs.txt 初步列出时间近邻和同步录像候选对。 |
| features | outputs/database.db 保存各图像的 SIFT 特征。 |
| match | 词汇树检索补充候选对。查看 metadata/match_audit.json 中通过几何验证的数量。 |
| map | outputs/reconstruction_report.json 记录注册数量、相机参数和独立模型。 |
| undistort | outputs/dense_ready 包含去畸变图、对齐后的 mask、相机及立体匹配配置。 |

下面第一行可选，用于检查文件和投影一致性。其余命令选择注册图像最多的模型，并设置后续路径。

~~~powershell
python verify_360_outputs.py --output $project
$report = Get-Content "$sparse/outputs/reconstruction_report.json" -Raw | ConvertFrom-Json
$report.models | Select-Object id, registered_images, points3D
$model = ($report.models | Sort-Object registered_images -Descending | Select-Object -First 1).id
$source = Join-Path $sparse "outputs/dense_ready/$model"
$dense = Join-Path $project 'dense_reconstruction/full'
~~~

若从已有工程开始，先设置 $project、$trainPython 和 $sparse。各独立模型具有各自的坐标系，融合、训练和渲染必须使用同一个模型编号。

### 3. 深度估计与分段融合

~~~powershell
python dense360.py --source $source --output $dense --all --size 640 --views 8 --segmented
~~~

该命令依次运行光度和几何一致性 PatchMatch，校验深度图与法线图，再自动执行带 mask 的分段融合。每个序列按最多 32 张一段、步长 16 张处理。查看 dense_reconstruction/full/report.json 中的点数和深度覆盖率。训练从同目录的 fused.ply 初始化。

## 训练

项目根目录需要包含原始鱼眼照片、mask、注册相机和融合点云。每次独立实验使用新的训练目录。下面显式指定正式训练参数。

~~~powershell
$training = Join-Path $project 'fisheye_3dgs/full_10000_b4'
& $trainPython train.py --project $project --model-id $model --output $training --from-fused --all-views --adaptive --steps 10000 --batch-size 4 --size 1920
~~~

| 参数 | 含义 |
|---|---|
| --from-fused | 从融合点云最多抽取 200 万点，随机种子为 360。 |
| --initial-points | 与 `--from-fused` 一起使用，指定精确的采样点数。 |
| --max-points | 高斯点数上限，默认 250 万。 |
| --all-views | 每轮打乱全部已注册视图的顺序，并导出阶段性 PLY。 |
| --adaptive | 第 100 步及之后每逢 400 的整数倍执行增密和剪枝，至第 8000 步。 |
| --steps | 全局目标步数。从第 610 步继续到 10,000 步时，还会执行 9,390 次更新。 |
| --batch-size | 每次更新累计的不同视图数量。 |
| --size | 训练图像最大边长，单位为像素。 |
| --sh-degree | `0` 为固定 RGB（默认），`1` 为一阶球谐颜色，允许颜色随视角变化。 |
| --adaptive-position-lr | 与 `--all-views` 一起使用，每轮遍历结束后根据平均训练损失调整高斯位置学习率。 |
| --checkpoint-every | 设为正数后，按步数间隔保存最新的完整检查点。默认 `0` 表示关闭。 |

如果只想先验证显卡和训练环境，使用下面的短测试。它仍会加载融合点云，结果写入单独目录。

~~~powershell
& $trainPython train.py --project $project --model-id $model --output "$project/fisheye_3dgs/check" --from-fused --all-views --steps 12 --batch-size 1 --size 320
~~~

查看 progress.json 中的最终步数和 finished 时间戳确认完成。用 SuperSplat 打开 gaussians.ply，保留 gaussians.pt 供后续渲染。report.json 记录损失和评估视图。评估视图来自已注册训练集，指标用于观察训练过程。

### 原始分辨率 SH1 训练

Capstone 项目使用 `--size 3840` 保留 3840 × 3840 的原始鱼眼图。位置学习率从 `0.00012` 开始。连续两轮的平均训练损失都未比历史最佳改善至少 1% 时减半，最低为 `0.000012`。其他参数组使用固定学习率。`--adaptive` 单独控制高斯分裂和剪枝。

~~~powershell
$sh1 = Join-Path $project 'fisheye_3dgs/sh1_native'
$settings = @('--project', $project, '--model-id', $model, '--all-views', '--adaptive',
              '--steps', '10000', '--batch-size', '4', '--size', '3840',
              '--sh-degree', '1', '--adaptive-position-lr', '--max-points', '3500000',
              '--checkpoint-every', '200')
& $trainPython train.py @settings --output $sh1 --from-fused --initial-points 3000000
~~~

### 从高斯 PLY 热启动

使用同一项目坐标系下导出的高斯 PLY，其球谐系数需与 `--sh-degree` 匹配。把 `--start-step` 设为 PLY 实际导出时的步数。下例读取第 610 步快照，从第 611 步开始更新。Adam、学习率调度器和分裂分数会重新初始化。全局步数也决定从固定随机种子生成的视图顺序中的哪个位置开始。

~~~powershell
$warm = Join-Path $project 'fisheye_3dgs/sh1_warm610'
$ply = Join-Path $sh1 'gaussians_step610.ply'  # 单独保留的第 610 步 gaussians.ply 副本。
& $trainPython train.py @settings --output $warm --warm-start-ply $ply --start-step 610
~~~

### 从完整检查点续训

`checkpoint.pt` 保存已完成步数、高斯参数、Adam 状态、调度器状态、分裂分数和当前轮已累计的损失。设定正数间隔后，会在首次更新、间隔整数倍、`--all-views` 每轮结束和训练最后一步保存。最新的完整检查点会替换旧文件。

确认旧任务已停止后，选择一个新的输出目录。沿用原任务的工程、模型编号、分辨率、批量大小、视图模式、分裂和剪枝设置、SH 阶数、位置学习率模式及点数上限。起始步数由检查点读取，`--steps` 必须大于已保存的步数。

~~~powershell
$resume = Join-Path $project 'fisheye_3dgs/sh1_resumed'
& $trainPython train.py @settings --output $resume --resume-checkpoint "$warm/checkpoint.pt"
~~~

## 渲染漫游视频

一键运行后若想单独渲染，请先按上文设置 $project、$trainPython、$model 和 $training。自定义步数时要同步修改训练目录。默认输出文件已存在时，使用 --output 指定新文件名。

~~~powershell
& $trainPython render.py $project $training --model $model
~~~

默认输出 scene_walkthrough.mp4，时长 18 秒，1080p、30 fps。默认沿最长注册序列开头最多 30 秒的轨迹移动。自定义路线时，从 manifest.json 选取序列前缀，并确认所选区间有连续注册的相机位姿。

~~~powershell
& $trainPython render.py $project $training --model $model --sequence lens0/00_mid --start 50 --end 80 --seconds 18 --roll 0 --output "$training/custom.mp4"
~~~

--start 和 --end 是按每秒一帧抽取后的源帧编号。--seconds 决定成片时长。画面侧倾时，可用 --roll 按角度旋转视图。

要渲染训练中的模型，可以加上 `--checkpoint "$training/checkpoint.pt"`，并用 `--output` 指定新的输出文件。

## 中断恢复

先确认旧任务已经停止写入。需要新目录时，将中断产生的目录移到工程外保存。

| 中断位置 | 恢复方法 |
|---|---|
| 抽帧至去畸变 | 重复原命令。state.json 记录已完成阶段，报错时查看 logs 和 last_error.json。 |
| PatchMatch，尚未生成分段清单 | 移走未完成的 dense_reconstruction/full，再执行稠密命令。 |
| 分段融合 | 几何深度图、法线图和 segments/manifest.json 完整时，执行 python segmented_fusion.py $dense $source，复用已完成分块。 |
| 训练 | 指定新的训练目录，根据保留的文件选择[完整检查点续训](#从完整检查点续训)、[PLY 热启动](#从高斯-ply-热启动)或从融合点云重新训练。 |
| 视频导出 | 复用 gaussians.pt 或 checkpoint.pt，指定新的 MP4 输出路径。 |

完整文件位置见[中文 README](README.zh-CN.md)。
