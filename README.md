# Fisheye 3D Gaussian Splatting

Reconstruct indoor scenes from dual-fisheye video with masked COLMAP, vocabulary retrieval, segmented fusion and native fisheye gsplat training. Export a SuperSplat PLY, PyTorch tensors and an optional 1080p walkthrough.

Windows + NVIDIA CUDA. [中文说明](README.zh-CN.md)

[Getting started: run individual stages, train and resume](Getting_started.md) · [中文上手指南](Getting_started.zh-CN.md)

## Walkthroughs from the 50,000-step model

Both 20-second loops were rendered from the final Capstone model (2,276,428 Gaussians).

![Final model walkthrough 1](assets/walk.gif)

![Final model walkthrough 2](assets/walk_glass_corridor.gif)

## Reconstruction pipeline

### 1. Preserve the two fisheye views

Stitching opposite lenses into an equirectangular panorama (ERP) can misalign nearby objects because the lenses see them from different positions. Blending can leave double edges, and ERP stretches the poles. Training directly on native fisheye frames avoids that extra stitching step and preserves each lens projection. The GoPro MAX adapter projects already processed EAC footage, so in-camera seam errors can persist.

Two synchronized recordings at different heights, mid.insv and high.insv, yielded four lens sequences. Sampling each at 1 fps produced 2,448 images at 3840 × 3840. The manifest links each image to its recording, lens, frame and time.

### 2. Mask people and invalid borders

Moving people introduce inconsistent observations across views. [Preprocessing](pipeline360.py) runs YOLO11s-seg on the person class at input size 1920, confidence 0.20 and batch 1. It dilates person regions by 12 pixels and keeps the remaining pixels inside a circle of radius 0.46 times the image width. Masks guide feature extraction, depth fusion and training loss.

![Camera image, binary mask and excluded areas in red](assets/mask.jpg)

Mid recording, lens 0, frame 100. White pixels contribute to training. Red marks excluded pixels, including the lens border. Recovering the background behind a person depends on observations from other views.

### 3. Combine temporal matching with vocabulary retrieval

The operator walked several laps, so the same doorway might appear again minutes later. To find photographs of the same area, the [pair selection script](vocab_pairs.py) first proposes pairs by capture time, then adds pairs by visual similarity. A candidate pair is an opportunity to try matching two photographs. Camera poses are estimated later, from the matches that succeed.

1. **Extract local features.** COLMAP resizes each photograph to a maximum side of 1920 and uses SIFT to find features at places such as doorway corners and textured surfaces. Each feature has a numeric vector describing its surrounding pattern, called a *descriptor*. COLMAP extracts up to 4096 features and descriptors per image and saves them for later matching.
2. **Pair photographs taken close in time.** Within one recording and lens, each image is paired with up to 20 preceding and 20 following frames, giving an interior frame up to 40 neighbors in its own sequence. Across the two synchronized recordings, images captured within one second of each other are also paired for every lens combination.
3. **Build an index of local patterns.** The pipeline samples up to 60,000 descriptors from this scene and clusters similar vectors into 1024 *visual words*. Each word has an identifier and a representative vector for a kind of local pattern. Clustering runs for one round with six iterations to adjust the cluster centers.
4. **Search for similar photographs using fewer features.** For retrieval, COLMAP uses up to 512 of the extracted features per image. It assigns each descriptor to its nearest visual word, then ranks up to 120 photographs by visual similarity. The saved features remain available for matching the selected image pairs.

   The similarity score adds up contributions from local patterns assigned to the same visual word in both photographs. Closer patterns contribute more. Common patterns receive less weight, as do repeated similar patterns within one photograph. COLMAP then adjusts the total score for the feature content of both photographs and uses it to rank the results. [COLMAP scoring implementation](https://github.com/colmap/colmap/blob/4.1.1/src/colmap/retrieval/inverted_index.h#L228)

5. **Add candidates farther apart in the recordings.** From the 120 highest-ranked results, the script skips images whose frame numbers differ by 20 or less from the query image. It keeps up to 10 of the remaining results per query, combines them with the time-based pairs, and records each image pair once. The larger initial list leaves room for candidates after nearby frames have been skipped.

All 2,448 images were queried. Time-based pairing produced 55,456 candidate pairs, and retrieval added 17,908 more. After deduplication, there were 73,364 candidate pairs. COLMAP matched features in each pair and checked their geometric consistency. **48,559 pairs passed geometric verification**. The number of added pairs does not directly measure the number of successful loop closures.

### 4. Estimate camera poses and sparse geometry

The previous stage found pairs of photographs worth matching. COLMAP finds corresponding details, such as the same doorway corner, in those pairs and uses their positions in the photographs to build the scene gradually. This is *incremental structure from motion* (SfM). Its results include a **camera pose** for each registered image, meaning where the camera was and which way it faced, and a set of 3D scene points.

When the same detail appears in several photographs, COLMAP combines the viewing directions to estimate where that detail lies in 3D. This is **triangulation**. As more images and points join the reconstruction, **bundle adjustment** repeatedly refines the camera parameters, poses, and point positions so that each 3D point projects as closely as possible onto its observed feature positions in the photographs.

Fisheye cameras also need **intrinsics**, parameters that describe where a direction in space lands in the image. The pipeline uses the `OPENCV_FISHEYE` model. Images from the same recording and lens share one set of intrinsics, while other recording and lens combinations are estimated separately. The pipeline starts with a rough focal length equal to the shorter image side divided by π, places the principal point at the image center, and initializes distortion to zero. The principal point stays fixed during reconstruction while the other parameters are refined from the image matches.

**2,439 of 2,448 images joined the reconstruction (99.63%)**, yielding **195,416 sparse points**. Both point-cloud illustrations use the same oblique projection, scale, and height cut to expose the interior below the ceiling. Counts refer to the full clouds.

![Oblique view of sparse COLMAP landmarks](assets/sparse.jpg)

### 5. Recover surfaces from multiple views

Sparse reconstruction tells us where each camera was and which way it faced. It may locate the corners of a desk while leaving most of the tabletop empty. Dense reconstruction uses overlapping photographs to recover more of each surface and supply the starting points for Gaussian training.

#### Estimate depth in each photograph

The pipeline rectifies each fisheye image and applies the same transformation to its mask so the pixels stay aligned. COLMAP takes each image in turn as the reference and selects up to eight other views of the same area.

Consider a pixel on the desk. PatchMatch tries different depths and surface orientations to predict where the surrounding patch would appear in the other photographs. It compares local brightness patterns and texture at those positions. Agreement across views supports the estimate. This is **photometric consistency**.

A second pass checks whether the depths estimated from the other views place the patch at the same 3D location. This **geometric consistency** check helps reject false matches. Each view yields a depth map and a normal map describing surface orientation.

All **2,439 registered views** produced both maps. Within each mask, we measured the fraction of usable pixels with finite, positive depth. The mean was **55.00%** across views, with individual values ranging from 2.58% to 86.34%. Another view can still recover a patch missing from one depth map.

#### Fuse the depth maps into a colored point cloud

Camera calibration, pose and depth together locate each pixel in 3D. COLMAP excludes masked regions and combines observations that agree on position and surface orientation.

Fusing the entire scene in one pass was slow. We sorted each lens sequence by time and processed overlapping blocks. The first block covers images 1–32 and the next covers 17–48. Sharing 16 images gives views near a block boundary more neighboring observations.

All blocks inherit the same coordinate frame from sparse reconstruction. Concatenating **151 blocks** produced **16,752,632 points** in `fused.ply`. Overlapping blocks can retain multiple samples of the same surface. The next stage samples two million points to initialize the Gaussians.

#### Run settings

| Stage | Parameter | Value |
|---|---|---|
| Depth | Image dimensions | Longest side capped at 640 pixels, preserving aspect ratio |
| Depth | Source views | Up to eight automatically selected views per reference |
| Depth | Resources | GPU index 0, two CPU threads, 2 GB PatchMatch cache |
| Fusion | Block size and stride | Up to 32 images per block, advancing 16 at a time |
| Fusion | Neighbor checks | StereoFusion.check_num_images set to 8 |

See [depth estimation](dense360.py) and [segmented fusion](segmented_fusion.py).

![Fused dense cloud from the same viewpoint](assets/dense.jpg)

### 6. Train fisheye Gaussians with lazy loading

[Training](train.py) initializes positions and colors from the fused cloud, aligns Gaussian orientations with surface normals and estimates scales from neighbor distances. It returns to the original fisheye images for [gsplat rendering](fisheye360.py) and computes RGB L1 loss over valid pixels.

| Parameter | Capstone run |
|---|---|
| Initialization | 2 million sampled points, seed 360 |
| Views | 2,439 registered images, shuffled each epoch, 1920 × 1920 |
| Renderer | fisheye, with_ut and with_eval3d enabled, packed disabled, view-independent color |
| Optimization | Adam, 10,000 updates, effective batch 4, 40,000 view samples |
| Learning rates | Position 0.00012, quaternion 0.001, log scale 0.003, opacity and color logits 0.01 each |
| Refinement | Step 100, then multiples of 400 through step 8,000. Cap of 2.5 million, final count **2,276,637 Gaussians** |

**Lazy loading.** The sampling order stores view records. In train.py, prefetch uses one CPU worker and at most 16 pending tasks, including any active decode. FisheyeViews.load reads and resizes each image and mask on demand, keeping queued RGB as uint8. The GPU processes one view at a time. Each loss is divided by four before backpropagation, and Adam updates after four views. The worker count and queue limit are set in prefetch. The CLI flag --batch-size controls gradient accumulation.

[Density refinement](fisheye_density.py) ranks candidates by accumulated position-gradient magnitude times maximum scale. Up to 1% split per event, restricted to scales at or above the median. Pruning targets opacity below 0.18 and gradient scores at or below the median. At most half as many points are pruned as split, subject to a two-million pruning floor. Smaller initial clouds can grow from below that floor.

### 7. Compare photographs and renders

![Matched crops of input photographs and final 3DGS renders](assets/comparison.jpg)

Left: camera images. Right: step-10,000 renders with the same intrinsics, poses and center crops. Rows show mid lens 0 at frames 50 and 200. Door fixtures and desk edges are recognizable, while distant people and fine textures remain soft. These training views illustrate fit. The two walkthroughs above show the later 50,000-step result.

## Repository layout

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

## Output layout

The example uses `--output runs/capstone`. Each registered component has its own `<id>`. The runner selects the largest for fusion and training. Keep the original frames, masks and matching camera model together. The training folder name reflects the step count and batch size. Runtime weights live in `models/` beside the scripts.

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

## Install

Reference environment: Python 3.10 x64, RTX 4060 Laptop 8 GB, CUDA COLMAP 4.1.1, PyTorch 2.4.1 cu124, gsplat 1.5.3 built for that Torch/CUDA combination. Install [COLMAP](https://github.com/colmap/colmap) and [FFmpeg](https://ffmpeg.org/) with v360 and libx264. Keep ffprobe beside ffmpeg. Set executable paths below or use PATH.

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

Use a matching [gsplat](https://github.com/nerfstudio-project/gsplat) binary wheel or install CUDA Toolkit 12.4 and Visual Studio C++ Build Tools for JIT compilation in a developer shell. First use may download YOLO weights. Offline users can put yolo11s-seg.pt and fallback yolo11n-seg.pt in models/.

## Run

Choose one command per experiment. Quote paths containing spaces.

~~~powershell
python run.py mid.insv high.insv --output runs/capstone --preview
python run.py --pair front.mp4 back.mp4 --output runs/paired --preview
python run.py capture.360 --output runs/gopro --preview
~~~

Dual-track INSV/MP4 inputs require two synchronized streams. Multiple recordings share relative time zero. Use --independent to disable cross-recording matching. The GoPro MAX adapter expects two 4096×1344 EAC tracks. It projects two 176° views at 2048², leaving a gap around the seam. In-camera stitching errors can persist. Single-track ERP is unsupported.

Use --extract-only for an input check, --steps to change the training budget or --train-python to select a separate training interpreter. In another terminal run the dashboard with the same output path. It refreshes every five seconds after video preparation.

~~~powershell
python progress360.py --output runs/capstone
python verify_360_outputs.py --output runs/capstone
~~~

Run verification after sparse reconstruction and rectification finish.

## Viewing and rendering

Open gaussians.ply in [SuperSplat](https://superspl.at/editor). The adjacent gaussians.pt stores learned tensors. Colors are view-independent. SfM scale is arbitrary and separate components have independent coordinate frames. Fusion blocks may duplicate points.

The preview smooths positions and interpolates orientations along the longest registered sequence, starting with up to 30 seconds of motion. For a custom route choose a continuous interval, the matching model ID and a sequence prefix from the manifest. Adjust roll for sideways recordings.

~~~powershell
python render.py runs/capstone runs/capstone/fisheye_3dgs/full_10000_b4 --model 0 --sequence lens0/00_mid --start 50 --end 80 --roll 0 --output tour.mp4
~~~

## Recovery

Run one job per checkout and output directory. Repeat the same command to reuse completed sparse stages, completed fusion blocks and finished training. For interrupted PatchMatch archive dense_reconstruction/full outside the project first. For interrupted training archive the incomplete training folder and restart from fusion. Intermediate PLY exports lack optimizer state. Use a fresh output when changing inputs or reconstruction settings.

## Historical runs

| Dataset | Registered views | Final Gaussians |
|---|---:|---:|
| Two synchronized dual-lens INSV recordings | 2439 / 2448 | 2276637 |
| GoPro MAX projected pair | 352 / 352 | 1667624 |

These measurements predate the unified runner and automatic camera path. Full datasets, trained models and external binaries are excluded. Review the licenses of COLMAP, FFmpeg, Ultralytics and its weights, PyTorch and gsplat before redistribution. The project owner has yet to select a repository license.
