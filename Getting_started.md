# Getting started

[中文上手指南](Getting_started.zh-CN.md)

Run commands in PowerShell from the repository root. Keep the same shell for the manual stages so the variables carry over. Replace the example input paths with your files.

1. [Install and check the environment](#setup)
2. [Run everything](#automatic) or [run individual stages](#manual)
3. [Train](#training), [render](#rendering) and [recover interrupted work](#recovery)

## Setup

Follow the [Windows installation instructions](README.md#install). Activate the environment and configure FFmpeg and CUDA COLMAP in each new shell. With executables on PATH, these checks work directly. For custom locations substitute `& $env:FFMPEG` and `& $env:COLMAP` for the executable names.

~~~powershell
ffmpeg -version
ffprobe -version
colmap help
python -m unittest discover -s tests
python run.py --help
~~~

Choose a writable output directory on a drive that supports hard links. Allow space for both depth passes, normal maps and intermediate point clouds. Use a fresh directory for each dataset.

~~~powershell
$project = Join-Path $PWD 'runs/capstone'
$trainPython = (Get-Command python).Source
$env:PYTHONUTF8 = '1'
~~~

If training uses another environment, set `$trainPython` to its absolute python.exe path. It needs CUDA PyTorch, gsplat and the scientific Python dependencies. Run the CUDA extension check in the README with that interpreter.

## Automatic

Choose **one** input form. Each command runs extraction through training and exports a walkthrough. Omit `--preview` to finish at model export.

~~~powershell
# Two synchronized dual-track INSV recordings
python run.py mid.insv high.insv --output $project --train-python $trainPython --preview

# Two synchronized single-track videos from opposite lenses
python run.py --pair front.mp4 back.mp4 --output $project --train-python $trainPython --preview

# GoPro MAX with two 4096 x 1344 EAC tracks
python run.py capture.360 --output $project --train-python $trainPython --preview
~~~

A single dual-track INSV or MP4 also works. Multiple recordings share time zero. Add `--independent` to disable cross-recording pairs. Use `--extract-only` for an initial frame check, then repeat without it. A completed automatic run already includes the stages below.

### Watch progress

In a second terminal, activate the reconstruction environment and point the viewer to the same project. Choose the window or a one-time snapshot.

~~~powershell
python progress360.py --output runs/capstone
python progress360.py --output runs/capstone --snapshot
~~~

The window refreshes every five seconds. Input conversion precedes the first counters. Closing the window leaves the job running. Automatic runs capture console output in sparse_reconstruction/console.log, dense_reconstruction/full_console.log and fisheye_3dgs/full_10000_b4.log. Manual commands also print to their terminal.

## Manual

### 1. Select inputs

For dual-track INSV or MP4, set the input array directly.

~~~powershell
$videos = @('mid.insv', 'high.insv')
~~~

For separate MP4 files or a GoPro recording, run **one** preparation command below. It also extracts the frames. Set the input array to the generated dual-track file.

~~~powershell
# Option A
python run.py --pair front.mp4 back.mp4 --output $project --extract-only
# Option B
python run.py capture.360 --output $project --extract-only

$videos = @(Join-Path $project 'dual.mp4')
~~~

### 2. Extract, mask, match and reconstruct

Define shared arguments once. These match the automatic runner. For independent recordings append `--no-cross-video` to the array before extraction. Keep input order and settings identical when resuming.

~~~powershell
$sparse = Join-Path $project 'sparse_reconstruction'
$options = @('--output', $project, '--decode', 'cpu', '--temporal-window', '20', '--vocab-retrieval')
~~~

Each command runs through the named stage, skipping completed stages. Run just the last line to finish the entire sparse workflow. When inspecting intermediate results, run one line at a time and resolve any errors before continuing.

~~~powershell
python pipeline360.py @videos @options --stop-after extract
python pipeline360.py @videos @options --stop-after mask
python pipeline360.py @videos @options --stop-after pairs
python pipeline360.py @videos @options --stop-after features
python pipeline360.py @videos @options --stop-after match
python pipeline360.py @videos @options --stop-after map
python pipeline360.py @videos @options --stop-after undistort
~~~

| Stage | What to inspect under sparse_reconstruction |
|---|---|
| extract | manifest.json and both lens folders. Expect one synchronized pair per second per recording. |
| mask | qa previews and yolo_mask. White pixels contribute to reconstruction, black pixels are excluded. |
| pairs | pairs.txt initially lists temporal and synchronized candidates. |
| features | outputs/database.db stores SIFT features for each image. |
| match | Vocabulary retrieval augments pairs.txt after feature extraction. Check metadata/match_audit.json for geometrically verified pairs. |
| map | outputs/reconstruction_report.json lists registration counts, camera parameters and independent models. |
| undistort | outputs/dense_ready contains rectified images, masks, cameras and stereo configuration. |

Run the optional projection and file checks. Select the component with the most registered images, matching the automatic runner.

~~~powershell
python verify_360_outputs.py --output $project
$report = Get-Content "$sparse/outputs/reconstruction_report.json" -Raw | ConvertFrom-Json
$report.models | Select-Object id, registered_images, points3D
$model = ($report.models | Sort-Object registered_images -Descending | Select-Object -First 1).id
$source = Join-Path $sparse "outputs/dense_ready/$model"
$dense = Join-Path $project 'dense_reconstruction/full'
~~~

For an existing project, set `$project`, `$trainPython` and `$sparse` first. Use the same model ID for fusion, training and rendering. Separate components have independent coordinate systems.

### 3. Compute depth and fuse

~~~powershell
python dense360.py --source $source --output $dense --all --size 640 --views 8 --segmented
~~~

This command starts photometric and geometric PatchMatch, validates the maps and then launches masked fusion. Each block contains up to 32 images from one sequence with stride 16. Inspect `report.json` for point count and depth coverage. Training reads `fused.ply`. To restart fusion alone after its block manifest exists, see [Recovery](#recovery).

## Training

Use the project root containing the original fisheye frames, masks, registered cameras and fused cloud. Choose a new training directory for every experiment. The explicit flags below reproduce the full training configuration.

~~~powershell
$training = Join-Path $project 'fisheye_3dgs/full_10000_b4'
& $trainPython train.py --project $project --model-id $model --output $training --from-fused --all-views --adaptive --steps 10000 --batch-size 4 --size 1920
~~~

| Flag | Effect |
|---|---|
| --from-fused | Sample up to two million points from fused.ply with seed 360. |
| --initial-points | Set an exact sample size with `--from-fused`. |
| --max-points | Cap the Gaussian count. The default is 2,500,000. |
| --all-views | Shuffle registered views each epoch and export PLY snapshots. |
| --adaptive | Split and prune at step 100 and multiples of 400 through step 8000. |
| --steps | Target global step. A run started at step 610 performs 9,390 updates when the target is 10,000. |
| --batch-size | Accumulate gradients over this many distinct views per update. |
| --size | Maximum training image dimension in pixels. |
| --sh-degree | Use `0` for fixed RGB (default) or `1` for first-order, view-dependent spherical harmonic color. |
| --adaptive-position-lr | With `--all-views`, adapt the Gaussian position learning rate to the mean training loss after each pass through the views. |
| --checkpoint-every | Set a positive interval to retain the latest full checkpoint. The default is 0 (disabled). |

For a short GPU check, use a separate destination. Initialization still loads the fused cloud.

~~~powershell
& $trainPython train.py --project $project --model-id $model --output "$project/fisheye_3dgs/check" --from-fused --all-views --steps 12 --batch-size 1 --size 320
~~~

Check `progress.json` for the final step and finished timestamp. Open `gaussians.ply` in SuperSplat. Keep `gaussians.pt` for rendering. The report includes training losses and evaluation views drawn from the registered set. These are training diagnostics.

### Native-resolution SH1 training

`--size 3840` preserves the original 3840 × 3840 Capstone fisheye frames. The position learning rate starts at `0.00012` and halves after two consecutive evaluations without a relative improvement of at least 1% over the best epoch-mean training loss, down to `0.000012`. Other parameter groups use fixed learning rates. `--adaptive` separately enables splitting and pruning.

~~~powershell
$sh1 = Join-Path $project 'fisheye_3dgs/sh1_native'
$settings = @('--project', $project, '--model-id', $model, '--all-views', '--adaptive',
              '--steps', '10000', '--batch-size', '4', '--size', '3840',
              '--sh-degree', '1', '--adaptive-position-lr', '--max-points', '3500000',
              '--checkpoint-every', '200')
& $trainPython train.py @settings --output $sh1 --from-fused --initial-points 3000000
~~~

### Warm start from a Gaussian PLY

Use a Gaussian PLY in the project's coordinate system with coefficients matching `--sh-degree`. Set `--start-step` to the PLY's actual export step. The example takes step 610 as input and starts the next update at step 611. Adam, the learning-rate scheduler and splitting scores start fresh. The global step also determines where to start in the deterministic view order.

~~~powershell
$warm = Join-Path $project 'fisheye_3dgs/sh1_warm610'
$ply = Join-Path $sh1 'gaussians_step610.ply'  # A retained copy of gaussians.ply from step 610.
& $trainPython train.py @settings --output $warm --warm-start-ply $ply --start-step 610
~~~

### Resume from a full checkpoint

`checkpoint.pt` stores the completed step, Gaussian parameters, Adam state, scheduler state, splitting scores and partial epoch losses. A positive interval saves it after the first update, at interval multiples, at view-pass boundaries with `--all-views`, and at the final step. The newest complete checkpoint replaces the previous file.

Stop the previous run and choose a fresh output directory. Reuse its project, model, resolution, batch size, view mode, split/prune setting, SH degree, position LR mode and point cap. The checkpoint supplies the start step. `--steps` must exceed that step.

~~~powershell
$resume = Join-Path $project 'fisheye_3dgs/sh1_resumed'
& $trainPython train.py @settings --output $resume --resume-checkpoint "$warm/checkpoint.pt"
~~~

## Rendering

After automatic execution, define the model and training paths above, adjusting the folder for custom step counts. Run the following if the video destination is free.

~~~powershell
& $trainPython render.py $project $training --model $model
~~~

The default exports scene_walkthrough.mp4 at 1080p and 30 fps. To choose a path, use a registered sequence from the manifest and a continuous source interval. Start and end refer to one-fps frame indices. Seconds controls playback duration. Roll rotates the view in degrees.

To render an intermediate model, pass `--checkpoint "$training/checkpoint.pt"` and a fresh `--output` path.

~~~powershell
& $trainPython render.py $project $training --model $model --sequence lens0/00_mid --start 50 --end 80 --seconds 18 --roll 0 --output "$training/custom.mp4"
~~~

## Recovery

Stop any remaining writer before restarting. Preserve interrupted outputs under a different name when a fresh directory is required.

| Interruption | Next action |
|---|---|
| Extraction through rectification | Repeat the same command. state.json records completed stages. Inspect logs and last_error.json if present. |
| PatchMatch before a segment manifest exists | Archive the incomplete dense_reconstruction/full directory outside the run and repeat the dense command. |
| Segmented fusion | With valid geometric maps and segments/manifest.json, run `python segmented_fusion.py $dense $source`. Completed blocks are reused. |
| Training | Choose a fresh output. Use [full checkpoint resume](#resume-from-a-full-checkpoint), [PLY warm start](#warm-start-from-a-gaussian-ply), or restart from the fused cloud, depending on the saved files. |
| Video export | Reuse gaussians.pt or checkpoint.pt and choose a fresh MP4 path. |

See the [repository and output trees](README.md#repository-layout) for file locations.
