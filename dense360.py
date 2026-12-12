"""Run geometric COLMAP PatchMatch and masked fusion on prepared 360 images."""
import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pipeline360 import APP, load_tools, save_json


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def depth_coverage(root, source, selected):
    """Fraction of usable mask pixels with positive, finite geometric depth."""
    coverage = {}
    for name in selected:
        path = root / "stereo/depth_maps" / (name + ".geometric.bin")
        with path.open("rb") as fp:
            parts = fp.read(64).split(b"&", 3)
            w, h, channels = map(int, parts[:3])
            if channels != 1:
                raise ValueError(f"Expected a scalar depth map: {path}")
            fp.seek(sum(len(part) + 1 for part in parts[:3]))
            depth = np.fromfile(fp, dtype="<f4").reshape(h, w)
        with Image.open(source / "masks" / (name + ".png")) as mask:
            usable = np.asarray(mask.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 0
        valid = usable & np.isfinite(depth) & (depth > 0)
        coverage[name] = float(valid.sum() / usable.sum()) if usable.any() else None
    return coverage


def run(args):
    source = args.source.resolve()
    names = (source / "stereo/fusion.cfg").read_text(encoding="utf-8").splitlines()
    selected = names if args.all else [
        name for name in names
        if args.start <= int(Path(name).stem.split("_")[-1]) < args.start + args.frames
    ]
    if len(selected) < 3 or len(selected) != len(set(selected)):
        raise ValueError("Expected at least three distinct registered views")
    root = args.output.resolve()
    if root == source or source in root.parents:
        raise ValueError("Choose an output outside the prepared input workspace")
    if args.resume_fusion:
        existing = (root / "stereo/fusion.cfg").read_text(encoding="utf-8").splitlines()
        if existing != selected or (root / "fused.ply").exists():
            raise ValueError("Fusion resume requires matching inputs and no existing point cloud")
    elif root.exists() and any(root.iterdir()):
        raise ValueError(f"Choose a new or empty output directory: {root}")
    # Two passes each store one float depth and three float normal components.
    estimate = len(selected) * args.size ** 2 * 32
    root.mkdir(parents=True, exist_ok=True)
    if not args.resume_fusion and shutil.disk_usage(root).free < estimate * 1.2:
        raise ValueError(f"Insufficient space for maps and fusion (maps up to {estimate:,} bytes)")
    started = time.monotonic()
    state = dict(pid=os.getpid(), started=time.time(), total=len(selected), stage="prepare")
    state_path = root / "dense_state.json"
    save_json(state_path, state)
    colmap = load_tools()["colmap"]
    # Launch the executable directly on Windows to preserve quoting and exit status.
    if Path(colmap).suffix.lower() == ".bat":
        colmap = str(Path(colmap).parent / "bin/colmap.exe")

    def execute(command, *options):
        state["stage"] = command
        save_json(state_path, state)
        with (root / (command + ".log")).open("w", encoding="utf-8") as log:
            argv = [colmap, command, *map(str, options)]
            print(command, flush=True)
            log.write(subprocess.list2cmdline(argv) + "\n")
            log.flush()
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)

    selected_set = set(selected)
    for name in ([] if args.resume_fusion else selected):
        image = source / "images" / name
        mask = source / "masks" / (name + ".png")
        with Image.open(image) as rgb, Image.open(mask) as valid:
            if rgb.size != valid.size:
                raise ValueError(f"Image and mask sizes differ: {name}")
            valid.verify()
        target = root / "images" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(image, target)
        except OSError:
            shutil.copy2(image, target)
        for folder in ("depth_maps", "normal_maps", "consistency_graphs"):
            (root / "stereo" / folder / Path(name).parent).mkdir(parents=True, exist_ok=True)
    excluded = [n for n in names if n not in selected_set]
    if args.resume_fusion:
        pass
    elif excluded:
        (root / "sparse").mkdir()
        write_lines(root / "excluded.txt", excluded)
        execute("image_deleter", "--input_path", source / "sparse", "--output_path",
                root / "sparse", "--image_names_path", root / "excluded.txt")
    else:
        shutil.copytree(source / "sparse", root / "sparse")
    views = min(args.views, len(selected) - 1)
    if not args.resume_fusion:
        write_lines(root / "stereo/fusion.cfg", selected)
        write_lines(root / "stereo/patch-match.cfg",
                    [line for n in selected for line in (n, f"__auto__, {views}")])
        execute("patch_match_stereo", "--workspace_path", root,
                "--PatchMatchStereo.max_image_size", args.size,
                "--PatchMatchStereo.geom_consistency", 1, "--PatchMatchStereo.gpu_index", 0,
                "--PatchMatchStereo.num_threads", 2, "--PatchMatchStereo.cache_size", 2)
    for name in selected:
        for folder, channels in (("depth_maps", 1), ("normal_maps", 3)):
            path = root / "stereo" / folder / (name + ".geometric.bin")
            with path.open("rb") as fp:
                header = fp.read(64).split(b"&", 3)
                w, h, c = map(int, header[:3])
                offset = sum(len(v) + 1 for v in header[:3])
                if not (0 < max(w, h) <= args.size and min(w, h) > 0 and c == channels
                        and path.stat().st_size == offset + w*h*c*4):
                    raise ValueError(f"Incomplete geometric map: {path}")
    if getattr(args, "segmented", False):
        from segmented_fusion import main as fuse_segments
        fuse_segments(root, source)
        return
    cloud = root / "fused.ply"
    execute("stereo_fusion", "--workspace_path", root, "--input_type", "geometric",
            "--output_path", cloud, "--StereoFusion.max_image_size", args.size,
            "--StereoFusion.mask_path", source / "masks", "--StereoFusion.use_cache", 1,
            "--StereoFusion.cache_size", 2, "--StereoFusion.num_threads", 2,
            "--StereoFusion.check_num_images", args.fusion_neighbors)
    with cloud.open("rb") as fp:
        header = fp.read(4096).split(b"end_header", 1)
        if len(header) != 2:
            raise ValueError("Missing PLY header")
        vertices = next(int(line.split()[2]) for line in header[0].splitlines()
                        if line.startswith(b"element vertex "))
    if vertices <= 0:
        raise ValueError("Fusion produced no points")
    state["stage"] = "coverage"
    save_json(state_path, state)
    report = dict(source=str(source), images=len(selected), max_image_size=args.size,
                  max_source_views=views, geometric_depth_maps=len(selected),
                  geometric_normal_maps=len(selected), fusion_masks=str(source / "masks"),
                  fusion_neighbors=args.fusion_neighbors, resumed_fusion=args.resume_fusion,
                  fused_points=vertices, elapsed_seconds=round(time.monotonic()-started, 1))
    report["depth_coverage_inside_mask"] = depth_coverage(root, source, selected)
    save_json(root / "report.json", report)
    state.update(stage="coverage", finished=time.time())
    save_json(state_path, state)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    project = Path(r"runs/default")
    p.add_argument("--source", type=Path, default=project / "sparse_reconstruction/outputs/dense_ready/0")
    p.add_argument("--output", type=Path, default=project / "dense_reconstruction/pilot_100_105")
    p.add_argument("--all", action="store_true", help="Use all registered views")
    p.add_argument("--start", type=int, default=100)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--resume-fusion", action="store_true")
    p.add_argument("--fusion-neighbors", type=int, default=50)
    p.add_argument("--segmented", action="store_true", help="Fuse overlapping 32-view blocks at 640 px")
    args = p.parse_args()
    if args.segmented and args.size != 640:
        p.error("Segmented fusion uses 640 px maps")
    if args.size < 32 or args.views < 2 or args.frames < 1:
        p.error("Require --size >= 32, --views >= 2 and --frames >= 1")
    with (APP / ".pipeline360_gpu.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
