"""Run the Capstone fisheye reconstruction from video through Gaussian export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from pipeline360 import APP, load_tools, save_json
from prepare_video import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pair", action="store_true", help="Two synchronized single-track files, front then back")
    parser.add_argument("--independent", action="store_true", help="Disable cross-video matching")
    parser.add_argument("--train-python", default=sys.executable)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--preview", action="store_true", help="Render an 18-second walkthrough")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    videos = [p.resolve(strict=True) for p in args.videos]
    gopro = any(p.suffix.lower() == ".360" for p in videos)
    if args.steps < 1 or (args.pair and len(videos)!=2) or (gopro and len(videos)!=1):
        parser.error("Use positive steps, two files for --pair, or one GoPro .360")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.pair or gopro:
        videos = [prepare(videos, root, gopro)]
    sparse = root / "sparse_reconstruction"
    dense = root / "dense_reconstruction/full"
    output = root / "fisheye_3dgs" / f"full_{args.steps}_b4"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    def run(python, script, options, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"Running {script}. Log: {log}", flush=True)
        with log.open("ab") as stream:
            subprocess.run([python, "-u", APP/script, *map(str, options)], stdout=stream,
                           stderr=subprocess.STDOUT, check=True)

    options = [*videos, "--output", root, "--decode", "cpu", "--temporal-window", 20, "--vocab-retrieval"]
    if args.independent:
        options.append("--no-cross-video")
    if args.extract_only:
        options.extend(["--stop-after", "extract"])
    run(sys.executable, "pipeline360.py", options, sparse/"console.log")
    if args.extract_only:
        return
    report = json.loads((sparse/"outputs/reconstruction_report.json").read_text(encoding="utf-8"))
    model = max(report["models"], key=lambda m:m["registered_images"])["id"]
    source = sparse/"outputs/dense_ready"/model
    if not (dense/"report.json").exists():
        if (dense/"segments/manifest.json").exists():
            run(sys.executable, "segmented_fusion.py", [dense, source], dense.parent/"segments_console.log")
        else:
            run(sys.executable, "dense360.py", ["--all","--source",source,"--output",dense,
                "--size",640,"--views",8,"--segmented"], dense.parent/"full_console.log")
    state = output/"progress.json"
    if not state.exists() or not json.loads(state.read_text(encoding="utf-8")).get("finished"):
        if output.exists():
            raise RuntimeError(f"Archive interrupted training folder before restarting: {output}")
        run(args.train_python, "train.py", ["--project",root,"--model-id",model,"--output",output,
            "--from-fused","--adaptive","--all-views","--steps",args.steps,"--batch-size",4,
            "--size",1920], output.with_suffix(".log"))
    print(output/"gaussians.ply")
    if args.preview and not (output/"scene_walkthrough.mp4").exists():
        run(args.train_python, "render.py", [root,output,"--model",model], output/"render.log")


if __name__ == "__main__":
    main()
