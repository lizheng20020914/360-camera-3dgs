"""Render a perspective camera following one registered fisheye sequence."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
import torch
from gsplat import rasterization
from pipeline360 import load_tools, read_images
from fisheye360 import gaussian_colors


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("--model", default="0")
    parser.add_argument("--sequence", help="Example: lens0/00_mid")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--roll", type=float, default=0, help="Camera roll in degrees")
    parser.add_argument("--look-right", type=float, default=0, help="Turn the perspective view right by this many degrees")
    parser.add_argument("--seconds", type=int, default=18)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Render the parameters in a full training checkpoint")
    args = parser.parse_args()
    folder = args.project/"sparse_reconstruction/outputs/sparse"/args.model
    groups = {}
    for view in read_images(folder/"images.bin").values():
        name = Path(view["name"])
        groups.setdefault(name.parent.as_posix(), {})[int(name.stem.split("_")[-1])] = view
    group = args.sequence or max(sorted(groups), key=lambda k:len(groups[k]))
    frames = sorted(groups[group])
    start = frames[0] if args.start is None else args.start
    end = min(start+30,frames[-1]) if args.end is None else args.end
    if not frames[0] <= start < end <= frames[-1] or args.seconds < 1:
        parser.error("Choose an increasing registered time interval and positive duration")
    views = [groups[group][i] for i in frames]
    quats = np.roll([v["qvec_wxyz"] for v in views], -1, axis=1)
    rotations = Rotation.from_quat(quats)
    centers = -rotations.inv().apply([v["tvec"] for v in views])
    path = PchipInterpolator(frames, gaussian_filter1d(centers, 1, axis=0))
    orientation = Slerp(frames, rotations)
    look = Rotation.from_euler("z", args.roll, degrees=True) * Rotation.from_euler("y", -args.look_right, degrees=True)
    if args.checkpoint is None:
        cloud = torch.load(args.training/"gaussians.pt", map_location="cuda", weights_only=True)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        print(f"Rendering checkpoint step {checkpoint['step']}", flush=True)
        cloud = {key: value.cuda() for key, value in checkpoint["params"].items()}
        del checkpoint
    colors, degree = gaussian_colors(cloud)
    params = dict(means=cloud["means"], quats=torch.nn.functional.normalize(cloud["quats"]),
                  scales=cloud["log_scales"].exp(), opacities=cloud["opacity_logits"].sigmoid(),
                  colors=colors, sh_degree=degree)
    intrinsics = torch.tensor([[[980,0,960],[0,980,540],[0,0,1]]],device="cuda",dtype=torch.float32)
    output = args.output or args.training/"scene_walkthrough.mp4"
    if output.exists():
        raise FileExistsError(output)
    draft = output.with_suffix(".partial.mp4")
    command = [load_tools()["ffmpeg"],"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
               "-s","1920x1080","-r","30","-i","-","-c:v","libx264","-crf","17",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(draft)]
    print(group, start, end, flush=True)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for t in np.linspace(start,end,30*args.seconds):
            matrix = np.eye(4)
            matrix[:3,:3] = (look*orientation(t)).as_matrix()
            matrix[:3,3] = -matrix[:3,:3] @ path(t)
            camera = torch.as_tensor(matrix,device="cuda",dtype=torch.float32)[None]
            rgb = rasterization(**params,viewmats=camera,Ks=intrinsics,width=1920,height=1080,packed=False)[0]
            encoder.stdin.write((rgb[0].clamp(0,1)*255).byte().cpu().numpy().tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg encoding failed")
    draft.replace(output)


if __name__ == "__main__":
    main()
