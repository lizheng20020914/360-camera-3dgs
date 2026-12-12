"""Short masked OPENCV_FISHEYE training run on the full 2M-point initialization."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import time
import os

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import torch

from fisheye360 import FisheyeViews, masked_rgb_loss, render_fisheye
from pipeline360 import APP, save_json
from fisheye_density import refine


def initialize(path, sample=False):
    vertices = PlyData.read(str(path))["vertex"].data
    if sample and len(vertices) > 2_000_000:
        indices = np.random.default_rng(360).choice(len(vertices), 2_000_000, replace=False)
        vertices = vertices[np.sort(indices)]
    if len(vertices) < 2 or (not sample and len(vertices) != 2_000_000):
        raise ValueError(f"Expected the 2M-point initialization, got {len(vertices)}")
    def columns(names):
        return np.column_stack([vertices[name] for name in names]).astype(np.float32)
    xyz = columns(("x", "y", "z"))
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite fused coordinates")
    rgb = columns(("red", "green", "blue")) / 255
    normal = columns(("nx", "ny", "nz"))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    # Rotate the thin local z axis onto the fused surface normal.
    quat = np.column_stack((1 + normal[:, 2], -normal[:, 1], normal[:, 0], np.zeros(len(xyz), np.float32)))
    quat[np.linalg.norm(quat, axis=1) < 1e-5] = (0, 1, 0, 0)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    distance = cKDTree(xyz).query(xyz, k=[2], workers=2)[0].astype(np.float32)
    radius = distance.clip(max(np.median(distance)*0.1, 1e-6), np.percentile(distance, 99))
    scales = np.log(radius * np.array([1, 1, .5], np.float32))
    values = dict(means=xyz, quats=quat, log_scales=scales, opacity_logits=np.full(len(xyz), -1., np.float32),
                  color_logits=np.log(rgb.clip(.001, .999) / (1 - rgb.clip(.001, .999))))
    return {k: torch.nn.Parameter(torch.from_numpy(v).cuda()) for k, v in values.items()}


def render(params, frame):
    active = dict(means=params["means"], quats=torch.nn.functional.normalize(params["quats"]),
                  scales=params["log_scales"].exp(), opacities=params["opacity_logits"].sigmoid(),
                  colors=params["color_logits"].sigmoid())
    return render_fisheye(active, frame)[:2]


def prefetch(dataset, order, size, stats):
    # A single CPU decoder. Every queued task, including a running decode,
    # consumes one slot until its result becomes the current frame.
    order = iter(order)
    pending = deque()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def submit_one():
            view = next(order, None)
            if view is not None:
                pending.append(pool.submit(dataset.load, view, size, compact=True))
                stats["max_pending"] = max(stats["max_pending"], len(pending))

        for _ in range(16):
            submit_one()
        while pending:
            current = pending.popleft().result()
            submit_one()
            yield current
            del current


def export_gaussian_ply(params, path):
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(len(params["means"]), dtype=[(name, "<f4") for name in fields])
    def assign(names, tensor):
        values = tensor.detach().cpu().numpy()
        for i, name in enumerate(names):
            data[name] = values[:, i]
    assign(fields[:3], params["means"])
    assign(fields[6:9], (params["color_logits"].sigmoid() - .5) / .28209479177387814)
    data["opacity"] = params["opacity_logits"].detach().cpu().numpy()
    assign(fields[10:13], params["log_scales"])
    assign(fields[13:], torch.nn.functional.normalize(params["quats"]))
    tmp = path.with_suffix(".part")
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(tmp))
    tmp.replace(path)


def train(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cloud = args.project / "dense_reconstruction/full" / ("fused.ply" if args.from_fused else "fused_init_2m.ply")
    dataset = FisheyeViews(args.project / "sparse_reconstruction", args.model_id)
    views = []
    for cid in sorted({v["camera_id"] for v in dataset.images}):
        candidates = [v for v in dataset.images if v["camera_id"] == cid]
        views.append(min(candidates, key=lambda v: abs(int(Path(v["name"]).stem.split("_")[-1]) - 100)))
    samples = args.steps * args.batch_size
    if args.batch_size > len(dataset.images if args.all_views else views):
        raise ValueError("Batch size exceeds available distinct views")
    if args.all_views:
        rng = np.random.default_rng(360)
        order = []
        while len(order) < samples:
            epoch = [dataset.images[i] for i in rng.permutation(len(dataset.images))]
            # At an epoch boundary, finish the partial batch with other views.
            partial = len(order) % args.batch_size
            if partial:
                used = {v["name"] for v in order[-partial:]}
                epoch = [v for v in epoch if v["name"] not in used] + [v for v in epoch if v["name"] in used]
            order.extend(epoch[:samples-len(order)])
    else:
        order = [views[i % len(views)] for i in range(samples)]
    stats = {"max_pending": 0}
    print(f"Initializing {cloud}", flush=True)
    params = initialize(cloud, sample=args.from_fused)
    rates = dict(means=.00012, quats=.001, log_scales=.003, opacity_logits=.01, color_logits=.01)
    optim = torch.optim.Adam([{"params":[p], "lr":rates[k], "name":k} for k,p in params.items()], foreach=False)
    events = []
    if args.adaptive:
        score = torch.zeros(len(params["means"]), device="cuda")
    state = dict(pid=os.getpid(), started=time.time(), step=0, steps=args.steps,
                 batch=args.batch_size, size=args.size, input=str(cloud), output=str(output.resolve()),
                 views=len(dataset.images), gaussians=len(params["means"]), adaptive=args.adaptive)
    state_path = output / "progress.json"
    save_json(state_path, state)
    save_json(output.parent / "current_training.json", {"state":str(state_path.resolve())})
    print(f"Registered views={len(dataset.images)}; batch={args.batch_size}; size={args.size}; adaptive={args.adaptive}", flush=True)
    def evaluate():
        losses = []
        with torch.no_grad():
            for view in views:
                f = dataset.load(view, args.size)
                rgb, alpha = render(params, f)
                if not torch.isfinite(rgb).all() or not torch.isfinite(alpha).all() or alpha.max() <= 0:
                    raise ValueError("Invalid render")
                losses.append(masked_rgb_loss(rgb, f).item())
        return losses
    before = evaluate()
    milestones = {0: before}
    first_grad = {}
    first_update = {}
    losses = []
    with closing(prefetch(dataset, order, args.size, stats)) as stream:
        for step in range(args.steps):
            optim.zero_grad(set_to_none=True)
            batch_loss = 0.
            for _ in range(args.batch_size):
                f = {key: tensor.to("cuda") for key, tensor in next(stream).items()}
                rgb, alpha = render(params, f)
                loss = masked_rgb_loss(rgb, f) / args.batch_size
                loss.backward()
                batch_loss += loss.item()
                del rgb, loss, alpha, f
            for k,p in params.items():
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise ValueError(f"Invalid {k} gradients at step {step+1}")
                if step == 0:
                    index = p.grad.abs().argmax().item()
                    first_grad[k] = p.grad.flatten()[index].abs().item()
                    if first_grad[k] <= 0:
                        raise ValueError(f"No gradient for {k}")
                    first_update[k] = (index, p.detach().flatten()[index].item())
            if args.adaptive:
                score.add_(params["means"].grad.detach().norm(dim=1))
            optim.step()
            if step == 0:
                for k, (index, previous) in list(first_update.items()):
                    delta = params[k].detach().flatten()[index].item() - previous
                    if not np.isfinite(delta) or delta == 0:
                        raise ValueError(f"No finite optimizer update for {k}")
                    first_update[k] = delta
            if args.adaptive and (step+1==100 or (step+1)%400==0) and step+1<=8000:
                event = refine(params, optim, score, max_points=2_500_000, opacity_threshold=.18)
                events.append(dict(step=step+1, **event))
                state["latest_refinement"] = events[-1]
                print(f"Topology step {step+1}: {event}", flush=True)
                score = torch.zeros(event["remaining"],device="cuda")
            losses.append(batch_loss)
            if step==0 or (step+1)%10==0:
                state.update(step=step+1, loss=batch_loss, gaussians=len(params["means"]))
                save_json(state_path,state)
            print(f"step {step+1}/{args.steps}, masked L1 {losses[-1]:.6f}", flush=True)
            if args.all_views and (step+1)*args.batch_size // len(dataset.images) > step*args.batch_size // len(dataset.images):
                milestones[step+1] = evaluate()
                print(f"Evaluation step {step+1}: {milestones[step+1]}", flush=True)
                export_gaussian_ply(params, output/"gaussians.ply")
    after = evaluate()
    milestones[args.steps] = after
    save_json(output/"report.json", dict(input=str(cloud), gaussians=len(params["means"]), images=[v["name"] for v in views],
              training_images=[v["name"] for v in order], cpu_prefetch=stats, size=args.size, steps=args.steps, gpu=torch.cuda.get_device_name(), torch=torch.__version__, gsplat=version("gsplat"),
              peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
              batch_size=args.batch_size, refinement_events=events, before=before, after=after, evaluation_by_step=milestones, training_loss=losses, max_abs_grad_first_step=first_grad,
              first_step_parameter_changes=first_update))
    torch.save({k:p.detach().cpu() for k,p in params.items()}, output/"gaussians.pt")
    if args.all_views:
        export_gaussian_ply(params, output/"gaussians.ply")
    with torch.no_grad():
        rgb, _ = render(params, dataset.load(views[0], args.size))
        img = (rgb[0].clamp(0,1)*255).byte().cpu().numpy()
        if not cv2.imwrite(str(output/"render.jpg"), cv2.cvtColor(img,cv2.COLOR_RGB2BGR)):
            raise IOError("Could not write rendered image")
    state.update(step=args.steps, finished=time.time())
    save_json(state_path,state)
    print(f"Mean masked L1 {np.mean(before):.6f} -> {np.mean(after):.6f}. Saved {output}", flush=True)


if __name__ == "__main__":
    import msvcrt
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(r"runs/default"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-views", action="store_true", help="Sample all registered images without replacement each epoch")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1, help="Distinct views averaged per optimizer update")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--model-id", default="0", help="Registered COLMAP model used by dense fusion")
    parser.add_argument("--from-fused", action="store_true", help="Sample 2M initial points from this project's fused cloud")
    parser.add_argument("--adaptive", action="store_true", help="Split high-gradient Gaussians and prune weak low-opacity Gaussians")
    args=parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.size < 32:
        parser.error("Use positive steps and batch size, and image size >=32")
    if args.output is None:
        args.output=args.project/"fisheye_3dgs"/time.strftime("smoke_2m_%Y%m%d_%H%M%S")
    with (APP/".pipeline360_gpu.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train(args)
