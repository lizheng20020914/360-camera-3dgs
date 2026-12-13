"""Train masked OPENCV_FISHEYE Gaussians from a fused cloud."""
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

from fisheye360 import FisheyeViews, gaussian_colors, masked_rgb_loss, render_fisheye
from pipeline360 import APP, save_json
from fisheye_density import refine


def initialize(path, sample=False, initial_points=None):
    vertices = PlyData.read(str(path))["vertex"].data
    target = initial_points if initial_points is not None else 2_000_000
    if initial_points is not None and len(vertices) < target:
        raise ValueError(f"Requested {target} initial points from only {len(vertices)} vertices")
    if sample and len(vertices) > target:
        indices = np.random.default_rng(360).choice(len(vertices), target, replace=False)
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


def load_gaussian_ply(path, sh_degree, max_points):
    vertices = PlyData.read(str(path))["vertex"].data
    if not 2 <= len(vertices) <= max_points:
        raise ValueError(f"PLY point count {len(vertices)} is outside [2, {max_points}]")
    sh_fields = [name for name in vertices.dtype.names if name.startswith("f_rest_")]
    if len(sh_fields) != sh_degree * 9:
        raise ValueError(f"PLY spherical harmonic coefficients do not match --sh-degree {sh_degree}")

    def columns(names):
        return torch.from_numpy(np.column_stack([vertices[name] for name in names])).float()

    rgb = columns([f"f_dc_{i}" for i in range(3)]) * .28209479177387814 + .5
    values = dict(means=columns("xyz"), quats=columns([f"rot_{i}" for i in range(4)]),
                  log_scales=columns([f"scale_{i}" for i in range(3)]),
                  opacity_logits=columns(["opacity"]).flatten(),
                  color_logits=torch.logit(rgb.clamp(1e-7, 1 - 1e-7)))
    if sh_degree == 1:
        values["sh_rest"] = columns([f"f_rest_{i}" for i in range(9)]).reshape(-1, 3, 3).transpose(1, 2).contiguous()
    return {key: torch.nn.Parameter(value.cuda()) for key, value in values.items()}


def render(params, frame):
    colors, degree = gaussian_colors(params)
    active = dict(means=params["means"], quats=torch.nn.functional.normalize(params["quats"]),
                  scales=params["log_scales"].exp(), opacities=params["opacity_logits"].sigmoid(),
                  colors=colors)
    return render_fisheye(active, frame, degree)[:2]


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

        # Keep approximately the same decoded-pixel budget at native resolution.
        for _ in range(min(16, max(1, 16 * 1920**2 // size**2))):
            submit_one()
        while pending:
            current = pending.popleft().result()
            submit_one()
            yield current
            del current


def export_gaussian_ply(params, path):
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rest = [f"f_rest_{i}" for i in range(9)] if "sh_rest" in params else []
    ply_fields = fields[:9] + rest + fields[9:]
    data = np.zeros(len(params["means"]), dtype=[(name, "<f4") for name in ply_fields])
    def assign(names, tensor):
        values = tensor.detach().cpu().numpy()
        for i, name in enumerate(names):
            data[name] = values[:, i]
    assign(fields[:3], params["means"])
    assign(fields[6:9], (params["color_logits"].sigmoid() - .5) / .28209479177387814)
    if rest:
        assign(rest, params["sh_rest"].detach().cpu().transpose(1, 2).reshape(-1, 9))
    data["opacity"] = params["opacity_logits"].detach().cpu().numpy()
    assign(fields[10:13], params["log_scales"])
    assign(fields[13:], torch.nn.functional.normalize(params["quats"]))
    tmp = path.with_suffix(".part")
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(tmp))
    tmp.replace(path)


def train(args):
    output = args.output
    warm_start = getattr(args, "warm_start_ply", None)
    resume = getattr(args, "resume_checkpoint", None)
    start_step = getattr(args, "start_step", 0)
    checkpoint_every = getattr(args, "checkpoint_every", 0)
    config = {key: getattr(args, key) for key in (
        "model_id", "size", "batch_size", "all_views", "adaptive", "adaptive_position_lr", "max_points", "sh_degree")}
    config["project"] = str(args.project.resolve())
    checkpoint = torch.load(resume, map_location="cpu", weights_only=True, mmap=True) if resume else None
    if checkpoint is not None:
        if checkpoint["config"] != config:
            raise ValueError("Resume requires the checkpoint's training configuration")
        start_step = checkpoint["step"]
        if start_step >= args.steps:
            raise ValueError("--steps must exceed the saved checkpoint step")
    output.mkdir(parents=True, exist_ok=False)
    cloud = resume or warm_start or args.project / "dense_reconstruction/full" / ("fused.ply" if args.from_fused else "fused_init_2m.ply")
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
    if checkpoint is not None:
        params = {key: torch.nn.Parameter(value.cuda()) for key, value in checkpoint["params"].items()}
    elif warm_start is not None:
        params = load_gaussian_ply(warm_start, args.sh_degree, args.max_points)
    else:
        params = initialize(cloud, sample=args.from_fused, initial_points=args.initial_points)
        if args.sh_degree == 1:
            params["sh_rest"] = torch.nn.Parameter(params["means"].new_zeros((len(params["means"]), 3, 3)))
    initial_count = len(params["means"])
    rates = dict(means=.00012, quats=.001, log_scales=.003, opacity_logits=.01, color_logits=.01)
    rates["sh_rest"] = .001
    optim = torch.optim.Adam([{"params":[p], "lr":rates[k], "name":k} for k,p in params.items()], foreach=False)
    position_schedule = None
    lr_history = []
    if args.adaptive_position_lr:
        position_group = next(g for g in optim.param_groups if g["name"] == "means")
        floors = [g["lr"] * .1 if g is position_group else g["lr"] for g in optim.param_groups]
        position_schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=.5, patience=1, threshold=.01,
            threshold_mode="rel", min_lr=floors)
    events = []
    score = torch.zeros(initial_count, device="cuda") if args.adaptive else None
    epoch_losses = []
    if checkpoint is not None:
        optim.load_state_dict(checkpoint["optimizer"])
        if position_schedule is not None:
            position_schedule.load_state_dict(checkpoint["scheduler"])
        if score is not None:
            score = checkpoint["score"].cuda()
        epoch_losses = checkpoint["epoch_losses"]
        del checkpoint
    state = dict(pid=os.getpid(), started=time.time(), step=start_step, start_step=start_step, steps=args.steps,
                 batch=args.batch_size, size=args.size, input=str(cloud), output=str(output.resolve()),
                 views=len(dataset.images), gaussians=initial_count, adaptive=args.adaptive,
                 initial_points=initial_count, max_points=args.max_points, sh_degree=args.sh_degree)
    state_path = output / "progress.json"
    state.update(adaptive_position_lr=args.adaptive_position_lr, position_lr=optim.param_groups[0]["lr"])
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
    milestones = {start_step: before}
    first_grad = {}
    first_update = {}
    losses = []
    def save_checkpoint(step):
        path = output / "checkpoint.pt"
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            torch.save(dict(step=step, config=config, params={k:p.detach() for k,p in params.items()},
                            optimizer=optim.state_dict(), score=score, epoch_losses=epoch_losses,
                            scheduler=position_schedule.state_dict() if position_schedule else None), stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        state["checkpoint_step"] = step
        print(f"Checkpoint step {step}: {path}", flush=True)

    remaining_order = order[start_step * args.batch_size:]
    with closing(prefetch(dataset, remaining_order, args.size, stats)) as stream:
        for step in range(start_step, args.steps):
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
                event = refine(params, optim, score, max_points=args.max_points, opacity_threshold=.18)
                events.append(dict(step=step+1, **event))
                state["latest_refinement"] = events[-1]
                print(f"Topology step {step+1}: {event}", flush=True)
                score = torch.zeros(event["remaining"],device="cuda")
            losses.append(batch_loss)
            epoch_losses.append(batch_loss)
            print(f"step {step+1}/{args.steps}, masked L1 {losses[-1]:.6f}", flush=True)
            epoch_end = args.all_views and (step+1)*args.batch_size // len(dataset.images) > step*args.batch_size // len(dataset.images)
            if epoch_end:
                if position_schedule is not None:
                    epoch_loss = float(np.mean(epoch_losses))
                    position_schedule.step(epoch_loss)
                    lr_history.append(dict(step=step+1, mean_loss=epoch_loss, position_lr=position_group["lr"]))
                    state["position_lr"] = position_group["lr"]
                    print(f"Position LR step {step+1}: {position_group['lr']:.8g}, mean loss {epoch_loss:.6f}", flush=True)
                epoch_losses.clear()
            checkpoint_due = checkpoint_every and (
                step == start_step or (step+1) % checkpoint_every == 0 or epoch_end or step+1 == args.steps)
            if checkpoint_due:
                save_checkpoint(step+1)
            if step == start_step or (step+1)%10==0 or checkpoint_due:
                state.update(step=step+1, loss=batch_loss, gaussians=len(params["means"]))
                save_json(state_path, state)
            if epoch_end:
                milestones[step+1] = evaluate()
                print(f"Evaluation step {step+1}: {milestones[step+1]}", flush=True)
                export_gaussian_ply(params, output/"gaussians.ply")
    after = evaluate()
    milestones[args.steps] = after
    save_json(output/"report.json", dict(input=str(cloud), gaussians=len(params["means"]), images=[v["name"] for v in views],
              training_images=[v["name"] for v in remaining_order], cpu_prefetch=stats, size=args.size, start_step=start_step, steps=args.steps, gpu=torch.cuda.get_device_name(), torch=torch.__version__, gsplat=version("gsplat"),
              peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
              initial_points=initial_count, max_points=args.max_points, sh_degree=args.sh_degree, batch_size=args.batch_size, refinement_events=events, before=before, after=after, evaluation_by_step=milestones, training_loss=losses, max_abs_grad_first_step=first_grad,
              first_step_parameter_changes=first_update, position_lr_history=lr_history))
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
    parser.add_argument("--from-fused", action="store_true", help="Sample initial points from this project's fused cloud")
    parser.add_argument("--initial-points", type=int, help="Exact sample size from fused.ply (default: up to 2M)")
    parser.add_argument("--max-points", type=int, default=2_500_000, help="Maximum Gaussian count")
    parser.add_argument("--sh-degree", type=int, choices=(0, 1), default=0)
    parser.add_argument("--adaptive-position-lr", action="store_true", help="Reduce position LR on a plateau in epoch-mean training loss")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--warm-start-ply", type=Path, help="Initialize learned parameters from an exported Gaussian PLY")
    source.add_argument("--resume-checkpoint", type=Path, help="Resume parameters and optimizer state from checkpoint.pt")
    parser.add_argument("--start-step", type=int, default=0, help="Number of completed steps represented by the warm-start PLY")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save full training state at this step interval and at epoch boundaries")
    parser.add_argument("--adaptive", action="store_true", help="Split high-gradient Gaussians and prune weak low-opacity Gaussians")
    args=parser.parse_args()
    if args.checkpoint_every < 0 or not 0 <= args.start_step < args.steps:
        parser.error("Use a nonnegative checkpoint interval and 0 <= start step < steps")
    if args.start_step and not args.warm_start_ply:
        parser.error("--start-step requires --warm-start-ply")
    if (args.warm_start_ply or args.resume_checkpoint) and (args.from_fused or args.initial_points is not None):
        parser.error("PLY warm starts and checkpoint resumes do not use fused-cloud sampling")
    if args.adaptive_position_lr and not args.all_views:
        parser.error("--adaptive-position-lr requires --all-views")
    if args.initial_points is not None and (not args.from_fused or args.initial_points < 2):
        parser.error("--initial-points requires --from-fused and at least two points")
    if not (args.warm_start_ply or args.resume_checkpoint) and args.max_points < (args.initial_points or 2_000_000):
        parser.error("--max-points must cover the initialization")
    if args.steps < 1 or args.batch_size < 1 or args.size < 32:
        parser.error("Use positive steps and batch size, and image size >=32")
    if args.output is None:
        args.output=args.project/"fisheye_3dgs"/time.strftime("smoke_2m_%Y%m%d_%H%M%S")
    with (APP/".pipeline360_gpu.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train(args)
