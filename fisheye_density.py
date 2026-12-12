"""Local Gaussian splitting and opacity pruning with Adam state transfer."""
import math
import torch


@torch.no_grad()
def refine(params, opt, score, *, max_points=None, opacity_threshold=.12):
    # The score accumulates position-gradient magnitudes in world coordinates.
    scales = params["log_scales"].exp()
    radius, axis = scales.max(1)
    ranking = score * radius
    ranking[radius < radius.median()] = 0
    n = len(radius)
    split_limit = n//100 if max_points is None else min(n//100, max(0, max_points-n))
    parents = ranking.topk(min(split_limit, int((ranking > 0).sum()))).indices
    opacity = params["opacity_logits"].sigmoid()
    eligible = (opacity < opacity_threshold) & (score <= score.median())
    eligible[parents] = False
    candidates = eligible.nonzero().flatten()
    count = min(len(candidates), len(parents)//2, max(0, n+len(parents)-2_000_000))
    removed = candidates[opacity[candidates].topk(count, largest=False).indices]
    keep = torch.ones(n, dtype=torch.bool, device=radius.device)
    keep[parents] = False
    keep[removed] = False
    survivors = keep.nonzero().flatten()
    index = torch.cat((survivors, parents, parents))
    q = torch.nn.functional.normalize(params["quats"][parents])
    unit = torch.nn.functional.one_hot(axis[parents], 3).to(scales)
    cross = torch.cross(q[:,1:], unit, dim=1)
    direction = unit + 2*(q[:,:1]*cross + torch.cross(q[:,1:],cross,dim=1))
    offset = direction * radius[parents,None] * .5
    start = len(survivors)
    for group in opt.param_groups:
        key = group["name"]
        old = params[key]
        data = old[index]
        if key == "means":
            data[start:start+len(parents)] -= offset
            data[start+len(parents):] += offset
        elif key == "log_scales":
            data[start:] -= unit.repeat(2,1)*math.log(1.45)
        elif key == "opacity_logits":
            # Two coincident layers approximate the parent's alpha.
            data[start:] = torch.logit((1-(1-opacity[parents]).sqrt()).clamp(.00001,.99999)).repeat(2)
        new = torch.nn.Parameter(data)
        state = opt.state.pop(old)
        for moment in ("exp_avg", "exp_avg_sq"):
            buf = state[moment][index]
            buf[start:] = 0
            state[moment] = buf
        params[key] = new
        group["params"] = [new]
        opt.state[new] = state
    return dict(split=len(parents), pruned=count, remaining=len(index))
