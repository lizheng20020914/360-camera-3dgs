"""COLMAP OPENCV_FISHEYE inputs for gsplat 1.5.3's 3DGUT rendering path."""
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from pipeline360 import read_cameras, read_images


class FisheyeViews:
    def __init__(self, sparse_root, model_id="0"):
        self.root = Path(sparse_root)
        model = self.root / "outputs/sparse" / model_id
        self.cameras = read_cameras(model / "cameras.bin")
        self.images = list(read_images(model / "images.bin").values())
        if any(camera["model"] != 5 for camera in self.cameras.values()):
            raise ValueError("Expected only COLMAP OPENCV_FISHEYE cameras")

    def load(self, view, size=960, *, compact=False):
        camera = self.cameras[view["camera_id"]]
        name = view["name"]
        rgb = cv2.imread(str(self.root / "images" / name))
        mask = cv2.imread(str(self.root / "yolo_mask" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        w, h = camera["width"], camera["height"]
        if rgb is None or mask is None or rgb.shape[:2] != (h, w) or mask.shape != (h, w):
            raise ValueError(f"Missing or mismatched fisheye image/mask: {name}")
        if size <= 0:
            raise ValueError("size must be positive")
        ratio = min(1., size / max(w, h))
        width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
        if (width, height) == (w, h):
            target = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            valid = mask > 0
        else:
            target = cv2.cvtColor(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            valid = cv2.resize((mask > 0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= 1.-1e-6
        # Require the complete area used by the RGB downsample to be valid.
        fx, fy, cx, cy, *dist = camera["params"]
        K = np.array([[fx*width/w, 0, cx*width/w], [0, fy*height/h, cy*height/h], [0, 0, 1]], np.float32)
        world_to_cam = np.eye(4, dtype=np.float32)
        q = view["qvec_wxyz"]
        world_to_cam[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        world_to_cam[:3, 3] = view["tvec"]
        rgb_tensor = torch.from_numpy(target)
        return dict(rgb=rgb_tensor if compact else rgb_tensor.float().div_(255), valid=torch.from_numpy(valid),
                    viewmats=torch.from_numpy(world_to_cam)[None], Ks=torch.from_numpy(K)[None],
                    radial_coeffs=torch.tensor([dist], dtype=torch.float32))


def gaussian_colors(params):
    rgb = params["color_logits"].sigmoid()
    if "sh_rest" in params:
        dc = (rgb - .5) / .28209479177387814
        return torch.cat((dc[:, None], params["sh_rest"]), dim=1), 1
    return rgb, None


def render_fisheye(gaussians, frame, sh_degree=None):
    """Pass activated gsplat tensors (means, quats, scales, opacities, colors)."""
    from gsplat import rasterization
    device = gaussians["means"].device
    height, width = frame["valid"].shape
    camera = {key: frame[key].to(device) for key in ("viewmats", "Ks", "radial_coeffs")}
    return rasterization(**gaussians, **camera, width=width, height=height, sh_degree=sh_degree,
                         camera_model="fisheye", with_ut=True, with_eval3d=True, packed=False)


def masked_rgb_loss(rendered, frame):
    valid = frame["valid"].to(rendered.device)
    if not valid.any():
        raise ValueError("No valid training pixels in view")
    target = frame["rgb"].to(rendered.device)
    if target.dtype == torch.uint8:
        target = target.float().div_(255)
    return (rendered[0][valid] - target[valid]).abs().mean()
