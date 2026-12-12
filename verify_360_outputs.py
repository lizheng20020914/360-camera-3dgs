"""Check sparse/dense-ready files and compare COLMAP rectification with OpenCV."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline360 import read_cameras, read_images, read_json, save_json


def verify(output):
    root = Path(output) / 'sparse_reconstruction'
    report = read_json(root / 'outputs' / 'reconstruction_report.json')
    checks = []
    cv2.setNumThreads(2)
    for model in report['models']:
        mid = model['id']
        raw = root / 'outputs' / 'sparse' / mid
        ready = root / 'outputs' / 'dense_ready' / mid
        raw_cameras = read_cameras(raw / 'cameras.bin')
        cameras = read_cameras(ready / 'sparse' / 'cameras.bin')
        images = read_images(ready / 'sparse' / 'images.bin')
        poses = read_json(ready / 'camera_poses.json')['images']
        assert len(images) == len(poses) == model['registered_images']
        assert {im['name'] for im in images.values()} == {p['name'] for p in poses}
        for image in images.values():
            assert (ready / 'images' / image['name']).is_file(), image['name']
            assert (ready / 'masks' / (image['name'] + '.png')).is_file(), image['name']
        image = next(iter(images.values()))
        cid, name = image['camera_id'], image['name']
        cam, original = cameras[cid], raw_cameras[cid]
        assert original['model'] == 5 and cam['model'] == 1
        fx, fy, cx, cy, *dist = original['params']
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        fx, fy, cx, cy = cam['params']
        newK = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        shape = (cam['width'], cam['height'])
        mx, my = cv2.fisheye.initUndistortRectifyMap(K, np.array(dist), np.eye(3), newK, shape, cv2.CV_32FC1)
        raw_rgb = cv2.imread(str(root / 'images' / name))
        raw_mask = cv2.imread(str(root / 'yolo_mask' / (name + '.png')), 0)
        rgb = cv2.imread(str(ready / 'images' / name))
        mask = cv2.imread(str(ready / 'masks' / (name + '.png')), 0)
        assert rgb is not None and mask is not None
        assert rgb.shape[:2] == mask.shape == (cam['height'], cam['width'])
        assert set(np.unique(mask)).issubset({0, 255})
        reference_mask = cv2.remap(raw_mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        assert np.array_equal(mask, reference_mask), 'Mask differs from calibrated remapping'
        reference = cv2.remap(raw_rgb, mx, my, cv2.INTER_LINEAR)
        valid = (mask[::8, ::8] > 0)
        error = np.abs(reference[::8, ::8].astype(float) - rgb[::8, ::8].astype(float))[valid]
        mae = float(error.mean()) if error.size else None
        assert mae is not None and mae < 10, f'Image and mask projection may be misaligned: MAE={mae}'
        errors = []
        for line in (root / 'outputs' / 'sparse_txt' / mid / 'points3D.txt').read_text().splitlines():
            if line and not line.startswith('#'):
                errors.append(float(line.split()[7]))
        checks.append({'model': mid, 'registered_images': len(images), 'points3D': model['points3D'],
                       'mean_reprojection_error_px': float(np.mean(errors)), 'sample': name,
                       'rectified_shape': shape, 'mask_exactly_matches_projection': True,
                       'colmap_vs_opencv_rgb_mae': mae, 'valid_mask_fraction': float((mask > 0).mean())})
    result = {'passed': True, 'models': checks, 'scope': 'All image/mask/pose files exist; projection comparison samples one image per model.'}
    save_json(root / 'outputs' / 'verification_report.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    verify(parser.parse_args().output)
