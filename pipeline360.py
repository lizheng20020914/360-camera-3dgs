"""INSV dual-fisheye preparation and sparse SfM. No dense reconstruction/training."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import time

APP = Path(__file__).resolve().parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_tools():
    return {"ffmpeg": os.getenv("FFMPEG", "ffmpeg"), "colmap": os.getenv("COLMAP", "colmap")}


def iter_matching_pairs(manifest, temporal_window=5, cross_window=1.0, cross_video=True):
    """Yield each allowed undirected edge once, without exhaustive/loop matching.

    Each video/lens is a temporal sequence. Different synchronized videos may
    match all lens combinations inside a bounded window on the relative clock.
    Lens labels need not indicate the same physical viewing direction across cameras.
    """
    groups = {}
    for rec in manifest['images']:
        groups.setdefault((rec['video'], rec['lens']), []).append(rec)
    fps = manifest.get('fps', 1)

    def timestamp(rec):
        return rec.get('time_seconds', rec['frame'] / fps)

    for records in groups.values():
        records.sort(key=timestamp)
        for i, rec in enumerate(records):
            for other in records[i+1:i+temporal_window+1]:
                yield rec['name'], other['name'], 'temporal'
    if not cross_video:
        return
    videos = [v['id'] for v in manifest['videos']]
    for vi, first in enumerate(videos):
        for second in videos[vi+1:]:
            left_groups = [records for (video, _), records in groups.items() if video == first]
            right_groups = [records for (video, _), records in groups.items() if video == second]
            for left in left_groups:
                for right in right_groups:
                    times = [timestamp(rec) for rec in right]
                    for rec in left:
                        t = timestamp(rec)
                        lo = bisect_left(times, t - cross_window - 1e-9)
                        hi = bisect_right(times, t + cross_window + 1e-9)
                        for other in right[lo:hi]:
                            yield rec['name'], other['name'], 'cross_video'


class Pipeline360:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.output).resolve() / 'sparse_reconstruction'
        self.root.mkdir(parents=True, exist_ok=True)
        self.tools = load_tools()
        self.ffprobe = str(Path(self.tools['ffmpeg']).with_name('ffprobe.exe' if os.name == 'nt' else 'ffprobe'))
        self.logs = self.root / 'logs'
        self.logs.mkdir(exist_ok=True)
        self.state_file = self.root / 'state.json'
        self.state = read_json(self.state_file) if self.state_file.exists() else {'completed': []}
        self.manifest_file = self.root / 'manifest.json'
        self.manifest = read_json(self.manifest_file) if self.manifest_file.exists() else None

    def log(self, text):
        message = time.strftime('%H:%M:%S') + ' ' + str(text)
        print(message, flush=True)
        with (self.root / 'run.log').open('a', encoding='utf-8') as log:
            log.write(message + '\n')

    def run(self, command, label):
        self.log(label)
        with (self.logs / (label + '.log')).open('a', encoding='utf-8') as log:
            log.write('\n' + subprocess.list2cmdline(list(map(str, command))) + '\n')
            log.flush()
            proc = subprocess.Popen(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT)
            try:
                code = proc.wait()
            except BaseException:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True)
                else:
                    proc.terminate()
                raise
        if code:
            tail = (self.logs / (label + '.log')).read_text(encoding='utf-8', errors='replace')[-5000:]
            raise RuntimeError(f'{label} failed ({code}):\n{tail}')

    def colmap(self, args, label):
        self.run([self.tools['colmap'], *args], label)

    def done(self, stage):
        if stage not in self.state['completed']:
            self.state['completed'].append(stage)
        save_json(self.state_file, self.state)

    def execute(self):
        inputs = [Path(v).resolve() for v in self.args.videos]
        if not inputs or any(not v.is_file() or v.suffix.lower() not in ('.insv', '.mp4') for v in inputs):
            raise ValueError('Select existing dual-stream .insv or .mp4 files.')
        signature = {'inputs': [{'path': str(v), 'size': v.stat().st_size,
                                  'mtime_ns': v.stat().st_mtime_ns} for v in inputs],
                     'limit_seconds': self.args.limit_seconds, 'fps': 1,
                     'window': self.args.temporal_window,
                     'cross_video': not self.args.no_cross_video,
                     'cross_window_seconds': self.args.cross_window,
                     'cross_video_lens_combinations': 'all',
                     'timeline_alignment': 'relative_start_zero_user_confirmed',
                     'model': self.args.model, 'imgsz': self.args.imgsz,
                     'mask_conf': self.args.mask_conf, 'mask_dilate': self.args.mask_dilate,
                     'valid_radius': self.args.valid_radius, 'feature_size': self.args.feature_size}
        if self.args.vocab_retrieval:
            signature['vocab_retrieval'] = True
        if self.state.get('signature', signature) != signature:
            raise ValueError('Output belongs to a different run/configuration. Choose a new output folder.')
        self.state['signature'] = signature
        save_json(self.state_file, self.state)
        stages = [('extract', self.extract), ('mask', self.mask), ('pairs', self.pairs),
                  ('features', self.features), ('match', self.match), ('map', self.map),
                  ('undistort', self.undistort)]
        for name, fn in stages:
            if name not in self.state['completed']:
                save_json(self.root / 'current_stage.json', {'stage': name, 'pid': os.getpid(), 'status': 'running',
                                                           'started_at': time.strftime('%Y-%m-%d %H:%M:%S')})
                fn(inputs) if name == 'extract' else fn()
                self.done(name)
            else:
                self.log('Resume: ' + name + ' already complete')
            if self.args.stop_after == name:
                break
        self.log('Requested stages complete. Output: ' + str(self.root))
        save_json(self.root / 'current_stage.json', {'stage': self.state['completed'][-1], 'pid': os.getpid(),
                                                   'status': 'complete', 'finished_at': time.strftime('%Y-%m-%d %H:%M:%S')})

    def extract(self, inputs):
        records, videos = [], []
        for vi, source in enumerate(inputs):
            info = json.loads(subprocess.check_output([self.ffprobe, '-v', 'error', '-show_streams',
                                                       '-of', 'json', str(source)], text=True))
            streams = [s for s in info['streams'] if s['codec_type'] == 'video']
            if len(streams) != 2:
                raise ValueError(f'{source}: expected exactly two video streams, found {len(streams)}')
            for key in ('width', 'height', 'avg_frame_rate', 'start_time', 'nb_frames'):
                if streams[0].get(key) != streams[1].get(key):
                    raise ValueError(f'{source}: unsynchronized lens streams: {key}')
            if any(abs(float(s.get('start_time', 0))) > 0.001 for s in streams):
                raise ValueError('Non-zero stream start time needs explicit synchronization.')
            stem = re.sub(r'[^a-zA-Z0-9_-]', '_', source.stem)
            vid = f'{vi:02d}_{stem}'
            folders = [self.root / 'images' / f'lens{lens}' / vid for lens in (0, 1)]
            marker = self.root / 'metadata' / f'{vid}_extraction.json'
            for folder in folders:
                folder.mkdir(parents=True, exist_ok=True)
            if not marker.exists():
                # fps start_time=0 samples the same clock for both tracks; never opens tracks separately.
                # Keep decoded frames on GPU until fps drops unwanted frames, then download only 1 FPS.
                use_cuda = self.args.decode == 'cuda'
                command = [self.tools['ffmpeg'], '-hide_banner', '-nostdin', '-y', '-threads', '4']
                if use_cuda:
                    command += ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
                command += ['-i', str(source)]
                for lens, folder in enumerate(folders):
                    vf = 'fps=fps=1:start_time=0:round=near'
                    if use_cuda:
                        vf += ',hwdownload,format=' + ('p010le' if '10' in streams[lens].get('pix_fmt', '') else 'nv12')
                    command += ['-map', f'0:v:{lens}', '-vf', vf,
                                '-threads', '4', '-q:v', '2', '-start_number', '0']
                    if self.args.limit_seconds:
                        command += ['-t', str(self.args.limit_seconds)]
                    command += [str(folder / 'frame_%06d.jpg')]
                self.run(command, f'extract_{vid}')
                files = [sorted(f.glob('frame_*.jpg')) for f in folders]
                if len(files[0]) != len(files[1]) or not files[0]:
                    raise RuntimeError('Dual stream extracted frame counts differ or are empty.')
                save_json(marker, {'source': str(source), 'frames_per_lens': len(files[0]), 'streams': streams})
            files = [sorted(f.glob('frame_*.jpg')) for f in folders]
            if len(files[0]) != len(files[1]) or not files[0]:
                raise RuntimeError('Invalid extracted frames; inspect extraction log.')
            for lens in (0, 1):
                for fi, file in enumerate(files[lens]):
                    records.append({'name': file.relative_to(self.root / 'images').as_posix(),
                                    'video': vid, 'lens': lens, 'frame': fi, 'time_seconds': fi})
            videos.append({'id': vid, 'source': str(source), 'streams': streams, 'frames_per_lens': len(files[0])})
            self.log(f'{vid}: {len(files[0])} synchronized pairs')
        self.manifest = {'fps': 1, 'videos': videos, 'images': records,
                         'mask_convention': '0=person/invalid, 255=usable static scene',
                         'calibration': 'OPENCV_FISHEYE initial equidistant guess; refined by SfM, not laboratory calibration'}
        save_json(self.manifest_file, self.manifest)

    def mask(self):
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        cv2.setNumThreads(4)
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Use the configured 360 Python environment.')
        weights = APP / 'models'
        weights.mkdir(exist_ok=True)
        candidates = [(self.args.model, self.args.imgsz)]
        if Path(self.args.model).name == 'yolo11s-seg.pt':
            candidates.append(('yolo11n-seg.pt', self.args.imgsz))
        candidates += [('yolo11n-seg.pt', n) for n in (1280, 960) if n < self.args.imgsz]
        probe = str(self.root / 'images' / self.manifest['images'][0]['name'])
        errors = []
        for weight, size in candidates:
            try:
                path = Path(weight) if Path(weight).is_absolute() else weights / weight
                model = YOLO(str(path))
                if model.task != 'segment':
                    raise ValueError('A segmentation model (-seg) is required.')
                if model.names.get(0) != 'person':
                    raise ValueError('Expected COCO person class 0.')
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                for _ in range(2):
                    model.predict(probe, imgsz=size, classes=[0], conf=self.args.mask_conf,
                                  device=0, half=True, retina_masks=True, verbose=False)
                torch.cuda.synchronize()
                report = {'weights': str(path), 'imgsz': size, 'device': torch.cuda.get_device_name(0),
                          'peak_allocated_mb': torch.cuda.max_memory_allocated() / 1024**2,
                          'peak_reserved_mb': torch.cuda.max_memory_reserved() / 1024**2,
                          'two_probe_seconds': time.monotonic() - start, 'fallback_errors': errors}
                save_json(self.root / 'metadata' / 'yolo_benchmark.json', report)
                self.log('YOLO selected: ' + json.dumps(report))
                break
            except torch.cuda.OutOfMemoryError as exc:
                errors.append(f'{weight} @ {size}: {exc}')
                model = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        else:
            raise RuntimeError('All YOLO CUDA configurations ran out of memory.')
        progress_file = self.root / 'metadata' / 'mask_progress.json'
        progress = read_json(progress_file) if progress_file.exists() else {}
        for i, rec in enumerate(self.manifest['images']):
            name = rec['name']
            target = self.root / 'yolo_mask' / (name + '.png')
            if name in progress and target.exists():
                continue
            image = cv2.imread(str(self.root / 'images' / name))
            if image is None:
                raise RuntimeError('Cannot decode ' + name)
            h, w = image.shape[:2]
            result = model.predict(image, imgsz=size, classes=[0], conf=self.args.mask_conf,
                                   device=0, half=True, retina_masks=True, verbose=False)[0]
            person = np.zeros((h, w), np.uint8)
            if result.masks is not None:
                # Polygons are in original image pixels, independent of letterboxing.
                for polygon in result.masks.xy:
                    cv2.fillPoly(person, [np.round(polygon).astype(np.int32)], 255)
            if self.args.mask_dilate:
                k = 2 * self.args.mask_dilate + 1
                person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            usable = np.zeros((h, w), np.uint8)
            cv2.circle(usable, (w // 2, h // 2), int(min(h, w) * self.args.valid_radius), 255, -1)
            usable[person > 0] = 0
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), usable):
                raise OSError('Cannot write mask ' + str(target))
            progress[name] = {'people': len(result.boxes), 'person_pixels': int(np.count_nonzero(person))}
            # Save representative overlays for visual QA, not every full-resolution image.
            if rec['frame'] in (0, 10, 60, 120, 300, 600):
                overlay = image.copy()
                overlay[person > 0] = (overlay[person > 0] * .4 + np.array([0, 0, 255]) * .6).astype(np.uint8)
                overlay[usable == 0] = (overlay[usable == 0] * .65).astype(np.uint8)
                preview = self.root / 'qa' / name.replace('/', '_')
                preview.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(preview), cv2.resize(overlay, (768, 768)))
            if i % 10 == 0:
                save_json(progress_file, progress)
                self.log(f'Masks {i+1}/{len(self.manifest["images"])}')
        save_json(progress_file, progress)
        self.log(f'Masks complete: {len(progress)} images')
        model = None
        result = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def pairs(self):
        pairs_file = self.root / 'pairs.txt'
        counts = {'temporal': 0, 'cross_video': 0}
        with pairs_file.open('w', encoding='utf-8', newline='\n') as out:
            for left, right, kind in iter_matching_pairs(self.manifest, self.args.temporal_window,
                                                       self.args.cross_window, not self.args.no_cross_video):
                out.write(f'{left} {right}\n')
                counts[kind] += 1
        total = sum(counts.values())
        save_json(self.root / 'metadata' / 'matching_policy.json',
                  {'pairs': total, 'temporal_pairs': counts['temporal'], 'cross_video_pairs': counts['cross_video'],
                   'previous': self.args.temporal_window, 'next': self.args.temporal_window,
                   'cross_video': not self.args.no_cross_video,
                   'cross_window_seconds': self.args.cross_window, 'cross_lens_combinations': 'all',
                   'timeline_alignment': 'relative_start_zero_user_confirmed',
                   'within_same_video_cross_lens': False, 'loop_closure': False, 'exhaustive': False})
        self.log(f'Explicit local pairs: {total} (temporal={counts["temporal"]}, cross-video={counts["cross_video"]})')

    def features(self):
        for video in self.manifest['videos']:
            for lens in (0, 1):
                group = f'lens{lens}/{video["id"]}'
                names = [r['name'] for r in self.manifest['images'] if r['video'] == video['id'] and r['lens'] == lens]
                listing = self.root / 'metadata' / f'{video["id"]}_lens{lens}.txt'
                listing.write_text('\n'.join(names) + '\n', encoding='utf-8')
                s = video['streams'][lens]
                w, h = s['width'], s['height']
                # Equidistant 180 degree circle diameter ~ image width. This is an initial guess ONLY.
                f = min(w, h) / math.pi
                params = f'{f},{f},{w/2},{h/2},0,0,0,0'
                existing_camera = self.resume_camera(group)
                camera_options = (['--ImageReader.existing_camera_id', str(existing_camera)]
                                  if existing_camera is not None else
                                  ['--ImageReader.camera_params', params])
                self.colmap(['feature_extractor', '--database_path', self.root / 'outputs' / 'database.db',
                             '--image_path', self.root / 'images', '--image_list_path', listing,
                             '--ImageReader.mask_path', self.root / 'yolo_mask',
                             '--ImageReader.camera_model', 'OPENCV_FISHEYE', '--ImageReader.single_camera', '1',
                             *camera_options, '--FeatureExtraction.use_gpu', '1', '--FeatureExtraction.gpu_index', '0',
                             '--FeatureExtraction.num_threads', '1', '--FeatureExtraction.max_image_size', str(self.args.feature_size),
                             '--SiftExtraction.first_octave', '0',
                             '--SiftExtraction.max_num_features', '4096'], 'features_' + group.replace('/', '_'))

    def resume_camera(self, group):
        """Keep a single intrinsic group even when native extraction was interrupted."""
        database = self.root / 'outputs' / 'database.db'
        if not database.exists():
            return None
        with closing(sqlite3.connect(database)) as db, db:
            rows = [(iid, cid) for iid, name, cid in db.execute('SELECT image_id,name,camera_id FROM images')
                    if name.startswith(group + '/')]
            if not rows:
                return None
            cid = min(camera for _, camera in rows)
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            rig_id = None
            if 'rigs' in tables:
                rig = db.execute('SELECT rig_id FROM rigs WHERE ref_sensor_id=? AND ref_sensor_type=0', (cid,)).fetchone()
                if not rig:
                    raise RuntimeError('Existing camera has no trivial rig; do not mix a rig database with this pipeline.')
                rig_id = rig[0]
            for iid, old in rows:
                if old == cid:
                    continue
                db.execute('UPDATE images SET camera_id=? WHERE image_id=?', (cid, iid))
                if rig_id is not None:
                    frames = list(db.execute('SELECT frame_id FROM frame_data WHERE data_id=? AND sensor_type=0', (iid,)))
                    db.execute('UPDATE frame_data SET sensor_id=? WHERE data_id=? AND sensor_type=0', (cid, iid))
                    for (frame_id,) in frames:
                        db.execute('UPDATE frames SET rig_id=? WHERE frame_id=?', (rig_id, frame_id))
            return cid

    def match(self):
        if self.args.vocab_retrieval:
            from vocab_pairs import prepare
            policy = prepare(self.root, self.root / 'outputs/database.db', self.root / 'pairs.txt',
                             self.args.temporal_window, self.args.cross_window, not self.args.no_cross_video)
            save_json(self.root / 'metadata/matching_policy.json', policy)
        self.colmap(['matches_importer', '--database_path', self.root / 'outputs' / 'database.db',
                     '--match_list_path', self.root / 'pairs.txt', '--match_type', 'pairs',
                     '--FeatureMatching.use_gpu', '1', '--FeatureMatching.gpu_index', '0',
                     '--FeatureMatching.max_num_matches', '8192', '--FeatureMatching.num_threads', '4'], 'matching')
        # Prove database matching stayed inside the requested graph.
        with closing(sqlite3.connect(self.root / 'outputs' / 'database.db')) as db:
            names = dict(db.execute('SELECT image_id,name FROM images'))
            image_info = {rec['name']: rec for rec in self.manifest['images']}
            allowed = {tuple(sorted(line.split())) for line in (self.root / 'pairs.txt').read_text().splitlines()}
            verified = cross_verified = 0
            for pair_id, rows in db.execute('SELECT pair_id,rows FROM two_view_geometries'):
                a, b = divmod(pair_id, 2147483647)
                if tuple(sorted((names[a], names[b]))) not in allowed:
                    raise RuntimeError('Database contains a match outside the candidate list!')
                verified += rows > 0
                cross_verified += rows > 0 and image_info[names[a]]['video'] != image_info[names[b]]['video']
        save_json(self.root / 'metadata' / 'match_audit.json',
                  {'candidate_pairs': len(allowed), 'verified_pairs': verified,
                   'verified_cross_video_pairs': cross_verified, 'outside_window': 0})
        self.log(f'Geometrically verified pairs: {verified}, cross-video: {cross_verified}; outside policy: 0')

    def map(self):
        sparse = self.root / 'outputs' / 'sparse'
        sparse.mkdir(parents=True, exist_ok=True)
        self.colmap(['mapper', '--database_path', self.root / 'outputs' / 'database.db',
                     '--image_path', self.root / 'images', '--output_path', sparse,
                     '--Mapper.num_threads', '8', '--Mapper.ba_refine_principal_point', '0',
                     '--Mapper.ba_global_function_tolerance', '0.000001', '--Mapper.min_model_size', '10'], 'mapper')
        models = []
        for folder in sorted(sparse.iterdir()):
            if not (folder / 'images.bin').exists():
                continue
            txt = self.root / 'outputs' / 'sparse_txt' / folder.name
            txt.mkdir(parents=True, exist_ok=True)
            self.colmap(['model_converter', '--input_path', folder, '--output_path', txt, '--output_type', 'TXT'],
                        'export_txt_' + folder.name)
            self.colmap(['model_converter', '--input_path', folder, '--output_path', folder / 'points3D.ply', '--output_type', 'PLY'],
                        'export_ply_' + folder.name)
            cameras = read_cameras(folder / 'cameras.bin')
            images = read_images(folder / 'images.bin')
            with (folder / 'points3D.bin').open('rb') as fp:
                point_count = unpack(fp, 'Q')[0]
            camera_checks = []
            for cam_id, cam in cameras.items():
                p = cam['params']
                healthy = all(math.isfinite(x) for x in p) and 0.1 < p[0] / cam['width'] < 2 and 0.1 < p[1] / cam['height'] < 2
                camera_checks.append({'id': cam_id, **cam, 'plausible': healthy})
            models.append({'id': folder.name, 'registered_images': len(images), 'points3D': point_count,
                           'cameras': camera_checks,
                           'spans_multiple_videos': len({im['name'].split('/')[1] for im in images.values()}) > 1,
                           'source_groups': sorted({im['name'].rsplit('/', 1)[0] for im in images.values()})})
        if not models:
            raise RuntimeError('No sparse model reconstructed. Inspect masks, matches and mapper log.')
        registered = {im['name'] for m in models for im in read_images(sparse / m['id'] / 'images.bin').values()}
        all_names = {r['name'] for r in self.manifest['images']}
        all_groups = {r['name'].rsplit('/', 1)[0] for r in self.manifest['images']}
        report = {'models': models, 'input_images': len(all_names), 'registered_unique_images': len(registered),
                  'registered_ratio': len(registered) / len(all_names), 'unregistered_images': sorted(all_names - registered),
                  'independent_coordinate_systems': len(models) > 1,
                  'cross_video_connected_models': [m['id'] for m in models if m['spans_multiple_videos']],
                  'all_input_groups_in_one_model': any(all_groups.issubset(m['source_groups']) for m in models),
                  'note': 'See metadata/matching_policy.json for the candidate selection. Separate components have independent scale and coordinate systems.'}
        save_json(self.root / 'outputs' / 'reconstruction_report.json', report)
        self.log(f'Sparse reconstruction: {len(models)} models, {len(registered)}/{len(all_names)} registered images')

    def undistort(self):
        import cv2
        import numpy as np
        cv2.setNumThreads(4)
        report = read_json(self.root / 'outputs' / 'reconstruction_report.json')
        for model in report['models']:
            mid = model['id']
            source = self.root / 'outputs' / 'sparse' / mid
            ready = self.root / 'outputs' / 'dense_ready' / mid
            ready.mkdir(parents=True, exist_ok=True)
            if not (ready / 'sparse' / 'cameras.bin').exists():
                self.colmap(['image_undistorter', '--image_path', self.root / 'images', '--input_path', source,
                             '--output_path', ready, '--output_type', 'COLMAP', '--max_image_size', '1920',
                             '--num_threads', '4'], 'undistort_' + mid)
            raw_cams = read_cameras(source / 'cameras.bin')
            cams = read_cameras(ready / 'sparse' / 'cameras.bin')
            images = read_images(ready / 'sparse' / 'images.bin')
            maps = {}
            for cid, cam in cams.items():
                raw = raw_cams[cid]
                if raw['model'] != 5:
                    raise RuntimeError('Expected calibrated OPENCV_FISHEYE camera.')
                fx, fy, cx, cy, *dist = raw['params']
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
                if cam['model'] == 1:
                    fx, fy, cx, cy = cam['params']
                elif cam['model'] == 0:
                    fx, cx, cy = cam['params']; fy = fx
                else:
                    raise RuntimeError('Unexpected undistorted camera model ' + str(cam['model']))
                newK = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
                maps[cid] = cv2.fisheye.initUndistortRectifyMap(K, np.array(dist), np.eye(3), newK,
                                                           (cam['width'], cam['height']), cv2.CV_32FC1)
            poses = []
            for image in images.values():
                name = image['name']
                target = ready / 'masks' / (name + '.png')
                if not target.exists():
                    mask = cv2.imread(str(self.root / 'yolo_mask' / (name + '.png')), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        raise RuntimeError('Missing source mask ' + name)
                    mx, my = maps[image['camera_id']]
                    projected = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), projected):
                        raise OSError('Cannot write projected mask')
                poses.append(image)
            save_json(ready / 'camera_poses.json', {'convention': 'COLMAP world-to-camera quaternion wxyz and translation; units arbitrary',
                                                  'images': poses})
        self.log('Dense preparation complete (undistorted images, masks, cameras, poses and sparse points).')


def unpack(fp, fmt):
    return struct.unpack('<' + fmt, fp.read(struct.calcsize('<' + fmt)))


def read_cameras(path):
    counts = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 16}
    cameras = {}
    with Path(path).open('rb') as fp:
        for _ in range(unpack(fp, 'Q')[0]):
            cid, model, w, h = unpack(fp, 'iiQQ')
            cameras[cid] = {'model': model, 'width': w, 'height': h, 'params': list(unpack(fp, 'd' * counts[model]))}
    return cameras


def read_images(path):
    images = {}
    with Path(path).open('rb') as fp:
        for _ in range(unpack(fp, 'Q')[0]):
            values = unpack(fp, 'idddddddi')
            name = bytearray()
            while True:
                char = fp.read(1)
                if not char:
                    raise ValueError('Truncated images.bin')
                if char == b'\0':
                    break
                name.extend(char)
            count = unpack(fp, 'Q')[0]
            fp.seek(count * 24, 1)
            images[values[0]] = {'image_id': values[0], 'qvec_wxyz': list(values[1:5]),
                                 'tvec': list(values[5:8]), 'camera_id': values[8], 'name': name.decode('utf-8')}
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', nargs='+', help='One or more dual-stream .insv or .mp4 videos')
    parser.add_argument('--output', default=r'runs/default')
    parser.add_argument('--model', default='yolo11s-seg.pt')
    parser.add_argument('--imgsz', type=int, default=1920)
    parser.add_argument('--mask-conf', type=float, default=.20)
    parser.add_argument('--mask-dilate', type=int, default=12)
    parser.add_argument('--valid-radius', type=float, default=.46, help='Conservative usable fisheye circle radius / image size')
    parser.add_argument('--feature-size', type=int, default=1920)
    parser.add_argument('--decode', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--temporal-window', type=int, default=5, help='Previous/next frames within the same video and lens')
    parser.add_argument('--cross-window', type=float, default=1.0, help='Synchronized cross-video time window in seconds, all lens combinations')
    parser.add_argument('--no-cross-video', action='store_true', help='Disable cross-video pairs for unrelated or unsynchronized inputs')
    parser.add_argument('--vocab-retrieval', action='store_true', help='Add geometrically verified vocabulary-tree candidates to temporal matches')
    parser.add_argument('--limit-seconds', type=int, default=0, help='Short separate smoke run only; 0 means entire video')
    parser.add_argument('--stop-after', choices=['extract', 'mask', 'pairs', 'features', 'match', 'map', 'undistort'])
    args = parser.parse_args()
    if (args.imgsz <= 0 or args.mask_dilate < 0 or not 0 < args.valid_radius <= .5 or args.limit_seconds < 0
            or args.temporal_window < 1 or not math.isfinite(args.cross_window) or args.cross_window < 0):
        parser.error('Invalid size, dilation, radius or duration')
    pipeline = Pipeline360(args)
    (pipeline.root / 'outputs').mkdir(exist_ok=True)
    # OS lock prevents a GUI and CLI run from modifying the same database concurrently.
    lock = (pipeline.root / 'run.lock').open('a+b')
    lock.seek(0, 2)
    if lock.tell() == 0:
        lock.write(b'0')
        lock.flush()
    lock.seek(0)
    if os.name == 'nt':
        import msvcrt
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError('Another pipeline is running in this output directory.') from None
    else:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_lock = (APP / '.pipeline360_gpu.lock').open('a+b')
    gpu_lock.seek(0, 2)
    if gpu_lock.tell() == 0:
        gpu_lock.write(b'0')
        gpu_lock.flush()
    waiting = False
    while True:
        gpu_lock.seek(0)
        try:
            if os.name == 'nt':
                msvcrt.locking(gpu_lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if not waiting:
                pipeline.log('Waiting for another 360 pipeline to release GPU (serialized on 8GB devices).')
                waiting = True
            time.sleep(1)
    try:
        pipeline.execute()
    except BaseException as exc:
        save_json(pipeline.root / 'last_error.json', {'error': str(exc), 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
        raise
    finally:
        gpu_lock.close()
        lock.close()


if __name__ == '__main__':
    main()
