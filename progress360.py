"""Read-only live progress viewer for a running INSV pipeline (no GPU imports)."""
from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk

from pipeline360 import iter_matching_pairs, load_tools

STAGES = [('extract', '1. 双镜头抽帧'), ('mask', '2. YOLO 人物 mask'),
          ('pairs', '3. 局部配对清单'), ('features', '4. 特征提取'),
          ('match', '5. 特征匹配'), ('map', '6. 位姿 / 稀疏重建'),
          ('undistort', '7. 去畸变 / 稠密输入准备')]
DENSE_STAGES = [('prepare', '准备全量输入'), ('photo', 'PatchMatch 光度深度'),
                ('geom', 'PatchMatch 几何一致性'), ('fusion', '带 mask 点云融合'),
                ('coverage', '有效深度覆盖率统计')]


def read_json_safe(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if default is None else default


def tail(path, limit=40000):
    try:
        with Path(path).open('rb') as fp:
            fp.seek(0, 2)
            fp.seek(max(0, fp.tell() - limit))
            return fp.read().decode('utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')
    except OSError:
        return ''


def pid_alive(pid):
    if not pid:
        return False
    if os.name == 'nt':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and exit_code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class ProgressReader:
    def __init__(self, output):
        self.root = Path(output).resolve() / 'sparse_reconstruction'
        self.plan_key = None
        self.plan = []
        self.planned_pairs = 0
        self.dense = self.root.parent / 'dense_reconstruction' / 'full'

    def dense_snapshot(self, state):
        root = self.dense
        total = state['total']
        raw = state['stage']
        maps = root / 'stereo/depth_maps'
        photo = sum(1 for _ in maps.glob('**/*.photometric.bin'))
        geom = sum(1 for _ in maps.glob('**/*.geometric.bin'))
        stage = {'patch_match_stereo': 'geom' if photo >= total or geom else 'photo',
                 'stereo_fusion': 'fusion', 'coverage': 'coverage'}.get(raw, 'prepare')
        stages = [key for key, _ in DENSE_STAGES]
        finished = state.get('finished')
        completed = stages if finished else stages[:stages.index(stage)]
        detail_file = root / ('stereo_fusion.log' if stage in ('fusion', 'coverage') else 'patch_match_stereo.log')
        if state.get('blocks'):
            detail_file = root / 'segments/current.log'
        detail = tail(detail_file)
        fusion = 0
        note = '光度与几何深度按落盘图数计，融合按已处理视图计。'
        if state.get('blocks') and stage == 'fusion':
            fusion = state['unique_done']
            note = f"已完成 {state['blocks_done']}/{state['blocks']} 段 · 已覆盖 {fusion}/{total} 张不同视图 · {state['block']}"
        elif stage == 'fusion':
            with detail_file.open('rb') as stream:
                first_lines = stream.read(8192).decode('utf-8', errors='replace')
            first_view = re.search(r'Fusing image \[1/\d+\][^\n]*\n[^\n]*? in ([\d.]+)s \((\d+) points\)', first_lines)
            if first_view:
                note = f'首张融合耗时 {first_view[1]} 秒，生成 {int(first_view[2]):,} 个点。'
            elif 'Fusing image [1/' in first_lines:
                note = '正在融合首张图像，完成后显示耗时和点数。'
            else:
                note = 'COLMAP 正在初始化融合工作区，尚未开始处理首张图像。'
            matches = list(re.finditer(r'Fusing image \[(\d+)/(\d+)\]', detail))
            if matches:
                fusion = int(matches[-1][1])-1
                if re.search(r'in [\d.]+s \(\d+ points\)', detail[matches[-1].end():]):
                    fusion += 1
        elif stage == 'coverage':
            fusion = total
        prepared = total if stage != 'prepare' else sum(1 for _ in (root / 'images').rglob('*.jpg'))
        console = tail(root.parent / 'full_console.log') + tail(root.parent / 'full_errors.log')
        if state.get('blocks'):
            console += tail(root.parent / 'segments_console.log') + tail(root.parent / 'segments_errors.log')
        return dict(dense=True, stage=stage, total=total, completed=completed,
                    numbers=dict(prepare=(prepared,total), photo=(photo,total), geom=(geom,total),
                                 fusion=(fusion,total), coverage=(1 if finished else 0,1)),
                    status='已完成' if finished else ('运行中' if pid_alive(state['pid']) else '已退出，请查看日志'),
                    note=note,
                    detail_path=str(detail_file), detail=detail, console=console,
                    elapsed_seconds=int((finished or time.time()) - state['started']),
                    updated_at=time.strftime('%H:%M:%S'))

    def refresh_plan(self, signature):
        key = json.dumps(signature, sort_keys=True)
        if key == self.plan_key:
            return
        tool = load_tools()['ffmpeg']
        ffprobe = str(Path(tool).with_name('ffprobe.exe' if os.name == 'nt' else 'ffprobe'))
        plan = []
        manifest = {'fps': 1, 'videos': [], 'images': []}
        for vi, source in enumerate(signature.get('inputs', [])):
            path = Path(source['path'])
            stem = re.sub(r'[^a-zA-Z0-9_-]', '_', path.stem)
            vid = f'{vi:02d}_{stem}'
            marker = read_json_safe(self.root / 'metadata' / f'{vid}_extraction.json')
            count = marker.get('frames_per_lens')
            if count is None:
                try:
                    raw = subprocess.check_output([ffprobe, '-v', 'error', '-select_streams', 'v:0',
                                                   '-show_entries', 'stream=duration', '-of', 'json', str(path)],
                                                  timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    duration = float(json.loads(raw)['streams'][0]['duration'])
                    duration = min(duration, signature['limit_seconds']) if signature.get('limit_seconds') else duration
                    count = math.floor(duration + .5)
                except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
                    count = 0
            plan.append({'id': vid, 'name': path.stem, 'frames_per_lens': count})
            manifest['videos'].append({'id': vid})
            for lens in (0, 1):
                manifest['images'].extend({'video': vid, 'lens': lens, 'frame': i, 'time_seconds': i,
                                           'name': f'lens{lens}/{vid}/frame_{i:06d}.jpg'} for i in range(count))
        self.plan = plan
        self.planned_pairs = sum(1 for _ in iter_matching_pairs(manifest, signature.get('window', 5),
                                                               signature.get('cross_window_seconds', 1),
                                                               signature.get('cross_video', True)))
        self.plan_key = key

    def snapshot(self):
        link = read_json_safe(self.root.parent / 'fisheye_3dgs/current_training.json')
        if link.get('state'):
            state = read_json_safe(Path(link['state']))
            if state:
                folder = Path(state['output'])
                log = folder.with_suffix('.log')
                return dict(training=True, stage='train', total=state['views'],
                            completed=['train'] if state.get('finished') else [],
                            numbers={'train':(state['step'],state['steps'])},
                            status='已完成' if state.get('finished') else ('运行中' if pid_alive(state['pid']) else '已退出，请查看日志'),
                            scope=f"batch {state['batch']} · {state['gaussians']:,} 个高斯",
                            note=f"最近一次增密和剪枝：{state.get('latest_refinement', '尚未触发')}",
                            folder=str(folder), detail_path=str(log), detail=tail(log),
                            console=tail(folder.with_suffix('.errors.log')),
                            elapsed_seconds=int((state.get('finished') or time.time())-state['started']),
                            updated_at=time.strftime('%H:%M:%S'))
        dense = read_json_safe(self.dense / 'dense_state.json')
        if dense:
            return self.dense_snapshot(dense)
        state = read_json_safe(self.root / 'state.json')
        stage_info = read_json_safe(self.root / 'current_stage.json')
        signature = state.get('signature', {})
        self.refresh_plan(signature)
        total = sum(p['frames_per_lens'] * 2 for p in self.plan)
        current = stage_info.get('stage')
        completed = set(state.get('completed', []))
        numbers = {}
        clip_counts = []
        extracted = 0
        for clip in self.plan:
            counts = [sum(1 for _ in (self.root / 'images' / f'lens{lens}' / clip['id']).glob('*.jpg')) for lens in (0, 1)]
            extracted += sum(counts)
            clip_counts.append(f'{clip["name"]}: {min(counts)}/{clip["frames_per_lens"]} 对')
        numbers['extract'] = (extracted, total)
        mask_progress = read_json_safe(self.root / 'metadata' / 'mask_progress.json')
        numbers['mask'] = (len(mask_progress), total)
        policy = read_json_safe(self.root / 'metadata' / 'matching_policy.json')
        pair_total = policy.get('pairs', self.planned_pairs)
        numbers['pairs'] = (pair_total if 'pairs' in completed else 0, pair_total)
        database = Path(stage_info.get('matching_database', self.root / 'outputs' / 'database.db'))
        feature_count = matched_count = 0
        if database.is_file():
            try:
                with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=.1)) as db:
                    feature_count = db.execute('SELECT COUNT(*) FROM keypoints').fetchone()[0]
                    matched_count = db.execute('SELECT COUNT(*) FROM two_view_geometries').fetchone()[0]
            except sqlite3.Error:
                pass  # Writer may briefly hold a lock. The GUI stays responsive.
        numbers['features'] = (feature_count, total)
        numbers['match'] = (matched_count, pair_total)
        reconstruction = read_json_safe(self.root / 'outputs' / 'reconstruction_report.json')
        if reconstruction:
            numbers['map'] = (reconstruction.get('registered_unique_images', 0), total)
        sparse_ready = self.root / 'outputs' / 'dense_ready'
        ready_masks = sum(1 for _ in sparse_ready.glob('*/masks/**/*.png')) if sparse_ready.exists() else 0
        ready_expected = sum(m['registered_images'] for m in reconstruction.get('models', []))
        numbers['undistort'] = (ready_masks, ready_expected or total)
        prefix = {'extract': 'extract_', 'features': 'features_', 'match': 'matching',
                  'map': 'mapper', 'undistort': 'undistort_'}.get(current)
        candidates = [p for p in (self.root / 'logs').glob('*.log') if prefix and p.name.startswith(prefix)]
        detail_file = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else self.root / 'console.log'
        if stage_info.get('matching_log'):
            detail_file = Path(stage_info['matching_log'])
        detail = tail(detail_file)
        # SfM registration counts reset per component: report them as a live log, never a false global %.
        note = '  |  '.join(clip_counts)
        if current == 'map':
            latest = [line for line in detail.splitlines() if 'Registering image' in line or 'bundle adjustment' in line]
            note = latest[-1].split('] ', 1)[-1] if latest else '相机注册与优化中；各连通模型分别计数，暂不估算百分比。'
        elif current == 'undistort':
            latest = [line for line in detail.splitlines() if 'Undistorting image' in line]
            note = f'{detail_file.name}  |  ' + (latest[-1].split('] ', 1)[-1] if latest else '正在生成去畸变图像或投影 mask。')
        elif current == 'mask':
            note = '人物 mask 进度每 10 张写入一次，显示值可能稍有延迟。'
        elif current == 'match':
            note = '显示已写入数据库的配对数量；几何验证结果分批写入。'
        errors = tail(self.root / 'console_errors.log', 8000)
        console = tail(self.root / 'console.log')
        if errors.strip():
            console += '\n--- 错误输出 ---\n' + errors
        alive = pid_alive(stage_info.get('pid'))
        status = '已完成' if stage_info.get('status') == 'complete' else ('运行中' if alive else '未运行 / 已退出')
        if not state:
            status = '尚未启动任务'
        elapsed = 0
        try:
            # state.json is atomically replaced at each checkpoint; its creation time
            # is not a stable run start. console.log is append-only for this run.
            clock_file = self.root / 'console.log'
            if not clock_file.exists():
                clock_file = self.root / 'run.log'
            elapsed = max(0, time.time() - clock_file.stat().st_ctime)
        except OSError:
            pass
        return {'stage': current, 'status': status, 'completed': sorted(completed), 'numbers': numbers,
                'total': total, 'pairs': pair_total, 'note': note, 'detail_path': str(detail_file),
                'detail': detail, 'console': console, 'elapsed_seconds': int(elapsed),
                'updated_at': time.strftime('%H:%M:%S')}


class ProgressWindow(tk.Tk):
    def __init__(self, output):
        super().__init__()
        self.title('360 重建实时进度 - Capstone Project')
        self.geometry('1120x820')
        self.minsize(900, 700)
        self.reader = ProgressReader(output)
        self.events = queue.Queue()
        self.stop_event, self.refresh_event = threading.Event(), threading.Event()
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill='both', expand=True)
        self.heading = tk.StringVar(value='正在读取任务进度…')
        ttk.Label(outer, textvariable=self.heading, font=('Microsoft YaHei UI', 17, 'bold')).pack(anchor='w')
        self.output_path = tk.StringVar(value=str(self.reader.root))
        ttk.Label(outer, textvariable=self.output_path, foreground='#555').pack(anchor='w', pady=5)
        ttk.Label(outer, text='每 5 秒刷新；关闭此窗口不会停止后台任务。', foreground='#555').pack(anchor='w')
        self.summary = tk.StringVar()
        ttk.Label(outer, textvariable=self.summary).pack(anchor='w', pady=8)
        self.progress = ttk.Progressbar(outer, mode='determinate', maximum=100)
        self.progress.pack(fill='x', pady=(0, 8))
        self.table = ttk.Treeview(outer, columns=('stage', 'status', 'count'), show='headings', height=7)
        for col, title, width in [('stage', '处理阶段', 280), ('status', '状态', 160), ('count', '完成数量（当前阶段）', 370)]:
            self.table.heading(col, text=title)
            self.table.column(col, width=width)
        for key, title in STAGES:
            self.table.insert('', 'end', iid=key, values=(title, '等待', '—'))
        self.table.pack(fill='x')
        self.note = tk.StringVar()
        ttk.Label(outer, textvariable=self.note, wraplength=1030).pack(anchor='w', pady=8)
        actions = ttk.Frame(outer)
        actions.pack(fill='x', pady=(0, 8))
        ttk.Button(actions, text='立即刷新', command=self.refresh_event.set).pack(side='left')
        ttk.Button(actions, text='打开日志目录', command=lambda: self.open_folder(self.log_folder)).pack(side='left', padx=8)
        ttk.Button(actions, text='打开输出目录', command=lambda: self.open_folder(self.result_folder)).pack(side='left')
        self.log_folder, self.result_folder = self.reader.root / 'logs', self.reader.root / 'outputs'
        self.dense_view = False
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(actions, text='自动滚动到最新日志', variable=self.follow).pack(side='left', padx=16)
        notebook = ttk.Notebook(outer)
        notebook.pack(fill='both', expand=True)
        self.log_widgets = {}
        for key, title in [('detail', '当前阶段日志'), ('console', '总日志 / 错误')]:
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=title)
            text = tk.Text(frame, wrap='word', font=('Consolas', 10), bg='#111827', fg='#e5e7eb', state='disabled')
            scroll = ttk.Scrollbar(frame, command=text.yview)
            text.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right', fill='y')
            text.pack(fill='both', expand=True)
            self.log_widgets[key] = text
        self.log_values = {}
        self.protocol('WM_DELETE_WINDOW', self.close)
        threading.Thread(target=self.watch, daemon=True).start()
        self.after(200, self.drain)

    def open_folder(self, path):
        if not path.is_dir():
            return
        if os.name == 'nt':
            os.startfile(path)
        else:
            subprocess.Popen(['xdg-open', str(path)])

    def watch(self):
        while not self.stop_event.is_set():
            try:
                self.events.put(self.reader.snapshot())
            except Exception as exc:
                self.events.put({'error': str(exc)})
            self.refresh_event.wait(5)
            self.refresh_event.clear()

    def drain(self):
        try:
            while True:
                data = self.events.get_nowait()
                if 'error' in data:
                    self.heading.set('暂时无法读取进度：' + data['error'])
                    continue
                dense = data.get('dense', False)
                training = data.get('training',False)
                mode = 'training' if training else dense
                stages = [('train','鱼眼 3DGS 训练')] if training else (DENSE_STAGES if dense else STAGES)
                if mode != self.dense_view:
                    self.table.delete(*self.table.get_children())
                    for key, title in stages:
                        self.table.insert('', 'end', iid=key, values=(title, '等待', '—'))
                    self.dense_view = mode
                    self.result_folder = Path(data['folder']) if training else (self.reader.dense if dense else self.reader.root / 'outputs')
                    self.log_folder = self.result_folder.parent if training else (self.reader.dense if dense else self.reader.root / 'logs')
                    self.output_path.set(str(self.result_folder))
                label = dict(stages).get(data['stage'], '等待任务')
                self.heading.set(f'{data["status"]} · {label}')
                elapsed = data['elapsed_seconds']
                scope = data['scope'] if training else ('全量稠密重建' if dense else f'{data["pairs"]:,} 对候选配对')
                self.summary.set(f'{data["total"]:,} 张图像 · {scope}  |  已完成 {len(data["completed"])}/{len(stages)} 个阶段  |  已用时 {elapsed//3600}小时{elapsed%3600//60}分  |  更新 {data["updated_at"]}')
                current_count = data['numbers'].get(data['stage'])
                self.progress.stop()
                if current_count and current_count[1] > 0 and data['stage'] != 'map':
                    self.progress.configure(mode='determinate', value=min(100, current_count[0] / current_count[1] * 100))
                elif data['status'] == '运行中':
                    self.progress.configure(mode='indeterminate')
                    self.progress.start(15)
                else:
                    self.progress.configure(mode='determinate', value=100 if data['status'] == '已完成' else 0)
                for key, title in stages:
                    done = key in data['completed']
                    current = key == data['stage'] and not done
                    count = data['numbers'].get(key)
                    amount = f'{count[0]:,} / {count[1]:,}' if count and count[1] else '—'
                    if done and key in ('extract', 'mask', 'features'):
                        amount = f'{data["total"]:,} / {data["total"]:,}'
                    self.table.item(key, values=(title, '已完成' if done else (data['status'] if current else '等待'), amount))
                self.note.set(data['note'])
                for key, widget in self.log_widgets.items():
                    value = data[key]
                    if key == 'detail':
                        value = data['detail_path'] + '\n\n' + value
                    if value != self.log_values.get(key):
                        position = widget.yview()[0]
                        widget.configure(state='normal')
                        widget.delete('1.0', 'end')
                        widget.insert('1.0', value)
                        widget.configure(state='disabled')
                        widget.see('end') if self.follow.get() else widget.yview_moveto(position)
                        self.log_values[key] = value
        except queue.Empty:
            pass
        self.after(200, self.drain)

    def close(self):
        self.stop_event.set()
        self.refresh_event.set()
        self.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=r'runs/default')
    parser.add_argument('--snapshot', action='store_true', help='Print one read-only snapshot without opening a window')
    args = parser.parse_args()
    if args.snapshot:
        snapshot = ProgressReader(args.output).snapshot()
        snapshot.pop('detail', None)
        snapshot.pop('console', None)
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    else:
        ProgressWindow(args.output).mainloop()
