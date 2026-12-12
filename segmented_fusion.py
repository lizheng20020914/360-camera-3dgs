"""Fuse overlapping temporal blocks of an existing geometric COLMAP workspace."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from plyfile import PlyData
from dense360 import depth_coverage, write_lines
from pipeline360 import load_tools, save_json


def plan(names):
    groups = defaultdict(list)
    for name in names:
        groups[Path(name).parent.as_posix()].append(name)
    blocks = []
    for group in sorted(groups):
        seq = sorted(groups[group], key=lambda n: int(Path(n).stem.split('_')[-1]))
        for start in range(0, len(seq), 16):
            blocks.append(seq[start:start + 32])
            if start + 32 >= len(seq):
                break
    if {n for block in blocks for n in block} != set(names) or len(names) != len(set(names)):
        raise ValueError('Invalid image coverage')
    return blocks


def fuse(block, names, root, source, exe, dest, log):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        (work/'sparse').mkdir()
        (work/'stereo').mkdir()
        chosen = set(block)
        write_lines(work/'exclude.txt', [n for n in names if n not in chosen])
        write_lines(work/'stereo/fusion.cfg', block)
        for n in block:
            for part in (Path('images')/n, Path('stereo/depth_maps')/(n+'.geometric.bin'),
                         Path('stereo/normal_maps')/(n+'.geometric.bin')):
                target = work/part
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(root/part, target)
        with log.open('w', encoding='utf-8') as fp:
            def run(*args):
                subprocess.run([str(exe), *map(str,args)], stdout=fp, stderr=subprocess.STDOUT, check=True)
            run('image_deleter', '--input_path',root/'sparse','--output_path',work/'sparse',
                '--image_names_path',work/'exclude.txt')
            cloud = work/'block.ply'
            run('stereo_fusion','--workspace_path',work,'--input_type','geometric',
                '--output_path',cloud,'--StereoFusion.mask_path',source/'masks',
                '--StereoFusion.max_image_size',640,'--StereoFusion.check_num_images',8,
                '--StereoFusion.use_cache',0,'--StereoFusion.num_threads',2)
        vertex_count(cloud)
        cloud.replace(dest)


def vertex_count(path):
    return len(PlyData.read(str(path))['vertex'].data)


def merge(paths, target):
    total = sum(vertex_count(path) for path in paths)
    if total == 0:
        raise ValueError('Empty merged cloud')
    draft = target.with_suffix('.partial.ply')
    schema = None
    with draft.open('wb') as dest:
        for path in paths:
            ply = PlyData.read(str(path))
            if len(ply.elements) != 1 or ply.text or ply.byte_order != '<':
                raise ValueError(f'Unexpected PLY format: {path}')
            header = ply.header.splitlines()
            normalized = [f'element vertex {total}' if l.startswith('element vertex ') else l for l in header]
            if schema is None:
                schema = normalized
                dest.write(('\n'.join(schema)+'\n').encode('ascii'))
            elif normalized != schema:
                raise ValueError('Incompatible block point attributes')
            ply['vertex'].data.tofile(dest)
    if vertex_count(draft) != total:
        raise ValueError('Incorrect merged vertex count')
    draft.replace(target)
    return total


def main(root, source):
    parts = root/'segments'
    parts.mkdir(exist_ok=True)
    exe = Path(load_tools()['colmap'])
    if exe.suffix.lower() == '.bat':
        exe = exe.parent/'bin/colmap.exe'
    names = (root/'stereo/fusion.cfg').read_text().splitlines()
    blocks = plan(names)
    manifest = dict(blocks=blocks, source=str(source), sparse_mtime=(root/'sparse/images.bin').stat().st_mtime_ns)
    index = parts/'manifest.json'
    if index.exists() and json.loads(index.read_text()) != manifest:
        raise ValueError('Existing blocks belong to different inputs')
    save_json(index, manifest)
    st = dict(started=time.time(),pid=os.getpid(),total=len(names),stage='stereo_fusion',
              blocks=len(blocks),blocks_done=0,unique_done=0)
    state_path = root/'dense_state.json'
    seen = set()
    paths = []
    for i,block in enumerate(blocks,1):
        dest = parts/f'{i:03}.ply'
        st.update(block=f'{block[0]} ... {Path(block[-1]).name}')
        save_json(state_path,st)
        if not dest.exists():
            fuse(block,names,root,source,exe,dest,parts/'current.log')
        n = vertex_count(dest)
        paths.append(dest)
        seen.update(block)
        st.update(blocks_done=i,unique_done=len(seen))
        save_json(state_path,st)
        print(f'{i}/{len(blocks)}: {n} points, {len(seen)}/{len(names)} unique images',flush=True)
    if seen != set(names):
        raise ValueError('Incomplete image coverage')
    st.update(block='正在合并全部片段')
    save_json(state_path,st)
    count = merge(paths,root/'fused.ply')
    st.update(stage='coverage')
    save_json(state_path,st)
    coverage = depth_coverage(root,source,names)
    valid = [v for v in coverage.values() if v is not None]
    save_json(root/'report.json',dict(source=str(source),images=len(names),max_image_size=640,
              geometric_depth_maps=len(names),geometric_normal_maps=len(names),fusion_neighbors=8,
              block_size=32,stride=16,blocks=len(blocks),fused_points=count,
              depth_coverage_inside_mask=coverage,mean_coverage=float(np.mean(valid)) if valid else None,
              elapsed_seconds=time.time()-st['started']))
    st.update(finished=time.time())
    save_json(state_path,st)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('workspace',type=Path)
    parser.add_argument('source',type=Path)
    args = parser.parse_args()
    import msvcrt
    with (args.workspace/'segment_fusion.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main(args.workspace.resolve(),args.source.resolve())
