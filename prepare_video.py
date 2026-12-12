"""Prepare a synchronized dual-track MP4 for the sparse pipeline."""
from pathlib import Path
import json
import subprocess
from pipeline360 import load_tools, save_json


def prepare(paths, root, gopro):
    ffmpeg = load_tools()["ffmpeg"]
    target = root / "dual.mp4"
    metadata = root / "sources.json"
    sources = [dict(path=str(p), size=p.stat().st_size, modified=p.stat().st_mtime_ns) for p in paths]
    if metadata.exists():
        if json.loads(metadata.read_text()) != sources:
            raise ValueError("Input changed. Choose a new output directory.")
        if target.exists():
            return target
    elif target.exists():
        raise FileExistsError(target)
    save_json(metadata, sources)
    command = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(paths[0])]
    if gopro:
        from PIL import Image, ImageDraw
        probe = str(Path(ffmpeg).with_name("ffprobe"))
        streams = json.loads(subprocess.check_output([
            probe, "-v", "error", "-select_streams", "v", "-show_streams", "-of", "json", str(paths[0])
        ]))["streams"]
        if [(s["width"], s["height"]) for s in streams] != [(4096,1344)] * 2:
            raise ValueError("Expected GoPro MAX dual 4096x1344 EAC tracks")
        mask = Image.new("RGBA", (2048, 2048), "black")
        ImageDraw.Draw(mask).ellipse((0,0,2047,2047), fill=(0,0,0,0))
        mask.save(root / "circle.png")
        # Remove duplicated EAC strips before projecting opposite hemispheres.
        graph = (
            "[0:v:0][0:v:1]vstack,split=3[a][b][c];"
            "[a]crop=672:2688:0:0[l];[b]crop=2688:2688:704:0[m];"
            "[c]crop=672:2688:3424:0[r];[l][m][r]hstack=3,split[x][y];"
            "[x]v360=eac:fisheye:w=2048:h=2048:h_fov=176:v_fov=176[f];"
            "[y]v360=eac:fisheye:yaw=180:w=2048:h=2048:h_fov=176:v_fov=176[g];"
            "[1:v]split[k][j];[f][k]overlay,setsar=1[front];[g][j]overlay,setsar=1[back]"
        )
        command += ["-i", str(root/"circle.png"), "-filter_complex", graph, "-map", "[front]",
                    "-map", "[back]", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16"]
    else:
        command += ["-i", str(paths[1]), "-map", "0:v:0", "-map", "1:v:0", "-c", "copy"]
    draft = root / "dual.partial.mp4"
    subprocess.run([*command, str(draft)], check=True)
    draft.replace(target)
    return target
