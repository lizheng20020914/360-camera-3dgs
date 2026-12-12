"""Build a union of temporal, synchronized and visually retrieved COLMAP pairs."""
import argparse
from pathlib import Path
import re
import subprocess

from pipeline360 import iter_matching_pairs, load_tools, read_json, save_json


def prepare(root, database, pair_path, window=20, cross_window=1, cross_video=True):
    manifest = read_json(root / "manifest.json")
    records = {r["name"]: r for r in manifest["images"]}
    edges = {tuple(sorted((a, b))) for a, b, _ in
             iter_matching_pairs(manifest, window, cross_window, cross_video)}
    local = len(edges)
    words = root / "metadata/visual_words.bin"
    exe = Path(load_tools()["colmap"])
    if exe.suffix.lower() == ".bat":
        exe = exe.parent / "bin/colmap.exe"
    if not words.is_file():
        subprocess.run([str(exe), "vocab_tree_builder", "--database_path", str(database),
                        "--vocab_tree_path", str(words), "--num_visual_words", "1024",
                        "--max_num_descriptors", "60000", "--num_rounds", "1",
                        "--num_iterations", "6", "--num_threads", "4"], check=True)
    args = [str(exe), "vocab_tree_retriever", "--database_path", str(database),
            "--vocab_tree_path", str(words), "--num_images", "120", "--num_neighbors", "1",
            "--num_checks", "64", "--max_num_features", "512", "--num_threads", "4",
            "--log_target", "stderr"]
    queries = set()
    query = None
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        for line in proc.stdout:
            match = re.search(r"Querying for image (.+?) \[", line)
            if match:
                query = match[1]
                queries.add(query)
                kept = 0
                if len(queries) % 200 == 0:
                    print(f"Retrieved {len(queries)}/{len(records)} images", flush=True)
            match = re.search(r"image_name=(.+?), score=", line)
            if match and query and kept < 10:
                name = match[1]
                a, b = records[name], records[query]
                if not cross_video and a["video"] != b["video"]:
                    continue
                if abs(a["frame"] - b["frame"]) <= window:
                    continue
                edges.add(tuple(sorted((name, query))))
                kept += 1
        if proc.wait() or queries != records.keys():
            raise RuntimeError(f"Incomplete COLMAP retrieval: {len(queries)} of {len(records)} images")
    pair_path.write_text("".join(f"{a} {b}\n" for a,b in sorted(edges)), encoding="utf-8")
    return dict(pairs=len(edges), local_pairs=local, remote_pairs=len(edges)-local,
                previous=window, next=window, loop_closure=True, queries=len(queries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    policy = prepare(args.root, args.database, args.pairs)
    save_json(args.pairs.with_suffix(".json"), policy)
    print(policy)
