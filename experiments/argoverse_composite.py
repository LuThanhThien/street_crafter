"""Combine two generated AV2 views using the projected footprints of annotated actors."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow.feather as feather

from experiments.argoverse_drone import matrix, nearest
from experiments.organize_outputs import publish_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="AV2 experiment containing camera.json")
    parser.add_argument("--background", type=Path, required=True, help="photo-guided diffusion MP4")
    parser.add_argument("--actors", type=Path, required=True, help="measured-LiDAR-guided diffusion MP4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    meta = json.loads((args.input / "camera.json").read_text())
    scene = Path(meta["scene"])
    poses = {r["timestamp_ns"]: matrix(r) for r in feather.read_table(scene / "city_SE3_egovehicle.feather").to_pylist()}
    times = np.array(sorted(poses))
    first = min(int(p.stem) for p in (scene / "sensors/lidar").glob("*.feather"))
    origin = poses[int(nearest(times, first))][:3, 3].copy()
    tracks = defaultdict(list)
    for row in feather.read_table(scene / "annotations.feather").to_pylist():
        tracks[row["timestamp_ns"]].append(row)
    signs = np.array(list(product([-.5, .5], repeat=3)))
    camera_K = np.array(meta["K"])
    a, b = (cv2.VideoCapture(str(path)) for path in [args.background, args.actors])
    if not a.isOpened() or not b.isOpened():
        raise OSError("both generated MP4s are required")
    width, height = int(a.get(3)), int(a.get(4))
    gw, gh = meta["size"]
    crop_width = min(gw, round(gh * width / height))
    crop_left = (gw - crop_width) // 2
    args.out.parent.mkdir(exist_ok=True, parents=True)
    partial = args.out.with_suffix(".partial.mp4")
    with imageio.get_writer(str(partial), fps=meta["fps"], codec="libx264", macro_block_size=1,
                            ffmpeg_params=["-threads", "1", "-crf", "17"]) as writer:
        for stamp, view in zip(meta["timestamp_ns"], meta["c2w"]):
            ok_a, bg = a.read()
            ok_b, actors = b.read()
            if not (ok_a and ok_b and actors.shape == bg.shape):
                raise ValueError("diffusion videos differ in length or resolution")
            view = np.array(view)
            ego = poses[int(nearest(times, stamp))].copy()
            ego[:3, 3] -= origin
            mask = np.zeros((height, width), np.uint8)
            for row in tracks[stamp]:
                pose = ego @ matrix(row)
                dims = np.array([row["length_m"], row["width_m"], row["height_m"]])
                corners = (signs * dims) @ pose[:3, :3].T + pose[:3, 3]
                points = (corners - view[:3, 3]) @ view[:3, :3]
                if np.any(points[:, 2] <= .1):
                    continue
                pixels = (points @ camera_K.T)[:, :2] / points[:, 2:3]
                pixels[:, 0] = (pixels[:, 0] - crop_left) * width / crop_width
                pixels[:, 1] *= height / gh
                hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
                cv2.fillConvexPoly(mask, hull, 255)
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
            alpha = cv2.GaussianBlur(mask, (15, 15), 3).astype(np.float32)[:, :, None] / 255
            frame = np.rint(actors * alpha + bg * (1 - alpha)).astype(np.uint8)
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if a.grab() or b.grab():
        raise ValueError("video has more frames than the camera trajectory")
    a.release()
    b.release()
    partial.replace(args.out)
    publish_result(args.out)
    print(f"Wrote {args.out} ({len(meta['timestamp_ns'])} frames)")


if __name__ == "__main__":
    main()
