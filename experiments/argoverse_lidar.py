"""Render AV2 drone guides from measured colored LiDAR surfaces and tracked returns."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow.feather as feather

from experiments.argoverse_drone import CAMERAS, matrix, nearest
from experiments.reproject_photos import project


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def camera_colors(world, cameras, poses, times, stamp):
    colors = np.zeros((len(world), 3), dtype=np.uint8)
    best = np.zeros(len(world), dtype=np.float32)
    for cam, (extrinsic, K, photo_times, directory) in cameras.items():
        photo_t = int(nearest(photo_times, stamp))
        pose = poses[int(nearest(times, photo_t))] @ extrinsic
        points = (world - pose[:3, 3]) @ pose[:3, :3]
        x, y, z = project(points, K)
        photo = cv2.imread(str(directory / f"{photo_t}.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
        if photo is None:
            raise IOError(f"cannot read {cam} at {photo_t}")
        h, w = photo.shape[:2]
        usable = .86 if cam == "ring_front_center" else .80 if cam.startswith("ring_rear") else 1.
        valid = (z > .7) & (x >= 0) & (x < w) & (y >= 0) & (y < h * usable)
        ids = np.flatnonzero(valid)
        u, v = x[ids].astype(int), y[ids].astype(int)
        grid = np.full(((h + 7) // 8, (w + 7) // 8), np.inf, np.float32)
        np.minimum.at(grid, (v // 8, u // 8), z[ids])
        score = 1 / (1 + np.square((x[ids] - K[0, 2]) / K[0, 0]) +
                     np.square((y[ids] - K[1, 2]) / K[1, 1]))
        keep = (score > best[ids]) & (z[ids] < grid[v // 8, u // 8] + 1.2)
        colors[ids[keep]] = photo[v[keep], u[keep]]
        best[ids[keep]] = score[keep]
    return colors, best > 0


def rasterize(cloud, colors, camera, K, size):
    w, h = size
    x, y, z = project((cloud - camera[:3, 3]) @ camera[:3, :3], K)
    x, y = np.rint(x).astype(int), np.rint(y).astype(int)
    ids = np.flatnonzero((z > .6) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    ix = y[ids] * w + x[ids]
    depth = np.full(w*h, np.inf, np.float32)
    np.minimum.at(depth, ix, z[ids])
    nearest_point = z[ids] == depth[ix]
    pixels = np.zeros((h*w, 3), dtype=np.uint8)
    pixels[ix[nearest_point]] = colors[ids[nearest_point]]
    valid = np.isfinite(depth).reshape(h, w)
    if not valid.any():
        return pixels.reshape(h, w, 3)
    # OpenCV labels index measured pixels in row-major order, starting at one.
    distance, labels = cv2.distanceTransformWithLabels((~valid).astype(np.uint8),
        cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    indices = np.flatnonzero(valid)[labels - 1]
    result = pixels[indices]
    radius = np.clip(K[0, 0] * .075 / depth[indices], 1.4, 5)
    result[distance > radius] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="prepared AV2 experiment with camera.json and source files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    meta = json.loads((args.input / "camera.json").read_text())
    scene = Path(meta["scene"])
    scans = sorted((scene / "sensors/lidar").glob("*.feather"))
    stamps = np.array([int(p.stem) for p in scans])
    poses = {r["timestamp_ns"]: matrix(r) for r in feather.read_table(scene / "city_SE3_egovehicle.feather").to_pylist()}
    times = np.array(sorted(poses))
    origin = poses[int(nearest(times, stamps[0]))][:3, 3].copy()
    for pose in poses.values():
        pose[:3, 3] -= origin
    extr = {r["sensor_name"]: matrix(r).astype("f") for r in
            feather.read_table(scene / "calibration/egovehicle_SE3_sensor.feather").to_pylist()}
    cameras = {}
    for r in feather.read_table(scene / "calibration/intrinsics.feather").to_pylist():
        cam = r["sensor_name"]
        if cam in CAMERAS:
            K = np.array([[r["fx_px"]/2, 0, r["cx_px"]/2], [0, r["fy_px"]/2, r["cy_px"]/2], [0, 0, 1]], dtype="f")
            directory = scene / "sensors/cameras" / cam
            cameras[cam] = extr[cam], K, np.array(sorted(int(p.stem) for p in directory.glob("*.jpg"))), directory
    tracks = defaultdict(dict)
    for r in feather.read_table(scene / "annotations.feather").to_pylist():
        tracks[r["timestamp_ns"]][r["track_uuid"]] = (matrix(r).astype("f"),
            np.array([r["length_m"], r["width_m"], r["height_m"]], dtype="f") / 2 + .06)

    static, actors = [], defaultdict(list)
    for i, (stamp, path) in enumerate(zip(stamps, scans)):
        table = feather.read_table(path, columns=list("xyz"))
        points = np.column_stack([table[k].to_numpy() for k in "xyz"]).astype("f")
        inside_ego = (points[:, 0] > -1.5) & (points[:, 0] < 4) & (abs(points[:, 1]) < 1.15)
        points = points[(np.linalg.norm(points[:, :2], axis=1) < 85) & ~inside_ego]
        ego = poses[int(nearest(times, stamp))].astype("f")
        world = transform(points, ego)
        colors, visible = camera_colors(world, cameras, poses, times, stamp)
        points, world, colors = points[visible], world[visible], colors[visible]
        background = np.ones(len(points), dtype=bool)
        for track, (pose, extent) in tracks[stamp].items():
            center = pose[:3, 3]
            bounds = np.abs(pose[:3, :3]) @ extent
            ids = np.flatnonzero((abs(points[:, 0] - center[0]) < bounds[0]) &
                                 (abs(points[:, 1] - center[1]) < bounds[1]) &
                                 (abs(points[:, 2] - center[2]) < bounds[2]))
            local = (points[ids] - center) @ pose[:3, :3]
            keep = np.all(abs(local) <= extent, axis=1)
            if keep.any():
                ids = ids[keep]
                actors[track].append((i, local[keep], colors[ids]))
                background[ids] = False
        if i % 3 == 0:
            ids = np.flatnonzero(background)[::2]
            static.append((i, world[ids], colors[ids]))
        if i % 15 == 0:
            print(f"Colored sweep {i+1}/{len(scans)}", flush=True)

    guides = args.out / "guides"
    guides.mkdir(parents=True, exist_ok=True)
    reference_dir = args.out / "reference-guides"
    reference_dir.mkdir(exist_ok=True)
    K = np.asarray(meta["K"], dtype="f")
    with imageio.get_writer(str(args.out / "guides.mp4"), fps=meta["fps"], codec="libx264",
                            macro_block_size=1, ffmpeg_params=["-threads", "1"]) as writer:
        for frame, stamp, view in zip(meta["frames"], meta["timestamp_ns"], meta["c2w"]):
            i = int(np.searchsorted(stamps, stamp))
            ego = poses[int(nearest(times, stamp))].astype("f")
            pieces = [(p, c) for j, p, c in static if abs(i-j) <= 32]
            for track, (pose, _) in tracks[stamp].items():
                target = ego @ pose
                pieces.extend((transform(p, target), c) for j, p, c in actors[track] if abs(i-j) <= 12)
            xyz, rgb = zip(*pieces)
            world, color = np.concatenate(xyz), np.concatenate(rgb)
            image = rasterize(world, color, np.asarray(view, dtype="f"), K, meta["size"])
            if not cv2.imwrite(str(guides / f"{frame:06d}.png"), image):
                raise IOError("could not save colored LiDAR guide")
            writer.append_data(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ref = meta["recorded_references"][str(frame)]
            photo = scene / ref["image"]
            ref_stamp = int(photo.stem)
            ext, intrinsics, _, _ = cameras[ref["camera"]]
            ref_pose = poses[int(nearest(times, ref_stamp))].astype("f") @ ext
            h, w = cv2.imread(str(photo), cv2.IMREAD_REDUCED_COLOR_2).shape[:2]
            ref_image = rasterize(world, color, ref_pose, intrinsics, (w, h))
            ref_path = reference_dir / f"{frame:06d}.png"
            if not cv2.imwrite(str(ref_path), ref_image):
                raise IOError("could not save recorded-camera LiDAR guide")
            ref["guide"] = os.path.relpath(ref_path, scene)
            if frame % 20 == 0:
                print(f"Rendered measured surfaces {frame+1}/{len(meta['frames'])}", flush=True)
    meta["guidance"] = "Calibrated RGB on measured LiDAR returns, accumulated in world and tracked object coordinates"
    (args.out / "camera.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
