"""Build Gaussian initialization PLYs one Waymo sweep at a time."""
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses, load_track
from experiments.gaussian_colmap import FIRST, LAST, SCENE, WORK
from street_gaussian.utils.colmap_utils import read_points3D_binary


def read_sweep(path):
    vertices = PlyData.read(path)["vertex"].data
    valid = vertices["mask"].astype(bool)
    return np.column_stack([vertices[k][valid] for k in ("x", "y", "z", "red", "green", "blue")]).astype(np.float32)


def save_cloud(path, cloud):
    fields = [(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")]
    fields += [(k, "u1") for k in ("red", "green", "blue")]
    vertices = np.zeros(len(cloud), dtype=fields)
    for i, name in enumerate(("x", "y", "z", "red", "green", "blue")):
        vertices[name] = cloud[:, i]
    tmp = path.with_suffix(".partial")
    PlyData([PlyElement.describe(vertices, "vertex")]).write(tmp)
    tmp.replace(path)


def accumulate(cloud):
    cells = np.floor(cloud[:, :3] / cloud[:, 6:] / .1).astype(np.int32)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    return np.column_stack([np.bincount(inverse, weights=col) for col in cloud.T]).astype(np.float32)


def main():
    out = WORK / "input_ply"
    out.mkdir(exist_ok=True)
    ego, _ = load_ego_poses(SCENE)
    exts, ks = load_calibration(SCENE)
    w2camera = np.linalg.inv(exts[0])
    parts = []
    for frame in range(FIRST, LAST+1):
        p = read_sweep(SCENE / f"lidar/background/{frame:06d}.ply")
        cam = p[:, :3] @ w2camera[:3, :3].T + w2camera[:3, 3]
        uvz = cam @ ks[0].T
        z = uvz[:, 2]
        visible = (z > 0) & (uvz[:, 0] >= 0) & (uvz[:, 0] < 1920*z) & (uvz[:, 1] >= 0) & (uvz[:, 1] < 1280*z)
        p = p[visible]
        p[:, :3] = p[:, :3] @ ego[frame, :3, :3].T + ego[frame, :3, 3]
        parts.append(np.column_stack((p, np.ones(len(p), np.float32))))
        if len(parts) >= 10:
            parts = [accumulate(np.concatenate(parts))]
    sums = accumulate(np.concatenate(parts))
    cloud = sums[:, :6] / sums[:, 6:]
    keep = cKDTree(cloud[:, :3]).query_ball_point(cloud[:, :3], .5, return_length=True, workers=1) >= 10
    xyz, rgb, _ = read_points3D_binary(WORK / "colmap/triangulated/sparse/model/points3D.bin")
    rng = np.random.default_rng(23)
    lidar = cloud[keep]
    if len(lidar) > 120000:
        lidar = lidar[rng.choice(len(lidar), 120000, replace=False)]
    background = np.concatenate((lidar, np.column_stack((xyz, rgb))))
    save_cloud(out / "points3D_bkgd.ply", background)
    _, visible, tracks = load_track(SCENE)
    ids = json.loads((SCENE / "track/track_ids.json").read_text())
    track_ids = set().union(*(visible[f"{f:06d}"][0] for f in range(FIRST, LAST+1)))
    for key in sorted(track_ids):
        if tracks[key]["stationary"]:
            continue
        parts = []
        for frame in range(FIRST, LAST+1):
            path = SCENE / f"lidar/actor/{key}/{frame:06d}.ply"
            if not path.exists():
                continue
            p = read_sweep(path)
            if not tracks[key]["deformable"]:
                sign = 1 if (p[:, 1] > 0).sum() >= (p[:, 1] < 0).sum() else -1
                half = p[p[:, 1]*sign > 0]
                flipped = half.copy()
                flipped[:, 1] *= -1
                p = np.concatenate((half, flipped))
            if len(p):
                parts.append(p)
        if parts:
            actor = np.concatenate(parts)
            if len(actor) > 6000:
                actor = actor[rng.choice(len(actor), 6000, replace=False)]
            save_cloud(out / f"points3D_obj_{ids[key]:03d}.ply", actor)
    print(f"Gaussian seeds: {len(lidar)} LiDAR + {len(xyz)} COLMAP background points", flush=True)


if __name__ == "__main__":
    main()
