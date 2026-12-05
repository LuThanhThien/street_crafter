"""Triangulate the authors' Waymo 049 front-camera training split with bounded CPU memory."""
import sqlite3
import struct
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses

SCENE = Path("data/waymo/049")
WORK = Path("experiments/work/gaussian-waymo-049")
FIRST, LAST = 93, 193
TRAIN_FRAMES = [FIRST, *range(FIRST + 1, LAST + 1, 2)]  # upstream get_val_frames(test_every=2)


def main():
    cv2.setNumThreads(1)
    folder = WORK / "colmap"
    images, masks, known, sparse = [folder / n for n in ("images", "masks", "known", "triangulated/sparse/model")]
    for path in (images, masks, known, sparse):
        path.mkdir(parents=True, exist_ok=True)
    points = sparse / "points3D.bin"
    if points.is_file() and points.stat().st_size > 8:
        return
    for frame in TRAIN_FRAMES:
        name = f"{frame:06d}_0.png"
        image = images / name
        if not image.exists():
            image.symlink_to((SCENE / "images" / name).resolve())
        mask = cv2.imread(str(SCENE / "dynamic_mask" / name), cv2.IMREAD_GRAYSCALE)
        if not cv2.imwrite(str(masks / (name + ".png")), 255 - mask):
            raise IOError(name)
    extrinsics, intrinsics = load_calibration(SCENE)
    _, ego = load_ego_poses(SCENE)
    k = intrinsics[0]
    params = f"{k[0,0]},{k[0,2]},{k[1,2]}"
    db = str(folder / "database.db")
    subprocess.run(["colmap", "feature_extractor", "--database_path", db, "--image_path", str(images),
        "--ImageReader.mask_path", str(masks), "--ImageReader.camera_model", "SIMPLE_PINHOLE",
        "--ImageReader.single_camera", "1", "--ImageReader.camera_params", params,
        "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", "1",
        "--SiftExtraction.max_image_size", "1280", "--SiftExtraction.first_octave", "0"], check=True)
    with sqlite3.connect(db) as conn:
        rows = conn.execute("select image_id, name, camera_id from images order by name").fetchall()
    if len(rows) != len(TRAIN_FRAMES):
        raise RuntimeError(f"COLMAP registered {len(rows)} of {len(TRAIN_FRAMES)} cameras")
    text = []
    for index, name, cam_id in rows:
        frame = int(name[:6])
        w2c = np.linalg.inv(ego[0, frame] @ extrinsics[0])
        q = Rotation.from_matrix(w2c[:3, :3]).as_quat()[[3, 0, 1, 2]]
        pose = " ".join(map(str, np.r_[q, w2c[:3, 3]]))
        text.append(f"{index} {pose} {cam_id} {name}\n\n")
    (known / "images.txt").write_text("".join(text))
    h, w = cv2.imread(str(images / rows[0][1])).shape[:2]
    (known / "cameras.txt").write_text(f"{rows[0][2]} SIMPLE_PINHOLE {w} {h} {params.replace(',', ' ')}\n")
    (known / "points3D.txt").touch()
    subprocess.run(["colmap", "exhaustive_matcher", "--database_path", db, "--SiftMatching.use_gpu", "0",
                    "--SiftMatching.num_threads", "2", "--SiftMatching.max_num_matches", "4096"], check=True)
    subprocess.run(["colmap", "point_triangulator", "--database_path", db, "--image_path", str(images),
        "--input_path", str(known), "--output_path", str(sparse), "--Mapper.num_threads", "2",
        "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
        "--Mapper.filter_min_tri_angle", "0.5", "--Mapper.tri_min_angle", "0.5",
        "--Mapper.ba_global_max_num_iterations", "30"], check=True)
    with points.open("rb") as f:
        count, = struct.unpack("<Q", f.read(8))
    if not count:
        raise RuntimeError("No triangulated points")
    print(f"Triangulated {count} static points from {len(rows)} training views", flush=True)


if __name__ == "__main__":
    main()
