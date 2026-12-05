"""Render calibrated, moving camera paths through a processed Waymo sequence."""
import argparse
import json
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from data_processor.utils.pcd_utils import fetchPly
from data_processor.utils.render_utils import render_pointcloud_diff_point_rasterization
from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses, load_track
from experiments.organize_outputs import publish_result

# End offsets from the front camera, in vehicle axes: forward, left, up (m), pitch down (deg).
PATHS = {"recorded": (0, 0, 0, 0), "left": (0, 2, 0, 0),
         "chase": (-4, 0, 2, 12), "drone": (-8, 0, 5, 24),
         "fixed-drone": (-9, 0, 6, 0), "orbit": (-9, 0, 6, 0),
         "left-lane": (0, 3.5, 0, 0), "change-left": (0, 3.5, 0, 0)}
SIZE = (512, 288)


def target_pose(ego, extrinsic, name, progress, look_ahead=0.0, radius=9.0, height=6.0):
    offsets = PATHS[name]
    if name in ("fixed-drone", "orbit"):
        angle = 2 * np.pi * progress if name == "orbit" else 0.0
        camera = np.eye(4)
        camera[:3, 3] = [-radius * np.cos(angle), -radius * np.sin(angle), height]
        forward = np.array([look_ahead, 0, 1]) - camera[:3, 3]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        camera[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        return ego @ camera
    ease = progress * progress * (3 - 2 * progress)
    if name == "left-lane":
        ease = 1.0
    elif name == "change-left":
        # Hold the recorded lane for 20%, change lanes over 45%, then hold the new lane.
        t = np.clip((progress - 0.2) / 0.45, 0, 1)
        ease = t * t * (3 - 2 * t)
    forward, left, up, pitch = np.asarray(offsets) * ease
    camera = extrinsic.copy()
    camera[:3, 3] += [forward, left, up]
    a = np.deg2rad(-pitch)  # OpenCV camera y points down
    camera[:3, :3] = camera[:3, :3] @ np.array(
        [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return ego @ camera


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def read_points(path):
    cloud = fetchPly(path)
    return cloud.points[cloud.mask], cloud.colors[cloud.mask].astype(np.float32)


def actor_pose(box):
    a = box["heading"]
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    pose[:3, 3] = [box["center_x"], box["center_y"], box["center_z"]]
    return pose


def bottom_crop(image):
    width, height = SIZE
    h, w = image.shape[:2]
    return cv2.resize(image[h - round(w * height / width):], SIZE, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("data/waymo/049"))
    parser.add_argument("--out", type=Path, default=Path("experiments/work/049"))
    parser.add_argument("--folder", help="name the output folder when rendering one path")
    parser.add_argument("--paths", nargs="+", choices=PATHS, default=list(PATHS))
    parser.add_argument("--scene-background", action="store_true",
                        help="use the processed full-scene static cloud and 10 cm world-space splats")
    parser.add_argument("--look-ahead", type=float, default=0, help="fixed drone aim point in meters ahead of ego")
    parser.add_argument("--radius", type=float, default=9., help="drone horizontal offset from ego in meters")
    parser.add_argument("--height", type=float, default=6., help="drone height above the ego origin in meters")
    parser.add_argument("--hfov", type=float, help="horizontal field of view of the virtual camera (degrees)")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=197)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.look_ahead != 0 and args.paths != ["fixed-drone"]:
        parser.error("--look-ahead is for the fixed-drone path")
    if args.folder and len(args.paths) != 1:
        parser.error("--folder requires a single path")
    folders = {name: args.out / (args.folder or name) for name in args.paths}
    frames = list(range(args.start, args.end + 1, args.stride))
    if len(frames) < 2:
        parser.error("select at least two frames")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    scene = args.scene
    egos, cam_egos = load_ego_poses(scene)
    extrinsics, intrinsics = load_calibration(scene)
    tracks, _, trajectories = load_track(scene)
    times = json.loads((scene / "timestamps.json").read_text())["FRAME"]
    width, height = SIZE
    sample = cv2.imread(str(scene / f"images/{frames[0]:06d}_0.png"))
    h, w = sample.shape[:2]
    K = intrinsics[0].copy()
    K[1, 2] -= h - round(w * height / width)
    K[:2] *= width / w
    if args.hfov is not None:
        if "recorded" in args.paths or not (0 < args.hfov < 180):
            parser.error("choose virtual paths and a horizontal field of view between 0 and 180")
        focal = 0.5 * width / np.tan(np.deg2rad(args.hfov / 2))
        K = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]])
    fps = (len(frames) - 1) / (times[f"{frames[-1]:06d}"] - times[f"{frames[0]:06d}"])
    fps = round(fps, 2)

    @lru_cache(maxsize=12)
    def background(frame):
        points, colors = read_points(scene / f"lidar/background/{frame:06d}.ply")
        return transform(points, egos[frame]).astype(np.float32), colors

    @lru_cache(maxsize=100)
    def actor(path):
        return read_points(path)

    if args.scene_background:
        scene_xyz, scene_rgb = read_points(scene / "lidar/background/full.ply")
    poses = {name: [] for name in args.paths}
    with ExitStack() as stack, torch.inference_mode():
        writers = {}
        for name in args.paths:
            folder = folders[name]
            (folder / "guides").mkdir(parents=True, exist_ok=True)
            writers[name] = stack.enter_context(imageio.get_writer(
                str(folder / "guides.mp4"), fps=fps, codec="libx264", macro_block_size=1,
                ffmpeg_params=["-threads", "1"]))
        for index, frame in enumerate(frames):
            frame_id = f"{frame:06d}"
            if args.scene_background:
                # Select a spatial neighborhood instead of rasterizing the entire drive.
                near = np.abs(scene_xyz[:, 0] - egos[frame, 0, 3]) < 65
                near &= np.abs(scene_xyz[:, 1] - egos[frame, 1, 3]) < 65
                clouds = [(scene_xyz[near], scene_rgb[near])]
            else:
                clouds = [background(f) for f in range(max(0, frame-5), min(len(egos), frame+6))]
            for key, track in tracks[frame_id].items():
                source = frame_id if trajectories[key]["deformable"] else "full"
                path = scene / f"lidar/actor/{key}/{source}.ply"
                if path.is_file():
                    points, colors = actor(path)
                    clouds.append((transform(points, egos[frame] @ actor_pose(track["lidar_box"])), colors))
            xyz = np.concatenate([c[0] for c in clouds]).astype(np.float32)
            rgb = np.concatenate([c[1] for c in clouds])
            for name in args.paths:
                pose = target_pose(cam_egos[0, frame], extrinsics[0], name, index/(len(frames)-1), args.look_ahead, args.radius, args.height)
                poses[name].append(pose.tolist())
                if name == "recorded":
                    bgr = bottom_crop(cv2.imread(str(scene / f"lidar/color_render/{frame_id}_0.png")))
                else:
                    rendered = render_pointcloud_diff_point_rasterization(
                        pose, K, xyz, rgb, height, width, scale=0.10 if args.scene_background else 0.01,
                        use_ndc_scale=not args.scene_background)
                    image = rendered[0, :, :, :3].clamp(0, 1).mul(255).byte().cpu().numpy()
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                if not cv2.imwrite(str(folders[name] / "guides" / f"{frame_id}.png"), bgr):
                    raise IOError(f"could not save guide {name}/{frame_id}")
                writers[name].append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if index % 20 == 0:
                print(f"Guide frame {index + 1}/{len(frames)}", flush=True)
    for name in args.paths:
        (folders[name] / "camera.json").write_text(json.dumps(dict(
            scene=str(scene), frames=frames, fps=fps, K=K.tolist(), c2w=poses[name],
            path=name, look_ahead=args.look_ahead, radius=args.radius, height=args.height, hfov=args.hfov, scene_background=args.scene_background, size=SIZE, timestamps=[times[f"{f:06d}"] for f in frames])))
        publish_result(folders[name] / "guides.mp4")


if __name__ == "__main__":
    main()
