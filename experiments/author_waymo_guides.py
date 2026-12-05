"""Render StreetCrafter's 3 m Waymo 049 condition for the first window shown online."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from data_processor.waymo_processor.waymo_helpers import LANE_SHIFT_SIGN, get_lane_shift_direction
from street_gaussian.config import cfg
from street_gaussian.pointcloud_processor.waymo_processor import WaymoPointCloudProcessor
from street_gaussian.utils.waymo_utils import get_obj_pose_tracking


def main(work=Path("experiments/work/waymo-049-author-website"), use_loader_resolution=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.87)
    scene = Path(cfg.source_path)
    assert scene.name == "049"
    frames = list(range(100, 124))
    # The last target requires sweep 133. Later sweeps cannot enter its 10-frame radius.
    cfg.data.selected_frames = [93, frames[-1] + cfg.data.delta_frames]
    proc = WaymoPointCloudProcessor()
    _, actors = get_obj_pose_tracking(scene, [93, 193], [0])
    guides = work / "guides"
    guides.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        ref = scene / f"images/{frame:06d}_0.png"
        h, w = cv2.imread(str(ref)).shape[:2]
        ego = proc.ego_cam_poses[0, frame]
        pose = ego.copy()
        pose[:3, 3] += 3. * LANE_SHIFT_SIGN["049"] * get_lane_shift_direction(proc.ego_frame_poses, frame)
        c2w = torch.from_numpy(pose @ proc.extrinsics[0]).float()
        K = torch.from_numpy(proc.intrinsics[0]).float()
        if use_loader_resolution:
            # Match loadCam in street_gaussian/utils/camera_utils.py at resolution_scale=1.
            scale = min(1., 1600 / w)
            h, w = int(h * scale), int(w * scale)
            K = K.clone()
            K[:2] *= scale
        meta = dict(frame=frame, ego_pose=ego, guidance_rgb_path=str(guides/f"{frame:06d}.png"),
                    guidance_mask_path=str(guides/f"{frame:06d}_mask.png"))
        camera = SimpleNamespace(meta=meta, image_height=h, image_width=w,
                                 get_extrinsic=lambda: c2w, get_intrinsic=lambda: K)
        proc.render_condition(camera, actors)
        print(f"Rendered author LiDAR condition at frame {frame}", flush=True)
    (work / "camera.json").write_text(json.dumps(dict(scene=str(scene), frames=frames, fps=10)))


if __name__ == "__main__":
    main()
