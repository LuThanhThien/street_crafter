"""Fit and render the authors' dynamic Gaussian scene with separate GPU phases on a 4 GiB card."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from experiments.gaussian_colmap import FIRST, LAST, SCENE, TRAIN_FRAMES, WORK

TARGETS = list(range(100, 124))
W, H = 576, 384
CROP_H = 320
VIEWS = ("author-3m-left", "3m-right", "raised-1m-front")
CONFIG = "configs/waymo_val_049.yaml"
MILESTONES = [7000, 12000, 17000, 22000]
TOTAL = 30000


def read_image(path, gray=False):
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(path)
    if gray:
        return torch.from_numpy(cv2.resize(image, (W, H), interpolation=cv2.INTER_NEAREST) > 0)[None]
    image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div_(255)


def build_scene(for_fit, view="author-3m-left"):
    from data_processor.waymo_processor.waymo_helpers import LANE_SHIFT_SIGN, get_lane_shift_direction
    from street_gaussian.models.street_gaussian_model import StreetGaussianModel
    from street_gaussian.utils.camera_utils import Camera
    from street_gaussian.utils.waymo_utils import generate_dataparser_outputs
    data = generate_dataparser_outputs(str(SCENE), [FIRST, LAST], [0])
    train_indices = [f-FIRST for f in TRAIN_FRAMES]
    metadata = dict(camera_tracklets=data["cams_tracklets"], obj_meta=data["obj_info"],
                    camera_timestamps={0: list(data["cams_timestamps"])}, scene_radius=20.,
                    scene_center=data["c2ws"][train_indices, :3, 3].mean(0))
    model = StreetGaussianModel(metadata)
    if for_fit:
        model.create_from_pcd(None, 20.)
    cameras, novel = [], []
    targets = TARGETS if view == "author-3m-left" else range(FIRST, LAST + 1)
    for shifted, frames in ((False, TRAIN_FRAMES if for_fit else []), (True, targets)):
        for frame in frames:
            i = frame - FIRST
            stem = f"{frame:06d}_0"
            k = data["ixts"][i].copy()
            k[:2] *= W/1920
            pose = data["ego_cam_poses"][i].copy()
            if shifted:
                if view == "raised-1m-front":
                    pose[2, 3] += 1.0  # Waymo world Z points up. Keep the original rotation.
                else:
                    right = get_lane_shift_direction(data["ego_frame_poses"], frame)
                    offset = 3.0 if view == "3m-right" else 3.0 * LANE_SHIFT_SIGN["049"]
                    pose[:3, 3] += offset * right
            w2c = np.linalg.inv(pose @ data["exts"][i])
            meta = dict(frame=frame, frame_idx=i, timestamp=data["cams_timestamps"][i], cam=0,
                        is_novel_view=shifted, is_val=frame not in TRAIN_FRAMES, skip_camera=False,
                        ego_pose=pose, extrinsic=data["exts"][i])
            guidance = {}
            if shifted:
                # A target pose only needs image dimensions until diffusion supplies its target.
                img = torch.zeros((3, H, W))
            else:
                img = read_image(SCENE / f"images/{stem}.png")
                guidance["sky_mask"] = read_image(SCENE / f"sky_mask/{stem}.png", gray=True)
                guidance["obj_bound"] = read_image(SCENE / f"dynamic_mask/{stem}.png", gray=True)
                with np.load(SCENE / f"lidar/depth/{stem}.npz") as disk:
                    mask = disk["mask"]
                    depth = np.zeros(mask.shape, np.float32)
                    depth[mask.astype(bool)] = disk["value"]
                guidance["lidar_depth"] = torch.from_numpy(cv2.resize(depth, (W,H), interpolation=cv2.INTER_NEAREST))[None]
            fovx = 2*np.arctan(W/(2*k[0,0]))
            fovy = 2*np.arctan(H/(2*k[1,1]))
            camera = Camera(i, w2c[:3,:3].T, w2c[:3,3], fovx, fovy, k, img, stem,
                            metadata=meta, guidance=guidance)
            (novel if shifted else cameras).append(camera)
    from types import SimpleNamespace
    return SimpleNamespace(gaussians=model, getTrainCameras=lambda: cameras, getNovelViewCameras=lambda: novel)


class NeedsDiffusion(Exception):
    pass


class LocalDistillation:
    def __init__(self, scene):
        self.scene = scene

    @staticmethod
    def preprocess_tensor(image):
        # Source and diffusion widths already match. The authors bottom-align this crop.
        return image[..., -CROP_H:, :]

    @torch.no_grad()
    def run(self, cameras, train_cameras, use_render, scale, masked_guidance):
        from street_gaussian.models.street_gaussian_renderer import StreetGaussianRenderer
        stage = WORK / f"refresh-{scale:.4f}"
        stage.mkdir(exist_ok=True)
        if (stage/"targets.pt").is_file():
            pixels = torch.load(stage/"targets.pt", map_location="cpu", weights_only=True)
            for camera, rgb in zip(cameras, pixels):
                camera.meta["diffusion_original_image"] = rgb.cuda().float().div_(255)
            print(f"Loaded {len(pixels)} scene-conditioned diffusion targets at strength {scale:.4f}", flush=True)
            return
        renderer = StreetGaussianRenderer()
        renders = []
        for camera in cameras:
            rgb = renderer.render_novel_view(camera, self.scene.gaussians)["rgb"]
            renders.append(self.preprocess_tensor(rgb).cpu().half())
        from experiments.sample_video import save_tensor
        save_tensor(torch.stack(renders), stage/"renders.pt")
        (WORK/"pending.json").write_text(json.dumps(dict(stage=str(stage), scale=scale)))
        print(f"Gaussian renders ready for the diffusion teacher at strength {scale:.4f}", flush=True)
        raise NeedsDiffusion()


def fit():
    import train
    from street_gaussian.config import cfg
    train.create_scene = lambda: build_scene(True)
    train.getDiffusionRunner = LocalDistillation
    started = time.monotonic()
    original_bkgd = cfg.optim.densify_grad_threshold_bkgd
    original_obj = cfg.optim.densify_grad_threshold_obj
    def report(writer, iteration, scalars, tensors, testing, scene, renderer):
        count = sum(getattr(scene.gaussians, name)._xyz.shape[0] for name in scene.gaussians.model_name_id)
        # Keep pruning active when the point budget is reached. Re-enable splitting as space frees up.
        if iteration % cfg.optim.densification_interval == 0:
            cfg.optim.densify_grad_threshold_bkgd = original_bkgd if count < 300000 else float("inf")
            cfg.optim.densify_grad_threshold_obj = original_obj if count < 300000 else float("inf")
        if iteration == 1 or iteration % 250 == 0:
            print(f"FIT step={iteration}/{TOTAL} gaussians={count} loss={scalars['loss']:.4f} "
                  f"peak_vram={torch.cuda.max_memory_allocated()/2**30:.2f}GiB "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    train.training_report = report
    # There is no interactive viewer or event writer in this batch run.
    Path(cfg.trained_model_dir).mkdir(exist_ok=True, parents=True)
    train.prepare_output_and_logger = lambda: None
    try:
        train.training()
    except NeedsDiffusion:
        return 75
    return 0


@torch.no_grad()
def refresh():
    from omegaconf import OmegaConf
    from experiments import author_waymo_window as window
    from experiments.sample_video import CONFIG as DIFF_CONFIG, WEIGHTS, Codec, save_tensor
    state = json.loads((WORK/"pending.json").read_text())
    stage, scale = Path(state["stage"]), state["scale"]
    if (stage/"targets.pt").exists():
        return
    base = Path("experiments/work/waymo-049-author-website")
    cache = base/"576x320_w24_s50_seed23/condition.pt"
    cfg = OmegaConf.load(DIFF_CONFIG).model.params
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        window.condition(cfg, base, cache, json.loads((base/"camera.json").read_text()), (W, CROP_H))
        window.release()
    # Keep the existing reference, noise, and LiDAR embeddings for all four refreshes.
    if not (stage/"sample.pt").is_file():
        data = torch.load(cache, weights_only=True, map_location="cpu")
        codec = Codec(cfg.first_stage_config, WEIGHTS)
        codec.en_and_decode_n_samples_a_time = 1
        rgb = torch.load(stage/"renders.pt", map_location="cpu", weights_only=True)
        encoded = [codec.encode(frame.cuda().float()[None].mul(2).sub(1)).cpu() for frame in rgb]
        rendered = torch.cat([data["refs"][:1], *encoded])
        for key in ("c", "uc"):
            data[key]["sample_guidance"] = {"input": rendered}
        save_tensor(data, stage/"condition.pt")
        del data, codec, rendered, rgb, encoded
        window.release()
        window.denoise(cfg, stage/"condition.pt", stage/"sample.pt", scale=scale)
        window.release()
    codec = Codec(cfg.first_stage_config, WEIGHTS)
    codec.en_and_decode_n_samples_a_time = 2
    rgb = codec.decode(torch.load(stage/"sample.pt", weights_only=True).cuda(), overlap=1)[1:]
    save_tensor(((rgb+1)*127.5).clamp(0,255).byte().cpu(), stage/"targets.pt")
    print(f"Diffusion refresh complete: {stage}, peak_vram={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)


@torch.inference_mode()
def render(view):
    from street_gaussian.config import cfg
    from street_gaussian.models.street_gaussian_renderer import StreetGaussianRenderer
    scene = build_scene(False, view)
    weights = Path(cfg.trained_model_dir) / f"iteration_{TOTAL}.pth"
    state = torch.load(weights, map_location="cuda", weights_only=False)
    scene.gaussians.load_state_dict(state)
    renderer = StreetGaussianRenderer()
    output = Path("experiments/outputs") / f"scene-fitted-gaussian_waymo-049_{view}_576x320"
    output.mkdir(exist_ok=True, parents=True)
    temp = output / "partial.mp4"
    preview = []
    cameras = scene.getNovelViewCameras()
    for camera in cameras[:3]:
        renderer.render_novel_view(camera, scene.gaussians)
    torch.cuda.synchronize()
    frame_times = []
    with imageio.get_writer(str(temp), fps=10, macro_block_size=1, ffmpeg_params=["-threads","1","-crf","17"]) as writer:
        for i, camera in enumerate(cameras):
            start = time.perf_counter()
            rgb = renderer.render_novel_view(camera, scene.gaussians)["rgb"][:, -CROP_H:]
            torch.cuda.synchronize()
            frame_times.append(time.perf_counter() - start)
            pixels = (rgb*255).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            writer.append_data(pixels)
            if view != "author-3m-left" and i % 5 == 0:
                preview.append(Image.fromarray(pixels).resize((320,178), Image.Resampling.LANCZOS))
    temp.replace(output/"video.mp4")
    if preview:
        preview[0].save(Path("experiments/previews")/f"waymo-049-gaussian-{view}.gif",
                        save_all=True, append_images=preview[1:],
                        duration=[min(5, len(cameras)-5*i)*100 for i in range(len(preview))], loop=0)
    timing = dict(gpu=torch.cuda.get_device_name(), raster_size=[W,H], crop_size=[W,CROP_H],
                  frames=len(frame_times), warmup_frames=3, seconds=frame_times,
                  mean_ms=1000*np.mean(frame_times), p95_ms=1000*np.percentile(frame_times,95),
                  render_fps=len(frame_times)/sum(frame_times))
    timing_file = "render-timing.json" if view == "author-3m-left" else f"render-timing-{view}.json"
    (WORK/timing_file).write_text(json.dumps(timing, indent=2))
    print(f"Renderer only: {timing['render_fps']:.1f} fps on {len(frame_times)} synchronized frames", flush=True)
    print(f"Rendered {len(cameras)} frames to {output/'video.mp4'}", flush=True)


def main():
    mode = sys.argv.pop(1)
    if mode == "render":
        parser = argparse.ArgumentParser(description="Render camera views from the existing Waymo 049 checkpoint.")
        parser.add_argument("--view", choices=VIEWS, default=VIEWS[0])
        view = parser.parse_args().view
        sys.argv = sys.argv[:1]
    sys.argv += ["--config", CONFIG, "model_path", str(WORK.resolve()), "mode", "novel_view" if mode=="render" else "train"]
    from street_gaussian.config import cfg
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.85)
    torch.manual_seed(23)
    np.random.seed(23)
    random.seed(23)
    cfg.model.sky.resolution = 256
    cfg.train.checkpoint_iterations = [200, *[i-1 for i in MILESTONES], TOTAL]
    cfg.train.test_iterations = []
    cfg.diffusion.sample_iterations = MILESTONES
    if mode == "fit":
        return fit()
    if mode == "refresh":
        refresh()
    elif mode == "render":
        render(view)
    else:
        raise ValueError(mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
