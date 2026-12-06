"""Run StreetCrafter inference in bounded temporal windows on a small GPU."""
import argparse
import gc
import json
import struct
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from accelerate import init_empty_weights
from omegaconf import OmegaConf
from experiments.organize_outputs import publish_result

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "video_diffusion"))
from sample_condition import get_batch, init_sampling
from vwm.models.diffusion_condition import DiffusionEngine
from vwm.modules.diffusionmodules.wrappers import OpenAIWrapper
from vwm.util import instantiate_from_config

CONFIG = ROOT / "video_diffusion/configs/inference/waymo_high_res.yaml"
WEIGHTS = ROOT / "video_diffusion/ckpts/vista_condition_high_res_mix_v2.safetensors"


def load_component(config, prefix, dtype, checkpoint):
    # WSL can reject a single 9.57 GB mmap. Read one dense tensor at a time.
    with init_empty_weights():
        module = instantiate_from_config(config)
    state = {}
    with checkpoint.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        for name in module.state_dict():
            entry = header[prefix + "." + name]
            start, end = entry["data_offsets"]
            stream.seek(8 + header_size + start)
            stored = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
                      "I64": torch.int64}[entry["dtype"]]
            dest_type = dtype if stored.is_floating_point else stored
            dest = torch.empty(entry["shape"], device="cuda", dtype=dest_type)
            flat = dest.view(-1)
            offset = 0
            remaining = end - start
            while remaining:
                # Large individual reads on a WSL Windows mount can fail with ENOMEM.
                block = bytearray(min(1024 * 1024, remaining))
                if stream.readinto(block) != len(block):
                    raise IOError(f"checkpoint truncated at {name}")
                values = torch.frombuffer(block, dtype=stored)
                flat[offset:offset + values.numel()].copy_(values)
                offset += values.numel()
                remaining -= len(block)
            state[name] = dest
    module.load_state_dict(state, assign=True, strict=True)
    # CLIP builds a text attention mask on meta; only its visual encoder is used.
    for child in module.modules():
        for name, value in child.named_buffers(recurse=False):
            if value.device.type == "meta" and name == "attn_mask":
                child.register_buffer(name, None, persistent=False)
    return module.eval().to("cuda")


def image_tensor(path, width, height, reference=False, center_vertical=False):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    if reference:  # Match the bottom 16:9 crop used to render the guides.
        crop_h = min(h, round(w * 9 / 16))
        top = (h - crop_h) // 2 if center_vertical else h - crop_h
        bgr = bgr[top:top + crop_h]
    h, w = bgr.shape[:2]
    crop_w = min(w, round(h * width / height))
    left = (w - crop_w) // 2
    bgr = cv2.resize(bgr[:, left:left + crop_w], (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


class Codec:
    encode = DiffusionEngine.encode_first_stage
    decode = DiffusionEngine.decode_first_stage
    scale_factor = 0.18215
    en_and_decode_n_samples_a_time = 6
    disable_first_stage_autocast = True

    def __init__(self, config, checkpoint):
        self.first_stage_model = load_component(config, "first_stage_model", torch.float32, checkpoint)


def move(value, device):
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value.to(device)


def prepare(args, cfg, jobs):
    todo = [job for job in jobs if not (job[0] / "sample.pt").exists() and not (job[0] / "cond.pt").exists()]
    if not todo:
        return
    print("Loading reference conditioner and first-stage VAE", flush=True)
    emb = cfg.conditioner_config.params.emb_models
    clip = emb[0].params.open_clip_embedding_config.params
    clip.version, clip.init_device = None, "meta"
    emb[3].params.disable_encoder_autocast = False
    conditioner = load_component(cfg.conditioner_config, "conditioner", torch.float16, args.checkpoint)
    codec = Codec(cfg.first_stage_config, args.checkpoint)
    codec.en_and_decode_n_samples_a_time = 1  # Share VRAM with the image conditioner.
    camera_metadata = {p: json.loads((p / "camera.json").read_text()) for p in {job[1] for job in todo}} if args.view_reference else {}
    for folder, path, ids, scene in todo:
        torch.manual_seed(args.seed + ids[0])
        if args.view_reference:
            meta = camera_metadata[path]
            ref = meta["recorded_references"][str(ids[0])]
            centered = meta.get("reference_crop") == "center"
            anchor = image_tensor(scene / ref["image"], args.width, args.height, True, centered)
            anchor_guide = image_tensor(scene / ref["guide"], args.width, args.height, True, centered) if "guide" in ref else anchor
        elif args.guide_init is None or args.rgb_reference:
            anchor = image_tensor(scene / f"images/{ids[0]:06d}_0.png", args.width, args.height, True)
            anchor_guide = image_tensor(scene / f"lidar/color_render/{ids[0]:06d}_0.png",
                                        args.width, args.height, True)
        else:
            anchor = image_tensor(path / "guides" / f"{ids[0]:06d}.png", args.width, args.height)
            anchor_guide = anchor
        anchor = anchor[None].cuda().float() / 127.5 - 1
        image_values = dict(fps_id=9, motion_bucket_id=127, cond_aug=0., cond_frames=anchor,
                            cond_frames_without_noise=anchor)
        # The author repeats the same input per clip. Embed it once, then broadcast.
        batch, uc_batch = get_batch(list(image_values), image_values, [1])
        with torch.autocast("cuda", cache_enabled=False):
            c, uc = conditioner.get_unconditional_conditioning(
                batch, uc_batch, force_uc_zero_embeddings=["cond_frames", "cond_frames_without_noise"])
        guides = [anchor_guide] + [image_tensor(path / "guides" / f"{i:06d}.png",
                                                args.width, args.height) for i in ids]
        guide = codec.encode(torch.stack(guides).cuda().float() / 127.5 - 1)
        z = codec.encode(anchor)
        for conditions, enabled in [(c, 1), (uc, 0)]:
            conditions["guidance"] = dict(input=guide, scale=guide.new_full((len(guides),), enabled))
        save_tensor(dict(c=move(c, "cpu"), uc=move(uc, "cpu"), z=z.cpu()), folder / "cond.pt")
        print(f"Conditioned {path.name} frame {ids[0]}", flush=True)


def save_tensor(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def sample(args, cfg, jobs):
    todo = [job for job in jobs if not (job[0] / "sample.pt").exists()]
    if not todo:
        return
    print("Loading denoising U-Net", flush=True)
    net = OpenAIWrapper(load_component(cfg.network_config, "model.diffusion_model", torch.float16, args.checkpoint))
    cfg.denoiser_config.params.num_frames = args.window + 1
    denoiser = instantiate_from_config(cfg.denoiser_config)
    sampler = init_sampling(steps=args.steps, num_frames=args.window + 1, guider="IdentityGuider")
    for folder, path, ids, _ in todo:
        data = move(torch.load(folder / "cond.pt", weights_only=True), "cuda")
        c, uc, anchor = data["c"], data["uc"], data["z"]
        count = len(ids) + 1
        mask = torch.zeros(count, device="cuda")
        mask[0] = 1
        torch.manual_seed(args.seed + ids[0])
        noise = torch.randn((count, *anchor.shape[1:]), device="cuda")

        def predict(x, sigma, conditioning, cond_mask):
            # Sequential classifier-free guidance avoids doubling the activation batch.
            with torch.autocast("cuda", cache_enabled=False):
                uncond = denoiser(net, x, sigma, uc.copy(), cond_mask)
                cond = denoiser(net, x, sigma, conditioning.copy(), cond_mask)
            return uncond + 2.5 * (cond - uncond)

        print(f"Denoising {path.name} frame {ids[0]} ({count} frames)", flush=True)
        sampler_args = {}
        if args.guide_init is not None:
            # Start at the chosen noise level around the target-pose guide latents.
            c["sample_guidance"] = {"input": c["guidance"]["input"]}
            sampler_args["scale"] = args.guide_init
        result = sampler(predict, noise, cond=c, cond_frame=anchor, cond_mask=mask, **sampler_args)
        if not torch.isfinite(result).all():
            raise FloatingPointError("non-finite denoised latents")
        save_tensor(result.cpu(), folder / "sample.pt")


def decode(args, cfg, jobs, paths):
    codec = Codec(cfg.first_stage_config, args.checkpoint)
    # High-resolution temporal VAE activations dominate memory on the 4 GB laptop.
    pixels = args.width * args.height
    if pixels > 448 * 256:
        codec.en_and_decode_n_samples_a_time, decode_overlap = 2, 1
    elif args.width > 320:
        codec.en_and_decode_n_samples_a_time, decode_overlap = 4, 2
    else:
        decode_overlap = 3
    for path, frame_ids, fps in paths:
        # Only the overlap is kept in memory between windows.
        pending = {}
        jobs_for_path = [(folder, ids) for folder, p, ids, _ in jobs if p == path]
        folder = jobs_for_path[0][0].parent
        video = folder / "diffusion.mp4"
        staging = folder / "diffusion.partial.mp4"
        with imageio.get_writer(str(staging), fps=fps, codec="libx264", macro_block_size=1,
                                ffmpeg_params=["-threads", "1"]) as writer:
            for index, (window_dir, ids) in enumerate(jobs_for_path):
                latents = torch.load(window_dir / "sample.pt", weights_only=True).cuda()
                images = codec.decode(latents, overlap=decode_overlap)[1:]
                if not torch.isfinite(images).all():
                    raise FloatingPointError("non-finite VAE output")
                rgb = ((images.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
                for j, frame in enumerate(dict.fromkeys(ids)):
                    if frame in pending:
                        weight = (j + 1) / (args.overlap + 1)
                        pending[frame] = cv2.addWeighted(pending[frame], 1-weight, rgb[j], weight, 0)
                    else:
                        pending[frame] = rgb[j]
                next_frame = jobs_for_path[index+1][1][0] if index+1 < len(jobs_for_path) else frame_ids[-1]+1
                for frame in sorted(f for f in pending if f < next_frame):
                    writer.append_data(pending.pop(frame))
        staging.replace(video)
        publish_result(video, args.checkpoint)
        print(f"Wrote {video} ({len(frame_ids)} frames, {fps} fps)", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/work/049"))
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS, help="StreetCrafter conditional safetensors checkpoint")
    parser.add_argument("--paths", nargs="+", default=["recorded", "drone", "fixed-drone", "orbit"])
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--window", type=int, default=12, help="target frames per window, plus one anchor")
    parser.add_argument("--overlap", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--guide-init", type=float, metavar="STRENGTH",
                        help="use the target guide as reference and start diffusion from its noisy latents")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--view-reference", action="store_true", help="use the recorded camera reference selected for each target pose")
    references.add_argument("--rgb-reference", action="store_true",
                        help="use a recorded front RGB anchor even when starting from noisy guide latents")
    args = parser.parse_args()
    if not (0 <= args.overlap < args.window and args.width % 64 == args.height % 64 == 0):
        parser.error("use dimensions divisible by 64 and overlap smaller than window")
    if args.guide_init is not None and not (1 <= int(args.steps * args.guide_init) <= args.steps and 0 < args.guide_init <= 1):
        parser.error("guide initialization requires at least one denoising step and strength at most 1")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.87)
    cfg = OmegaConf.load(CONFIG).model.params
    jobs, paths = [], []
    name = f"{args.width}x{args.height}_w{args.window}_o{args.overlap}_s{args.steps}_seed{args.seed}"
    if args.checkpoint.resolve() != WEIGHTS.resolve():
        name += f"_{args.checkpoint.stem}"
    if args.guide_init is not None:
        name += f"_guide{args.guide_init:g}"
        if args.rgb_reference:
            name += "_rgb"
    if args.view_reference:
        name += "_viewref"
    if args.limit:
        name += f"_first{args.limit}"
    for name_path in args.paths:
        path = args.root / name_path
        camera = json.loads((path / "camera.json").read_text())
        ids = camera["frames"][:args.limit]
        paths.append((path, ids, camera["fps"]))
        for start in range(0, len(ids), args.window-args.overlap):
            batch = ids[start:start+args.window]
            folder = path / name / f"window_{batch[0]:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            jobs.append((folder, path, batch + [batch[-1]]*(args.window-len(batch)), Path(camera["scene"])))
            if start+args.window >= len(ids):
                break
    for stage in (prepare, sample):
        stage(args, cfg, jobs)
        gc.collect()
        torch.cuda.empty_cache()
    decode(args, cfg, jobs, paths)
    print(f"Peak GPU allocation: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
