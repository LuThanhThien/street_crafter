"""Reproduce one 25-frame StreetCrafter diffusion window for Waymo scene 049."""
import argparse
import gc
import json
from pathlib import Path
import time

from accelerate import cpu_offload
import imageio.v2 as imageio
from omegaconf import OmegaConf
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from experiments.sample_video import (CONFIG, WEIGHTS, Codec, OpenAIWrapper, get_batch, init_sampling,
                                      instantiate_from_config, load_component, move, save_tensor)
from experiments.organize_outputs import publish_result


def cropped(path, size, guide):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w / h > size[0] / size[1]:
            new_w = int(h * size[0] / size[1])
            im = im.crop(((w - new_w) // 2, 0, (w + new_w) // 2, h))
        else:
            im = im.crop((0, h - int(w * size[1] / size[0]), w, h))
        if guide:
            tensor = TF.to_tensor(im.resize(size, Image.Resampling.LANCZOS))
        else:
            tensor = TF.resize(TF.to_tensor(im), [size[1], size[0]], antialias=True)
    return tensor.cuda().mul(2).sub(1)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def condition(cfg, work, cache, meta, size):
    scene = Path(meta["scene"])
    frames = meta["frames"]
    # For the published split (93..193, test_every=2), frame 100 is an observed training camera.
    ref = frames[0]
    photo = cropped(scene / f"images/{ref:06d}_0.png", size, False)[None]
    emb = cfg.conditioner_config.params.emb_models
    clip = emb[0].params.open_clip_embedding_config.params
    clip.version, clip.init_device = None, "meta"
    emb[3].params.disable_encoder_autocast = False
    conditioner = load_component(cfg.conditioner_config, "conditioner", torch.float16, WEIGHTS)
    torch.manual_seed(23)
    values = dict(fps_id=9, motion_bucket_id=127, cond_aug=0.,
                  cond_frames=photo + 0. * torch.randn_like(photo), cond_frames_without_noise=photo)
    batch, uc_batch = get_batch(list(values), values, [1])
    with torch.autocast("cuda", cache_enabled=False):
        c, uc = conditioner.get_unconditional_conditioning(
            batch, uc_batch, force_uc_zero_embeddings=["cond_frames", "cond_frames_without_noise"])
    del conditioner
    release()
    codec = Codec(cfg.first_stage_config, WEIGHTS)
    codec.en_and_decode_n_samples_a_time = 1
    guide_paths = [scene / f"lidar/color_render/{ref:06d}_0.png"] + [work / "guides" / f"{i:06d}.png" for i in frames]
    guide = torch.cat([codec.encode(cropped(p, size, True)[None]) for p in guide_paths])
    # Upstream encodes a repeated reference sequence. Only its first latent is clamped.
    refs = torch.cat([codec.encode(photo) for _ in guide_paths])
    noise = torch.randn_like(refs)
    for cond, enabled in [(c, 1), (uc, 0)]:
        cond["guidance"] = dict(input=guide, scale=guide.new_full((len(guide_paths),), enabled))
    save_tensor(dict(c=move(c, "cpu"), uc=move(uc, "cpu"), refs=refs.cpu(), noise=noise.cpu()), cache)


def denoise(cfg, cache, latents, scale=1.):
    data = move(torch.load(cache, weights_only=True), "cuda")
    unet = load_component(cfg.network_config, "model.diffusion_model", torch.float16, WEIGHTS)
    # Offload the largest blocks. Computation and temporal attention still cover all 25 frames.
    for layer in [unet.middle_block, *unet.input_blocks[7:9], *unet.output_blocks[3:6]]:
        cpu_offload(layer, execution_device=torch.device("cuda"), offload_buffers=True)
    release()
    net = OpenAIWrapper(unet)
    denoiser = instantiate_from_config(cfg.denoiser_config)
    n = cfg.num_frames
    sampler = init_sampling(steps=50, num_frames=n, guider="IdentityGuider")
    mask = torch.zeros(n, device="cuda")
    mask[0] = 1
    iteration = 0
    steps = int(sampler.num_steps * scale) if "sample_guidance" in data["c"] else sampler.num_steps
    def predict(x, sigma, cond, cond_mask):
        nonlocal iteration
        with torch.autocast("cuda", cache_enabled=False):
            # Sequential classifier-free guidance fits the same two network forwards in VRAM.
            uc = denoiser(net, x, sigma, data["uc"].copy(), cond_mask)
            c = denoiser(net, x, sigma, cond.copy(), cond_mask)
        iteration += 1
        if iteration == 1 or iteration % 5 == 0 or iteration == steps:
            print(f"Euler step {iteration}/{steps}", flush=True)
        return uc + 2.5 * (c - uc)
    result = sampler(predict, data["noise"], cond=data["c"], cond_frame=data["refs"], cond_mask=mask, scale=scale)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite diffusion output")
    save_tensor(result.cpu(), latents)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    args = parser.parse_args()
    size = (args.width, args.height)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.87)
    work = Path("experiments/work/waymo-049-author-website")
    meta = json.loads((work / "camera.json").read_text())
    cfg = OmegaConf.load(CONFIG).model.params
    assert len(meta["frames"]) == cfg.num_frames - 1 == 24
    folder = work / f"{args.width}x{args.height}_w24_s50_seed23"
    folder.mkdir(exist_ok=True)
    cache, latents = folder / "condition.pt", folder / "sample.pt"
    start = time.monotonic()
    if not cache.exists():
        print("Encoding the recorded reference and 24 shifted LiDAR guides", flush=True)
        condition(cfg, work, cache, meta, size)
    release()
    if not latents.exists():
        print("Running the authors' 50-step Euler sampler", flush=True)
        denoise(cfg, cache, latents)
    release()
    codec = Codec(cfg.first_stage_config, WEIGHTS)
    codec.en_and_decode_n_samples_a_time = 2
    pixels = codec.decode(torch.load(latents, weights_only=True).cuda(), overlap=1)[1:]
    pixels = ((pixels + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    video = folder / "diffusion.mp4"
    temp = folder / "diffusion.partial.mp4"
    imageio.mimwrite(str(temp), pixels, fps=meta["fps"], macro_block_size=1, ffmpeg_params=["-threads", "1", "-crf", "17"])
    temp.replace(video)
    publish_result(video, WEIGHTS)
    print(f"Wrote {video}. Elapsed {time.monotonic()-start:.1f}s. Peak GPU allocation {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
