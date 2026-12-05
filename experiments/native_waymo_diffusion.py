"""StreetCrafter's native 25-frame Waymo inference with sequential execution on a 4 GiB GPU."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import struct
import warnings
import time
from types import MethodType

from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import functional as TF
import torch
from accelerate import init_empty_weights
import numpy as np

from experiments.author_waymo_window import cropped, release
from experiments.sample_video import CONFIG, WEIGHTS, OpenAIWrapper, get_batch, init_sampling, instantiate_from_config, move, save_tensor
from pytorch_lightning import seed_everything
from vwm.modules.diffusionmodules.openaimodel import ResBlock
from vwm.modules.diffusionmodules.util import timestep_embedding
from vwm.modules.diffusionmodules.video_model import VideoResBlock
from vwm.modules.video_attention import SpatialVideoTransformer

WORK = Path("experiments/work/waymo-049-native-diffusion")
GUIDES = WORK
OUTPUT = Path("experiments/outputs/original-pretrained_waymo-049_author-3m-left_1024x576")
SIZE = (1024, 576)


def map_weights():
    # A Linux file mapping allows reclaiming individual checkpoint pages under WSL.
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache")) / "streetcrafter-native"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / WEIGHTS.name
    if not path.exists() or path.stat().st_size != WEIGHTS.stat().st_size or path.stat().st_mtime_ns != WEIGHTS.stat().st_mtime_ns:
        temp = path.with_suffix(".partial")
        shutil.copy2(WEIGHTS, temp)
        temp.replace(path)
    return path


def component(config, prefix, weights):
    with init_empty_weights():
        model = instantiate_from_config(config)
    # Read-only mappings avoid the enormous writable reservation safetensors'
    # torch backend requests for a whole-file mmap under strict WSL overcommit.
    with weights.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_size))
    state = {}
    for key in model.state_dict():
        entry = header[prefix + "." + key]
        dtype = {"F32": np.float32, "I64": np.int64}[entry["dtype"]]
        offset = 8 + header_size + entry["data_offsets"][0]
        array = np.memmap(weights, mode="r", dtype=dtype, offset=offset, shape=tuple(entry["shape"]))
        # The mapping is only used as the source of device transfers.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            state[key] = torch.from_numpy(array)
    model.load_state_dict(state, strict=True, assign=True)
    for layer in model.modules():
        for key, buf in layer.named_buffers(recurse=False):
            if key == "attn_mask" and buf.is_meta:
                layer.register_buffer(key, None, persistent=False)
    return model.eval()


@contextlib.contextmanager
def gpu(layer):
    # Restore the file-backed tensors directly. Copying them to anonymous RAM on
    # every offload would exhaust host memory on this laptop.
    host = layer.state_dict()
    layer.cuda()
    try:
        yield layer
    finally:
        layer.load_state_dict(host, strict=True, assign=True)


def framewise(function, frames, chunk=1):
    result = None
    for start in range(0, len(frames), chunk):
        part = function(frames[start:start+chunk], start)
        if result is None:
            result = part.new_empty((len(frames), *part.shape[1:]))
        result[start:start+len(part)].copy_(part)
    return result


def video_residual(self, x, emb, num_frames):
    spatial = framewise(lambda f, i: ResBlock.forward(self, f, emb[i:i+len(f)]), x)
    spatial = spatial.transpose(0, 1).unsqueeze(0)
    temporal = self.time_stack(spatial, emb.unsqueeze(0))
    return self.time_mixer(x_spatial=spatial, x_temporal=temporal).squeeze(0).transpose(0, 1)


def video_attention(self, x, context=None, time_context=None, timesteps=None):
    # Each frame sees every spatial token. Each spatial token sees all 25 frames.
    assert self.use_linear and self.use_spatial_context and len(x) == timesteps and context.shape[0] == timesteps
    height, width = x.shape[-2:]
    z = framewise(lambda f, i: self.proj_in(self.norm(f).flatten(2).transpose(1, 2)), x)
    ids = torch.arange(timesteps, device=x.device)
    offset = self.time_pos_embed(timestep_embedding(ids, self.in_channels, max_period=self.max_time_embed_period))[:, None]
    for space, temporal in zip(self.transformer_blocks, self.time_stack):
        z = framewise(lambda f, i: space(f, context=context[i:i+len(f)]), z)
        for start in range(0, height*width, 192):
            segment = z[:, start:start+192]
            refs = context[:1].expand(segment.shape[1], -1, -1)
            mixed = temporal(segment + offset, context=refs, timesteps=timesteps)
            segment.copy_(self.time_mixer(x_spatial=segment, x_temporal=mixed))
    return framewise(lambda f, i: self.proj_out(f).transpose(1, 2).reshape(len(f), -1, height, width) + x[i:i+len(f)], z)


def video_forward(self, x, timesteps, context, y, cond_mask, num_frames, guidance):
    assert num_frames == len(x) == 25 and context.shape[0] == y.shape[0] == 25
    t = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
    mask = cond_mask[:, None].float()
    with gpu(self.cond_time_stack_embed):
        emb = self.cond_time_stack_embed(t) * mask
    with gpu(self.time_embed):
        emb = emb + self.time_embed(t) * (1 - mask)
    with gpu(self.label_emb):
        emb = emb + self.label_emb(y)
    opts = dict(context=context, num_frames=num_frames)
    h = x
    skips = []
    for i, block in enumerate(self.input_blocks):
        with gpu(block):
            h = block(h, emb, **opts)
        if i == 0:
            hint = guidance["input"]
            for layer in self.condition_input_blocks:
                with gpu(layer):
                    hint = layer(hint, emb, **opts)
            h = h + hint * guidance["scale"][:, None, None, None]
            del hint
        skips.append(h.cpu())
    with gpu(self.middle_block):
        h = self.middle_block(h, emb, **opts)
    for block in self.output_blocks:
        h = torch.cat([h, skips.pop().cuda()], dim=1)
        with gpu(block):
            h = block(h, emb, **opts)
    with gpu(self.out):
        return self.out(h.type_as(x))


def prepare(cfg, weights):
    meta = json.loads((GUIDES/"camera.json").read_text())
    scene, frames = Path(meta["scene"]), meta["frames"]
    assert frames == list(range(100, 124))
    ref = frames[0]
    with Image.open(scene/f"images/{ref:06d}_0.png") as source:
        w, h = source.size
        scale = min(1., 1600 / w)
        w, h = int(w*scale), int(h*scale)
        image = TF.to_tensor(source.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
    # The Waymo front camera is 3:2. DiffusionRunner bottom-crops its loaded image.
    assert (w, h) == (1600, 1066)
    image = image[:, -int(w*SIZE[1]/SIZE[0]):]
    photo = TF.resize(image, [SIZE[1], SIZE[0]], antialias=True)[None].cuda().mul(2).sub(1)
    paths = [scene/f"lidar/color_render/{ref:06d}_0.png", *[GUIDES/f"guides/{f:06d}.png" for f in frames]]
    emb = cfg.conditioner_config.params.emb_models
    # Initialize OpenCLIP from the StreetCrafter checkpoint rather than downloading its base weights.
    clip = emb[0].params.open_clip_embedding_config.params
    clip.version, clip.init_device = None, "meta"
    conditioner = component(cfg.conditioner_config, "conditioner", weights)
    seed_everything(23)
    values = dict(fps_id=9, motion_bucket_id=127, cond_aug=0., cond_frames=photo + 0.*torch.randn_like(photo),
                  cond_frames_without_noise=photo)
    batch, uncond = get_batch(list(values), values, [1])
    # The upstream conditioner calls each per-image embedder on the same reference
    # 25 times. These encoders are deterministic in eval mode; broadcast that result.
    for embedder in conditioner.embedders:
        original = embedder.forward
        def on_gpu(*args, layer=embedder, forward=original, **kwargs):
            with gpu(layer):
                return forward(*args, **kwargs)
        embedder.forward = on_gpu
    with torch.autocast("cuda", cache_enabled=False):
        c, uc = conditioner.get_unconditional_conditioning(batch, uncond, force_uc_zero_embeddings=["cond_frames", "cond_frames_without_noise"])
    for v in (c, uc):
        for k in v:
            v[k] = v[k].expand(25, *v[k].shape[1:]).contiguous()
    del conditioner
    release()
    with torch.random.fork_rng(devices=[0]):
        vae = component(cfg.first_stage_config, "first_stage_model", weights)
    with gpu(vae.encoder), torch.autocast("cuda", enabled=False):
        moments = torch.cat([vae.encoder(cropped(p,SIZE,True)[None]) for p in paths])
        ref_moments = vae.encoder(photo)
    # Draw the stochastic posterior in the original 14/11 batches so seed and RNG
    # shapes agree with DiffusionEngine.encode_first_stage.
    def draw(m):
        return torch.cat([vae.regularization(part)[0] for part in m.split(cfg.en_and_decode_n_samples_a_time)]) * cfg.scale_factor
    guide = draw(moments)
    refs = draw(ref_moments.expand(25, -1, -1, -1))
    noise = torch.randn_like(refs)
    for cond, enabled in ((c,1),(uc,0)):
        cond["guidance"] = dict(input=guide, scale=torch.full((25,), float(enabled), device="cuda"))
    save_tensor(dict(c=move(c,"cpu"), uc=move(uc,"cpu"), refs=refs.cpu(), noise=noise.cpu()), WORK/"condition.pt")


def denoise(cfg, weights):
    data = move(torch.load(WORK/"condition.pt", map_location="cpu", weights_only=True), "cuda")
    model = component(cfg.network_config, "model.diffusion_model", weights)
    # Check the two memory-scheduled blocks against the released implementations.
    # This is a numerical check on small tensors, separate from the full-size run.
    with torch.random.fork_rng(devices=[0]), torch.autocast("cuda", cache_enabled=False):
        torch.manual_seed(31)
        probe = torch.randn(25, 320, 8, 16, device="cuda", dtype=torch.float16)
        embed = torch.randn(25, 1280, device="cuda")
        context = torch.randn(25, 1, 1024, device="cuda", dtype=torch.float16)
        residual = next(layer for layer in model.modules() if isinstance(layer, VideoResBlock))
        attention = next(layer for layer in model.modules() if isinstance(layer, SpatialVideoTransformer))
        for layer, replacement, args in ((residual, video_residual, (probe, embed, 25)),
                                         (attention, video_attention, (probe, context, None, 25))):
            with gpu(layer):
                expected = layer(*args).float()
                actual = replacement(layer, *args).float()
            relative = (expected-actual).norm() / expected.norm()
            if not torch.isfinite(relative) or relative > .005:
                raise RuntimeError(f"{type(layer).__name__} scheduling mismatch: {relative.item():.6f}")
            print(f"{type(layer).__name__} scheduling check, relative L2 {relative.item():.6f}", flush=True)
    for layer in model.modules():
        if isinstance(layer, VideoResBlock):
            layer.forward = MethodType(video_residual, layer)
        elif isinstance(layer, SpatialVideoTransformer):
            layer.forward = MethodType(video_attention, layer)
    model.forward = MethodType(video_forward, model)
    net = OpenAIWrapper(model)
    denoiser = instantiate_from_config(cfg.denoiser_config)
    sampler = init_sampling(steps=50, cfg_scale=2.5, num_frames=25)
    mask = torch.zeros(25, device="cuda")
    mask[0] = 1
    progress = WORK/"euler.pt"
    if progress.is_file():
        state = torch.load(progress, map_location="cuda", weights_only=True)
        start, x = state["step"], state["x"]
    else:
        start, x = 0, data["noise"]
    sigmas = sampler.discretization(sampler.num_steps, device="cuda")
    if start == 0:
        x = x * torch.sqrt(1 + sigmas[0]**2)
    def predict(batch, sigma, cond, mask):
        # VanillaCFG builds two independent videos in one batch. Evaluate each
        # complete video separately, then return them to the original guider.
        def half(value, index):
            if isinstance(value, dict):
                return {key:half(val,index) for key,val in value.items()}
            return value.chunk(2)[index]
        with torch.autocast("cuda", cache_enabled=False):
            results = [denoiser(net, b, s, half(cond, idx), m)
                       for idx,(b,s,m) in enumerate(zip(batch.chunk(2), sigma.chunk(2), mask.chunk(2)))]
        return torch.cat(results)
    for i in range(start,50):
        t0 = time.monotonic()
        x[:1].copy_(data["refs"][:1])
        ones = x.new_ones(25)
        x = sampler.sampler_step(ones*sigmas[i], ones*sigmas[i+1], predict, x, data["c"], mask, data["uc"], 0.)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"non-finite latent after step {i+1}")
        save_tensor(dict(x=x.cpu(), step=i+1), progress)
        print(f"Native Euler {i+1}/50, {time.monotonic()-t0:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    x[:1].copy_(data["refs"][:1])
    save_tensor(x.cpu(), WORK/"sample.pt")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "denoise", "decode"])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.88)
    WORK.mkdir(exist_ok=True, parents=True)
    cfg = OmegaConf.load(CONFIG).model.params
    weights = map_weights()
    print(f"Native {stage}: {SIZE}, 25 frames, source {WEIGHTS.name}", flush=True)
    if stage == "prepare":
        prepare(cfg, weights)
    elif stage == "denoise":
        denoise(cfg, weights)
    else:
        from experiments.native_waymo_decode import decode
        decode(cfg, weights)


if __name__ == "__main__":
    main()
