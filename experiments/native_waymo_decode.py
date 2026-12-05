"""Exact 14-frame, three-frame-overlap temporal VAE windows with disk-backed activations."""
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from experiments.native_waymo_diffusion import WORK, OUTPUT, component, gpu
from experiments.sample_video import save_tensor
from vwm.modules.diffusionmodules.model import ResnetBlock, nonlinearity


class Frames:
    """An unlinked Linux temporary file is reclaimed when the last layer releases it."""
    def __init__(self, directory, shape):
        self.file = TemporaryFile(dir=directory)
        self.file.truncate(int(np.prod(shape)) * 4)
        frames, channels, height, width = shape
        # Rows are contiguous across all channels. A temporal band now issues
        # one sequential copy per frame rather than one page fault per channel.
        self.array = np.memmap(self.file, mode="r+", dtype="float32", shape=(frames, height, width, channels))
        self.buffer = torch.from_numpy(self.array)
        self.data = self.buffer.permute(0, 3, 1, 2)
        self.moments = []

    def add_moments(self, tensor, groups):
        flattened = tensor.reshape(groups, -1)
        var, mean = torch.var_mean(flattened, dim=1, unbiased=False)
        self.moments.append((flattened.shape[1], mean.double(), var.double()))

    def read_band(self, band):
        compact = self.buffer[:, band].contiguous().cuda()
        return compact.permute(3, 0, 1, 2).unsqueeze(0)


def spatial(video, function, directory, groups=None):
    output = None
    for i, image in enumerate(video.data):
        frame = function(image[None].cuda().contiguous())[0]
        if output is None:
            output = Frames(directory, (len(video.data), *frame.shape))
        if groups is not None:
            output.add_moments(frame, groups)
        output.buffer[i].copy_(frame.permute(1, 2, 0).contiguous().cpu())
    return output


def stats(video, norm):
    # Combine the per-band population moments across the whole temporal window.
    total = sum(count for count, _, _ in video.moments)
    mean = sum(count * m for count, m, _ in video.moments) / total
    var = sum(count * (v + (m - mean).square()) for count, m, v in video.moments) / total
    group_size = video.data.shape[1] // norm.num_groups
    shape = (1, -1, 1, 1, 1)
    return (mean.float().repeat_interleave(group_size).view(shape),
            (var + norm.eps).rsqrt().float().repeat_interleave(group_size).view(shape))


def temporal_conv(video, norm, conv, directory, residual=None, alpha=None):
    assert conv.kernel_size == (3, 1, 1) and conv.stride == (1, 1, 1)
    mean, inv_std = stats(video, norm)
    output = Frames(directory, video.data.shape)
    for top in range(0, video.data.shape[2], 8):
        band = slice(top, top+8)
        x = video.read_band(band)
        normalized = (x - mean) * inv_std
        normalized = normalized * norm.weight.view(1,-1,1,1,1) + norm.bias.view(1,-1,1,1,1)
        x = conv(F.silu(normalized))
        if residual is None:
            output.add_moments(x[0], norm.num_groups)
        else:
            spatial_x = residual.read_band(band)
            x = alpha * (spatial_x + x) + (1. - alpha) * spatial_x
        packed = x[0].permute(1, 2, 3, 0).contiguous().cpu()
        output.buffer[:, band].copy_(packed)
    return output


def block(video, module, directory):
    with gpu(module):
        stack = module.time_stack
        space = spatial(video, lambda v: ResnetBlock.forward(module, v, None), directory, stack.in_layers[0].num_groups)
        assert stack.skip_t_emb and isinstance(stack.skip_connection, torch.nn.Identity)
        hidden = temporal_conv(space, stack.in_layers[0], stack.in_layers[-1], directory)
        return temporal_conv(hidden, stack.out_layers[0], stack.out_layers[-1], directory, space, module.get_alpha())


def decode_window(decoder, z, directory):
    source = Frames(directory, z.shape)
    source.data.copy_(z)
    with gpu(decoder.conv_in):
        h = spatial(source, decoder.conv_in, directory)
    del source
    h = block(h, decoder.mid.block_1, directory)
    with gpu(decoder.mid.attn_1):
        h = spatial(h, decoder.mid.attn_1, directory)
    h = block(h, decoder.mid.block_2, directory)
    for level in reversed(range(decoder.num_resolutions)):
        print(f"VAE resolution {h.data.shape[-1]}×{h.data.shape[-2]}", flush=True)
        up = decoder.up[level]
        assert not len(up.attn)
        for res in up.block:
            h = block(h, res, directory)
        if level:
            with gpu(up.upsample):
                h = spatial(h, up.upsample, directory)
    with gpu(decoder.norm_out), gpu(decoder.conv_out):
        out = spatial(h, lambda v: torch.nn.Conv2d.forward(decoder.conv_out, nonlinearity(decoder.norm_out(v))), directory)
        # Only three color channels remain, so the last temporal convolution fits as-is.
        x = out.data.cuda().transpose(0,1).unsqueeze(0)
        return decoder.conv_out.time_mix_conv(x).squeeze(0).transpose(0,1).cpu()


def decode(cfg, weights):
    vae = component(cfg.first_stage_config, "first_stage_model", weights)
    z = torch.load(WORK/"sample.pt", map_location="cpu", weights_only=True) / cfg.scale_factor
    assert z.shape == (25, 4, 72, 128) and cfg.en_and_decode_n_samples_a_time == 14
    with TemporaryDirectory(prefix="streetcrafter-native-vae-") as directory:
        # Compare the global temporal normalization and banded convolutions with
        # the upstream block before using them on full-resolution activations.
        res = vae.decoder.mid.block_1
        random = torch.Generator().manual_seed(31)
        probe = torch.randn(14, res.in_channels, 9, 16, generator=random)
        stored = Frames(directory, probe.shape)
        stored.data.copy_(probe)
        # Compare in full FP32 to isolate the scheduling transformation. cuDNN can
        # choose different TF32 kernels for single frames and frame batches.
        # Restore the authors' standard CUDA backend settings for the actual video.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            with gpu(res):
                expected = res(probe.cuda(), None, timesteps=14).cpu()
            actual = block(stored, res, directory).data
        peak_error = (actual - expected).abs().max().item()
        print(f"FP32 temporal VAE scheduling check: maximum absolute difference {peak_error:.8f}", flush=True)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
        print("Native temporal VAE scheduling check passed", flush=True)
        chunks = []
        for start in (0, 11):
            cache = WORK/f"decoded-{start}.pt"
            if not cache.exists():
                print(f"Decoding frames {start}–{start+13} with the full temporal VAE", flush=True)
                save_tensor(decode_window(vae.decoder, z[start:start+14], directory), cache)
            chunks.append(torch.load(cache, map_location="cpu", weights_only=True))
    chunks[0][-3:] = (chunks[0][-3:] + chunks[1][:3]) / 2
    output = torch.cat([chunks[0], chunks[1][3:]])
    assert output.shape == (25, 3, 576, 1024) and torch.isfinite(output).all()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame_dir = OUTPUT/"frames"
    frame_dir.mkdir(exist_ok=True)
    tmp = OUTPUT/"partial.mp4"
    preview = []
    with imageio.get_writer(str(tmp), fps=10, macro_block_size=1, ffmpeg_params=["-threads","1","-crf","16"]) as writer:
        for number, frame in enumerate(output[1:], start=100):
            rgb = ((frame+1.)/2.).clamp(0,1).mul(255).byte().permute(1,2,0).numpy()
            image = Image.fromarray(rgb)
            image.save(frame_dir/f"{number:06d}.png")
            writer.append_data(rgb)
            preview.append(image.resize((320,180), Image.Resampling.LANCZOS))
    tmp.replace(OUTPUT/"video.mp4")
    preview[0].save(Path("experiments/previews/waymo-049-native-diffusion.gif"), save_all=True, append_images=preview[1:], duration=100, loop=0)
    print(f"Saved 24 target frames to {OUTPUT/'video.mp4'}", flush=True)
