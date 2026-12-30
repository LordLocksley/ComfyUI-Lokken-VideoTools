# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.

import logging
import math
from itertools import product

import torch

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes
from comfy_api.latest import io

try:
    from comfy.ldm.lightricks.vae.na_diffusion_decoder import CausalDiffusionVAE, NADiffusionDecoder
except ImportError:
    CausalDiffusionVAE = NADiffusionDecoder = None


def _supports_diffusion(vae, video):
    if (type(vae) is not comfy.sd.VAE or type(getattr(vae, "first_stage_model", None)) is not CausalDiffusionVAE
            or not isinstance(video, torch.Tensor) or video.is_nested or video.ndim != 5
            or video.shape[:2] != (1, 128) or min(video.shape[2:]) <= 2):
        return False

    decoder = getattr(vae.first_stage_model, "decoder", None)
    if type(decoder) is not NADiffusionDecoder:
        return False
    steps = getattr(decoder, "default_inference_timesteps", None)
    device = getattr(vae, "device", None)
    output_device = getattr(vae, "output_device", None)
    return (
        getattr(decoder, "model_output_type", None) == "x0"
        and isinstance(steps, torch.Tensor) and steps.shape == (1,)
        and getattr(decoder, "temporal_upscale", None) == 8
        and getattr(decoder, "spatial_upscale", None) == 32
        and getattr(decoder, "patch_size", None) == 4
        and getattr(decoder, "out_channels", None) == 3
        and getattr(decoder, "trailing_pad_latent_frames", None) == 2
        and callable(getattr(decoder, "forward_pre_diffusion", None))
        and callable(getattr(decoder, "forward_diff_step", None))
        and isinstance(device, torch.device) and device.type == "cuda"
        and isinstance(output_device, torch.device) and output_device.type == "cpu"
        and vae.vae_dtype == torch.bfloat16 and vae.vae_output_dtype() == torch.float32
        # ComfyUI builds predating seamless tiling have no wrapping option.
        and getattr(vae, "seamless_tiling", (False, False)) == (False, False)
    )


# Two latent units correspond to 16 frames or 64 pixels at the final stage.
_OVERLAP = 2
_TILE_LIMIT = 5300


def _layout(shape):
    # Rank by repeated output volume, then tile count. Only the first window
    # loses seven frames to the causal upsampling at the start of the clip.
    t, h, w = shape
    best = None
    for nt, ny, nx in product(range(1, t + 1), range(1, 5), range(1, 5)):
        counts = nt, ny, nx
        size = tuple(math.ceil((n - _OVERLAP) / k) + _OVERLAP for n, k in zip(shape, counts))
        if math.prod(size) > _TILE_LIMIT:
            continue
        if any((k - 1) * (s - _OVERLAP) + _OVERLAP >= n for k, s, n in zip(counts, size, shape)):
            continue
        frames = 8 * (t + (nt - 1) * _OVERLAP) - 7
        volume = frames * (h + (ny - 1) * _OVERLAP) * (w + (nx - 1) * _OVERLAP)
        candidate = volume, math.prod(counts), size
        if best is None or candidate < best:
            best = candidate
    return best[2] if best else None


def _grid(length, size):
    return [(i, min(i + size, length)) for i in range(0, length - _OVERLAP, size - _OVERLAP)]


def _frame(index):
    return max(0, 8 * index - 7)


def _ramp(length):
    # Ignore each unreliable outer quarter and fade through the middle half.
    edge = length // 4
    return ((torch.arange(length, device="cpu", dtype=torch.float32) + 1 - edge)
            / (length + 1 - 2 * edge)).clamp_(0, 1)


def _blend_previous(current, previous, axis):
    length = previous.shape[axis]
    shape = [1] * current.ndim
    shape[axis] = length
    current.narrow(axis, 0, length).lerp_(previous, _ramp(length).flip(0).view(shape))


def _context(vae, video, time, row, column):
    # Extend stages 1-4 by two latent units on each available side. Only
    # the cropped context enters the more expensive final diffusion step.
    a, b = time
    y, end_y = row
    x, end_x = column
    start, stop = max(0, a - 2), min(video.shape[2], b + 2)
    top, left = max(0, y - 2), max(0, x - 2)
    latent = video[:, :, start:stop, top:end_y + 2, left:end_x + 2].to(vae.device, vae.vae_dtype)
    model = vae.first_stage_model
    context = model.decoder.forward_pre_diffusion(
        model.per_channel_statistics.un_normalize(latent),
        drop_leading_frame=start == 0, pad_trailing=stop == video.shape[2],
    )
    origin = _frame(start)
    region = context[:, _frame(a) - origin:_frame(b) - origin,
                     (y - top) * 8:(end_y - top) * 8, (x - left) * 8:(end_x - left) * 8, :]
    if region.numel() != context.numel():
        return region.clone(memory_format=torch.contiguous_format)
    return region


def _decode_tiles(vae, video, tile):
    time_grid, rows, columns = [_grid(n, s) for n, s in zip(video.shape[2:], tile)]
    frames, height, width = _frame(video.shape[2]), video.shape[3] * 32, video.shape[4] * 32
    output = torch.empty((frames, height, width, 3), dtype=torch.float32, device="cpu")
    decoder = vae.first_stage_model.decoder
    timestep = decoder.default_inference_timesteps.to(vae.device)[0].expand(1)
    generator = torch.Generator(device=vae.device).manual_seed(0)
    progress = comfy.utils.ProgressBar(len(time_grid) * len(rows) * len(columns))
    overlap = _OVERLAP * 32
    fade = _ramp(overlap).view(1, 1, -1, 1)

    for index, window in enumerate(time_grid):
        mm.throw_exception_if_processing_interrupted()
        start, stop = map(_frame, window)
        current = output[start:stop]
        shared = _OVERLAP * 8 if index else 0
        if shared:
            previous_time = current[:shared].clone()

        # Each coordinate gets the same noise on both sides of any join.
        field = torch.empty((stop - start, 3, height, width), device=vae.device, dtype=vae.vae_dtype)
        if shared:
            field[:shared].copy_(saved_noise)
            del saved_noise
        for frame in range(shared, len(field)):
            torch.randn((3, height, width), generator=generator, out=field[frame])

        for row in rows:
            top, bottom = row[0] * 32, row[1] * 32
            strip = current[:, top:bottom]
            if top:
                previous_row = strip[:, :overlap].clone()
            for column in columns:
                mm.throw_exception_if_processing_interrupted()
                left, right = column[0] * 32, column[1] * 32
                context = _context(vae, video, window, row, column)
                noise = field[:, :, top:bottom, left:right].transpose(0, 1).unsqueeze(0)
                decoded = decoder.forward_diff_step(context, noise, timestep)
                del context, noise
                pixels = decoded[0].permute(1, 2, 3, 0).contiguous().float()
                del decoded
                dest = strip[:, :, left:right]
                offset = overlap if left else 0
                if offset:
                    dest[:, :, :offset].lerp_(pixels[:, :, :offset].cpu(), fade)
                dest[:, :, offset:].copy_(pixels[:, :, offset:])
                del pixels
                progress.update(1)
            if top:
                _blend_previous(strip, previous_row, 1)
                del previous_row
        if shared:
            _blend_previous(current, previous_time, 0)
            del previous_time
        if index + 1 < len(time_grid):
            saved_noise = field[-_OVERLAP * 8:].clone()
        del field
    return vae.process_output(output)


def _decode_diffusion(vae, video, tile):
    vae.throw_exception_if_invalid()
    with mm.cuda_device_context(vae.device):
        need = vae.memory_used_decode((1, 128, *tile), vae.vae_dtype)
        mm.load_models_gpu([vae.patcher], memory_required=need, force_full_load=vae.disable_offload)
        return _decode_tiles(vae, video, tile)


class SmartVAEDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LokkenSmartVAEDecode",
            display_name="Lokken Smart VAE Decode",
            category="Lokken/Video",
            description="Reduce tile seams on supported LTX diffusion VAEs. Other inputs use ComfyUI VAE Decode.",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae")],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, samples, vae):
        video = samples.get("samples")
        tile = _layout(video.shape[2:]) if _supports_diffusion(vae, video) else None
        if tile:
            logging.info("Lokken Smart VAE Decode using LTX diffusion tiles %s (latent T, H, W).", tile)
            try:
                return io.NodeOutput(_decode_diffusion(vae, video, tile))
            except Exception as exc:
                mm.raise_non_oom(exc)
                logging.warning("Lokken Smart VAE Decode ran out of GPU memory. Retrying with ComfyUI "
                                "VAE Decode. The image may differ.")
            # Let the exception release its traceback and all tile buffers first.
            mm.soft_empty_cache()
            mm.throw_exception_if_processing_interrupted()
        return io.NodeOutput(*nodes.VAEDecode().decode(vae, samples))
