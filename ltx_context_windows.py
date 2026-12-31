# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""Sequential and joint LTX audiovisual context windows."""
from copy import copy
from functools import partial
import math

import torch
import comfy.conds
import comfy.context_windows as cw
from comfy.model_base import LTXAV
from comfy.patcher_extension import WrappersMP
from comfy.utils import pack_latents, unpack_latents
from comfy_extras.nodes_lt import Guider_LTXAVDualCFG, LTXVAddGuide


class _LTXWindows(cw.IndexListContextHandler):
    reference = None

    def get_resized_cond(self, cond_in, x_in, window, device=None):
        # Native center-based regions can repeat a prompt at high overlap.
        # Static windows are one stride apart except a left-shifted last one.
        if self.split_conds_to_windows and cond_in and len(cond_in) > 1:
            stride = self.context_length - self.context_overlap
            count = 1 + math.ceil((window.total_frames - self.context_length) / stride)
            if len(cond_in) == count:
                ordinal = math.ceil(window.index_list[0] / stride)
                cond_in = [cond_in[ordinal]]
        result = super().get_resized_cond(cond_in, x_in, window, device)
        if self.reference is not None and window.index_list[0] > 0:
            for item in result or ():
                item["model_conds"]["lokken_i2v_ref"] = comfy.conds.CONDRegular(self.reference)
        return result


def _first_image(guider, handler, latent_image, denoise_mask):
    # Inspect the original video mask once, before sequential sampling adds carry masks.
    shapes = guider.inner_model.latent_shapes
    if (denoise_mask is None or latent_image is None or not shapes or len(shapes) != 2
            or len(shapes[0]) != 5 or len(shapes[1]) != 4 or shapes[0][2] <= handler.context_length):
        return None
    conds = list(guider.conds.values())
    if handler._get_guide_entries(conds) or handler._get_keyframe_idxs(conds) is not None:
        return None
    if any("generated_keyframes" in item.get("model_conds", {})
           for group in conds for item in group or ()):
        return None

    mask, _ = unpack_latents(denoise_mask, shapes)
    first = mask[:, :, :1]
    value = first[:, :1, :, :1, :1]
    # One spatially uniform I2V strength per clip. The audio mask is independent.
    if not (((value >= 0) & (value < 1)).all() & (first == value).all() & (mask[:, :, 1:] == 1).all()):
        return None
    video, _ = unpack_latents(latent_image, shapes)
    return video[:, :, :1].clone()


def _with_reference(executor, guider, sigmas, extra_args, callback, noise, latent_image,
                    denoise_mask, disable_pbar):
    # Own the clean reference for this sampler call only. Never cache it on the patcher.
    reference = _first_image(guider, extra_args["model_options"]["context_handler"], latent_image, denoise_mask)
    if reference is None:
        return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
    opts = extra_args["model_options"].copy()
    handler = copy(opts["context_handler"])
    opts["context_handler"] = handler
    args = dict(extra_args, model_options=opts)
    handler.reference = reference
    try:
        return executor(guider, sigmas, args, callback, noise, latent_image, denoise_mask, disable_pbar)
    finally:
        handler.reference = None


def _apply_reference(executor, x, t, *args, strength, lokken_i2v_ref=None, **kw):
    if lokken_i2v_ref is None:
        return executor(x, t, *args, **kw)

    # Work inside the window, after AV slicing and before native timestep processing.
    video, audio = unpack_latents(x, kw["latent_shapes"])
    ref = lokken_i2v_ref.to(video)
    scales = executor.class_obj.diffusion_model.vae_scale_factors
    # Native LTXV Add Latent Guide, latent index -1. Unit strength has no attention bias.
    indexed = LTXVAddGuide.add_keyframe_index([[None, {}]], -scales[0], ref, scales)
    kw["keyframe_idxs"] = indexed[0][1]["keyframe_idxs"]
    if strength < 1.0:
        # Keep the reference clean. Native LTX weights video self-attention
        # between guide and timeline tokens, without scaling the latent.
        kw["guide_attention_entries"] = [{
            "pre_filter_count": kw["keyframe_idxs"].shape[2],
            "latent_shape": list(ref.shape[2:]),
            "strength": strength,
            "pixel_mask": None,
        }]
    mask = kw["denoise_mask"]
    kw["denoise_mask"] = torch.cat((mask, torch.zeros_like(mask[:, :, :1])), dim=2)
    extended, kw["latent_shapes"] = pack_latents([torch.cat((video, ref), dim=2), audio])
    output = executor(extended, t, *args, **kw)
    pred, audio_pred = unpack_latents(output, kw["latent_shapes"])
    return pack_latents([pred[:, :, :-1], audio_pred])[0]


def _sequential(executor, guider, sigmas, extra_args, callback, noise, latent_image,
                denoise_mask, disable_pbar):
    handler = extra_args["model_options"]["context_handler"]
    conds = list(guider.conds.values())
    shapes = guider.inner_model.latent_shapes
    if not shapes or len(shapes) != 2 or len(shapes[0]) != 5 or len(shapes[1]) != 4:
        raise ValueError("Sequential LTX needs packed video and audio. Connect LTXV Concat AV Latent.")
    if handler._get_guide_entries(conds) or handler._get_keyframe_idxs(conds) is not None:
        raise ValueError("Sequential LTX cannot carry appended guide frames. Use LTXV Img to Video Inplace or set sequential_steps to 0.")

    def sample_window(g, schedule, args, cb, z, image, mask, quiet):
        # Comfy removes context_handler for warm-up subcalls only. It also
        # makes fresh model_conds dicts and restores the originals in finally.
        if "context_handler" in args["model_options"]:
            return executor(g, schedule, args, cb, z, image, mask, quiet)
        if mask is not None:
            video, audio = unpack_latents(mask, g.inner_model.latent_shapes)
            masks = {"denoise_mask": comfy.conds.CONDRegular(video),
                     "audio_denoise_mask": comfy.conds.CONDRegular(audio)}
            for group in g.conds.values():
                for item in group or ():
                    item["model_conds"].update(masks)
        if isinstance(g, Guider_LTXAVDualCFG) and not math.isclose(g.video_cfg, g.audio_cfg):
            # Comfy computes this split once for the complete packed timeline.
            previous = g._v_numel
            g._v_numel = math.prod(g.inner_model.latent_shapes[0][1:])
            try:
                return executor(g, schedule, args, cb, z, image, mask, quiet)
            finally:
                g._v_numel = previous
        return executor(g, schedule, args, cb, z, image, mask, quiet)

    return handler.sample_sequential(sample_window, guider, sigmas, extra_args, callback,
                                     noise, latent_image, denoise_mask, disable_pbar)


class LokkenLTXContextWindows:
    DESCRIPTION = (
        "Generate one LTX audio/video timeline in overlapping windows. "
        "Set sequential_steps to 0 for joint refinement. Use the same length and overlap in both passes."
    )
    CATEGORY = "Lokken/Video"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "context_length": ("INT", {"tooltip": "Video frames per window, 8n + 1. At 24 FPS, 15 seconds uses 361.", "default": 361, "min": 9, "step": 8}),
            "context_overlap": ("INT", {"tooltip": "Shared video frames in multiples of 8. Count the overlap only once in the full timeline.", "default": 40, "min": 0, "step": 8}),
            "sequential_steps": ("INT", {"tooltip": "Initial steps run window by window. Remaining steps refine all windows jointly.", "default": 5, "min": 0}),
            "carry_frames": ("INT", {"tooltip": "Final video frames held from the previous window in multiples of 8. Audio carries the entire overlap.", "default": 16, "min": 8, "step": 8}),
            "fuse_method": (cw.ContextFuseMethods.LIST_STATIC, {"tooltip": "Weights for combining predictions in the shared region during joint sampling.", "default": "pyramid"}),
            "split_conds_to_windows": ("BOOLEAN", {"tooltip": "With one conditioning per window, use them in order. Other counts use native time regions.", "default": True}),
        }, "optional": {
            "persistent_i2v_reference": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider",
                "tooltip": (
                    "Starting image attention in later windows only. 0 disables reuse, 1 uses full attention. "
                    "Requires LTXV Img to Video Inplace on frame 0 only. No effect on text-only video."
                ),
            }),
        }}

    def apply(self, model, context_length, context_overlap, sequential_steps,
              carry_frames, fuse_method, split_conds_to_windows, persistent_i2v_reference=1.0):
        # Both passes use the handler constructor introduced with sequential sampling.
        if not callable(getattr(cw.IndexListContextHandler, "sample_sequential", None)):
            raise RuntimeError(
                "Lokken LTX Context Windows needs sequential window support, which this ComfyUI build lacks. "
                "Update ComfyUI itself to 0.48.0 or newer and restart it. "
                "Updating Lokken VideoTools alone will not add this feature."
            )
        if not isinstance(model.model, LTXAV):
            raise ValueError("Lokken LTX Context Windows requires an LTX audiovisual model.")
        if model.model_options.get("context_handler") is not None:
            raise ValueError("A context handler is already active. Feed each pass from the same unwindowed model.")
        if context_length < 9 or (context_length - 1) % 8:
            raise ValueError("LTX context_length must be 8n + 1 frames, e.g. 361.")
        if context_overlap < 0 or context_overlap % 8 or context_overlap >= context_length:
            raise ValueError("LTX context_overlap must be a nonnegative multiple of 8 smaller than context_length.")
        if sequential_steps < 0:
            raise ValueError("Set sequential_steps to 0 for joint sampling, or a positive step count.")
        if sequential_steps and (carry_frames % 8 or not 0 < carry_frames <= context_overlap):
            raise ValueError("Sequential carry_frames must be a positive multiple of 8 up to context_overlap.")
        if context_overlap == 0 and fuse_method == cw.ContextFuseMethods.OVERLAP_LINEAR:
            raise ValueError(
                "overlap-linear needs shared frames to blend adjacent windows. "
                "Set context_overlap to at least 8 frames or choose Pyramid for zero overlap."
            )
        # The original workflow saved a boolean under this same input name.
        strength = float(persistent_i2v_reference)
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Persistent I2V reference strength must be between 0 and 1.")
        out = model.clone()
        out.model_options["context_handler"] = _LTXWindows(
            context_schedule=cw.get_matching_context_schedule(cw.ContextSchedules.STATIC_STANDARD),
            fuse_method=cw.get_matching_fuse_method(fuse_method),
            context_length=(context_length - 1) // 8 + 1,
            context_overlap=context_overlap // 8, dim=2, causal_window_fix=True,
            split_conds_to_windows=split_conds_to_windows, freenoise=False,
            sequential_steps=sequential_steps, sequential_carry=carry_frames // 8)
        cw.create_prepare_sampling_wrapper(out)
        if strength > 0.0:
            # Capture before the sequential wrapper divides the timeline.
            out.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "LokkenLTXReference", _with_reference)
            out.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "LokkenLTXReference",
                                     partial(_apply_reference, strength=strength))
        if sequential_steps:
            out.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "LokkenLTXWindows", _sequential)
        return (out,)
