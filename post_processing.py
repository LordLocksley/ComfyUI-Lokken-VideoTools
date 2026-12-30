# SPDX-License-Identifier: GPL-3.0-or-later AND AGPL-3.0-only
# Derived from Elvax Nodes' Turbo Post Processing node.
# Contains Fast Film Grain-derived code; see NOTICE.md for scoped attribution.
# Original notices are retained in LICENSE and NOTICE.md.
# Modifications Copyright (C) 2026 LordLocksley.
# Modified 2026-10-21: standalone identity and medium encoder-preset default.
# Modified 2026-12-23: V2 effects and encoding, shared segment lifetime.
# Modified 2026-12-30: filtered, brightness-weighted grain for both processors.
# See LICENSE (GPLv3), LICENSE-AGPL-3.0.txt and NOTICE.md for applicable terms.

import gc
import logging
import math
import os
import queue
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from fractions import Fraction
from itertools import islice

import av
from av.video.reformatter import VideoReformatter
import comfy.model_management
import comfy.utils
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import InputImpl, Types
from comfy_api.latest._input_impl.video_types import BT709_NCL, set_video_color_properties, video_encoder_options
from server import PromptServer


class PostProcessing:
    _workflow_started = None
    SEARCH_ALIASES = ["lokken", "turbo", "turbo post processing", "upscale", "upscale video", "interpolate", "interpolate video", "grain", "film grain", "rife"]
    _UPSCALE_WORKERS = 6
    _TONE_FRAMES = 8
    _TONE_THUMBNAIL = 192
    _GROUP_MODES = ("full sequence", "normal (64)", "low vram (16)", "custom")
    # Keep the saved x264 names in widget order. Values are the nearest NVENC speed tiers.
    _ENCODER_PRESETS = {
        "ultrafast": "p1", "superfast": "p2", "veryfast": "p3", "faster": "p3",
        "fast": "p4", "medium": "p4", "slow": "p5", "slower": "p6", "veryslow": "p7",
    }
    _H264_PROFILES = ("auto", "baseline", "main", "high")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "upscale": ("BOOLEAN", {"default": True}),
                "upscale_method": (["lanczos"], {"default": "lanczos"}),
                "upscale_by": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 8.0, "step": 0.01}),
                "interpolate": ("BOOLEAN", {"default": True}),
                "original_fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1}),
                "interpolate_by": ("INT", {"default": 2, "min": 2, "max": 10, "step": 1}),
                "dual_pass_rife": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Runs RIFE in both directions and combines the results. May improve interpolation quality, but takes longer and uses more VRAM.",
                }),
                "grain": ("BOOLEAN", {"default": True,
                    "tooltip": "Enable the grain controls. At zero intensity no grain is added."}),
                "grain_intensity": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "0 = OFF. Try 0.005–0.010 for subtle film grain after scaling and interpolation."}),
                "saturation_mix": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "0 gives monochrome grain. The default 0.25 adds subtle color. Higher values "
                               "increase color variation. Has no effect when grain intensity is 0."}),
                "compress": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Compresses the finished video to reduce file size. Disable for lossless encoding.",
                }),
                "crf": ("INT", {
                    "default": 18, "min": 0, "max": 51, "step": 1,
                    "tooltip": "Lower values preserve more detail and produce larger files.",
                }),
                "batching_mode": (list(cls._GROUP_MODES), {
                    "default": "normal (64)",
                    "tooltip": "Frames processed at a time. Smaller batches use less memory but may be slower.",
                }),
                "custom_batch_size": ("INT", {
                    "default": 16, "min": 1, "max": 2147483647, "step": 1,
                    "tooltip": "Used only when batching_mode is custom.",
                }),
                "encoder_preset": (list(cls._ENCODER_PRESETS), {
                    "default": "medium",
                    "tooltip": "H.264 encoding speed versus compression efficiency. Slower presets take longer but generally produce smaller files at the same CRF.",
                }),
                "h264_profile": (list(cls._H264_PROFILES), {
                    "default": "auto",
                    "tooltip": "H.264 profile constraints. Auto preserves the encoder's current behavior. The actual profile may be lower if the preset disables higher-profile features. Forced profiles require compression enabled and CRF above 0.",
                }),
            },
            "optional": {
                "video": ("VIDEO", {"tooltip": "Optional video source. When connected, its frames and frame rate are used instead of images."}),
                "images": ("IMAGE", {"tooltip": "Image batch used when no video is connected."}),
                "audio_pass": ("AUDIO", {"tooltip": "Optional audio input, passed through unchanged."}),
                "tone_reference": ("VIDEO", {
                    "tooltip": "Optional encoded previous segment. Automatically matches incoming luma to its tail during H.264 encoding.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO", "FLOAT", "STRING")
    RETURN_NAMES = ("VIDEO", "FPS", "stats")
    FUNCTION = "process"
    CATEGORY = "Lokken/Video"
    DESCRIPTION = "Video post-processing for ComfyUI: Lanczos upscaling, optional RIFE frame interpolation (Fill Nodes required), adjustable film grain, automatic join tone matching, audio passthrough, configurable H.264 presets/profiles and CRF or lossless encoding, with selectable frame batching. Accepts video or image batches; outputs video, FPS and timing statistics."

    @classmethod
    def _open_rife(cls, images, low_vram):
        import nodes

        rife_class = nodes.NODE_CLASS_MAPPINGS.get("FL_RIFE")
        if rife_class is None:
            raise RuntimeError("Post Processing requires the FL RIFE node from Fill Nodes.")
        rife = rife_class()
        if low_vram and rife.device.type != "cpu":
            frame_bytes = images.shape[1] * images.shape[2] * images.shape[3] * images.element_size()
            comfy.model_management.free_memory(max(1024 ** 3, frame_bytes * 16), rife.device)
        return rife, rife.load_model("rife49")

    @staticmethod
    def _close_rife(rife):
        if rife is not None:
            rife.model = None
            del rife
            gc.collect()
            comfy.model_management.soft_empty_cache()

    @staticmethod
    def _interpolate_group(images, interpolate_by, rife, model, ensemble, frame_cache, pbar, drop_first=False):
        output = torch.empty((4, *images.shape[1:]), dtype=images.dtype, device=rife.device)
        count = 0
        img0 = frame_cache[0]
        if img0 is None:
            img0 = images[:1].permute(0, 3, 1, 2).to(rife.device)
        if not drop_first:
            output[0].copy_(img0[0].permute(1, 2, 0))
            count = 1
        for index in range(images.shape[0] - 1):
            img1 = images[index + 1:index + 2].permute(0, 3, 1, 2).to(rife.device)
            for step in range(1, interpolate_by):
                pred = rife.make_inference(model, img0, img1, step / interpolate_by, ensemble)
                output[count].copy_(
                    pred[0].permute(1, 2, 0).detach().clamp(0, 1))
                count += 1
                pbar.update(1)
                if count == 4:
                    yield output
                    count = 0
            output[count].copy_(img1[0].permute(1, 2, 0))
            count += 1
            if count == 4:
                yield output
                count = 0
            img0 = img1
        frame_cache[0] = img0
        if count:
            yield output[:count]

    @staticmethod
    def _grain_chunk(batch, intensity, saturation_mix, device):
        """Add fresh, spatially filtered grain to each output frame."""
        batch = batch.to(device=device, dtype=torch.float32)
        count, height, width, _ = batch.shape
        mix = saturation_mix
        channels = 3 if mix else 1
        # Unit L2 norm preserves noise variance. Draw a border for valid convolutions
        # so the grain has the same strength at the edges as in the center.
        taps = batch.new_tensor([1, 8, 28, 56, 70, 56, 28, 8, 1])
        taps = taps / taps.norm()
        noise = torch.randn(count * channels, 1, height + 8, width + 8, device=device, dtype=batch.dtype)
        noise = F.conv2d(noise, taps[None, None, None, :])
        noise = F.conv2d(noise, taps[None, None, :, None])
        noise = noise.reshape(count, channels, height, width).movedim(1, -1)

        # Match the expected BT.709 luma deviation of the original 0.25 mix.
        # All three channels share the green field in the monochrome component.
        def luma_sigma(s):
            return math.sqrt((0.2126 * 2 * s) ** 2 + (0.7152 + (1 - s) * (0.2126 + 0.0722)) ** 2
                             + (0.0722 * 3 * s) ** 2)

        if mix:
            noise[..., 0] *= 2
            noise[..., 2] *= 3
            noise = noise.mul(mix).add_(noise[..., 1:2], alpha=1 - mix)
        y = batch[..., 0] * 0.2126 + batch[..., 1] * 0.7152 + batch[..., 2] * 0.0722
        noise.mul_(intensity * luma_sigma(0.25) / luma_sigma(mix)).mul_((4 * y * (1 - y))[..., None])
        return (batch + noise).clamp_(0, 1).mul_(255).byte().cpu()

    @staticmethod
    def _upscale_group(images, method, scale, executor, frame_cache, drop_first, pbar=None, size=None):
        import nodes

        def upscale_frame(index):
            if size is not None:
                return nodes.ImageScale().upscale(images[index:index + 1], method, *size, "disabled")[0]
            return nodes.ImageScaleBy().upscale(images[index:index + 1], method, scale)[0]

        output = None
        workers = min(PostProcessing._UPSCALE_WORKERS, os.cpu_count() or 1)
        indices = iter(range(int(drop_first), images.shape[0]))
        pending = {}
        for _ in range(min(workers, images.shape[0] - int(drop_first))):
            index = next(indices)
            pending[executor.submit(upscale_frame, index)] = index
        while pending:
            comfy.model_management.throw_exception_if_processing_interrupted()
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                chunk = future.result()
                if output is None:
                    output = torch.empty((images.shape[0], *chunk.shape[1:]), dtype=chunk.dtype, device="cpu")
                    if drop_first:
                        output[:1].copy_(frame_cache[0])
                output[index:index + 1].copy_(chunk)
                if pbar is not None:
                    pbar.update(1)
                following = next(indices, None)
                if following is not None:
                    pending[executor.submit(upscale_frame, following)] = following
        if frame_cache is not None:
            frame_cache[0] = output[-1:].clone()
        return output

    def _finish_group(self, images, grain, grain_intensity, saturation_mix):
        if grain:
            device = comfy.model_management.get_torch_device()
            return self._grain_chunk(images, grain_intensity, saturation_mix, device)
        return images.mul(255).clamp_(0, 255).byte().cpu()

    @classmethod
    def _luma_thumbnail(cls, frame):
        size = cls._TONE_THUMBNAIL
        thumb = frame.reformat(width=size, height=size, format="yuv420p", interpolation="AREA")
        return thumb.to_ndarray(format="yuv420p")[:size].astype(np.float32)

    @classmethod
    def _read_tone_reference(cls, video):
        if isinstance(video, InputImpl.VideoFromList):
            video = video.videos[-1]
        if not isinstance(video, InputImpl.VideoFromFile):
            raise ValueError("Tone matching needs an encoded previous segment.")

        start, duration = video.get_active_trim_window()
        tail = deque(maxlen=cls._TONE_FRAMES)
        with av.open(video.get_stream_source()) as container:
            if not container.streams.video:
                raise ValueError("Tone matching reference has no video stream.")
            stream = container.streams.video[0]
            origin = stream.start_time or 0
            end = start + duration if duration else None
            if stream.duration is not None:
                stream_end = float(stream.duration * stream.time_base)
                end = stream_end if end is None else min(end, stream_end)

            # Seek to the preceding keyframe and retain only the last few thumbnails.
            if end is not None and stream.average_rate and stream.time_base:
                seek = max(0.0, end - 2 * cls._TONE_FRAMES / float(stream.average_rate))
                if seek:
                    container.seek(origin + int(seek / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.pts is not None:
                    time_in_clip = float((frame.pts - origin) * stream.time_base)
                    if time_in_clip < start:
                        continue
                    if duration and end is not None and time_in_clip >= end:
                        break
                tail.append(cls._luma_thumbnail(frame))
        if not tail:
            raise ValueError("Tone matching reference has no decodable frames in its selected range.")
        return np.stack(tail)

    @classmethod
    def _tone_offset(cls, reference, incoming):
        count = len(incoming)
        previous = reference[-count:]
        following = np.stack([cls._luma_thumbnail(f) for f in incoming])

        def tiles(image):
            # The 192x192 thumbnails form 144 tiles of 16x16 pixels.
            return image.reshape(12, 16, 12, 16).transpose(0, 2, 1, 3).reshape(144, 256)

        difference = tiles(np.median(following, axis=0) - np.median(previous, axis=0))
        offsets = np.median(difference, axis=1)
        detail_error = np.median(np.abs(difference - offsets[:, None]), axis=1)
        activity = tiles(np.std(previous, axis=0) + np.std(following, axis=0)).mean(axis=1)
        stable_tiles = np.argsort(activity + detail_error, kind="stable")[:48]
        return -round(float(np.median(offsets[stable_tiles])))

    @classmethod
    def _open_encoder(cls, containers, path, rate, width, height, crf, preset, profile, method):
        def open_stream(codec, options):
            output = containers.enter_context(av.open(path, mode="w", format="mp4"))
            stream = output.add_stream(codec, rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            if profile != "auto":
                options["profile"] = profile
            stream.options = options
            ctx = stream.codec_context
            set_video_color_properties(ctx, "sRGB")
            if codec == "h264_nvenc":
                ctx.bit_rate = 0
                ctx.open()  # Check the driver and session before consuming frames or writing the MP4.
            else:
                ctx.thread_type = "FRAME"
            return output, stream

        if crf and method in ("Auto", "NVENC"):
            tier = cls._ENCODER_PRESETS[preset]
            cq = min(crf + 8, 51)
            try:
                output, stream = open_stream("h264_nvenc", {
                    "preset": tier, "tune": "hq", "rc": "vbr", "cq": str(cq)})
            except (av.codec.codec.UnknownCodecError, av.error.FFmpegError) as exc:
                if method == "NVENC":
                    raise RuntimeError(
                        f"NVENC could not start. Check NVIDIA driver and PyAV NVENC support, "
                        f"or select Auto or libx264. {exc}") from exc
                # Discard the unopened stream. No frame has been passed to either encoder yet.
                containers.close()
                logging.warning("Lokken V2: NVENC unavailable, using libx264 (%s)", exc)
            else:
                return output, stream, f"NVENC {tier.upper()} CQ {cq} ({preset})"

        options = video_encoder_options(Types.VideoCodec.H264, crf, preset)
        output, stream = open_stream("libx264", options)
        return output, stream, f"libx264 {preset} CRF {crf}"

    @classmethod
    def _encode_video(cls, path, frame_rate, batches, cancelled, timings, crf=0,
                      encoder_preset="medium", h264_profile="auto", reference_luma=None,
                      encoding_method=None):
        rate = Fraction(round(frame_rate * 1000), 1000)
        stream = None
        reformatter = VideoReformatter()
        frame_index = 0
        pending = []
        correction = None if reference_luma is not None else 0

        encoder_info = None
        with ExitStack() as containers:
            def encode_frame(frame):
                nonlocal frame_index
                if correction:
                    plane = frame.planes[0]
                    luma = np.frombuffer(plane, dtype=np.uint8).reshape(frame.height, plane.line_size)[:, :frame.width]
                    luma[:] = np.clip(luma.astype(np.int16) + correction, 0, 255)
                frame.pts = frame_index
                frame.time_base = Fraction(rate.denominator, rate.numerator)
                frame_index += 1
                output.mux(stream.encode(frame))

            while not cancelled.is_set():
                try:
                    batch = batches.get(timeout=0.1)
                except queue.Empty:
                    continue
                if batch is None:
                    break
                started = time.perf_counter()
                if stream is None:
                    output, stream, encoder_info = cls._open_encoder(
                        containers, path, rate, batch.shape[2], batch.shape[1], crf,
                        encoder_preset, h264_profile, encoding_method)
                    if encoding_method is not None:
                        logging.info("Lokken V2: Encoder: %s", encoder_info)
                for image in batch:
                    if cancelled.is_set():
                        return
                    pixels = image.numpy() if image.dtype == torch.uint8 else image.mul(255).clamp_(0, 255).byte().numpy()
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    frame = reformatter.reformat(frame, format="yuv420p", dst_colorspace=BT709_NCL)
                    set_video_color_properties(frame, "sRGB")
                    if correction is not None:
                        encode_frame(frame)
                        continue
                    pending.append(frame)
                    if len(pending) == len(reference_luma):
                        correction = cls._tone_offset(reference_luma, pending)
                        for buffered in pending:
                            encode_frame(buffered)
                        pending.clear()
                timings["Encoding"] += time.perf_counter() - started
                del batch, image, pixels, frame
            if stream is not None and not cancelled.is_set():
                started = time.perf_counter()
                if pending:
                    correction = cls._tone_offset(reference_luma, pending)
                    for buffered in pending:
                        encode_frame(buffered)
                output.mux(stream.encode(None))
                timings["Encoding"] += time.perf_counter() - started
        return correction, encoder_info

    @staticmethod
    def _source(images, video, original_fps, audio_pass, encoding_crf, h264_profile):
        if encoding_crf == 0 and h264_profile != "auto":
            raise ValueError(
                "H.264 Baseline/Main/High profiles do not support this encoder's lossless mode. "
                "Set h264_profile to auto, or enable compression with CRF above 0.")
        if video is not None:
            components = video.get_components()
            images = components.images
            original_fps = float(components.frame_rate)
            if audio_pass is None:
                audio_pass = components.audio
        if images is None:
            raise ValueError("Video Post Processing — Lokken needs a video or image batch.")
        if not len(images):
            raise ValueError("Video Post Processing — Lokken needs at least one frame.")
        return images, original_fps, audio_pass

    def process(self, images=None, upscale=True, upscale_method="lanczos", upscale_by=2.0,
                interpolate=True, original_fps=24.0, interpolate_by=2,
                grain=True, grain_intensity=0.0, saturation_mix=0.25,
                batching_mode="normal (64)", custom_batch_size=16, audio_pass=None, unique_id=None,
                dual_pass_rife=False, compress=True, crf=18, video=None,
                encoder_preset="medium", h264_profile="auto", tone_reference=None):
        started = time.perf_counter()
        encoding_crf = crf if compress else 0
        images, original_fps, audio_pass = self._source(
            images, video, original_fps, audio_pass, encoding_crf, h264_profile)
        frame_count = len(images)
        batching_mode = batching_mode.lower()
        grain = grain and grain_intensity > 0
        do_interpolate = interpolate and frame_count > 1
        use_dual_pass_rife = dual_pass_rife
        multiplier = int(interpolate_by) if do_interpolate else 1
        fps = float(original_fps) * multiplier
        group_size = {
            "full sequence": frame_count,
            "normal (64)": 64,
            "low vram (16)": 16,
            "custom": int(custom_batch_size),
        }.get(batching_mode, 64)
        group_size = max(1, min(group_size, frame_count))
        progress_total = (frame_count - 1) * (multiplier - 1) + 1
        for start in range(0, frame_count, group_size):
            source_frames = min(start + group_size, frame_count) - max(0, start - 1)
            processed_frames = (source_frames - 1) * multiplier + 1 - int(start > 0)
            if upscale:
                progress_total += min(group_size, frame_count - start)
            if grain:
                progress_total += (processed_frames + 3) // 4
        pbar = comfy.utils.ProgressBar(progress_total, node_id=unique_id)
        pbar.update_absolute(0)
        timings = {"RIFE": 0.0, "Upscale": 0.0, "Grain": 0.0, "Encoding": 0.0}
        groups = self._legacy_groups(images, group_size, upscale, upscale_method, upscale_by,
                                     do_interpolate, multiplier, use_dual_pass_rife, batching_mode,
                                     grain, grain_intensity, saturation_mix, pbar, timings)
        return self._save(groups, fps, audio_pass, tone_reference, encoding_crf, encoder_preset,
                          h264_profile, pbar, timings, started)

    def _save(self, groups, fps, audio_pass, tone_reference, encoding_crf, encoder_preset,
              h264_profile, pbar, timings, started, encoding_method=None):
        workflow_started = self._workflow_started
        reference_luma = self._read_tone_reference(tone_reference) if tone_reference is not None else None
        temp_dir = tempfile.TemporaryDirectory(prefix="lokken_video_")
        path = os.path.join(temp_dir.name, "video.mp4")
        batches = queue.Queue(maxsize=1)
        cancelled = threading.Event()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lokken-video")
        encoder = executor.submit(self._encode_video, path, fps, batches, cancelled, timings,
                                  encoding_crf, encoder_preset, h264_profile, reference_luma,
                                  encoding_method)

        def submit_batch(batch):
            while True:
                comfy.model_management.throw_exception_if_processing_interrupted()
                if encoder.done():
                    encoder.result()
                    raise RuntimeError("Lokken's video encoder stopped before receiving all frames.")
                try:
                    batches.put(batch, timeout=0.1)
                    return
                except queue.Full:
                    continue

        finished = False
        try:
            with closing(groups):
                for pixels in groups:
                    submit_batch(pixels)
                    del pixels
            submit_batch(None)
            tone_offset, encoder_info = encoder.result()
            pbar.update(1)
            finished = True
        finally:
            cancelled.set()
            executor.shutdown(wait=True)
            if not finished:
                temp_dir.cleanup()

        # ConcatenateVideo flattens VideoFromList and keeps only its file segments.
        segment = InputImpl.VideoFromFile(path)
        segment._lokken_temp_dir = temp_dir
        video = InputImpl.VideoFromList([segment], complete_audio=audio_pass, codec=Types.VideoCodec.H264)
        video._lokken_temp_dir = temp_dir
        finished_at = time.perf_counter()
        stats = "Node generation time: {:.2f}s\n{}\n\nTotal Elapsed Time: {}".format(
            finished_at - started,
            "\n".join("{}: {}".format(stage, "Off" if duration < 0.005 else "{:.2f}s".format(duration))
                      for stage, duration in timings.items()),
            "{:.2f}s".format(finished_at - workflow_started) if workflow_started is not None else "Unavailable")
        if encoding_method is not None:
            stats += f"\nEncoder: {encoder_info}"
        if reference_luma is not None:
            stats += f"\nJoin tone correction: {tone_offset:+d} luma levels"
        return (video, fps, stats)

    def _legacy_groups(self, images, group_size, upscale, upscale_method, upscale_by,
                       do_interpolate, interpolate_by, use_dual_pass_rife, batching_mode,
                       grain, grain_intensity, saturation_mix, pbar, timings):
        frame_count = len(images)
        rife = model = None
        frame_cache = [None]
        upscale_cache = [None]
        upscale_executor = None
        prepare_executor = None
        prepared = None
        group_frames = batch = pixels = None
        rife_events = None

        def prepare_group(start):
            started = time.perf_counter()
            source = images[max(0, start - 1):min(start + group_size, frame_count)].detach().cpu()
            result = self._upscale_group(
                source, upscale_method, upscale_by, upscale_executor, upscale_cache, start > 0)
            return result, time.perf_counter() - started

        try:
            if upscale:
                upscale_executor = ThreadPoolExecutor(
                    max_workers=min(self._UPSCALE_WORKERS, os.cpu_count() or 1, group_size),
                    thread_name_prefix="lokken-upscale")
            if do_interpolate:
                load_started = time.perf_counter()
                rife, model = self._open_rife(images, batching_mode == "low vram (16)")
                timings["RIFE"] += time.perf_counter() - load_started
                if rife.device.type == "cuda":
                    rife_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            if upscale and do_interpolate and group_size < frame_count:
                prepare_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lokken-prepare")
                prepared = prepare_executor.submit(prepare_group, 0)
            for chunk_index, start in enumerate(range(0, frame_count, group_size)):
                end = min(start + group_size, frame_count)
                source = images[max(0, start - 1):end]
                if upscale:
                    if prepared is not None:
                        source, duration = prepared.result()
                        prepared = None
                    else:
                        source, duration = prepare_group(start)
                    timings["Upscale"] += duration
                    pbar.update(end - start)
                    if prepare_executor is not None and end < frame_count:
                        prepared = prepare_executor.submit(prepare_group, end)
                if do_interpolate:
                    group_frames = self._interpolate_group(
                        source, int(interpolate_by), rife, model, use_dual_pass_rife, frame_cache, pbar,
                        chunk_index > 0)
                else:
                    group_frames = (source[index:index + 4]
                                    for index in range(int(chunk_index > 0), source.shape[0], 4))
                while True:
                    stage_started = time.perf_counter()
                    if rife_events is not None:
                        rife_events[0].record(torch.cuda.current_stream(rife.device))
                    try:
                        batch = next(group_frames)
                    except StopIteration:
                        break
                    if rife_events is not None:
                        rife_events[1].record(torch.cuda.current_stream(rife.device))
                    rife_elapsed = time.perf_counter() - stage_started if do_interpolate else 0.0
                    pixels = self._finish_group(batch, grain, grain_intensity, saturation_mix)
                    elapsed = time.perf_counter() - stage_started
                    if rife_events is not None:
                        rife_elapsed = max(rife_elapsed, rife_events[0].elapsed_time(rife_events[1]) / 1000)
                    if do_interpolate:
                        timings["RIFE"] += min(elapsed, rife_elapsed) if grain else elapsed
                    if grain:
                        timings["Grain"] += max(0.0, elapsed - rife_elapsed)
                        pbar.update(1)
                    yield pixels
                    batch = pixels = None
                group_frames = None
                del source
        finally:
            if prepare_executor is not None:
                prepare_executor.shutdown(wait=True, cancel_futures=True)
            prepared = None
            group_frames = batch = pixels = None
            if upscale_executor is not None:
                upscale_executor.shutdown(wait=True, cancel_futures=True)
            upscale_cache[0] = None
            frame_cache[0] = None
            model = None
            self._close_rife(rife)


class PostProcessingV2(PostProcessing):
    DESCRIPTION = (
        "Process video or image batches in small groups. Auto selects RTX or Lanczos upscaling, "
        "RTX or RIFE interpolation and NVENC or libx264 H.264 encoding independently. "
        "Set a multiplier to 1 to skip that effect and grain intensity to 0 to skip grain. "
        "Optional inputs supply audio and a previous segment for brightness matching."
    )
    _ENCODING_METHODS = ("Auto", "NVENC", "libx264")
    _RIFE = "rife_v4.25.safetensors"
    _RIFE_URL = "https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/" + _RIFE

    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        old = schema["required"]
        levels = ["LOW", "MEDIUM", "HIGH", "ULTRA"]
        schema["required"] = {
            "original_fps": ("FLOAT", {**old["original_fps"][1],
                "tooltip": "Frame rate before interpolation. A connected VIDEO supplies its own FPS."}),
            "upscale_method": (["Auto", "RTX", "Lanczos"], {
                "tooltip": "Auto uses NVIDIA VFX on supported RTX GPUs, otherwise CPU Lanczos. "
                           "For RTX, install ComfyUI Nvidia VFX Nodes in Manager and restart ComfyUI. "
                           "Both use the same output dimensions. Set upscale_by to 1.00 to skip either."}),
            "upscale_by": ("FLOAT", {"default": 1.3, "min": 1.0, "max": 4.0, "step": 0.01,
                "tooltip": "1.00 = OFF. Larger values scale each dimension and align it to 8 pixels."}),
            "rtx_quality": (levels + ["HIGHBITRATE_" + level for level in levels], {
                "default": "ULTRA", "tooltip": "RTX upscaling only. HIGHBITRATE presets are for clean sources."}),
            "rtx_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "RTX enhancement strength. To disable scaling, set upscale_by to 1.00."}),
            "framegen_method": (["Auto", "RTX", "RIFE"], {
                "tooltip": "Auto uses RTX FrameGen where supported, otherwise native RIFE. "
                           "For RTX, install ComfyUI Nvidia VFX Nodes in Manager and restart ComfyUI. "
                           "RIFE needs " + cls._RIFE + " in ComfyUI/models/frame_interpolation/. "
                           "No model is needed at 1x."}),
            "interpolate_by": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1,
                "tooltip": "1 = OFF. 2–8 multiply the input FPS. For example, 2 turns 24 FPS into 48 FPS."}),
            "rtx_framegen_quality": (["LOW", "MEDIUM", "HIGH"], {"default": "HIGH",
                "tooltip": "Quality of NVIDIA-generated intermediate frames. No effect on RIFE."}),
            "rtx_shot_detection": ("BOOLEAN", {"default": True,
                "tooltip": "Let RTX FrameGen detect cuts between shots. No effect on RIFE."}),
            "rtx_encoding": (["10-bit RGB", "8-bit RGB"], {
                "tooltip": "Precision between RTX effects. H.264 output remains 8-bit SDR."}),
            "grain_intensity": old["grain_intensity"],
            "saturation_mix": old["saturation_mix"],
            "compress": ("BOOLEAN", {**old["compress"][1],
                "tooltip": "Disable for lossless H.264 after conversion to 8-bit YUV 4:2:0. "
                           "Use Auto or libx264 with H.264 profile auto."}),
            "crf": ("INT", {**old["crf"][1],
                "display_name": "Encoding quality",
                "tooltip": "Lower values preserve more detail and usually produce larger files. "
                           "Enter a libx264 CRF value. NVENC automatically adds 8 for CQ, capped at 51.\n"
                           "CRF 16 ≈ CQ 24   •   CRF 18 ≈ CQ 26 (default)   •   CRF 20 ≈ CQ 28\n"
                           "These are approximate quality matches. For lossless, select Auto or libx264, "
                           "leave the H.264 profile on auto and set quality to 0 or disable compression."}),
            "encoder_preset": (list(cls._ENCODER_PRESETS), {
                "default": "medium", "display_name": "Encoding preset",
                "tooltip": "Faster presets favor speed. Slower ones favor compression efficiency. "
                           "libx264 uses the selected preset directly. NVENC maps ultrafast to P1, "
                           "superfast to P2, veryfast and faster to P3, fast and medium to P4, "
                           "slow to P5, slower to P6 and veryslow to P7."}),
            "h264_profile": old["h264_profile"],
        }
        # Append the widget and allow previously saved API prompts to omit it.
        schema["optional"]["encoding_method"] = (list(cls._ENCODING_METHODS), {
            "default": "Auto", "display_name": "Encoding method",
            "tooltip": "Auto tries NVIDIA NVENC for compressed H.264 and uses CPU libx264 if "
                       "NVENC cannot start. Lossless always uses libx264 in Auto. "
                       "Select NVENC to require hardware encoding or libx264 to force CPU encoding. "
                       "This setting is independent of RTX upscaling and frame generation."})
        return schema

    @staticmethod
    def _backends(device, upscale, framegen):
        nv = None
        capability = (0, 0)
        if (device.type == "cuda" and not torch.version.hip
                and {upscale, framegen}.intersection({"Auto", "RTX"})):
            capability = torch.cuda.get_device_capability(device)
            if capability >= (7, 5) and "GTX" not in torch.cuda.get_device_name(device):
                try:
                    import nvvfx as nv
                except (ImportError, OSError) as exc:
                    logging.info("Lokken: NVIDIA VFX unavailable (%s)", exc)

        def select(method, supported, alternative):
            if method == "Auto":
                return "RTX" if supported else alternative
            if method == "RTX" and not supported:
                raise RuntimeError(
                    f"RTX {'upscaling' if alternative == 'Lanczos' else 'FrameGen'} is unavailable. "
                    "Check GPU support, install or update 'ComfyUI Nvidia VFX Nodes' in ComfyUI Manager "
                    f"and restart ComfyUI. Or choose {alternative} or set this multiplier to 1.")
            return method

        upscale = select(upscale, hasattr(nv, "VideoSuperRes"), "Lanczos")
        framegen = select(framegen, capability >= (8, 9) and hasattr(nv, "VideoFrameGeneration"), "RIFE")
        return upscale, framegen, nv

    @classmethod
    def _rife_loader(cls):
        import folder_paths

        if not folder_paths.get_full_path("frame_interpolation", cls._RIFE):
            raise FileNotFoundError(
                f"RIFE frame generation needs {cls._RIFE}. Download {cls._RIFE_URL} "
                "to ComfyUI/models/frame_interpolation/ or set interpolate_by to 1 to disable FrameGen.")
        try:
            from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader
        except ImportError as exc:
            raise RuntimeError("Update ComfyUI for native RIFE support or set interpolate_by to 1.") from exc
        return FrameInterpolationModelLoader

    @classmethod
    def _load_rife(cls):
        return cls._rife_loader().execute(cls._RIFE)[0]

    @classmethod
    def VALIDATE_INPUTS(cls, upscale_method=None, upscale_by=None, framegen_method=None, interpolate_by=None):
        # ComfyUI skips its choice and range checks for named validation arguments.
        # Linked values arrive as None until execution.
        schema = cls.INPUT_TYPES()["required"]
        for key, value in (("upscale_method", upscale_method), ("upscale_by", upscale_by),
                           ("framegen_method", framegen_method), ("interpolate_by", interpolate_by)):
            if value is None:
                continue
            kind, options = schema[key]
            if isinstance(kind, list):
                if value not in kind:
                    return f"{key} must be one of {', '.join(kind)}."
            elif not options["min"] <= value <= options["max"]:
                return f"{key} must be between {options['min']} and {options['max']}."

        upscale = upscale_method if upscale_method and upscale_by is not None and upscale_by > 1 else "Off"
        framegen = framegen_method if framegen_method and interpolate_by is not None and interpolate_by > 1 else "Off"
        try:
            _, selected, _ = cls._backends(comfy.model_management.get_torch_device(), upscale, framegen)
            if selected == "RIFE":
                cls._rife_loader()  # Check availability without loading weights.
        except (FileNotFoundError, RuntimeError) as exc:
            return str(exc)
        return True

    @staticmethod
    def _rtx_input(image, device, ten_bit):
        rgb = image.to(device=device, dtype=torch.float32)
        if not ten_bit:
            return rgb.movedim(-1, 0).contiguous()
        r, g, b = rgb.clamp(0, 1).mul_(1023).round_().int().unbind(-1)
        return (r | (g << 10) | (b << 20) | (3 << 30)).view(torch.uint32).contiguous()

    @staticmethod
    def _rtx_rgb(frame):
        if frame.dtype != torch.uint32:
            return frame.movedim(0, -1)
        pixels = frame.view(torch.int32)
        return torch.stack([(pixels >> shift) & 1023 for shift in (0, 10, 20)], -1).float().div_(1023)

    @staticmethod
    def _rife_frames(frames, patcher, multiplier, height, width):
        from comfy.ldm.common_dit import pad_to_patch_size

        model = patcher.model
        device, dtype = patcher.load_device, patcher.model_dtype()
        memory = model.memory_used_forward((2, height, width, 3), dtype)
        comfy.model_management.load_models_gpu([patcher], memory_required=memory)
        previous = features = None
        align = model.pad_align
        # Match native RIFE's timestep batch for each pair. A smaller batch after
        # an OOM persists for this clip, independently of the four-frame encoder groups.
        batch = multiplier - 1
        steps = torch.tensor([i / multiplier for i in range(1, multiplier)],
                             dtype=dtype, device=device).view(-1, 1, 1, 1)
        for frame in frames:
            current = frame.movedim(-1, 0).unsqueeze(0).to(device=device, dtype=dtype)
            current = pad_to_patch_size(current, (align, align), padding_mode="reflect")
            next_features = model.extract_features(current)
            if previous is not None:
                times = steps.expand(-1, 1, *current.shape[-2:])
                offset = 0
                while offset < len(times):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    count = min(batch, len(times) - offset)
                    try:
                        mids = model(previous.expand(count, -1, -1, -1),
                                     current.expand(count, -1, -1, -1),
                                     timestep=times[offset:offset + count],
                                     cache={"img0": features, "img1": next_features})
                    except comfy.model_management.OOM_EXCEPTION:
                        if batch <= 1:
                            raise
                        batch = max(1, batch // 2)
                        comfy.model_management.soft_empty_cache()
                        continue
                    for i in range(count):
                        yield mids[i, :, :height, :width].movedim(0, -1).float().clamp_(0, 1)
                    del mids
                    offset += count
            yield frame.to(device)
            previous, features = current, next_features

    def _scaled_frames(self, images, size, upscale, sr, device, ten_bit, stream):
        if upscale == "Lanczos":
            with ThreadPoolExecutor(max_workers=min(self._UPSCALE_WORKERS, os.cpu_count() or 1, 4),
                                    thread_name_prefix="lokken-upscale") as pool:
                for start in range(0, len(images), 4):
                    yield from self._upscale_group(images[start:start + 4].cpu(), "lanczos", None,
                                                   pool, None, False, size=size)
            return
        for image in images:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if sr is None:
                yield image
            else:
                source = self._rtx_input(image, device, ten_bit)
                # The SDK reuses its output on the next run. Copy on the effect stream.
                yield torch.from_dlpack(sr.run(source, stream_ptr=stream).image).clone()

    def _rtx_frames(self, frames, fg, multiplier, from_sr, device, ten_bit, stream):
        previous = None
        for frame in frames:
            current = frame if from_sr else self._rtx_input(frame, device, ten_bit)
            if previous is not None:
                for step in range(1, multiplier):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    result = fg.run(previous, current, frame_index=step, stream_ptr=stream)
                    yield self._rtx_rgb(torch.from_dlpack(result.image).clone())
            # Preserve original endpoints when only interpolating.
            yield self._rtx_rgb(current) if from_sr else frame.to(device)
            previous = current

    def _groups(self, images, size, device, nv, upscale, framegen, multiplier, ten_bit,
                quality, strength, fg_quality, detect, intensity, saturation, pbar, timings):
        width, height = size
        sr = fg = stream = None
        with ExitStack() as stack:
            if "RTX" in (upscale, framegen):
                stack.enter_context(torch.cuda.device(device))
                index = torch.cuda.current_device()
                # Both SDKs load on the default stream. Keep runs and copies on it too.
                caller = torch.cuda.current_stream(device)
                cuda_stream = torch.cuda.default_stream(device)
                if caller != cuda_stream:
                    cuda_stream.wait_stream(caller)
                    stack.enter_context(torch.cuda.stream(cuda_stream))
                stream = cuda_stream.cuda_stream
                encoding = nv.ImageEncoding.RGB10A2 if ten_bit else nv.ImageEncoding.RGB8
                if upscale == "RTX":
                    sr = stack.enter_context(nv.VideoSuperRes(
                        device=index, image_encoding=encoding, quality=nv.QualityLevel[quality], strength=strength))
                    sr.output_width, sr.output_height = size
                    sr.load()
                if framegen == "RTX":
                    fg = stack.enter_context(nv.VideoFrameGeneration(
                        device=index, image_encoding=encoding, mode=nv.VideoFrameGeneration.Mode[fg_quality],
                        automatic_shot_change_detection_enabled=detect))
                    fg.input_width, fg.input_height = size
                    fg.frame_multiplier = multiplier
                    fg.load()
                stack.callback(cuda_stream.synchronize)

            scaled = stack.enter_context(closing(
                self._scaled_frames(images, size, upscale, sr, device, ten_bit, stream)))
            if fg is not None:
                frames = self._rtx_frames(scaled, fg, multiplier, sr is not None, device, ten_bit, stream)
            else:
                frames = (self._rtx_rgb(frame) for frame in scaled) if sr is not None else scaled
                if framegen == "RIFE":
                    frames = self._rife_frames(frames, self._load_rife(), multiplier, height, width)
            if frames is not scaled:
                stack.enter_context(closing(frames))

            while True:
                started = time.perf_counter()
                group = list(islice(frames, 4))
                if not group:
                    break
                batch = torch.stack(group)
                del group
                now = time.perf_counter()
                timings["Scaling and interpolation"] += now - started
                pixels = self._finish_group(batch, intensity > 0, intensity, saturation)
                timings["Finishing and transfer"] += time.perf_counter() - now
                pbar.update(len(batch))
                del batch
                yield pixels
                del pixels

    def process(self, images=None, original_fps=24.0, upscale_method="Auto", upscale_by=1.3,
                rtx_quality="ULTRA", rtx_strength=1.0, framegen_method="Auto", interpolate_by=1,
                rtx_framegen_quality="HIGH", rtx_shot_detection=True, rtx_encoding="10-bit RGB",
                grain_intensity=0.0, saturation_mix=0.25, compress=True, crf=18,
                encoder_preset="medium", h264_profile="auto", video=None, audio_pass=None,
                tone_reference=None, unique_id=None, encoding_method="Auto"):
        started = time.perf_counter()
        if not isinstance(interpolate_by, int) or not 1 <= interpolate_by <= 8:
            raise ValueError("FrameGen multiplier must be an integer from 1 (off) to 8.")
        if not 1.0 <= upscale_by <= 4.0:
            raise ValueError("Upscale factor must be 1.00 (off) to 4.00.")
        encoding_crf = crf if compress else 0
        if encoding_method not in self._ENCODING_METHODS:
            raise ValueError("Encoding method must be Auto, NVENC or libx264.")
        if encoding_method == "NVENC" and encoding_crf == 0:
            raise ValueError("For lossless encoding select Auto or libx264. "
                             "To use NVENC, enable compression and set Encoding quality above 0.")
        images, original_fps, audio_pass = self._source(
            images, video, original_fps, audio_pass, encoding_crf, h264_profile)
        multiplier = interpolate_by if len(images) > 1 else 1
        device = comfy.model_management.get_torch_device()
        upscale, framegen, nv = self._backends(device, upscale_method if upscale_by > 1 else "Off",
                                               framegen_method if multiplier > 1 else "Off")
        size = (images.shape[2], images.shape[1])
        if upscale != "Off":
            size = tuple(max(8, round(int(dim * upscale_by) / 8) * 8) for dim in size)

        fps = float(original_fps) * multiplier
        count = (len(images) - 1) * multiplier + 1
        summary = (f"Upscale: {upscale} {upscale_by:g}x | FrameGen: {framegen} {multiplier}x | "
                   f"Grain: {grain_intensity:g} | {size[0]}x{size[1]}, {count} frames at {fps:g} FPS")
        logging.info("Lokken V2: %s", summary)
        pbar = comfy.utils.ProgressBar(count + 1, node_id=unique_id)
        pbar.update_absolute(0)
        timings = {"Scaling and interpolation": 0.0, "Finishing and transfer": 0.0, "Encoding": 0.0}
        groups = self._groups(images[..., :3], size, device, nv, upscale, framegen, multiplier,
                              rtx_encoding == "10-bit RGB", rtx_quality, rtx_strength,
                              rtx_framegen_quality, rtx_shot_detection, grain_intensity,
                              saturation_mix, pbar, timings)
        output, fps, stats = self._save(groups, fps, audio_pass, tone_reference, encoding_crf,
                                        encoder_preset, h264_profile, pbar, timings, started,
                                        encoding_method)
        return output, fps, summary + "\n" + stats


if PromptServer.instance is not None:
    _send_sync = PromptServer.instance.send_sync

    def _track_workflow_time(event, data, sid=None):
        if event == "execution_start":
            PostProcessing._workflow_started = time.perf_counter()
        elif event in ("execution_success", "execution_error", "execution_interrupted"):
            PostProcessing._workflow_started = None
        return _send_sync(event, data, sid)

    PromptServer.instance.send_sync = _track_workflow_time
