# ComfyUI Lokken VideoTools

**[Lokken LTX Context Windows](#lokken-ltx-context-windows)** (2.3.0) generates
a continuous LTX video with sound in overlapping segments. Use a single
prompt or direct each segment separately.

**[Lokken Smart VAE Decode](#lokken-smart-vae-decode)** (2.2.0) reduces tile seams
on supported LTX diffusion VAEs. Other inputs use ComfyUI's regular VAE Decode.

**[Lokken Power LoRA Loader](#lokken-power-lora-loader)** (2.1.1) stacks
LoRAs on a diffusion model. It runs independently of the video nodes and
requires only ComfyUI and its existing dependencies.

**Video Post Processing V2 — Lokken** takes a video or image batch through
upscaling, frame interpolation, film grain and H.264 encoding. Each effect is
optional. V2 can use NVIDIA hardware or run without NVIDIA components.

Existing workflows keep **Video Post Processing — Lokken** and its saved
settings. You can use both processing nodes in the same installation.

**Video File Picker — Lokken** (2.0.1) sends a local video path to a loader.
It works independently of the processing nodes.

## Quick start

1. In ComfyUI Manager, install or update [Lokken VideoTools](https://registry.comfy.org/nodes/lokken-videotools)
   to **2.3.0 or newer** for LTX Context Windows. Restart ComfyUI and search
   for **Lokken**.
2. To decode a video or image, connect the latent and VAE to **Lokken
   Smart VAE Decode**. Send its `IMAGE` output to your usual image or
   video processing node.
3. For **Video Post Processing V2**, connect `images` and set `original_fps`
   (default 24), or connect `video`
   to use its frames, FPS and audio. If both are connected, the video wins.
   An optional `audio_pass` replaces the soundtrack.
4. Connect the `VIDEO` output to ComfyUI's **Save Video**. V2 also returns
   the output FPS and a text summary of methods and timings.

By default, V2 upscales **1.3×** and uses the **medium** preset at
quality **18**. Frame generation and grain are off. For encoding alone, set
`upscale_by` to **1.00** too.

For a manual Git installation, run this from `ComfyUI/custom_nodes/` and
restart ComfyUI. Choose one installation method to avoid duplicate nodes.

```sh
git clone https://github.com/LordLocksley/ComfyUI-Lokken-VideoTools.git
```

## Lokken LTX Context Windows

Use this node with LTX audio and video packed by **LTXV Concat AV Latent**.
Feed each pass from a model without another context handler. Match the window
length and overlap in both passes. At 24 fps, a 361-frame window with 40 frames
of overlap gives three windows in a 1,017-frame take. With 5 sequential steps
and a 16-frame carry, the first pass starts each window using the previous
window's last 16 video frames and the shared audio. The remaining steps blend
overlapping predictions. Use 0 sequential steps for joint refinement.

Use a current ComfyUI build with native LTX guide attention. ComfyUI 0.48.0
introduced the required sequential window interface. The tested combination
is ComfyUI 0.50.0 with LTX 2.5 AV. Connect the
patched model to the guider. With **split_conds_to_windows** enabled, supply
one prompt for the whole clip or one conditioning per window in order.
Other counts use ComfyUI's time regions. Use a length of 8n + 1 frames
and an overlap in multiples of 8. Sequential carry must fit within the
overlap. For zero overlap, select joint sampling and Pyramid.

### Keeping a consistent appearance

For image-to-video, use **LTXV Img to Video Inplace** on frame zero only.
The first window keeps the starting strength chosen for that pass.
**persistent_i2v_reference** controls reuse in later windows during both
sequential and joint sampling. The Long workflow shares one slider across
both passes.

| Strength | Effect in later windows |
| --- | --- |
| 0.00 | Skip the extra image. Previous-window carry and overlap still work. |
| 0.01–0.99 | Weight attention between the video and the clean image. Try lowering this if the opening pose keeps returning. |
| 1.00 (default) | Give the image full attention to help preserve appearance. |

The slider weights attention before normalization. At 0.50 the visible
effect may be more or less than halfway between the endpoints. Intermediate
settings use masked attention and can take longer. The image occupies one
extra latent position before local time zero and adds no output frames.
Audio keeps its original timing. Older boolean values map to 0 or 1.

Single windows, text-only input and masks other than a uniformly conditioned
first frame with all later frames unmasked skip the reference. Appended
guide frames are unsupported during sequential sampling. Use joint sampling
for those guides. Windowing limits the context per model call. Decoding,
audio and export still need memory for the full clip.

## Lokken Smart VAE Decode

Connect the video or image latent to `samples` and the matching VAE to
`vae`. The output is an `IMAGE` batch. Keep audio on its own decoder.
You can replace VAE Decode or VAE Decode (Tiled) without entering tile
sizes. The node chooses the decoding path automatically.

- **LTX diffusion** uses overlapping rectangular tiles, extra context around
  their edges and consistent noise across joins. The console logs the tile
  dimensions. This path was tested with the LTX 2.5 one-step diffusion VAE
  on CUDA in BF16, one video per batch, with standard CPU FP32 output.
  Selection uses the loaded decoder and latent shape, so renaming a file
  has no effect. The goal is more consistent detail across joins.
  Detail at joins can differ from VAE Decode (Tiled).
- **Native** passes the inputs to ComfyUI VAE Decode. This preserves the
  decoder's own memory handling for LTX Conv, H3, image VAEs, other models
  and unsupported configurations such as seamless wrapping.

For LTX 2.5, choose the diffusion video VAE for high quality or the
convolutional video VAE for a faster decode. Both use the same node.
Changing the decoder can change fine details even with a fixed seed.

### Memory at high resolutions

The optimized diffusion path keeps the full RGB frame batch in system RAM.
Allow 12 bytes per pixel per frame for that FP32 output alone. A 361-frame
clip needs about **4.2 GiB** at 1344 × 768 and **33.7 GiB** at 3840 × 2176.
These are the dimensions before post-processing. Weights, intermediate
buffers and later processing need additional memory.

Tiles limit the work per decoder call. The shared noise buffer still spans
the full frame width and height for one window of frames in VRAM. If system
RAM is tight, reduce duration or decode resolution. You can upscale later
in Video Post Processing V2.

If the optimized path runs out of GPU memory, the node logs a warning and
tries native decoding once. The result can look different. ComfyUI handles
any further memory recovery. Use the regular VAE Decode node directly when
you want native output on every run.

## Lokken Power LoRA Loader

Connect the diffusion loader's `MODEL` to this node and use its `MODEL`
output for sampling. Leave the text encoder on its own path. Select
**+ Add LoRA** to search by folder or filename. Click a filename to
replace it, use the arrows to reorder rows and **×** to remove a row.
The top checkbox switches all rows together. Negative strengths reverse
the contribution. Disabled and zero-strength rows do not load a file.
An empty stack passes the model through unchanged.

| Mode | How the node applies each active row |
| --- | --- |
| **Auto** (default) | Merge FP32, FP16 and BF16 linear layers, convolutions and compatible standalone 2D parameters. Bypass quantized and FP8 linear weights. |
| **Merge** | Use ComfyUI's standard model loader in row order, including its handling of unmatched keys and other adapter formats. Quantized weights may be requantized. |
| **Bypass** | Run the low-rank contribution alongside each supported linear layer, keeping the underlying weights unchanged. |

Auto and Bypass accept standard model-only LoRA pairs in FP16, BF16 or
FP32. Optional alpha must be one finite real number. Quantized checkpoints
still need floating-point adapters.

Auto uses ComfyUI's native merge for Conv1d, Conv2d and Conv3d. The down
factor carries the full kernel, optionally flattened. The up factor must
be a matrix or a pointwise kernel. Auto rejects quantized convolutions
and stops before a native merge if a layer has child parameters that
could cause ComfyUI to skip its weight. Forced Bypass requires linear layers.

Some models read parameters such as scale and shift tables directly. These
have no linear forward pass for Bypass to hook, so forced Bypass stops the
stack. Auto applies the LoRA to a temporary copy of each floating-point
table and restores the original on unload. This costs extra memory for
the copies. Both modes reject quantized standalone parameters.

Auto and Bypass stop on unmatched keys, text-encoder tensors, partial weight
slices, DoRA, LoHa, LoKr and direct replacements. Choose Merge for other
formats supported by ComfyUI. Merge can ignore unmatched keys and does
not perform Auto's adapter checks. For adapters that also modify the text
encoder, use a compatible loader with both MODEL and CLIP connections.

Connect **report** to a text display to see how each file was routed.
Bypass factor sizes are shown per row and for the combined stack. These
figures exclude the base model, table copies and temporary allocations.
The counts describe registered patches and branches. A model that calls
a custom kernel directly may skip a module's forward method. The node uses
ComfyUI's force-forward flag where available. Validate the effect on the
intended model, especially with third-party optimizations.

Branches on the same target share one pair of concatenated factors.
Strength and alpha/rank (1 without alpha) scale the up matrix in FP32 before
storage in inference precision. Results can round differently from separate
branches. ComfyUI manages the factor bank. Inference splits large residuals
by token with a 64 MiB target per temporary output. This does not cap total
VRAM. Bypass can increase sampling time and memory use.

For API prompts, `stack` is a JSON string containing an ordered list, for
example `[{"on":true,"lora":"example.safetensors","strength":0.75}]`.

## Video file picker

Connect **path** to a loader that accepts a filename, such as **Load Video
(Path)** from VideoHelperSuite. Paste a path on the ComfyUI server or use
**Browse**. To switch drives, enter a folder such as `G:/` and click **Go**.
Double-click a file to select it. No copy is uploaded.

**Browse** and **Preview** use [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
and respect its folder access settings. Preview uses FFmpeg and starts off
each time the workflow opens. Only the path is saved. Clear it before sharing
a workflow if it contains private information. Manual entry works without VHS.

## Optional setup

V2 uses the PyTorch, NumPy and PyAV packages supplied with ComfyUI. The
default settings require no additional models. **Auto** chooses upscaling,
interpolation and encoding independently. Check the console or the `stats`
output to see which methods ran.

| Feature | Auto preference | Alternative |
| --- | --- | --- |
| Upscaling | RTX Super Resolution on supported RTX hardware with NVIDIA VFX | CPU Lanczos |
| Frame generation at 2×–8× | RTX Frame Generation on supported RTX 40 series or newer with NVIDIA VFX | Native RIFE 4.25, requires the model below |
| Compressed H.264 | NVENC when available through PyAV and the NVIDIA driver | CPU libx264 |

**RTX effects.** Install [ComfyUI Nvidia VFX Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes)
in Manager and restart ComfyUI. This supplies the `nvidia-vfx` library.
If RTX effects already work, skip this step. Lokken calls the library
directly, so you don't need separate RTX nodes in the graph. NVENC works
independently of this library.

**RIFE interpolation.** Download [rife_v4.25.safetensors](https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.25.safetensors)
(about 23 MB) into `ComfyUI/models/frame_interpolation/` and restart ComfyUI.
Use this exact filename. V2 uses ComfyUI's native loader. You can skip the
download if you use RTX interpolation or keep `interpolate_by` at **1**.

**Without NVIDIA hardware**, choose Lanczos, RIFE if needed and libx264.
AMD/ROCm support has yet to be verified on hardware.

## V2 controls

| Setting | How to use it |
| --- | --- |
| `upscale_method`, `upscale_by` | Choose Auto, RTX or Lanczos. **1.00** disables scaling. Both methods align scaled dimensions to multiples of 8, up to 4×. |
| `rtx_quality`, `rtx_strength` | Choose an RTX upscaling preset from LOW to ULTRA. The HIGHBITRATE variants target clean sources. Strength controls enhancement. Use the scale multiplier to turn the effect off. |
| `framegen_method`, `interpolate_by` | Choose Auto, RTX or RIFE. **1** disables interpolation. **2** turns 24 FPS into 48 FPS. With multiple frames, V2 inserts frames between consecutive inputs and preserves both endpoints. |
| `rtx_framegen_quality`, `rtx_shot_detection` | Set RTX interpolation quality and let RTX detect scene cuts. These settings have no effect on RIFE. |
| `rtx_encoding` | Choose 8-bit or 10-bit RGB between RTX effects. H.264 output remains 8-bit SDR. |
| `grain_intensity`, `saturation_mix` | **0** intensity skips grain. Try **0.005–0.010** intensity with **0.25** saturation mix for subtle color grain. Set the mix to **0** for monochrome grain. |
| `tone_reference` | Connect an encoded previous segment for automatic brightness matching. Leave it empty for a deliberate lighting change. |

### Film grain and compression

Both processors add fresh grain to each frame after scaling and interpolation, before
H.264 encoding. Starting in 2.2.0, a 9-tap filter spreads the texture across
neighboring pixels so more of it can survive compression. Grain is strongest
in the midtones and fades toward black and white.

Both nodes start at **0** intensity and skip grain entirely. To add grain,
try **0.005–0.010** intensity with the default **0.25** saturation mix.
Raise the mix to **0.50** for more color, or use **0** for monochrome.
Both nodes adjust the noise strength as you change the mix to keep the expected
brightness variation consistent.

Existing workflows use the new grain automatically. Saved settings stay in
place, but texture and file size can change when grain is enabled. The original
node's **Film Grain** switch lets you disable grain without losing your chosen
intensity. Leave the switch on to adjust the strength.

Compare short exports with grain off and on using the same source and
encoder. Check normal playback size first, then inspect fine detail at 100%.

NVENC and libx264 can retain different amounts of grain at the same
**Encoding quality** setting. Lowering the number can increase file size
substantially for little visible change. To compare with the original
Lokken processor's encoding, select **libx264**, match its preset and CRF
and use the same grain settings on both nodes.

### H.264 settings

- **Encoding method** defaults to Auto. If NVENC cannot start, Auto logs
  the reason and uses libx264. Explicit NVENC reports an error instead.
  Errors after encoding starts stop the export.
- **Encoding quality** (`crf`) controls the quality and file size tradeoff.
  Lower values usually preserve more detail and produce larger files.
  libx264 uses the value directly. NVENC adds 8 for CQ, capped at 51.
  CRF 16, 18 and 20 map to CQ 24, 26 and 28. These are approximate matches.
- **Encoding preset** controls speed versus compression efficiency. libx264
  uses the selected name directly. NVENC uses the corresponding tier below.
- **H.264 profile** defaults to `auto`. Choose `baseline`, `main` or `high`
  only for a specific playback requirement.
- **Lossless** requires Auto or libx264 and profile `auto`. Disable
  `compress` or set quality to **0**. This preserves the frames after
  conversion to 8-bit YUV 4:2:0. RGB conversion and chroma subsampling
  still happen.

| Preset | ultrafast | superfast | veryfast | faster | fast | medium | slow | slower | veryslow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NVENC | P1 | P2 | P3 | P3 | P4 | P4 | P5 | P6 | P7 |

## Joining clips and memory use

For a join, feed the previous encoded `VIDEO` into the next node's
`tone_reference`. The node samples up to eight frames on each side and
uses stable areas to estimate a brightness correction for the incoming
segment. It preserves chroma and timing. Use **Concatenate Video** to join
the segments. Match the encoder, FPS, dimensions, quality, preset and
profile across segments to help ComfyUI avoid a second encode.

V2 processes consecutive frames in small groups, so it avoids storing
an entire upscaled or interpolated batch. Input frames can still occupy
substantial RAM. A `VIDEO` input is decoded before processing. Temporary
encoded segments stay on disk while their video objects are held, including
by ComfyUI's cache. Encoding overlaps processing, so stage timings can add
up to more than the elapsed time.

## Older workflows and troubleshooting

- **Missing V2 node.** Check the installed version, restart ComfyUI and
  reload the workflow. The new ID is `LokkenVideoPostProcessingV2`.
- **RTX unavailable.** Check the [NVIDIA setup requirements](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes#requirements)
  and restart after installation. Choose Lanczos or RIFE to bypass RTX.
- **RIFE model missing.** Check the exact file and folder above. Auto can
  select RIFE when RTX interpolation is unavailable. Set the multiplier to
  1 to skip interpolation. Update ComfyUI if its native RIFE loader is missing.
- **Original node.** `LokkenVideoPostProcessing` keeps Lanczos, libx264,
  separate effect toggles and selectable batch sizes. Its optional
  interpolation uses [Fill Nodes](https://github.com/filliptm/ComfyUI_Fill-Nodes)
  and `rife49`, including the dual-pass option. V2 does not require Fill Nodes.
  Elvax workflows still use their original Elvax node.

See the [changelog](CHANGELOG.md), [development checks](https://github.com/LordLocksley/ComfyUI-Lokken-VideoTools/blob/main/tests/README.md)
and [publishing instructions](PUBLISHING.md). The inherited workflow timer
forwards events through a local `PromptServer.send_sync` wrapper.

## Attribution and license

The original backend and frontend derive from **Elvax Nodes**, maintained by
[younestft](https://github.com/younestft/Elvax-nodes), and its contributors.
Our H.264 preset/profile controls are also available in the
[upstream pull request](https://github.com/younestft/Elvax-nodes/pull/1).

The inherited grain routine is credited to **Fast Film Grain by Jean Thompson
(VRGameDevGirl)**. It is covered here by the historical AGPLv3 source grant
identified in [NOTICE.md](NOTICE.md).

The Elvax-derived code and Lokken additions use **GPL-3.0-or-later**. The
grain-derived portion uses **AGPL-3.0-only**. The shared routine retains the inherited color
mixing method and adds spatial filtering and brightness weighting.
See [NOTICE.md](NOTICE.md) for the combined terms, dated changes and credits.
Both [GPLv3](LICENSE) and [AGPLv3](LICENSE-AGPL-3.0.txt) are included.
External libraries and model weights retain their own licenses.
