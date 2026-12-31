## 2.3.0

Added **Lokken LTX Context Windows** for longer LTX audiovisual takes. Start overlapping windows sequentially, carry video and audio across joins, then refine jointly. Use one prompt or supply one conditioning per window.

For image-to-video, **persistent_i2v_reference** adjusts the starting image's influence in later windows from 0 to 1. The default is 1. The first window keeps its own starting strength. Text-only clips skip this guidance.

Requires ComfyUI's sequential context windows and LTX guide attention. Tested on ComfyUI 0.50.0 with LTX 2.5 AV.

## 2.2.0

Added **Lokken Smart VAE Decode**. Connect a latent and its VAE to get an image batch. The node automatically reduces tile seams on supported LTX diffusion VAEs using overlapping tiles, extra edge context and shared noise.

LTX Conv, H3, image VAEs, seamless wrapping and nonstandard device settings use ComfyUI's regular VAE Decode. Smart VAE Decode treats a missing seamless tiling option as disabled. If the optimized path runs out of GPU memory, the node warns and retries once through ComfyUI. The result can differ.

**Video Post Processing** and **Video Post Processing V2** now share filtered film grain that fades toward black and white. Both start at **0** intensity, which skips grain. Try **0.005–0.010** intensity with **0.25** saturation mix for subtle color or **0** mix for monochrome. Existing workflows keep their saved values and use the new texture when grain is enabled. File sizes can change.

No new dependencies. Existing workflows keep their current decoders.

## 2.1.1

**Lokken Power LoRA Loader** now merges compatible floating-point Conv1d, Conv2d and Conv3d weights in Auto while keeping quantized linear layers on bypass.

Auto and Bypass check alpha values and adapter precision. Auto stops if ComfyUI could skip a merge on a layer with child parameters. Errors identify damaged files, missing tensors and unsupported formats. The report shows bypass factor storage per row and across the stack. Merge keeps ComfyUI's native model-only behaviour.

## 2.1.0

Added **Lokken Power LoRA Loader**. Stack model LoRAs with individual strengths, toggles, search and reordering. Auto bypasses quantized linear weights and merges ordinary floating-point weights. Bypass keeps all supported LoRAs separate. Merge uses the native ComfyUI loader. Connect the report output for per-row details.

Auto also merges standard LoRA pairs into temporary copies of standalone 2D floating-point parameters such as modulation tables. Forced Bypass explains why these parameters need Auto. Both modes stop on unmatched or unsupported data. No new dependencies. Existing video nodes keep their settings.

## 2.0.1

Added **Video File Picker — Lokken** with manual path entry and optional VideoHelperSuite browsing and preview. The picker passes a path to the loader without copying the source file. Both processing nodes are unchanged.

## 2.0.0

Added **Video Post Processing V2 — Lokken**. Existing workflows keep the original node and its controls.

- Upscale with NVIDIA RTX or CPU Lanczos. Generate intermediate frames at 2×–8× with RTX or native ComfyUI RIFE 4.25.
- Process frames in small groups through film grain and encoding to limit additional memory use.
- Choose Auto, NVENC or libx264 for H.264. Auto tries hardware encoding first and uses libx264 if NVENC cannot start. Lossless uses libx264.
- Keep audio passthrough, automatic join tone matching and timing statistics. Both nodes now keep temporary segments available when ComfyUI joins videos.

No new mandatory dependencies. For RTX effects, install ComfyUI Nvidia VFX Nodes in Manager. For RIFE, see the [model download and setup](https://github.com/LordLocksley/ComfyUI-Lokken-VideoTools#optional-setup). Interpolation and grain are off by default in V2.

## 1.2.0

H.264 encoding now uses frame threading to improve MP4 startup and seeking in VLC with hardware decoding enabled. The fix applies to new exports using ComfyUI's Save Video.

## 1.1.0

Added optional automatic join tone matching. Connect the encoded previous segment to `tone_reference` and Lokken measures the brightness step at the join, then brightens or darkens the incoming segment during H.264 encoding.

- Preserves frame timing, chroma, and audio.
- Existing workflows keep their current encoding behavior when the new input is unused.
- No new dependencies.
