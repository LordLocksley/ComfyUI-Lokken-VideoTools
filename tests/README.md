# CPU checks

`test_ltx_context_windows.py` uses synthetic packed audiovisual latents with
ComfyUI's sampler. It checks window geometry, prompt routing, native joint
parity, sequential carry, separate audio and video guidance, persistent
reference weights and masks, LoRA coexistence and cleanup after cancellation.
It needs ComfyUI with sequential context windows and LTX guide attention.
These fixtures check data flow and numerical behavior. Inspect actual renders
separately for continuity, appearance and audio.

`test_smart_vae_decode.py` checks registration, prompt validation, native
delegation, video batch order, tile layouts, overlap blending, interruption
and a simulated out-of-memory retry. It covers older VAEs without the
seamless tiling attribute, wrapping on either axis and nonstandard device
values. It compares single-tile and multi-tile output using a synthetic
decoder and shared noise. It needs a
ComfyUI build with the LTX diffusion decoder classes for the test fixtures.

`test_power_lora_loader.py` creates tiny synthetic LoRAs and models. It checks
native merge parity, floating-point convolutions alongside quantized linear
layers, table restoration, combined branches, slicing, reloading, factor
memory reporting, invalid adapters, simulated allocation errors and the
fused activation path. The quantized fixtures use
the ComfyUI and Comfy Kitchen layouts for W3–W6, INT8 and FP8. No downloaded
model or adapter files are used.

`test_post_processing.py` exercises pack registration, encoder defaults and
profiles, batching, grain input preservation, optional upscaling/interpolation,
segment stitching with audio and workflow timing event forwarding. Film grain
checks cover the 9-tap filter, monochrome and color output, black and white
protection, fresh grain per frame, a partial final batch and identical seeded
libx264 output across both processors with matched inputs. RIFE is
replaced by a small deterministic stand-in. The V2 check simulates a memory
limit and verifies frame order after reducing the RIFE batch. The encoder
tests simulate missing NVENC support and driver errors, check that Auto
can fall back only at startup and compare libx264 packets. No model is
downloaded or loaded. Testing hardware encoding requires a separate GPU run.

Set `COMFYUI_PATH` to the ComfyUI source directory and run each test file with
ComfyUI's Python interpreter. For Windows portable, from the pack directory:

```powershell
$env:COMFYUI_PATH = (Resolve-Path '..\..').Path
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_post_processing.py'
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_power_lora_loader.py'
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_smart_vae_decode.py'
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_ltx_context_windows.py'
```

The launcher enables ComfyUI argument parsing so `--cpu` takes effect before
device selection. The checks run in a separate
process and do not connect to, restart or queue work in a running ComfyUI server.
They do not establish GPU performance, actual RIFE quality or live frontend loading.

For GPU comparisons, compare the pre-grain frames directly. Native RIFE and
standalone Lanczos can return planar RGB, while V2 groups contiguous RGB.
When testing exact seeded grain, use the same frame groups and random state.
Both processors default to zero intensity and skip grain at zero.
