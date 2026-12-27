# CPU checks

`test_power_lora_loader.py` creates tiny synthetic LoRAs and models. It checks
native merge parity, floating-point convolutions alongside quantized linear
layers, table restoration, combined branches, slicing, reloading, factor
memory reporting, invalid adapters, simulated allocation errors and the
fused activation path. The quantized fixtures use
the ComfyUI and Comfy Kitchen layouts for W3–W6, INT8 and FP8. No downloaded
model or adapter files are used.

`test_post_processing.py` exercises pack registration, encoder defaults and
profiles, batching, grain input preservation, optional upscaling/interpolation,
segment stitching with audio and workflow timing event forwarding. RIFE is
replaced by a small deterministic stand-in. The V2 check simulates a memory
limit and verifies frame order after reducing the RIFE batch. The encoder
tests simulate missing NVENC support and driver errors, check that Auto
can fall back only at startup and compare libx264 packets. No model is
downloaded or loaded. Testing hardware encoding requires a separate GPU run.

Set `COMFYUI_PATH` to the ComfyUI source directory and run the test file with
ComfyUI's Python interpreter. For Windows portable, from the pack directory:

```powershell
$env:COMFYUI_PATH = (Resolve-Path '..\..').Path
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_post_processing.py'
& '..\..\..\python_embeded\python.exe' -s '.\tests\test_power_lora_loader.py'
```

The launcher enables ComfyUI argument parsing so `--cpu` takes effect before
device selection. The checks run in a separate
process and do not connect to, restart or queue work in a running ComfyUI server.
They do not establish GPU performance, actual RIFE quality or live frontend loading.

For GPU comparisons, compare the pre-grain frames directly. Native RIFE and
standalone Lanczos can return planar RGB, while V2 groups contiguous RGB.
When testing exact seeded grain, give both paths the same tensor layout and
random state. Otherwise the same random draws can land on different pixels,
producing a different grain pattern and H.264 packets. Grain is off by default.
