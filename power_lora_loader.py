# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""Model-only LoRA stack. ComfyUI owns key resolution and patch lifetime."""
import json
import math
import pickle

import torch
from safetensors import SafetensorError
from torch import nn
from torch.nn import functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.model_patcher
import comfy.sd
import comfy.utils
from comfy.quant_ops import QuantizedTensor
from comfy.weight_adapter import LoRAAdapter
import folder_paths


_RESIDUAL_BYTES = 64 * 1024 * 1024
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_NATIVE_HINT = (
    "For model-only files supported by ComfyUI, disable this row and use the native "
    "Load LoRA node for this file, or switch the entire stack to Merge. "
    "Both options may skip unmatched keys or lose precision when requantizing weights."
)


def _add_residual(x, out, down, up):
    # Split leading axes as necessary, including [batch, tokens, channels].
    # Avoid flattening a strided output into a copy that loses the update.
    if out.ndim > 1 and out.numel() * out.element_size() > _RESIDUAL_BYTES:
        per_item = out[0].numel() * out.element_size()
        if per_item > _RESIDUAL_BYTES:
            for i in range(len(out)):
                _add_residual(x[i], out[i], down, up)
        else:
            step = _RESIDUAL_BYTES // per_item
            for start in range(0, len(out), step):
                part = slice(start, start + step)
                _add_residual(x[part], out[part], down, up)
    else:
        out.add_(F.linear(F.linear(x, down), up))


class _Branch:
    def __init__(self, forward, factors):
        self.forward = forward
        self.factors = factors

    def __call__(self, *args, **kwargs):
        x = args[0] if args else kwargs.get("input", kwargs.get("x"))
        out = self.forward(*args, **kwargs)
        down, up = (comfy.model_management.cast_to_device(w, x.device, x.dtype)
                    for w in self.factors)
        if out.requires_grad:
            return out + F.linear(F.linear(x, down), up).to(out.dtype)
        _add_residual(x, out, down, up)
        return out


def _attach(model, groups):
    # One managed model for the entire stack. Only low-rank factors are joined.
    bank = nn.ModuleList()
    shared = 0
    for path in groups:
        rows = groups[path]
        if len(rows) == 1:
            down, up = rows[0]
        else:
            shared += 1
            down = torch.cat([a for a, _ in rows], dim=0)
            up = torch.cat([b for _, b in rows], dim=1)
            rows.clear()
        pair = nn.ParameterList(nn.Parameter(w, requires_grad=False) for w in (down, up))
        bank.append(pair)
        key = path + ".forward"
        model.add_object_patch(key, _Branch(model.get_model_object(key), pair))
        if hasattr(model.get_model_object(path), "comfy_force_forward"):
            model.add_object_patch(path + ".comfy_force_forward", True)

    managed = comfy.model_patcher.ModelPatcher(bank, model.load_device, model.offload_device)
    index = 0
    while model.get_additional_models_with_key(f"lokken_lora_{index}"):
        index += 1
    model.set_additional_models(f"lokken_lora_{index}", [managed])
    return shared


def _allocation_failed(exc):
    # CPU allocations can raise a plain RuntimeError from PyTorch's allocator.
    return (isinstance(exc, MemoryError) or comfy.model_management.is_oom(exc)
            or "can't allocate memory" in str(exc).lower())


def _read_adapter(path):
    try:
        return comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    except RuntimeError as exc:
        if _allocation_failed(exc):
            raise
        raise ValueError(f"Cannot read adapter. Check the file format and download. {exc}") from exc
    except (SafetensorError, EOFError, pickle.UnpicklingError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid or incomplete adapter file. Check the file size and download. {exc}") from exc


def _resolve(data, key_map):
    data = comfy.lora_convert.convert_lora(data)
    # ComfyUI calls .item() on alpha while resolving adapters.
    for name, value in data.items():
        if name.endswith(".alpha") and (value.numel() != 1 or value.is_complex()
                                        or not math.isfinite(value.item())):
            raise ValueError(f"{name} must contain one finite real number. Use a corrected "
                             "adapter. Merge can pass invalid scaling through to generation.")
    try:
        patches = comfy.lora.load_lora(data, key_map, log_missing=False)
    except KeyError as exc:
        raise ValueError(f"Missing adapter tensor {exc}. Check the download or obtain a complete "
                         "adapter. Merge cannot reconstruct missing tensors.") from exc
    # Native loading can ignore keys or overwrite two aliases of one target.
    # Account for the actual pair tensors and their optional alpha.
    used = set()
    scaled = set()
    for key, patch in patches.items():
        if not isinstance(key, str):
            raise ValueError(f"{key} targets a weight slice. Auto and Bypass require full targets. "
                             f"{_NATIVE_HINT}")
        if not isinstance(patch, LoRAAdapter):
            kind = patch[0] if isinstance(patch, tuple) else type(patch).__name__.removesuffix("Adapter")
            raise ValueError(f"{key} uses {kind}. Auto and Bypass require standard LoRA pairs. "
                             f"{_NATIVE_HINT}")
        up, down, alpha, mid, dora, reshape = patch.weights
        for extra, kind in ((dora, "DoRA"), (mid, "a LoCon middle tensor"), (reshape, "weight reshaping")):
            if extra is not None:
                raise ValueError(f"{key} uses {kind}, which Auto and Bypass cannot apply. {_NATIVE_HINT}")
        for side, tensor in (("up/B", up), ("down/A", down)):
            if isinstance(tensor, QuantizedTensor) or tensor.dtype not in _FLOATS:
                raise ValueError(f"{key} has unsupported {side} storage ({tensor.dtype}). "
                                 "Use an FP16, BF16 or FP32 adapter even on a quantized model. "
                                 "Merge may misinterpret the scaling of quantized LoRA factors.")
        used.update((id(up), id(down)))
        if alpha is not None:
            scaled.add(key)
    unused = []
    for name, value in data.items():
        if id(value) in used:
            continue
        target = key_map.get(name.removesuffix(".alpha"))
        if name.endswith(".alpha") and target in scaled:
            scaled.remove(target)
        else:
            unused.append(name)
    if unused:
        reason = ("Check the base model version and that each pair has both down/A and up/B. "
                  "Merge may silently skip unmatched weights.")
        if any(k.startswith(("text_encoder", "lora_te", "clip.")) for k in unused):
            reason = ("This file includes text-encoder weights. Disable this row and use ComfyUI's "
                      "Load LoRA (Model and CLIP) with MODEL and CLIP connected. "
                      "Merge here applies only the model portion.")
        elif unused[0].endswith((".lora_A.weight", ".lora_down.weight")):
            target = unused[0].rsplit(".", 2)[0]
            if target in key_map:
                reason = (f"Missing or mismatched up/B tensor for {target}. Use a complete adapter "
                          "for this model. Merge may skip the incomplete pair.")
        raise ValueError(f"{len(unused)} unmatched tensor(s), including {unused[0]}. {reason}")
    if not patches:
        raise ValueError("No matching model targets. Check the file and select a LoRA trained "
                         "for this model. Merge may load zero weights.")
    return patches


def _route(model, patches, mode, strength, groups, tables):
    merge = {}
    table_count = 0
    factor_bytes = 0
    dtype = model.model.get_dtype_inference()
    for key, patch in patches.items():
        path = key.removesuffix(".weight")
        layer = model.get_model_object(path) if path != key else None
        weight = layer.weight if layer is not None else model.get_model_object(key)
        up, down, alpha = patch.weights[:3]
        if layer is None and not isinstance(weight, nn.Parameter):
            raise ValueError(f"{key} is not a standalone model parameter. Check that the adapter "
                             "matches this checkpoint and model version.")
        conv = isinstance(layer, _CONVS)
        shape = tuple(weight.shape)
        if conv:
            # ComfyUI multiplies flattened factors. Only the down factor carries the kernel.
            expected = (layer.out_channels, layer.in_channels // layer.groups, *layer.kernel_size)
            valid = (shape == expected and up.shape[2:] in ((), (1,) * len(layer.kernel_size))
                     and down.shape[1:] in (shape[1:], (math.prod(shape[1:]),)))
        else:
            valid = up.ndim == down.ndim == 2 and len(shape) == 2 and down.shape[1] == shape[1]
            if layer is not None and (getattr(layer, "out_features", None),
                                      getattr(layer, "in_features", None)) != shape:
                raise ValueError(f"{key} is not a compatible full linear or convolutional target. "
                                 f"Check the model architecture. {_NATIVE_HINT}")
        if (not valid or up.ndim < 2 or down.ndim < 2 or not down.shape[0]
                or up.shape[1] != down.shape[0] or up.shape[0] != shape[0]):
            raise ValueError(f"{key} has incompatible LoRA dimensions. Expected target {shape} "
                             f"with matching rank. Got down/A {tuple(down.shape)}, up/B {tuple(up.shape)}. "
                             "Check the model architecture and version. Merge cannot fix a shape mismatch.")
        rank = down.shape[0]
        quantized = isinstance(weight, QuantizedTensor) or weight.dtype in _FP8
        if not quantized and weight.dtype not in _FLOATS:
            raise ValueError(f"{key} uses unsupported model weight storage ({weight.dtype}). "
                             f"Use a checkpoint with FP16, BF16 or FP32 weights. {_NATIVE_HINT}")
        if layer is None:
            if quantized:
                raise ValueError(f"{key} is a quantized standalone parameter with no linear forward "
                                 "pass to bypass. Use Auto with a checkpoint that stores this parameter "
                                 "in FP16, BF16 or FP32. Native Merge may skip it or requantize it.")
            if mode != "Auto":
                raise ValueError(f"Forced Bypass cannot apply {key}. The model reads this "
                                 "floating-point parameter directly, so there is no linear "
                                 "forward pass to add the LoRA to. Choose Auto to merge this "
                                 "parameter and keep quantized linear layers on bypass.")
            tables.setdefault(key, []).append((strength, patch, 1.0, None, None))
            table_count += 1
            continue
        if conv:
            if quantized:
                raise ValueError(f"{key} is a quantized convolution. Bypass requires a linear layer. "
                                 f"Use Auto with a floating-point convolution. {_NATIVE_HINT}")
            if mode != "Auto":
                raise ValueError(f"Forced Bypass requires linear layers. Choose Auto to merge the "
                                 f"floating-point convolution {key} and bypass quantized linear layers.")
        if mode == "Auto" and not quantized:
            # ComfyUI's load list skips parent weights when a child owns parameters.
            if any("." in name for name, _ in layer.named_parameters()):
                advice = ("Choose a model or adapter without this nested convolution." if conv else
                          "If this file targets only linear layers, disable this row and try it "
                          "in a separate Lokken loader set to Bypass. The model must call the layer's forward method.")
                raise ValueError(f"{key} has child parameters. ComfyUI can skip this weight even "
                                 f"in Merge mode. {advice}")
            merge[key] = patch
            continue
        if dtype not in _FLOATS:
            raise ValueError(f"Cannot run bypass for {key} with compute dtype {dtype}. "
                             f"Use FP16, BF16 or FP32 model compute precision. {_NATIVE_HINT}")
        scale = strength if alpha is None else strength * (float(alpha) / rank)
        pair = down.to(dtype), (up.float() * scale).to(dtype)
        groups.setdefault(path, []).append(pair)
        factor_bytes += sum(t.numel() * t.element_size() for t in pair)
    accepted = model.add_patches(merge, strength) if merge else []
    if len(accepted) != len(merge):
        missing = next((key for key in merge if key not in accepted), "unknown target")
        raise ValueError(f"ComfyUI accepted {len(accepted)} of {len(merge)} floating-point targets. "
                         f"Check {missing} against the checkpoint. Merge may skip rejected targets.")
    return len(merge) + table_count, factor_bytes


def _attach_tables(model, tables):
    # Native weight loading skips direct parameters on modules with children.
    # Apply all rows to one private copy and let the patcher restore the original.
    for key, patches in tables.items():
        weight = model.get_model_object(key)
        work = weight.detach().to(dtype=torch.float32, copy=True)
        merged = comfy.lora.calculate_weight(patches, work, key)
        model.add_object_patch(key, nn.Parameter(merged.to(weight.dtype), requires_grad=False))


class PowerLoraLoader:
    CATEGORY = "Lokken/Video"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("MODEL", "report")
    DESCRIPTION = ("Auto merges floating-point linear layers, convolutions and 2D parameters "
                   "and bypasses quantized linear layers. Bypass requires linear targets. "
                   "Merge uses ComfyUI's model-only loader for the entire stack and may "
                   "skip unmatched keys or requantize weights.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "application_mode": (["Auto", "Merge", "Bypass"], {"default": "Auto"}),
            "stack": ("LOKKEN_LORA_STACK", {"default": "[]"}),
        }}

    def apply(self, model, application_mode, stack):
        rows = json.loads(stack)
        if not isinstance(rows, list):
            raise ValueError("Expected a list of LoRA rows.")
        lines = [f"Lokken Power LoRA Loader — {application_mode}"]
        groups = {}
        tables = {}
        factor_bytes = 0
        key_map = None
        active = 0
        for index, row in enumerate(rows, 1):
            if not row["on"]:
                continue
            name = row["lora"]
            try:
                strength = float(row["strength"])
                if not math.isfinite(strength):
                    raise ValueError("Strength must be finite.")
                if strength == 0:
                    continue
                path = folder_paths.get_full_path_or_raise("loras", name)
                data, metadata = _read_adapter(path)
                if application_mode == "Merge":
                    before = sum(map(len, model.patches.values()))
                    model, _ = comfy.sd.load_lora_for_models(
                        model, None, data, strength, 0, lora_metadata=metadata)
                    merged = sum(map(len, model.patches.values())) - before
                    detail = f"{merged} native weight patches"
                else:
                    if key_map is None:
                        model = model.clone()
                        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
                    patches = _resolve(data, key_map)
                    merged, size = _route(model, patches, application_mode, strength, groups, tables)
                    factor_bytes += size
                    detail = (f"{len(patches)} matched, {merged} merged, {len(patches)-merged} bypassed, "
                              f"{size / 2**20:.2f} MiB in bypass factors")
                    del patches
                del data
            except (KeyError, ValueError, AttributeError, OSError, TypeError) as exc:
                raise ValueError(f"LoRA row {index} ({name}): {exc}") from exc
            except (RuntimeError, MemoryError) as exc:
                if _allocation_failed(exc):
                    exc.args = (f"Out of memory loading LoRA row {index} ({name}). "
                                f"Disable one or more rows and retry. {exc}",)
                raise
            lines.append(f"{name} @ {strength:g} — {detail}")
            active += 1
        try:
            _attach_tables(model, tables)
            if groups:
                shared = _attach(model, groups)
        except (RuntimeError, MemoryError) as exc:
            if _allocation_failed(exc):
                exc.args = (f"Out of memory building the LoRA stack with {factor_bytes / 2**20:.2f} "
                            f"MiB in bypass factors. Disable one or more rows and retry. {exc}",)
            raise
        if groups:
            lines.append(f"{len(groups)} runtime branches ({shared} shared), "
                         f"{factor_bytes / 2**20:.2f} MiB total bypass factors (not peak VRAM)")
        lines.append(f"{active} active, {len(rows)-active} inactive")
        return model, "\n".join(lines)
