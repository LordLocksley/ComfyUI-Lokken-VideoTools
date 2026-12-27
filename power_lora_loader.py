# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""Model-only LoRA stack. ComfyUI owns key resolution and patch lifetime."""
import json
import math

import torch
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
    for path in groups:
        rows = groups[path]
        if len(rows) == 1:
            down, up = rows[0]
        else:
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
    return sum(p.numel() * p.element_size() for p in bank.parameters())


def _resolve(data, key_map):
    data = comfy.lora_convert.convert_lora(data)
    patches = comfy.lora.load_lora(data, key_map, log_missing=False)
    # Native loading can ignore keys or overwrite two aliases of one target.
    # Account for the actual pair tensors and their optional alpha.
    used = set()
    scaled = set()
    for key, patch in patches.items():
        if not isinstance(key, str) or not isinstance(patch, LoRAAdapter):
            raise ValueError(f"{key} needs a full target and a standard LoRA pair. "
                             "Choose Merge for native adapter handling.")
        up, down, alpha, mid, dora, reshape = patch.weights
        if (up.ndim != 2 or down.ndim != 2 or mid is not None
                or dora is not None or reshape is not None):
            raise ValueError(f"{key} needs a nonstandard adapter. Try Merge.")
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
        raise ValueError(f"{len(unused)} unmatched tensor(s), including {unused[0]}. "
                         "Check the model and LoRA or choose Merge for native handling.")
    if not patches:
        raise ValueError("No matching model targets.")
    return patches


def _route(model, patches, mode, strength, groups, tables):
    merge = {}
    table_count = 0
    dtype = model.model.get_dtype_inference()
    for key, patch in patches.items():
        path = key.removesuffix(".weight")
        layer = model.get_model_object(path) if path != key else None
        weight = layer.weight if layer is not None else model.get_model_object(key)
        up, down, alpha = patch.weights[:3]
        rank = down.shape[0]
        shape = (up.shape[0], down.shape[1])
        if layer is None and not isinstance(weight, nn.Parameter):
            raise ValueError(f"{key} is not a standalone model parameter. Check the LoRA and model.")
        if not rank or rank != up.shape[1] or tuple(weight.shape) != shape:
            raise ValueError(f"{key} has incompatible LoRA dimensions. Check the LoRA and model.")
        if layer is not None and (not hasattr(layer, "in_features") or not hasattr(layer, "out_features")
                                  or shape != (layer.out_features, layer.in_features)):
            raise ValueError(f"{key} is not a compatible full linear target.")
        quantized = isinstance(weight, QuantizedTensor) or weight.dtype in _FP8
        if not quantized and weight.dtype not in _FLOATS:
            raise ValueError(f"Unknown weight format on {key}. Try Merge.")
        if layer is None:
            if quantized:
                raise ValueError(f"{key} is a quantized standalone parameter. It has no linear "
                                 "forward pass to bypass and Auto cannot merge quantized parameters.")
            if mode != "Auto":
                raise ValueError(f"Forced Bypass cannot apply {key}. The model reads this "
                                 "floating-point parameter directly, so there is no linear "
                                 "forward pass to add the LoRA to. Choose Auto to merge this "
                                 "parameter and keep quantized linear layers on bypass.")
            tables.setdefault(key, []).append((strength, patch, 1.0, None, None))
            table_count += 1
            continue
        if mode == "Auto" and not quantized:
            merge[key] = patch
            continue
        if dtype not in _FLOATS:
            raise ValueError(f"Unsupported branch compute dtype {dtype} on {key}.")
        scale = strength if alpha is None else strength * (float(alpha) / rank)
        groups.setdefault(path, []).append((down.to(dtype), (up.float() * scale).to(dtype)))
    accepted = model.add_patches(merge, strength) if merge else []
    if len(accepted) != len(merge):
        raise ValueError("ComfyUI did not accept all floating-point targets.")
    return len(merge) + table_count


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
    DESCRIPTION = ("Auto merges ordinary floating-point weights and bypasses quantized "
                   "linear weights. Bypass requires a linear layer for every target. "
                   "Merge uses ComfyUI's standard model loader.")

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
                data, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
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
                    merged = _route(model, patches, application_mode, strength, groups, tables)
                    detail = f"{len(patches)} matched, {merged} merged, {len(patches)-merged} bypassed"
                    del patches
                del data
            except (KeyError, ValueError, AttributeError, OSError, TypeError) as exc:
                raise ValueError(f"LoRA row {index} ({name}): {exc}") from exc
            lines.append(f"{name} @ {strength:g} — {detail}")
            active += 1
        _attach_tables(model, tables)
        if groups:
            shared = sum(len(rows_for_layer) > 1 for rows_for_layer in groups.values())
            size = _attach(model, groups)
            lines.append(f"{len(groups)} runtime branches ({shared} shared), "
                         f"{size / 2**20:.2f} MiB in factors")
        lines.append(f"{active} active, {len(rows)-active} inactive")
        return model, "\n".join(lines)
