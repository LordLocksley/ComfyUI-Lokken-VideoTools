# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
# Created 2026-10-21. See LICENSE and NOTICE.md.

from .post_processing import PostProcessing, PostProcessingV2
from .power_lora_loader import PowerLoraLoader
from .ltx_context_windows import LokkenLTXContextWindows
from .smart_vae_decode import SmartVAEDecode


class VideoFilePicker:
    """Keep browsing and preview in the frontend. The loader owns decoding."""

    CATEGORY = "Lokken/Video"
    FUNCTION = "pick"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    DESCRIPTION = (
        "Choose a video on the ComfyUI server or paste its path. Browse and Preview "
        "use VideoHelperSuite. Only the path is saved and passed to the loader."
    )

    @classmethod
    def INPUT_TYPES(cls):
        options = {"default": "", "multiline": False, "dynamicPrompts": False}
        return {"required": {"path": ("STRING", options)}}

    def pick(self, path):
        return (path.strip().strip('"'),)


NODE_CLASS_MAPPINGS = {
    "LokkenVideoFilePicker": VideoFilePicker,
    "LokkenVideoPostProcessing": PostProcessing,
    "LokkenVideoPostProcessingV2": PostProcessingV2,
    "LokkenPowerLoraLoader": PowerLoraLoader,
    "LokkenLTXContextWindows": LokkenLTXContextWindows,
    "LokkenSmartVAEDecode": SmartVAEDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LokkenVideoFilePicker": "Video File Picker — Lokken",
    "LokkenVideoPostProcessing": "Video Post Processing — Lokken",
    "LokkenVideoPostProcessingV2": "Video Post Processing V2 — Lokken",
    "LokkenPowerLoraLoader": "Lokken Power LoRA Loader",
    "LokkenLTXContextWindows": "Lokken LTX Context Windows",
    "LokkenSmartVAEDecode": "Lokken Smart VAE Decode",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
