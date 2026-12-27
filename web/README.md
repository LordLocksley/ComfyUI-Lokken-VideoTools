# Frontend

`power_lora_loader.js` supplies the searchable row editor for `LokkenPowerLoraLoader`. It reads ComfyUI's LoRA listing and serializes rows together as a single JSON string.

`post_processing.js` provides control labels, enabled states and saved-setting handling for `LokkenVideoPostProcessing` only.

`video_picker.js` adds browsing and optional playback to `LokkenVideoFilePicker`. It uses the existing VideoHelperSuite routes. Only the path is serialized.
