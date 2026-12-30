# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""CPU checks for dispatch, tile geometry, streaming and recovery."""

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).parent))
from test_post_processing import PACK, torch
import execution

smart = PACK.smart_vae_decode
Node = PACK.NODE_CLASS_MAPPINGS["LokkenSmartVAEDecode"]


def fixture():
    # Build just the type and attributes used for dispatch, without any weights.
    vae = smart.comfy.sd.VAE.__new__(smart.comfy.sd.VAE)
    model = smart.CausalDiffusionVAE.__new__(smart.CausalDiffusionVAE)
    decoder = smart.NADiffusionDecoder.__new__(smart.NADiffusionDecoder)
    torch.nn.Module.__init__(model)
    torch.nn.Module.__init__(decoder)
    decoder.model_output_type = "x0"
    decoder.default_inference_timesteps = torch.ones(1)
    decoder.temporal_upscale, decoder.spatial_upscale = 8, 32
    decoder.patch_size, decoder.out_channels = 4, 3
    decoder.trailing_pad_latent_frames = 2
    model.decoder = decoder
    vae.first_stage_model = model
    vae.device = torch.device("cuda")
    vae.vae_dtype = torch.bfloat16
    vae.output_device = torch.device("cpu")
    return vae


class SmartDecodeChecks(unittest.TestCase):
    def setUp(self):
        self.samples = {"samples": torch.zeros(1, 128, 9, 6, 6)}

    def test_registration(self):
        schema = Node.GET_SCHEMA()
        self.assertEqual(schema.node_id, "LokkenSmartVAEDecode")
        self.assertEqual(schema.display_name, PACK.NODE_DISPLAY_NAME_MAPPINGS[schema.node_id])
        self.assertEqual(list(Node.INPUT_TYPES()["required"]), ["samples", "vae"])
        self.assertEqual(Node.RETURN_TYPES, ["IMAGE"])

    def test_api_prompt(self):
        class Source:
            RETURN_TYPES = ("LATENT", "VAE")

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}

        payload = {"1": {"class_type": "TestInputs", "inputs": {}},
                   "2": {"class_type": "LokkenSmartVAEDecode", "inputs": {
                       "samples": ["1", 0], "vae": ["1", 1]}}}
        with patch.dict(smart.nodes.NODE_CLASS_MAPPINGS, {"TestInputs": Source, **PACK.NODE_CLASS_MAPPINGS}):
            valid, errors, _ = asyncio.run(execution.validate_inputs("test", payload, "2", {}))
        self.assertTrue(valid, errors)

    def test_native_batch_and_nested(self):
        frames = torch.rand(2, 3, 5, 6, 3)
        vae = SimpleNamespace(decode=Mock(return_value=frames))
        video = self.samples["samples"]
        nested = SimpleNamespace(is_nested=True, unbind=lambda: (video, object()))
        for latent in (video, nested):
            result = Node.execute({"samples": latent}, vae)[0]
            self.assertTrue(torch.equal(result, frames.flatten(0, 1)))
            vae.decode.assert_called_with(video)

    def test_diffusion_without_seamless_tiling_attribute(self):
        vae = fixture()
        # Older ComfyUI builds have the diffusion decoder but no wrapping option.
        if "seamless_tiling" in vars(type(vae)):
            self.addCleanup(setattr, type(vae), "seamless_tiling", type(vae).seamless_tiling)
            delattr(type(vae), "seamless_tiling")
        self.assertFalse(hasattr(vae, "seamless_tiling"))
        with patch.object(smart, "_decode_diffusion") as decode:
            self.assertIs(Node.execute(self.samples, vae)[0], decode.return_value)
            decode.assert_called_once_with(vae, self.samples["samples"], (9, 6, 6))

    def test_wrapping_on_either_axis_uses_native(self):
        vae = fixture()
        for flags in ((True, False), (False, True), (True, True)):
            vae.seamless_tiling = flags
            with self.subTest(flags=flags), patch.object(smart.nodes.VAEDecode, "decode") as native:
                native.return_value = (self.samples["samples"],)
                Node.execute(self.samples, vae)
                native.assert_called_once_with(vae, self.samples)

    def test_unexpected_device_representations_use_native(self):
        for key, value in (("device", "cuda:0"), ("output_device", "cpu"),
                           ("device", None), ("output_device", None)):
            vae = fixture()
            setattr(vae, key, value)
            with self.subTest(key=key, value=value), patch.object(smart.nodes.VAEDecode, "decode") as native:
                native.return_value = (self.samples["samples"],)
                Node.execute(self.samples, vae)
                native.assert_called_once_with(vae, self.samples)
                self.assertIs(getattr(vae, key), value)

    def test_unrecognized_inputs_pass_through_unchanged(self):
        vae = fixture()
        video = self.samples["samples"]
        self.assertTrue(smart._supports_diffusion(vae, video))
        with patch.object(smart.nodes.VAEDecode, "decode", return_value=(video,)) as native:
            for obj, key, value in (
                    (vae, "device", torch.device("cpu")),
                    (vae, "vae_dtype", torch.float32),
                    (vae, "first_stage_model", object()),
                    (vae.first_stage_model.decoder, "default_inference_timesteps", torch.ones(2)),
                    (vae.first_stage_model.decoder, "model_output_type", "v"),
                    (vae.first_stage_model.decoder, "forward_pre_diffusion", None)):
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.assertIs(Node.execute(self.samples, vae)[0], video)
                    native.assert_called_once_with(vae, self.samples)
                    native.reset_mock()
            for latent in (video.expand(2, -1, -1, -1, -1), video[:, :4], video[:, :, 0], video[:, :, :1]):
                self.assertFalse(smart._supports_diffusion(vae, latent))

    def test_reference_layouts(self):
        for shape, expected in (((46, 24, 42), (17, 13, 22)), ((31, 28, 28), (12, 15, 28)),
                                ((46, 32, 42), (13, 17, 22)), ((61, 48, 28), (14, 25, 15))):
            self.assertEqual(smart._layout(shape), expected)
        self.assertIsNone(smart._layout((30, 512, 512)))

    def test_fade(self):
        for size in (16, 64):
            fade = smart._ramp(size)
            self.assertTrue(torch.equal(fade[:size // 4], torch.zeros(size // 4)))
            self.assertTrue(torch.equal(fade + fade.flip(0), torch.ones(size)))

    def test_streaming_matches_one_tile(self):
        # Echo frame/row/column coordinates and shared noise through both stages.
        vae = fixture()
        vae.device = torch.device("cpu")
        vae.vae_dtype = torch.float32
        vae.process_output = lambda x: x
        model = vae.first_stage_model
        model.per_channel_statistics = SimpleNamespace(un_normalize=lambda x: x)
        video = self.samples["samples"]
        video[0, :3] = torch.stack(torch.meshgrid(*(torch.arange(n) for n in video.shape[2:]), indexing="ij"))

        def context(z, drop_leading_frame, pad_trailing):
            self.assertEqual(drop_leading_frame, z[0, 0, 0, 0, 0].item() == 0)
            self.assertEqual(pad_trailing, z[0, 0, -1, 0, 0].item() == 8)
            grid = z[:, :3].movedim(1, -1)
            for axis in (1, 2, 3):
                grid = grid.repeat_interleave(8, dim=axis)
            return grid[:, 7:] if drop_leading_frame else grid

        def step(ctx, noise, t):
            return ctx.movedim(-1, 1).repeat_interleave(4, dim=3).repeat_interleave(4, dim=4) + noise

        model.decoder.forward_pre_diffusion = context
        model.decoder.forward_diff_step = step
        state = torch.random.get_rng_state()
        single = smart._decode_tiles(vae, video, (9, 6, 6))
        tiled = smart._decode_tiles(vae, video, (5, 4, 4))
        self.assertEqual(tiled.shape, (65, 192, 192, 3))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(single, tiled))

    def test_oom_retries_once(self):
        vae = fixture()
        with (patch.object(smart, "_decode_diffusion", side_effect=torch.cuda.OutOfMemoryError()),
              patch.object(smart.mm, "soft_empty_cache") as release,
              patch.object(smart.nodes.VAEDecode, "decode", side_effect=torch.cuda.OutOfMemoryError()) as native,
              self.assertLogs(level="WARNING"), self.assertRaises(torch.cuda.OutOfMemoryError)):
            Node.execute(self.samples, vae)
        release.assert_called_once()
        native.assert_called_once_with(vae, self.samples)

    def test_other_errors_and_interrupts_propagate(self):
        for error in (ValueError, smart.mm.InterruptProcessingException):
            with (patch.object(smart, "_decode_diffusion", side_effect=error()),
                  patch.object(smart.nodes.VAEDecode, "decode") as native, self.assertRaises(error)):
                Node.execute(self.samples, fixture())
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
