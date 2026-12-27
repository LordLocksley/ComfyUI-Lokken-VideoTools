# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""Small CPU fixtures using real ComfyUI adapters, patchers and quantized tensors."""
import json
import asyncio
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from test_post_processing import PACK, torch

import comfy.ops
import comfy.sd
import execution
import nodes
from comfy.model_patcher import ModelPatcher
from comfy.quant_ops import QuantizedTensor
import folder_paths
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

loader = PACK.power_lora_loader
CPU = torch.device("cpu")


class Fixture(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.model_config = SimpleNamespace(unet_config={})
        self.diffusion_model = nn.Module()
        self.dtype = dtype
        for name in ("left", "right"):
            layer = nn.Linear(256, 16, bias=False, dtype=dtype)
            layer.comfy_force_forward = False
            setattr(self.diffusion_model, name, layer)

    def get_dtype_inference(self):
        return self.dtype


class StackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.node = PACK.NODE_CLASS_MAPPINGS["LokkenPowerLoraLoader"]()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        folders = patch.dict(folder_paths.folder_names_and_paths,
                             {"loras": ([tmp.name], {".safetensors"})})
        folders.start()
        self.addCleanup(folders.stop)
        self.base = ModelPatcher(Fixture(torch.float32), CPU, CPU)
        self.x = torch.randn(2, 9, 256) * 0.1

    def pair(self, rank, name="left", alpha=None):
        prefix = "diffusion_model." + name
        data = {prefix + ".lora_A.weight": torch.randn(rank, 256) * 0.1,
                prefix + ".lora_B.weight": torch.randn(16, rank) * 0.1}
        if alpha is not None:
            data[prefix + ".alpha"] = torch.tensor(alpha)
        return data

    def row(self, data, strength=1.0, name="test.safetensors"):
        save_file(data, self.directory / name)
        return dict(on=True, lora=name, strength=strength)

    def apply(self, mode, *rows, model=None):
        return self.node.apply(model or self.base, mode, json.dumps(rows))

    def test_inactive(self):
        for mode in ("Auto", "Bypass", "Merge"):
            for rows in ([], [dict(on=False)], [dict(on=True, strength=0, lora="missing")]):
                model, _ = self.apply(mode, *rows)
                self.assertIs(model, self.base)

    def test_api_prompt_validation(self):
        class Source:
            RETURN_TYPES = ("MODEL",)

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}

        payload = {"1": {"class_type": "TestModel", "inputs": {}},
                   "2": {"class_type": "LokkenPowerLoraLoader", "inputs": {
                       "model": ["1", 0], "application_mode": "Auto", "stack": "[]"}}}
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, {"TestModel": Source, **PACK.NODE_CLASS_MAPPINGS}):
            valid, errors, _ = asyncio.run(execution.validate_inputs("test", payload, "2", {}))
        self.assertTrue(valid, errors)

    def test_overlap_scaling_slicing_and_restore(self):
        a, b = self.pair(3, alpha=6), self.pair(5)
        first = self.row(a, -0.75)
        second = self.row(b, 0.4, "second.safetensors")
        for dtype in (torch.float32, torch.bfloat16):
            base = ModelPatcher(Fixture(dtype), CPU, CPU)
            layer = base.model.diffusion_model.left
            original = layer.forward
            x = self.x.to(dtype)
            expected = layer(x).float()
            for data, scale in ((a, -1.5), (b, 0.4), (b, 0.4)):
                down, up = list(data.values())[:2]
                expected = expected + scale * F.linear(F.linear(x.float(), down), up)
            model, report = self.apply("Bypass", first, second, second, model=base)
            self.assertIn("1 shared", report)
            self.assertFalse(base.object_patches)
            self.assertFalse(model.patches)
            self.assertEqual(len(model.get_additional_models()), 1)
            bank = model.get_additional_models()[0]
            self.assertEqual(bank.model[0][0].shape, (13, 256))
            bank.patch_model(CPU)
            model.patch_model(load_weights=False)
            try:
                self.assertTrue(layer.comfy_force_forward)
                with torch.inference_mode(), patch.object(loader, "_RESIDUAL_BYTES", 128):
                    actual = layer(x)
                tol = (1e-5, 1e-6) if dtype == torch.float32 else (0.02, 0.02)
                torch.testing.assert_close(actual.float(), expected, rtol=tol[0], atol=tol[1])
            finally:
                model.unpatch_model()
                bank.unpatch_model(CPU)
            self.assertEqual(layer.forward, original)
            self.assertFalse(layer.comfy_force_forward)

    def test_merge_and_auto_float_match_core(self):
        data = self.pair(4, alpha=2)
        row = self.row(data, -0.7)
        native, _ = comfy.sd.load_lora_for_models(self.base, None, data, -0.7, 0)
        def output(model):
            model.patch_model(CPU)
            try:
                return model.model.diffusion_model.left(self.x).detach()
            finally:
                model.unpatch_model(CPU)
        expected = output(native)
        for mode in ("Merge", "Auto"):
            model, _ = self.apply(mode, row)
            self.assertFalse(model.object_patches)
            self.assertTrue(torch.equal(output(model), expected))

    def test_quantized_auto_and_fused_forward(self):
        left = self.pair(4)
        row = self.row({**left, **self.pair(3, "right")})
        layouts = [("AsymW4A8Int8Layout", dict(bits=n, codebook=n < 5)) for n in (3, 4, 5, 6)]
        layouts.extend([("TensorWiseINT8Layout", {}), ("TensorCoreFP8E4M3Layout", {})])
        for layout, opts in layouts:
            with self.subTest(layout=layout, **opts):
                base = ModelPatcher(Fixture(torch.float32), CPU, CPU)
                layer = base.model.diffusion_model.left
                q = QuantizedTensor.from_float(layer.weight.detach(), layout, **opts)
                layer.weight = nn.Parameter(q, requires_grad=False)
                saved = layer.weight._qdata.clone()
                # The native low-bit kernel also quantizes activations. A dense
                # dequantized matmul would change the base of this comparison.
                with torch.inference_mode():
                    x = F.gelu(self.x, approximate="tanh")
                    down, up = left.values()
                    expected = layer(x) + F.linear(F.linear(x, down), up)
                model, report = self.apply("Auto", row, model=base)
                self.assertIn("1 merged, 1 bypassed", report)
                self.assertEqual(list(model.patches), ["diffusion_model.right.weight"])
                self.assertIs(layer.weight, model.get_model_object("diffusion_model.left.weight"))
                with torch.inference_mode():
                    model.patch_model(load_weights=False)
                    try:
                        actual = comfy.ops.linear_input_act(layer, self.x, "gelu_tanh")
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    finally:
                        model.unpatch_model()
                self.assertTrue(torch.equal(saved.view(torch.uint8), layer.weight._qdata.view(torch.uint8)))

    @torch.inference_mode()
    def test_auto_stacked_parent_table_and_quantized_linear_restore(self):
        parent = self.base.model.diffusion_model
        original = nn.Parameter(torch.randn(16, 256), requires_grad=False)
        parent.table = original
        saved = original.clone()
        q = QuantizedTensor.from_float(parent.left.weight.detach(), "TensorWiseINT8Layout")
        parent.left.weight = nn.Parameter(q, requires_grad=False)
        a = self.pair(3, "table", alpha=6)
        b = self.pair(2, "table")
        first = self.row({**a, **self.pair(2), **self.pair(3, "right")}, -0.5)
        second = self.row(b, 0.25, "second.safetensors")
        down, up, _ = a.values()
        expected = saved - up @ down
        down, up = b.values()
        both = expected + 0.25 * (up @ down)
        one, report = self.apply("Auto", first)
        self.assertIn("3 matched, 2 merged, 1 bypassed", report)
        self.assertEqual(list(one.patches), ["diffusion_model.right.weight"])
        self.assertIn("diffusion_model.left.forward", one.object_patches)
        stacked, _ = self.apply("Auto", first, second)
        chained, _ = self.apply("Auto", second, model=one)
        for model, target in ((one, expected), (stacked, both), (chained, both), (one, expected)):
            self.assertIs(parent.table, original)
            model.patch_model(CPU)
            try:
                torch.testing.assert_close(parent.table, target, rtol=1e-5, atol=1e-6)
            finally:
                model.unpatch_model(CPU)
            self.assertIs(parent.table, original)
            self.assertTrue(torch.equal(original, saved))

    def test_standalone_parameter_errors(self):
        parent = self.base.model.diffusion_model
        parent.table = nn.Parameter(torch.zeros(16, 256))
        row = self.row({**self.pair(3), **self.pair(2, "table")})
        with self.assertRaisesRegex(ValueError, r"row 1 .*Forced Bypass.*diffusion_model.table.*"
                                                r"no linear forward pass.*Auto.*quantized"):
            self.apply("Bypass", row)
        parent.table = nn.Parameter(torch.zeros(256, 16))
        with self.assertRaisesRegex(ValueError, "incompatible LoRA dimensions"):
            self.apply("Auto", row)
        parent.table = nn.Parameter(torch.zeros(16, 256, dtype=torch.float8_e4m3fn), requires_grad=False)
        for mode in ("Auto", "Bypass"):
            with self.assertRaisesRegex(ValueError, "quantized standalone"):
                self.apply(mode, row)
        self.assertFalse(self.base.patches or self.base.object_patches)

    def test_reject_partial_or_invalid(self):
        for mode in ("Auto", "Bypass"):
            for data in ({**self.pair(3), **self.pair(2, "wrong")},
                         {**self.pair(2, alpha=4), "lora_unet_left.alpha": torch.tensor(5.)},
                         {**self.pair(3), "diffusion_model.left.lora_A.weight": torch.ones(3, 32)},
                         {**self.pair(3), "diffusion_model.left.diff_b": torch.zeros(16)},
                         {"diffusion_model.left.lora_B.weight": torch.ones(16, 2)},
                         {**self.pair(3), "diffusion_model.left.dora_scale": torch.ones(16)}):
                with self.assertRaisesRegex(ValueError, "row 1"):
                    self.apply(mode, self.row(data))
                self.assertFalse(self.base.patches or self.base.object_patches)
            with self.assertRaisesRegex(ValueError, "finite"):
                self.apply(mode, self.row(self.pair(2), float("nan")))

    @torch.inference_mode()
    def test_comfy_mixed_precision_module_and_mode_switch(self):
        ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
        layer = ops.Linear(256, 16, bias=False, device=CPU)
        q = QuantizedTensor.from_float(self.base.model.diffusion_model.left.weight.detach(),
                                       "AsymW4A8Int8Layout", bits=3)
        state = q.state_dict("weight")
        state["comfy_quant"] = torch.tensor(list(b'{"format":"w3a8_int8"}'), dtype=torch.uint8)
        layer.load_state_dict(state)
        self.base.model.diffusion_model.left = layer
        data = self.pair(3)
        down, up = data.values()
        row = self.row({**data, **self.pair(4, "right")})
        original = layer.forward
        with torch.inference_mode():
            x = F.gelu(self.x, approximate="tanh")
            expected = layer(x) + F.linear(F.linear(x, down), up)
            for mode in ("Auto", "Bypass", "Auto"):
                model, _ = self.apply(mode, row)
                self.assertEqual(len(model.patches), int(mode == "Auto"))
                model.patch_model(CPU)
                try:
                    actual = comfy.ops.linear_input_act(layer, self.x, "gelu_tanh")
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                finally:
                    model.unpatch_model(CPU)
                self.assertEqual(layer.forward, original)
                self.assertFalse(layer.comfy_force_forward)
                self.assertTrue(torch.equal(q._qdata, layer.weight._qdata))

    def test_chained_stacks_and_switching(self):
        row = self.row(self.pair(2))
        one, _ = self.apply("Bypass", row)
        two, _ = self.apply("Bypass", row, model=one)
        self.assertEqual(len(two.get_additional_models()), 2)
        layer = self.base.model.diffusion_model.left
        plain = layer(self.x)
        for model, count in ((one, 1), (two, 2), (self.base, 0), (one.clone(), 1)):
            model.patch_model(load_weights=False)
            try:
                down, up = one.get_additional_models()[0].model[0]
                expected = plain + count * F.linear(F.linear(self.x, down), up)
                torch.testing.assert_close(layer(self.x), expected, rtol=1e-5, atol=1e-6)
            finally:
                model.unpatch_model()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
