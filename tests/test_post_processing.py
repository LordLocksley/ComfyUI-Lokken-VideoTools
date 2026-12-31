# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
# Created 2026-10-21. See LICENSE and NOTICE.md.

"""Small CPU checks using ComfyUI's real video implementation; no model loading."""
import gc
import importlib.util
import inspect
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], '--cpu']
sys.path.insert(0, os.environ['COMFYUI_PATH'])

import comfy.options
comfy.options.enable_args_parsing()  # Honor --cpu before ComfyUI imports its CLI settings.

import av
import torch
from comfy_api.latest import InputImpl, Types
from server import PromptServer

torch.set_num_threads(2)
PromptServer.instance = None


def load_pack(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'__init__.py',
                                                submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PACK = load_pack('lokken_video_tools_check')
Node = PACK.NODE_CLASS_MAPPINGS['LokkenVideoPostProcessing']
V2 = PACK.NODE_CLASS_MAPPINGS['LokkenVideoPostProcessingV2']


class PostProcessingChecks(unittest.TestCase):
    def setUp(self):
        self.images = torch.rand((5, 32, 48, 3), generator=torch.Generator().manual_seed(123))

    def encode(self, **kwargs):
        options = dict(images=self.images, upscale=False, interpolate=False, grain=False,
                       original_fps=24, batching_mode='custom', custom_batch_size=4)
        options.update(kwargs)
        video, fps, stats = Node().process(**options)
        self.addCleanup(video._lokken_temp_dir.cleanup)
        self.assertEqual(video.get_frame_rate(), fps)
        self.assertIn('Node generation time:', stats)
        return video

    def packets(self, video):
        with av.open(video.videos[0].get_stream_source()) as container:
            stream = container.streams.video[0]
            return (stream.codec_context.extradata,
                    [bytes(packet) for packet in container.demux(video=0) if packet.size])

    def test_registration_and_medium_defaults(self):
        self.assertEqual(list(PACK.NODE_CLASS_MAPPINGS),
                         ['LokkenVideoFilePicker', 'LokkenVideoPostProcessing', 'LokkenVideoPostProcessingV2',
                          'LokkenPowerLoraLoader', 'LokkenLTXContextWindows', 'LokkenSmartVAEDecode'])
        self.assertEqual(PACK.NODE_DISPLAY_NAME_MAPPINGS['LokkenVideoFilePicker'], 'Video File Picker — Lokken')
        picker = PACK.NODE_CLASS_MAPPINGS['LokkenVideoFilePicker']
        self.assertEqual(list(picker.INPUT_TYPES()['required']), ['path'])
        self.assertEqual(picker.RETURN_TYPES, ('STRING',))
        pick = getattr(picker(), picker.FUNCTION)
        self.assertEqual(pick(''), ('',))
        self.assertEqual(pick(' "G:/My Clips/scene #1.mp4" '), ('G:/My Clips/scene #1.mp4',))
        self.assertEqual(PACK.NODE_DISPLAY_NAME_MAPPINGS['LokkenVideoPostProcessing'],
                         'Video Post Processing — Lokken')
        schema = Node.INPUT_TYPES()['required']
        self.assertEqual(schema['encoder_preset'][1]['default'], 'medium')
        self.assertEqual(schema['h264_profile'][1]['default'], 'auto')
        self.assertEqual(list(schema)[-2:], ['encoder_preset', 'h264_profile'])
        self.assertEqual(inspect.signature(Node.process).parameters['encoder_preset'].default, 'medium')
        self.assertEqual(inspect.signature(Node._encode_video).parameters['encoder_preset'].default, 'medium')
        self.assertEqual(self.packets(self.encode()), self.packets(self.encode(encoder_preset='medium')))

    def test_presets_profiles_and_lossless_errors(self):
        for preset, profile in [('ultrafast','auto'), ('medium','auto'), ('slow','high')]:
            with self.subTest(preset=preset, profile=profile):
                video = self.encode(encoder_preset=preset, h264_profile=profile)
                self.assertEqual(video.get_frame_count(), 5)
                with av.open(video.videos[0].get_stream_source()) as container:
                    self.assertEqual(sum(1 for _ in container.decode(video=0)), 5)
        self.assertEqual(self.encode(compress=False).get_frame_count(), 5)
        for options in [{'compress':False}, {'crf':0}]:
            for profile in ['baseline','main','high']:
                with self.assertRaisesRegex(ValueError, 'Set h264_profile to auto'):
                    self.encode(h264_profile=profile, **options)

    def test_batching_grain_and_input_preservation(self):
        original = self.images.clone()
        reference = self.packets(self.encode())
        for mode in Node._GROUP_MODES:
            with self.subTest(mode=mode):
                self.assertEqual(self.packets(self.encode(batching_mode=mode, custom_batch_size=1)), reference)
        grain = self.encode(grain=True, grain_intensity=0.008)
        self.assertEqual(grain.get_frame_count(), 5)
        self.assertNotEqual(self.packets(grain), reference)
        self.assertTrue(torch.equal(self.images, original))

    def test_lanczos_and_interpolation_standin(self):
        class Rife:
            device = torch.device('cpu')
            model = None

            def make_inference(self, model, first, second, amount, ensemble):
                return first.lerp(second, amount)

        with patch.object(Node, '_open_rife', return_value=(Rife(), object())):
            video = self.encode(upscale=True, upscale_by=2, interpolate=True,
                                interpolate_by=2, custom_batch_size=2)
        self.assertEqual(video.get_dimensions(), (96, 64))
        self.assertEqual(video.get_frame_count(), 9)
        self.assertEqual(video.get_frame_rate(), 48)

    def test_matching_segments_and_audio_without_reencode(self):
        first, second = self.encode(), self.encode()
        audio = {'waveform':torch.zeros((1,2,20000)), 'sample_rate':48000}
        combined = InputImpl.VideoFromList([first,second], complete_audio=audio, codec=Types.VideoCodec.H264)
        output = io.BytesIO()
        with patch.object(InputImpl.VideoFromFile, '_save_transcoded',
                          side_effect=AssertionError('Unexpected additional video encoding')):
            combined.save_to(output, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        with av.open(io.BytesIO(output.getvalue())) as container:
            self.assertEqual(len(container.streams.audio), 1)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 10)

    def test_v2_defaults_and_off_values(self):
        from comfy import model_management
        self.assertEqual(model_management.get_torch_device().type, 'cpu')
        controls = V2.INPUT_TYPES()['required']
        for key, spec in controls.items():
            self.assertEqual(spec[1].get("default", spec[0][0]),
                             inspect.signature(V2.process).parameters[key].default)
        self.assertEqual(controls['crf'][1]['display_name'], 'Encoding quality')
        methods, options = V2.INPUT_TYPES()['optional']['encoding_method']
        self.assertEqual(methods, ['Auto', 'NVENC', 'libx264'])
        self.assertEqual(options['default'], 'Auto')
        self.assertNotIn('encoding_method', Node.INPUT_TYPES()['optional'])
        with patch.object(V2, '_load_rife', side_effect=AssertionError('RIFE disabled')), \
             patch.object(V2, '_grain_chunk', side_effect=AssertionError('Grain disabled')):
            result, fps, stats = V2().process(images=self.images, upscale_by=1, encoding_method='libx264')
            self.assertEqual(self.packets(result), self.packets(self.encode()))
            self.assertEqual(fps, 24)
            self.assertIn('FrameGen: Off', stats)
            self.assertIn('libx264 medium CRF 18', stats)
            upscaled, _, stats = V2().process(images=self.images, encoding_method='libx264')
            self.assertIn('Upscale: Lanczos', stats)
            self.assertEqual(upscaled.get_dimensions(), (64, 40))
            self.assertEqual(upscaled.get_frame_count(), 5)

    def test_grain_defaults_and_zero_bypass(self):
        for node in (Node, V2):
            controls = node.INPUT_TYPES()['required']
            self.assertEqual(controls['grain_intensity'][1]['default'], 0)
            self.assertEqual(controls['grain_intensity'][1]['min'], 0)
            self.assertEqual(inspect.signature(node.process).parameters['grain_intensity'].default, 0)
            self.assertEqual(controls['saturation_mix'][1]['default'], 0.25)
        with patch.object(Node, '_grain_chunk', side_effect=AssertionError('Grain should be skipped')):
            result, _, _ = Node().process(images=self.images, upscale=False, interpolate=False)
            self.addCleanup(result._lokken_temp_dir.cleanup)
            reference = self.packets(self.encode(grain=False, grain_intensity=0.010))
            self.assertEqual(self.packets(result), reference)
            self.assertEqual(self.packets(self.encode(grain=True, grain_intensity=0)), reference)

    def test_v2_grain_color_and_tonal_protection(self):
        frames = torch.full_like(self.images, 0.5)
        frames[:, 0] = 0
        frames[:, -1] = 1
        original = frames.clone()
        for mix in (0, 0.25, 0.5, 1):
            with self.subTest(mix=mix), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(207326)
                result = V2()._finish_group(frames, True, 0.010, mix)
                self.assertEqual(result.dtype, torch.uint8)
                self.assertEqual(result.shape, frames.shape)
                self.assertTrue(torch.all(result[:, 0] == 0))
                self.assertTrue(torch.all(result[:, -1] == 255))
                self.assertFalse(torch.equal(result[0], result[1]))
                self.assertEqual(torch.equal(result[..., 0], result[..., 1]), mix == 0)
                self.assertEqual(torch.equal(result[..., 2], result[..., 1]), mix == 0)
                self.assertTrue(torch.equal(frames, original))

    def test_v2_grain_filter_and_batching(self):
        # A single impulse produces the symmetric 9 by 9 footprint on a grey frame.
        frame = torch.full((1, 11, 11, 3), 0.5)
        impulse = torch.zeros(1, 1, 19, 19)
        impulse[0, 0, 9, 9] = 1
        with patch.object(torch, 'randn', return_value=impulse):
            result = V2()._finish_group(frame, True, 1.0, 0)
        field = result[0, ..., 0]
        self.assertTrue(torch.equal(field, field.flip(0)))
        self.assertTrue(torch.equal(field, field.flip(1)))
        self.assertEqual((field != 127).any(dim=0).sum().item(), 9)
        self.assertEqual((field != 127).any(dim=1).sum().item(), 9)

        original = self.images.clone()
        self.assertIs(Node._grain_chunk, V2._grain_chunk)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(207326)
            first = self.encode(grain=True, grain_intensity=0.010, compress=False)
            torch.random.default_generator.manual_seed(207326)
            result, _, _ = V2().process(images=self.images, upscale_by=1, grain_intensity=0.010,
                                        encoding_method='libx264', compress=False)
        self.addCleanup(result._lokken_temp_dir.cleanup)
        self.assertEqual(result.get_frame_count(), len(self.images))
        self.assertEqual(self.packets(result), self.packets(first))
        self.assertNotEqual(self.packets(result), self.packets(self.encode(compress=False)))
        self.assertTrue(torch.equal(self.images, original))

    def test_v2_lossless_and_encoder_errors(self):
        for settings in ({'crf': 0}, {'compress': False}):
            video, _, stats = V2().process(images=self.images, upscale_by=1, **settings)
            self.assertIn('libx264 medium CRF 0', stats)
            self.assertEqual(self.packets(video), self.packets(self.encode(compress=False)))
            with self.assertRaisesRegex(ValueError, 'lossless'):
                V2().process(images=self.images, encoding_method='NVENC', **settings)
        with self.assertRaisesRegex(ValueError, 'Encoding method'):
            V2().process(images=self.images, encoding_method='unknown')

    def test_v2_auto_retries_only_at_encoder_start(self):
        real_open = av.open
        expected = self.packets(self.encode())
        for method in ('Auto', 'NVENC'):
            for missing_codec in (True, False):
                first = MagicMock()
                add = first.__enter__.return_value.add_stream
                if missing_codec:
                    add.side_effect = av.codec.codec.UnknownCodecError('h264_nvenc')
                else:
                    add.return_value.codec_context.open.side_effect = av.error.ExternalError(1, 'no driver')

                def open_output(*args, **kwargs):
                    return real_open(*args, **kwargs) if first.__enter__.called else first

                with patch.object(av, 'open', side_effect=open_output) as attempted:
                    if method == 'NVENC':
                        with self.assertRaisesRegex(RuntimeError, 'NVENC could not start'):
                            V2().process(images=self.images, upscale_by=1, encoding_method=method)
                        self.assertEqual(attempted.call_count, 1)
                    else:
                        with self.assertLogs(level='WARNING'):
                            video, _, stats = V2().process(images=self.images, upscale_by=1)
                        self.assertIn('libx264 medium CRF 18', stats)
                self.assertEqual(add.call_args.args[0], 'h264_nvenc')
                first.__exit__.assert_called_once()
                if method == 'Auto':
                    self.assertEqual(self.packets(video), expected)

        with patch.object(av, 'open') as attempted:
            stream = attempted.return_value.__enter__.return_value.add_stream.return_value
            stream.encode.side_effect = av.error.ExternalError(1, 'encode failed')
            with self.assertRaisesRegex(av.error.ExternalError, 'encode failed'):
                V2().process(images=self.images, upscale_by=1)
            self.assertEqual(attempted.call_count, 1)
            self.assertEqual(stream.options['preset'], 'p4')
            self.assertEqual(stream.options['cq'], '26')

    def test_v2_optional_backends_and_errors(self):
        for multiplier in [0, 9]:
            with self.assertRaisesRegex(ValueError, 'multiplier'):
                V2().process(images=self.images, interpolate_by=multiplier)
        with self.assertRaisesRegex(RuntimeError, 'ComfyUI Nvidia VFX Nodes'):
            V2().process(images=self.images, upscale_method='RTX')
        with patch('folder_paths.get_full_path', return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, 'rife_v4.25.safetensors'):
                V2().process(images=self.images, interpolate_by=2)
        with self.assertRaisesRegex(ValueError, 'auto'):
            V2().process(images=self.images, compress=False, h264_profile="high")

    def test_v2_queue_checks_without_loading_models(self):
        check = V2.VALIDATE_INPUTS
        with patch('folder_paths.get_full_path', return_value=None) as lookup:
            self.assertIs(check('Auto', 1.3, 'Auto', 1), True)
            self.assertIs(check('RTX', 1, 'RIFE', 1), True)
            self.assertIs(check('RTX', None, 'RIFE', None), True)
            self.assertIs(check(None, 1.3, None, 2), True)
            lookup.assert_not_called()
            self.assertIn('ComfyUI Nvidia VFX Nodes', check('RTX', 1.3, 'Auto', 1))
            self.assertIn('ComfyUI Nvidia VFX Nodes', check('Auto', 1, 'RTX', 2))
            for method in ('Auto', 'RIFE'):
                self.assertIn(V2._RIFE_URL, check('Lanczos', 1.3, method, 2))
        with patch.object(V2, '_rife_loader') as loader:
            self.assertIs(check('Auto', 1, 'RIFE', 2), True)
            loader.return_value.execute.assert_not_called()
        for key, value in [('upscale_method', 'unknown'), ('upscale_by', 4.1),
                           ('framegen_method', 'unknown'), ('interpolate_by', 9)]:
            self.assertIn(key, check(**{key: value}))

    def test_rtx_uses_default_stream_for_both_effects(self):
        nv = MagicMock()
        sr = nv.VideoSuperRes.return_value.__enter__.return_value
        fg = nv.VideoFrameGeneration.return_value.__enter__.return_value
        sr.run.return_value.image = fg.run.return_value.image = torch.zeros(3, 32, 48)
        with patch.object(torch, 'cuda') as cuda:
            default = cuda.default_stream.return_value
            default.cuda_stream = 0
            groups = V2()._groups(self.images[:2], (48, 32), torch.device('cpu'), nv,
                                  'RTX', 'RTX', 2, False, 'ULTRA', 1, 'HIGH', True,
                                  0, 0.25, MagicMock(), {'Scaling and interpolation': 0, 'Finishing and transfer': 0})
            self.assertEqual(len(torch.cat(list(groups))), 3)
            default.wait_stream.assert_called_once_with(cuda.current_stream.return_value)
            cuda.stream.assert_called_once_with(default)
            default.synchronize.assert_called_once()
            for effect in (sr, fg):
                effect.load.assert_called_once_with()
                self.assertEqual(effect.run.call_args.kwargs['stream_ptr'], 0)

    def test_join_keeps_files_after_releasing_both_wrappers(self):
        from comfy_extras.nodes_video import ConcatenateVideo

        first = Node().process(images=self.images, upscale=False, interpolate=False, grain=False)[0]
        second, _, stats = V2().process(images=self.images, upscale_by=1, tone_reference=first,
                                        encoding_method='libx264')
        self.assertIn("Join tone correction:", stats)
        audio = {'waveform': torch.zeros((1, 2, 20000)), 'sample_rate': 48000}
        result = ConcatenateVideo.execute({'video0': [first], 'video1': [second]},
                                          codec=['h264'], complete_audio=[audio])[0]
        paths = [Path(segment.get_stream_source()) for segment in result.videos]
        del first, second
        gc.collect()
        self.assertTrue(all(path.exists() for path in paths))
        target = io.BytesIO()
        with patch.object(InputImpl.VideoFromFile, '_save_transcoded', side_effect=AssertionError('Re-encoded')):
            result.save_to(target, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        with av.open(io.BytesIO(target.getvalue())) as container:
            self.assertEqual(len(container.streams.audio), 1)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 10)
        del result
        gc.collect()
        self.assertFalse(any(path.exists() for path in paths))

    def test_rife_batch_reduction_keeps_order_across_pairs(self):
        from comfy import model_management

        calls = []

        class FakeRife:
            pad_align = 1

            def memory_used_forward(self, shape, dtype):
                return 0

            def extract_features(self, frame):
                return frame

            def __call__(self, left, right, timestep, cache):
                calls.append(len(left))
                if len(left) > 3:
                    raise model_management.OOM_EXCEPTION("simulated OOM")
                return left.lerp(right, timestep)

        patcher = SimpleNamespace(model=FakeRife(), load_device=torch.device("cpu"),
                                  model_dtype=lambda: torch.float32)
        frames = torch.tensor([0., .5, 1.]).view(3, 1, 1, 1).expand(3, 2, 2, 3)
        with patch.object(model_management, 'load_models_gpu'), \
             patch.object(model_management, 'soft_empty_cache') as clear:
            out = torch.stack(list(V2._rife_frames(frames, patcher, 8, 2, 2)))
            clear.assert_called_once()
        self.assertEqual(calls, [7, 3, 3, 1, 3, 3, 1])
        self.assertTrue(torch.equal(out[:, 0, 0, 0], torch.linspace(0, 1, 17)))

    def test_v2_worker_failure_and_interruption(self):
        with patch.object(V2, '_encode_video', side_effect=RuntimeError('worker failed')):
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                V2().process(images=self.images, upscale_by=1)
        with patch('comfy.model_management.throw_exception_if_processing_interrupted',
                   side_effect=InterruptedError('stopped')):
            with self.assertRaisesRegex(InterruptedError, 'stopped'):
                V2().process(images=self.images, upscale_by=1)
        self.assertEqual(V2().process(images=self.images, upscale_by=1,
                                     encoding_method='libx264')[0].get_frame_count(), 5)

    def test_timing_hook_forwards_existing_handler(self):
        calls = []
        server = SimpleNamespace(send_sync=lambda *args: calls.append(args))
        with patch.object(PromptServer, 'instance', server):
            other = load_pack('lokken_video_tools_hook_check')
            node = other.NODE_CLASS_MAPPINGS['LokkenVideoPostProcessing']
            server.send_sync('execution_start', {}, 'local-check')
            self.assertIsInstance(node._workflow_started, float)
            server.send_sync('execution_success', {}, 'local-check')
            self.assertIsNone(node._workflow_started)
            self.assertEqual([event for event, _, _ in calls], ['execution_start','execution_success'])


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
