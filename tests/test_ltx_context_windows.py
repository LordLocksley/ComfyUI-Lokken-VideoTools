# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LordLocksley.
"""Run with portable Python -B -s and COMFYUI_PATH. Synthetic CPU only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import weakref
import gc

args = sys.argv[1:]
sys.path.insert(0, str(Path(__file__).parent))
from test_post_processing import PACK, torch
import comfy.latent_formats
import comfy.patcher_extension
import comfy.samplers as samplers
import comfy.model_base as mb
import comfy.model_management as mm
import comfy.context_windows as cw
from comfy.ldm.lightricks.model import LTXVModel
from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier, AudioPatchifier
from comfy.model_patcher import ModelPatcher
from comfy.nested_tensor import NestedTensor
from comfy.utils import unpack_latents
from comfy_extras.nodes_lt import Guider_LTXAVDualCFG
from comfy_extras.nodes_context_windows import LTXVContextWindowsNode, ContextWindowsManualNode
LokkenLTXContextWindows = PACK.NODE_CLASS_MAPPINGS["LokkenLTXContextWindows"]

torch.set_num_threads(2)
CPU = torch.device("cpu")
assert mm.get_torch_device().type == 'cpu' and not torch.cuda.is_initialized()
DEFAULT = dict(context_length=361, context_overlap=40, sequential_steps=5,
               carry_frames=16, fuse_method='pyramid', split_conds_to_windows=True)


class SyntheticAV(mb.LTXAV):
    """Real LTX mask processing, patchifiers, modal mapping, conds and sampling."""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.diffusion_model = SimpleNamespace(dtype=torch.float32, vae_scale_factors=(8, 32, 32),
                                               patchifier=SymmetricPatchifier(1, start_end=True),
                                               a_patchifier=AudioPatchifier(1, start_end=True))
        self.latent_format = comfy.latent_formats.LTXAV()
        self.model_sampling = mb.model_sampling(None, mb.ModelType.FLUX)
        self.manual_cast_dtype = None
        self.concat_keys = ()
        self.calls = []
        self.failure = None

    def memory_required(self, *a, **k):
        return 0

    # Keep BaseModel.apply_model so the actual per-window wrappers execute.
    def _apply_model(self, x, timestep, c_concat, c_crossattn, control, transformer_options,
                     latent_shapes, denoise_mask=None, audio_denoise_mask=None, **kw):
        window = transformer_options.get('context_window')
        video, audio = unpack_latents(x, latent_shapes)
        vt, at = self.process_timestep(timestep, x, denoise_mask, audio_denoise_mask)
        tags = c_crossattn[:, 0, 0].tolist()
        self.calls.append(SimpleNamespace(v=video, a=audio, vm=denoise_mask, am=audio_denoise_mask,
                                          t=timestep, vt=vt, at=at, tags=tags, window=window,
                                          coords=kw.get('keyframe_idxs'),
                                          entries=kw.get('guide_attention_entries')))
        if self.failure:
            self.failure(self.calls[-1])
        return c_crossattn[:, :1, :1].expand_as(x).clone()


def make_model():
    return ModelPatcher(SyntheticAV(), CPU, CPU)


def lokken(model, **kwargs):
    return LokkenLTXContextWindows().apply(model, **(DEFAULT | kwargs))[0]


def native(model, steps=0):
    if steps:
        return ContextWindowsManualNode.execute(model, 46, 5, "standard_static", 1, False,
            "pyramid", 2, False, split_conds_to_windows=True, sequential_steps=steps, sequential_carry=2)[0]
    return LTXVContextWindowsNode.execute(model, 361, 40, "standard_static", "pyramid", False,
                                         split_conds_to_windows=True)[0]


def sample(model, n=2, length=46, overlap=5, mask=None, cfg=(1., 1.), prompts=None,
           seed=123, steps=8, extra=None, audio_t=None, callback=True, guider=None):
    total = length + (n-1)*(length-overlap)
    audio_t = audio_t or round(((total-1)*8+1)*25/24)
    v = torch.zeros(1, 128, total, 2, 2)
    a = torch.zeros(1, 2, audio_t, 2)
    if mask is not None:
        v[:, :, 0] = 9
        vm, am = torch.ones_like(v), torch.ones_like(a)
        if torch.is_tensor(mask):
            vm = mask
        else:
            vm[:, :, 0] = mask
        am[:, :, 1] = 0.5
        mask = NestedTensor([vm, am])
    rng = torch.Generator().manual_seed(seed)
    noise = NestedTensor([torch.randn(x.shape, generator=rng) for x in (v,a)])
    g = guider or Guider_LTXAVDualCFG(model)
    g.set_cfg(*cfg)
    def prompt(i):
        return [torch.full((1, 3, 4), float(i)), {"frame_rate": 24, **(extra or {})}]
    g.set_conds([prompt(i+1) for i in range(prompts or n)], [prompt(0)])
    sigmas = samplers.linear_quadratic_schedule(model.model.model_sampling, steps)
    progress = []
    def cb(i, x0, x, count):
        progress.append((i, count, [tuple(p.shape) for p in x0.unbind()]))
    model.model.calls.clear()
    model.model.current_patcher = model
    with torch.inference_mode(), patch.object(mm, 'load_models_gpu', return_value=None):
        output = g.sample(noise, NestedTensor([v,a]), samplers.ksampler("euler_ancestral"), sigmas,
                          denoise_mask=mask, callback=cb if callback else None, disable_pbar=True, seed=seed)
    assert not torch.cuda.is_initialized()
    return SimpleNamespace(result=output.unbind(), calls=list(model.model.calls), cb=progress,
                           shapes=[tuple(v.shape), tuple(a.shape)], sigmas=sigmas, guider=g)


class WindowTests(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(PACK.NODE_DISPLAY_NAME_MAPPINGS["LokkenLTXContextWindows"], "Lokken LTX Context Windows")
        schema = LokkenLTXContextWindows.INPUT_TYPES()["required"]
        self.assertEqual(list(schema), ["model", *DEFAULT])
        self.assertEqual({key: schema[key][1]["default"] for key in DEFAULT}, DEFAULT)

        option = LokkenLTXContextWindows.INPUT_TYPES()["optional"]["persistent_i2v_reference"]
        self.assertEqual(option[0], "FLOAT")
        self.assertEqual([option[1][k] for k in ("min", "max", "default", "step")], [0., 1., 1., .01])

    def test_older_comfyui(self):
        with patch.object(cw.IndexListContextHandler, "sample_sequential", None):
            for warm in (0, 5):
                with self.assertRaisesRegex(RuntimeError, r"Update ComfyUI itself to 0\.48\.0 or newer and restart"):
                    lokken(make_model(), sequential_steps=warm)
            self.assertIn("fuse_method", LokkenLTXContextWindows.INPUT_TYPES()["required"])

    def test_reference_strength(self):
        for strength in (-.01, 1.01, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "strength"):
                lokken(make_model(), persistent_i2v_reference=strength)
        for warm, steps, mask in ((5, 8, .3), (0, 4, 0.)):
            for strength in (False, 0., .25, .50, .75, 1., True):
                with self.subTest(warm=warm, strength=strength):
                    model = lokken(make_model(), sequential_steps=warm, persistent_i2v_reference=strength)
                    run = sample(model, n=3, steps=steps, mask=mask)
                    self.assertEqual(len(run.calls), 3 * steps)
                    for c in run.calls:
                        active = c.tags[0] > 1 and bool(strength)
                        self.assertEqual(c.coords is not None, active)
                        if active:
                            self.assertTrue((c.v[:, :, -1] == 9).all())
                            self.assertTrue((c.vm[:, :, -1] == 0).all())
                        if not active or strength == 1.:
                            self.assertIsNone(c.entries)
                            continue
                        entry, = c.entries
                        self.assertEqual(entry["latent_shape"], [1, 2, 2])
                        self.assertEqual(entry["pre_filter_count"], 4)
                        self.assertEqual(entry["strength"], strength)
                    if 0. < strength < 1.:
                        # Verify both directions of native cross-boundary attention.
                        bias = LTXVModel._build_guide_self_attention_mask(
                            None, torch.zeros(1, 12, 4), {}, {
                                "num_guide_tokens": 4,
                                "resolved_guide_entries": [dict(entry, surviving_count=4)],
                            })
                        torch.testing.assert_close(bias.noisy_mask.exp().flatten(),
                                                   torch.tensor([1.] * 8 + [strength] * 4))
                        torch.testing.assert_close(bias.tracked_mask.exp().view(4, 12),
                                                   torch.tensor([strength] * 8 + [1.] * 4).expand(4, -1))

    def test_persistent_i2v(self):
        for warm, steps, mask in ((5, 8, 0.3), (0, 4, 0.)):
            with self.subTest(warm=warm):
                model = lokken(make_model(), sequential_steps=warm)
                off = lokken(make_model(), sequential_steps=warm, persistent_i2v_reference=False)
                run = sample(model, n=3, steps=steps, mask=mask)
                base = sample(off, n=3, steps=steps, mask=mask)
                self.assertEqual(len(run.calls), 3 * steps)
                self.assertEqual(run.cb, base.cb)
                self.assertIsNone(model.model_options["context_handler"].reference)
                for c, b in zip(run.calls, base.calls):
                    self.assertEqual(c.tags, b.tags)
                    self.assertIsNone(b.coords)
                    self.assertTrue(torch.equal(c.a, b.a) and torch.equal(c.am, b.am))
                    later = c.tags[0] > 1
                    self.assertEqual(c.coords is not None, later)
                    self.assertEqual(c.v.size(2), b.v.size(2) + int(later))
                    self.assertTrue(torch.equal(c.v[:, :, :b.v.size(2)], b.v))
                    self.assertTrue(torch.equal(c.vm[:, :, :b.v.size(2)], b.vm))
                    if later:
                        self.assertTrue((c.coords[:, 0, :, 0] == -8).all())
                        self.assertTrue((c.v[:, :, -1] == 9).all())
                        self.assertTrue((c.vm[:, :, -1] == 0).all())
                        self.assertTrue((c.vt[:, -4:] == 0).all())
                for x, y in zip(run.result, base.result):
                    self.assertTrue(torch.equal(x, y))

    def test_reference_requires_only_a_uniform_first_frame(self):
        # Same compact mask shape as LTXV Img to Video Inplace, expanded by Comfy.
        mask = torch.ones(1, 1, 87, 1, 1)
        mask[:, :, 0] = 0.3
        model = lokken(make_model())
        self.assertTrue(any(c.coords is not None for c in sample(model, mask=mask).calls))
        spatial = mask.expand(1, 1, 87, 2, 2).clone()
        spatial[0, 0, 0, 0, 0] = 1.
        mask[:, :, -1] = 0.
        for value in (None, 1., mask, spatial):
            run = sample(model, mask=value)
            self.assertTrue(all(c.coords is None for c in run.calls))
        self.assertTrue(all(c.coords is None for c in sample(model, n=1, mask=0.).calls))

    def test_mask_repair(self):
        for strength in [None, 0., 0.3]:
            with self.subTest(initial_mask=strength):
                ref=sample(native(make_model(),5),mask=strength)
                fixed=sample(lokken(make_model(),persistent_i2v_reference=False),mask=strength)
                self.assertTrue(ref.calls[5].vm is None or ref.calls[5].vm.all())
                self.assertTrue(ref.calls[5].am is None or ref.calls[5].am.all())
                for c in fixed.calls[5:10]:
                    expected=torch.ones_like(c.vm)
                    expected[:,:,3:5]=0
                    self.assertTrue(torch.equal(c.vm,expected))
                    self.assertTrue(torch.equal(c.vt.flatten(),expected[:,0].flatten()*c.t[0]))
                    self.assertTrue(torch.equal(c.at.flatten(),c.am[:,0,:,0].flatten()*c.t[0]))
                    self.assertTrue((c.v[:,:,3:5]==1).all())
                    audio_t = fixed.shapes[1][2]
                    expected_held = round(46*audio_t/87) - round(41*audio_t/87)
                    self.assertEqual(c.am[0,0,:,0].eq(0).sum().item(),expected_held)
                    self.assertTrue((c.a[c.am==0]==1).all())
                if strength is not None:
                    self.assertEqual(fixed.calls[0].vm[0,0,0,0,0].item(),torch.tensor(strength).item())
                    self.assertEqual(fixed.calls[0].am[0,0,1,0].item(),0.5)

    def test_native_joint(self):
        for mask in (None,0.,0.3):
            a=sample(native(make_model()),mask=mask)
            b=sample(lokken(make_model(),sequential_steps=0,persistent_i2v_reference=False),mask=mask)
            for x,y in zip(a.result,b.result):
                self.assertTrue(torch.equal(x,y))

    def test_dual(self):
        # After the first warm-up, the next window's first held audio value
        # should match the positive prediction (1) scaled by audio CFG (3).
        a=sample(lokken(make_model()),cfg=(2.,3.))
        c=next(c for c in a.calls if 2 in c.tags and c.am is not None)
        torch.testing.assert_close(c.a[0,0,0,0],torch.tensor(3.))

    def test_geometry_and_prompt_regions(self):
        for length in (7, 10, 16, 31, 46, 61):
            for n in range(1,5):
                with self.subTest(length=length,n=n):
                    p = lokken(make_model(), context_length=8*(length-1)+1)
                    h = p.model_options['context_handler']
                    total = length+(n-1)*(length-5)
                    frames = (total-1)*8+1
                    if length==46:
                        self.assertEqual(frames,(361,689,1017,1345)[n-1])
                    v = torch.empty(1,2,total,1,1)
                    windows = h.get_context_windows(p.model,v,{})
                    self.assertEqual(len(windows),n)
                    prompts = [{"tag":i} for i in range(n)]
                    self.assertEqual([h.get_resized_cond(prompts,v,w)[0]["tag"] for w in windows],list(range(n)))
                    for audio in [round(frames*25/24),round(frames*25/24)+1]:
                        visited = [set(),set()]
                        for i,w in enumerate(windows):
                            indices = p.model.map_context_window_to_modalities(w.index_list,
                                                      [v.shape,(1,2,audio,2)],2)
                            self.assertEqual(indices[0],list(range(i*(length-5),i*(length-5)+length)))
                            for m,ix in enumerate(indices):
                                self.assertEqual(ix,list(range(ix[0],ix[-1]+1)))
                                visited[m].update(ix)
                        self.assertEqual(visited,[set(range(total)),set(range(audio))])

    def test_single_window_identity(self):
        for length in (10,46):
            for m in (None,0.,0.3):
                a=sample(make_model(),n=1,length=length,mask=m)
                b=sample(lokken(make_model()),n=1,length=length,mask=m)
                self.assertEqual(a.cb,b.cb)
                for x,y in zip(a.result,b.result):
                    self.assertTrue(torch.equal(x,y))

    def test_failure_and_cancellation(self):
        for err in (mm.InterruptProcessingException, RuntimeError):
            model=lokken(make_model())
            g=Guider_LTXAVDualCFG(model)
            def fail(c):
                if 2 in c.tags:
                    self.assertEqual(g._v_numel,46*128*4)
                    raise err()
            model.model.failure=fail
            with self.assertRaises(err):
                sample(model,mask=0.3,guider=g,cfg=(2.,3.))
            self.assertEqual(g._v_numel,87*128*4)
            self.assertIsNone(model.model_options["context_handler"].reference)
            self.assertEqual(len(g.conds["positive"]),2)
            self.assertEqual(g.inner_model.latent_shapes[0][2],87)
            for items in g.conds.values():
                for item in items:
                    mc=item["model_conds"]
                    self.assertNotIn("lokken_i2v_ref", mc)
                    self.assertEqual(mc["denoise_mask"].cond.shape[2],87)
                    self.assertEqual(mc["audio_denoise_mask"].cond.shape[2],718)
                    self.assertTrue(mc["denoise_mask"].cond[:,:,1:].all())
            model.model.failure=None
            good=sample(model,guider=g,cfg=(2.,3.))
            self.assertEqual(g._v_numel,87*128*4)
            self.assertTrue(all(x.isfinite().all() for x in good.result))

    def test_isolation_and_reuse(self):
        base=make_model()
        base.add_object_patch('test_table',torch.ones(1))
        a=lokken(base)
        b=lokken(base,sequential_steps=0)
        self.assertNotIn("context_handler",base.model_options)
        self.assertIsNot(a.model_options['context_handler'],b.model_options['context_handler'])
        self.assertEqual(a.object_patches,base.object_patches)
        self.assertEqual(base.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE),[])
        r=sample(a,n=4)
        ref=weakref.ref(r.calls[6].vm)
        first=[x.clone() for x in r.result]
        del r
        a.model.calls.clear()
        gc.collect()
        self.assertIsNone(ref())
        repeat=sample(a,n=4,callback=False)
        self.assertFalse(repeat.cb)
        for x,y in zip(first,repeat.result):
            self.assertTrue(torch.equal(x,y))

    def test_diagnostics(self):
        base=make_model()
        for bad in (dict(context_length=360),dict(context_overlap=41),dict(context_overlap=368),
                    dict(context_overlap=0),dict(carry_frames=5),dict(carry_frames=48),
                    dict(sequential_steps=-1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lokken(base,**bad)
        with self.assertRaisesRegex(ValueError,"already active"):
            lokken(lokken(base))
        with self.assertRaisesRegex(ValueError,"audiovisual"):
            lokken(SimpleNamespace(model=object()))
        with self.assertRaisesRegex(ValueError,"guide frames"):
            sample(lokken(base),extra=dict(guide_attention_entries=[dict(latent_shape=[1,2,2])]))

    def test_handoff_and_causal_context(self):
        # The second window must see its local predecessor at joint time,
        # without an extra audio slice or a new copy of the I2V mask.
        r=sample(lokken(make_model(),persistent_i2v_reference=False),mask=0.,n=4)
        for i in range(1,4):
            prev,cur=r.calls[20+i-1:20+i+1]
            self.assertEqual(cur.window.causal_anchor_index,41*i-1)
            self.assertTrue(torch.equal(prev.v[:,:,-6:],cur.v[:,:,:6]))
            self.assertTrue(cur.vm.all())
            self.assertTrue(cur.am.all())
            a0=cur.window.modality_windows[1].index_list[0]
            a1=prev.window.modality_windows[1].index_list[-1]+1
            self.assertTrue(torch.equal(prev.a[:,:,-(a1-a0):],cur.a[:,:,:a1-a0]))
            warm=r.calls[i*5]
            self.assertEqual(warm.a.shape,cur.a.shape)
            self.assertTrue((warm.v[:,:,3:5]==i).all())
            self.assertTrue((warm.a[:,:,:a1-a0]==i).all())
            self.assertTrue((warm.am[:,:,:a1-a0]==0).all())
            self.assertTrue(warm.am[:,:,a1-a0:].all())
            self.assertTrue((warm.vm[:,:,:3]==1).all())
        self.assertTrue((r.result[0][:,:,0]==9).all())

    def test_all_sequential_first_owner(self):
        r=sample(lokken(make_model(),sequential_steps=8),n=3)
        v,a=r.result
        for i in range(3):
            start=0 if i==0 else 46+41*(i-1)
            end=46+41*i
            self.assertTrue((v[:,:,start:end]==i+1).all())
            self.assertTrue((a[:,:,round(start*a.size(2)/128):round(end*a.size(2)/128)]==i+1).all())
        self.assertEqual(len(r.cb),24)

    def test_shared_prompt_and_variable_audio(self):
        for audio in (717,718,719):
            r=sample(lokken(make_model()),prompts=1,audio_t=audio)
            self.assertTrue(all(c.tags==[1] for c in r.calls))
            self.assertTrue(all((x==1).all() for x in r.result))

    def test_short_prompt_routing(self):
        for n in (3,4):
            for steps in (0,5):
                p=lokken(make_model(),context_length=49,sequential_steps=steps)
                r=sample(p,n=n,length=7)
                order=list(range(1,n+1))
                warm=[tag for tag in order for _ in range(steps)]
                self.assertEqual([c.tags[0] for c in r.calls],warm+order*(8-steps))
                h=p.model_options['context_handler']
                v=torch.empty(1,2,7+2*(n-1),1,1)
                windows=h.get_context_windows(p.model,v,{})
                self.assertNotEqual([w.get_region_index(n) for w in windows],list(range(n)))
                other=[{"tag":0},{"tag":1}]
                for w in windows:
                    self.assertEqual(h.get_resized_cond(other,v,w)[0]["tag"],w.get_region_index(2))

    def test_shifted_final_window_and_no_split(self):
        for split in (True,False):
            p=lokken(make_model(),split_conds_to_windows=split)
            h=p.model_options['context_handler']
            v=torch.empty(1,2,90,1,1)
            windows=h.get_context_windows(p.model,v,{})
            self.assertEqual([w.index_list[0] for w in windows],[0,41,44])
            tags=[{"tag":i} for i in range(3)]
            for i,w in enumerate(windows):
                self.assertEqual(h.get_resized_cond(tags,v,w),[tags[i]] if split else tags)

    def test_dual_split_entire_window(self):
        for cfg in ((2.,3.),(1.,2.),(2.,1.),(2.,2.)):
            p=lokken(make_model())
            results=[]
            def trace(args):
                results.append(unpack_latents(args['denoised'],p.model.latent_shapes))
                return args['denoised']
            p.set_model_sampler_post_cfg_function(trace)
            r=sample(p,cfg=cfg,prompts=1)
            self.assertEqual(len(results),13)
            for i,(v,a) in enumerate(results):
                self.assertEqual(v.shape[2],46 if i<10 else 87)
                torch.testing.assert_close(v,torch.full_like(v,cfg[0]))
                torch.testing.assert_close(a,torch.full_like(a,cfg[1]))
            self.assertEqual(r.guider._v_numel,87*128*4)

    def test_handoff_state_and_seeds(self):
        # Record real sampler boundaries; compare first-owner rows in both streams.
        p=lokken(make_model())
        trace=[]
        real=samplers.KSAMPLER.sample
        def spy(sampler,g,sigmas,args,cb,z,initial,mask,quiet):
            shapes=g.inner_model.latent_shapes
            start=g.inner_model.model_sampling.noise_scaling(sigmas[0],z,initial)
            out=real(sampler,g,sigmas,args,cb,z,initial,mask,quiet)
            end=g.inner_model.model_sampling.noise_scaling(sigmas[-1],torch.zeros_like(out),out)
            trace.append((args['seed'],unpack_latents(start,shapes),unpack_latents(end,shapes)))
            return out
        with patch.object(samplers.KSAMPLER,'sample',spy):
            r=sample(p,n=3)
        self.assertEqual([t[0] for t in trace],[123,124,125,123])
        for stream,total in enumerate([128,r.shapes[1][2]]):
            for i,(_,_,end) in enumerate(trace[:3]):
                start=0 if not i else round((41*i+5)*total/128)
                stop=round((41*i+46)*total/128)
                handoff=trace[3][1][stream][:,:,start:stop]
                torch.testing.assert_close(handoff,end[stream][:,:,-(stop-start):])

    def test_repeated_seed_and_independent_warm_noise(self):
        p=lokken(make_model())
        a=sample(p)
        b=sample(p)
        other=sample(p,seed=456)
        for x,y,z in zip(a.calls,b.calls,other.calls):
            self.assertTrue(torch.equal(x.v,y.v))
            self.assertTrue(torch.equal(x.a,y.a))
            self.assertFalse(torch.equal(x.v,z.v))
        self.assertFalse(torch.equal(a.calls[0].v,a.calls[5].v))

    def test_lokken_lora(self):
        loader = PACK.power_lora_loader
        base=make_model()
        base.model.model_config=SimpleNamespace(unet_config={})
        net=torch.nn.Module()
        net.dtype=torch.float32
        net.patchifier=base.model.diffusion_model.patchifier
        net.a_patchifier=base.model.diffusion_model.a_patchifier
        base.model.diffusion_model=net
        net.linear=torch.nn.Linear(4,2,bias=False)
        net.linear.weight.data.zero_()
        net.linear.comfy_force_forward=False
        data={"diffusion_model.linear.lora_A.weight":torch.ones(1,4),
              "diffusion_model.linear.lora_B.weight":torch.ones(2,1)}
        for mode in ("Auto","Bypass"):
            with patch.object(loader.folder_paths,"get_full_path_or_raise",return_value="fixture"), \
                 patch.object(loader,"_read_adapter",return_value=(data.copy(),{})):
                adapted,_=loader.PowerLoraLoader().apply(base,mode,
                      '[{"lora":"fixture","strength":1,"on":true}]')
            p=lokken(adapted)
            banks=p.get_additional_models()
            self.assertEqual(len(banks),int(mode=="Bypass"))
            for b in banks:
                b.patch_model(CPU)
            p.patch_model(CPU,load_weights=not banks)
            try:
                def check(c):
                    self.assertTrue((net.linear(torch.ones(1,4))==4).all())
                p.model.failure=check
                r=sample(p)
                self.assertEqual(len(r.calls),16)
            finally:
                p.unpatch_model(CPU)
                for b in banks:
                    b.unpatch_model(CPU)
            self.assertFalse(net.linear.comfy_force_forward)
            self.assertTrue((net.linear(torch.ones(1,4))==0).all())

    def test_fusion_modes(self):
        for fuse in cw.ContextFuseMethods.LIST_STATIC:
            with self.subTest(fuse=fuse):
                r=sample(lokken(make_model(),fuse_method=fuse),prompts=1)
                for t in r.result:
                    torch.testing.assert_close(t,torch.ones_like(t))

    def test_joint_zero_overlap_and_minimum_linear_overlap(self):
        linear = cw.ContextFuseMethods.OVERLAP_LINEAR
        with self.assertRaisesRegex(ValueError, "overlap-linear.*at least 8 frames.*Pyramid"):
            lokken(make_model(), sequential_steps=0, context_overlap=0, fuse_method=linear)

        for fuse in cw.ContextFuseMethods.LIST_STATIC:
            frames = 8 if fuse == linear else 0
            with self.subTest(fuse=fuse, frames=frames):
                p = lokken(make_model(), sequential_steps=0, context_overlap=frames, fuse_method=fuse)
                run = sample(p, overlap=frames // 8, prompts=1)
                for stream in run.result:
                    torch.testing.assert_close(stream, torch.ones_like(stream))

    def test_causal_grid(self):
        from comfy.ldm.lightricks.symmetric_patchifier import latent_to_pixel_coords
        patchifier=SymmetricPatchifier(1,start_end=True)
        def intervals(t):
            grid=patchifier.get_latent_coords(t,1,1,1,CPU)
            return latent_to_pixel_coords(grid,(8,32,32),causal_fix=True)[0,0]
        warm,joint=intervals(46),intervals(47)[1:]
        self.assertEqual(warm[0].tolist(),[0,1])
        self.assertEqual(joint[0].tolist(),[1,9])
        self.assertTrue(torch.equal(warm[1:]+8,joint[1:]))
        self.assertTrue(torch.equal(warm[5:]-warm[3],joint[5:]-joint[3]))

    def test_warm_and_joint(self):
        run = sample(lokken(make_model()), n=3)
        self.assertEqual(len(run.calls), 3*8)
        self.assertEqual([c.tags for c in run.calls], [[i] for i in [1]*5+[2]*5+[3]*5+[1,2,3]*3])
        self.assertEqual([c.v.shape[2] for c in run.calls], [46]*15+[46,47,47]*3)
        self.assertEqual(run.cb, [(i,18,run.shapes) for i in range(18)])
        self.assertEqual([tuple(p.shape) for p in run.result], run.shapes)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], '-v', *args])
