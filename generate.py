"""Run DS-Edit with the frozen per-image plans and general target anchors."""
import sys
from protocol import ROOT, INPUT, load, options, save

args, cases = options()
out = args.out
sys.path.insert(0, str(ROOT/"directedit"))
import torch
from PIL import Image
from mmdit.sd35_pipeline import StableDiffusion3Pipeline
from inversion.flow_direct_correction_inv_sd35 import Accurate_Inversion_SD3
from controller import attn_norm_ctrl_sd35 as ctrl
from depth_fields import estimate
from steering import Control, LAYERS, extract, audit

torch.manual_seed(2024)
assert torch.cuda.device_count() == 1, "Expose one CUDA device per process"
torch.cuda.set_per_process_memory_fraction(.21)
anchors = load(INPUT/"anchors.json")
groups = load(INPUT/"pairs.json")
if args.fresh:
    for item in cases:
        k = item["id"]
        groups[k] = load(out/"verified"/(k+".json"))["pairs"]
(out/"edited").mkdir(exist_ok=True)
pipe = StableDiffusion3Pipeline.from_pretrained(
    args.models/"stable-diffusion-3.5-medium", torch_dtype=torch.float16, local_files_only=True)
enc = [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3]
for module in enc + [pipe.transformer, pipe.vae]:
    module.eval().requires_grad_(False)


class CPUCache(dict):
    def __getitem__(self, key):
        return tuple(t.cuda() for t in super().__getitem__(key))


@torch.no_grad()
def edit(item, inv, cache):
    k = item["id"]
    folder = out/"records"/k
    folder.mkdir(exist_ok=True, parents=True)
    texts = [item["source"], item["target"]]
    ctrl.register_attention_control_sd35(pipe, None, None)
    with Image.open(item["image"]) as image:
        size = image.size
    lat, deltas = inv.euler_flow_inversion(prompt=texts[0], image=item["image"])
    fields, m, mask = estimate(pipe, cache, texts, lat, folder, (6,12,18)+LAYERS)
    vectors = [extract(pipe, cache, p) for p in groups[k]]
    shared = extract(pipe, cache, anchors[k])
    basis = {}
    for layer in LAYERS:
        if vectors:
            matrix = torch.stack([v[layer] for v in vectors], 1).float()
            q, r = torch.linalg.qr(matrix, mode="reduced")
            assert r.diag().abs().min() > .001
        else:
            q = shared[layer].new_empty((shared[layer].numel(), 0))
        basis[layer] = q
    ada = ctrl.Adalayernorm_replace(texts, 30, 0., pipe.tokenizer, pipe.tokenizer_3, device="cuda")
    att = ctrl.SD3attentionreplace(texts, 30, .3)
    ctrl.register_attention_control_sd35(pipe, att, ada)
    with Control(pipe, fields, m, shared, basis) as ctl:
        _, result = inv.direct_inversion(texts, ada, lat, deltas, size, mask)
    assert att.cur_step == 30 and result.size == (512,512)
    assert result.convert("L").getextrema()[1] > 0
    report = audit(ctl)
    report.update(rank=len(vectors), fresh=args.fresh, id=k)
    result.save(out/"edited"/(k+".png"))
    save(folder/"audit.json", report)
    print(k, report, flush=True)


# Bound host memory by caching prompt embeddings in batches.
with torch.no_grad():
    for start in range(0, len(cases), 40):
        batch = cases[start:start+40]
        pipe.transformer.cpu()
        pipe.vae.cpu()
        torch.cuda.empty_cache()
        for model in enc:
            model.cuda()
        inv = Accurate_Inversion_SD3(pipe, 30, "cuda", 1., 2., 0, str(out))
        cache = CPUCache()
        for item in batch:
            k = item["id"]
            prompts = [item["source"], item["target"]] + anchors[k]
            for pair in groups[k]:
                prompts.extend(pair)
            for prompt in prompts:
                if prompt not in cache:
                    cache[prompt] = tuple(t.cpu() for t in inv.get_embeddings(prompt))
        inv.get_embeddings = cache.__getitem__
        for model in enc:
            model.cpu()
        torch.cuda.empty_cache()
        pipe.vae.cuda()
        pipe.transformer.cuda()
        for item in batch:
            edit(item, inv, cache)
            torch.cuda.empty_cache()
