"""Evaluate generated images with the DirectEdit metric implementation."""
import math
import os
import sys
from protocol import ROOT, METRICS, options, load, save

args, cases = options()
os.environ["TORCH_HOME"] = str(args.models/"torch")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT/"directedit"/"evaluation"))
from unittest.mock import patch
import torch
from PIL import Image
from evaluate import calculate_metric, mask_decode, MetricsCalculator

assert torch.cuda.device_count() == 1
torch.cuda.set_per_process_memory_fraction(.12)
# TorchMetrics uses this relative name for both CLIP weights and model type.
os.chdir(args.models)
assert (args.models/"openai"/"clip-vit-large-patch14").is_dir()
original = torch.hub.load


def local_dino(repo, name, *a, **kw):
    if repo == "facebookresearch/dino:main":
        return original(str(args.models/"dino"), name, *a, source="local", **kw)
    return original(repo, name, *a, **kw)


with patch.object(torch.hub, "load", local_dino):
    calc = MetricsCalculator("cuda")
mapping = load(args.pie/"mapping_file.json")
with torch.no_grad():
    for item in cases:
        k = item["id"]
        row = mapping[k]
        src = Image.open(item["image"]).convert("RGB")
        dst = Image.open(args.out/"edited"/(k+".png")).convert("RGB")
        assert src.size == dst.size == (512,512)
        mask = mask_decode(row["mask"])[:,:,None].repeat(3,axis=2)
        prompts = [row[x].replace("[","").replace("]","") for x in ("original_prompt","editing_prompt")]
        scores = {}
        for metric in METRICS:
            value = float(calculate_metric(calc, metric, src, dst, mask, mask, *prompts))
            if not math.isfinite(value):
                assert mask.all() and "unedit" in metric
                value = None
            scores[metric] = value
        save(args.out/"scores"/(k+".json"), scores)
        print(k, scores)
