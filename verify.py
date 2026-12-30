"""Optional CLIP re-scoring of the four non-target candidates."""
from protocol import INPUT, options, load, select, save

args, cases = options()
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer

assert torch.cuda.device_count() == 1
torch.cuda.set_per_process_memory_fraction(.12)
p = args.models/"clip-vit-large-patch14"
tok = CLIPTokenizer.from_pretrained(p, local_files_only=True)
proc = CLIPImageProcessor.from_pretrained(p, local_files_only=True)
model = CLIPModel.from_pretrained(p, local_files_only=True).eval().cuda()
plans = load(INPUT/"plans.json")
reference = load(INPUT/"pairs.json")
with torch.inference_mode():
    for item in cases:
        k = item["id"]
        plan = plans[k]
        texts = []
        for f in plan["factors"][1:]:
            for value in f["values"]:
                phrase = f["template"].format(value)
                texts.extend([plan["scene"]+". "+phrase+".", phrase.capitalize()+"."])
        image = Image.open(item["image"]).convert("RGB")
        result = model(**tok(texts, padding=True, return_tensors="pt").to("cuda"),
                       **proc(images=image, return_tensors="pt").to("cuda"))
        v = result.image_embeds[0]
        checks = []
        for j, x in enumerate(result.text_embeds.reshape(4,3,2,-1), start=2):
            sim = F.normalize(x.mean(1), dim=-1) @ v
            scores, order = sim.sort(descending=True)
            checks.append(dict(j=j, winner=int(order[0]), scores=sim.tolist(),
                               agree=bool(((x @ v).argmax(0) == order[0]).all()),
                               margin=float(scores[0]-scores[1])))
        pairs = select(plan, checks)
        save(args.out/"verified"/(k+".json"), dict(checks=checks, pairs=pairs,
                                                    matches_reference=pairs == reference[k]))
        print(k, len(pairs), pairs == reference[k])
