"""Optional ViT-B/16 re-evaluation of user-supplied C and E images."""
from pathlib import Path
import argparse,json
import torch,clip
from PIL import Image
import torch.nn.functional as F
p=argparse.ArgumentParser()
for name in ("pie","weights","without","full","out"):
    p.add_argument("--"+name,type=Path,required=True)
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
groups=json.loads((root/"inputs/pairs.json").read_text())
mapping=json.loads((args.pie/"mapping_file.json").read_text(encoding="utf-8-sig"))
items={x["id"]:{"image":args.pie/"annotation_images"/mapping[x["id"]]["image_path"]} for x in json.loads((root/"inputs/cases.json").read_text())}
model,proc=clip.load(str(args.weights),device="cuda",jit=False)
model.eval().float()
ids=[k for k in items if groups[k]]
stats={}
with torch.inference_mode():
 for s in range(0,len(ids),16):
    batch=ids[s:s+16]
    imgs=[];txt=[]
    for k in batch:
        for path in [items[k]['image'],args.without/(k+'.png'),args.full/(k+'.png')]:
            with Image.open(path) as im:imgs.append(proc(im.convert('RGB')))
        for p,q,_,r in groups[k]:txt.extend([p,q,r])
    v=F.normalize(model.encode_image(torch.stack(imgs).cuda()).float(),dim=-1).reshape(-1,3,512)
    t=F.normalize(model.encode_text(clip.tokenize(txt,truncate=True).cuda()).float(),dim=-1).reshape(-1,3,512)
    j=0
    for i,k in enumerate(batch):
        n=len(groups[k])
        stats[k]=(v[i]@t[j:j+n].transpose(1,2)).cpu().tolist()
        j+=n
    print(s,len(stats))
assert len(stats)==565
args.out.write_text(json.dumps(stats))
