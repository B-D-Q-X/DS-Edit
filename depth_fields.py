"""Compare source and target prompt on exactly the same inversion state."""
import torch
import torch.nn.functional as F
from PIL import Image

@torch.no_grad()
def estimate(pipe,cache,texts,lat,folder,layers=(6,12,18)):
    emb,_,pool,_=[torch.cat(x) for x in zip(*(cache[t] for t in texts))]
    store={l:[] for l in layers}
    def capture(l):
        def fn(m,args,result):
            x=result[1].float()
            store[l].append((x[1]-x[0]).cpu())
        return fn
    handles=[pipe.transformer.transformer_blocks[l].register_forward_hook(capture(l)) for l in layers]
    sal=[]
    def unit(x):
        low,high=torch.quantile(x,torch.tensor([.35,.975],device=x.device))
        return ((x-low)/(high-low+1e-7)).clamp(0,1)
    try:
        for i,t in enumerate(pipe.scheduler.timesteps):
            v=pipe.transformer(hidden_states=lat[-i-2].repeat(2,1,1,1),timestep=t.expand(2),
               encoder_hidden_states=emb,pooled_projections=pool,return_dict=False)[0].float()
            if 5<=i<=24:
                diff=(v[1]-v[0]).square().mean(0).sqrt()[None,None]
                sal.append(unit(F.avg_pool2d(diff,4,2,1,count_include_pad=False)))
    finally:
        for h in handles: h.remove()
    fields={l:torch.stack(items).cuda() for l,items in store.items()}
    scores=[unit(torch.stack(sal).mean(0))]
    for layer in (6,12,18):
        d=fields[layer]
        mag=d.square().mean(-1).sqrt().view(-1,1,32,32)
        scores.append(unit(torch.stack([unit(x) for x in mag[5:25]]).mean(0)[None]))
    m=.5*scores[0]+.5*torch.stack(scores[1:]).mean(0)
    m=F.avg_pool2d(m,3,1,1,count_include_pad=False)
    m=unit(m)
    def pil(x):
        y=F.interpolate(x,(512,512),mode='bilinear',align_corners=False)
        return Image.fromarray((y[0,0]*255).round().byte().cpu().numpy())
    pil(m).save(folder/'attention.png')
    mask=pil(((m-.17)/.21).clamp(0,1))
    mask.save(folder/'pred.png')
    return fields,m,mask
