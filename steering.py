"""Local directions, paired attribute readout and target-only intervention."""
import torch
import torch.nn.functional as F

LAYERS=(2,8,14)

@torch.no_grad()
def extract(pipe,cache,prompts):

    emb,_,pooled,_=[torch.cat(v) for v in zip(*(cache[t] for t in prompts))]
    states={l:[] for l in LAYERS}
    def collect(l):
        def hook(mod,args,res):
            h=res[1].float()
            states[l].append((h[1::2]-h[::2]).mean((0,1)))
        return hook
    handles=[pipe.transformer.transformer_blocks[l].register_forward_hook(collect(l)) for l in LAYERS]
    try:
        z=torch.randn((2,16,48,48),generator=torch.Generator().manual_seed(712)).half().cuda()
        for i in [0,5,10,15,20,25]:
            v=pipe.transformer(hidden_states=z.repeat_interleave(2,0),
                timestep=pipe.scheduler.timesteps[i].expand(4),encoder_hidden_states=emb,
                pooled_projections=pooled,return_dict=False)[0]
            z=(z.float()+(pipe.scheduler.sigmas[i+5]-pipe.scheduler.sigmas[i])*v[::2].float()).half()
    finally:
        for h in handles: h.remove()
    return {l:F.normalize(torch.stack(seq).mean(0),dim=0) for l,seq in states.items()}


class LocalSteer:
    def __init__(self,pipe,fields,m,shared=None):
        self.pipe=pipe
        self.directions={}
        w=m.flatten().view(1,-1,1)
        for l in LAYERS:
            x=fields[l]
            pooled=(x*w).sum(1,keepdim=True)/w.sum().clamp_min(1)
            self.directions[l]=(.65*x+.35*pooled)*w
        self.shared=shared
        self.region=(w*1.65).clamp(max=1)
        self.steps={l:0 for l in LAYERS}
    def __enter__(self):
        self.handles=[self.pipe.transformer.transformer_blocks[l].register_forward_hook(self.hook(l)) for l in LAYERS]
        return self
    def __exit__(self,exc,*rest):
        for h in self.handles: h.remove()
        if exc is None: assert all(v==30 for v in self.steps.values())


class Control(LocalSteer):
    anchor_coeff = 0.035
    def __init__(self,pipe,fields,m,shared,qs):
        super().__init__(pipe,fields,m,shared)
        self.qs={}
        self.recover=True
        self.weight=m.float().reshape(1,-1,1).clamp(0,1)
        self.stats=[]
        for l,q in qs.items():
            self.qs[l]=q

    def hook(self,l):
        q=self.qs[l]
        def fn(module,args,res):
            ctx,h=res
            assert len(h)==4
            i=self.steps[l]
            self.steps[l]+=1
            d=self.directions[l][i:i+1].float()
            if self.shared is not None:
                scale=h[2:3].float().square().mean().sqrt()*h.shape[-1]**.5
                d=d+self.anchor_coeff*scale*self.shared[l]*self.region
            y=d-(d@q)@q.T
            norm=lambda x:torch.linalg.vector_norm(x,dim=-1,keepdim=True)
            a,b=norm(d),norm(y)
            if self.recover:
                y=y*(1+self.weight*(a/b.clamp_min(1e-20)-1))
            err=(norm(y)-(b+self.weight*(a-b))).abs()/a.clamp_min(1e-20)
            self.stats.append(torch.stack([a.square().sum(),b.square().sum(),err.max(),(y@q).square().sum()]))
            return ctx,torch.cat((h[:3],(h[3:].float()+y).to(h.dtype)))
        return fn

    def audit(self):
        assert len(self.stats)==90
        a,b,err,res=torch.stack(self.stats).T
        assert torch.isfinite(torch.stack(self.stats)).all()
        if self.recover: assert err.max()<1e-5
        assert res.sum()/a.sum()<1e-8
        return dict(removed=float(1-b.sum()/a.sum()),max_norm_error=float(err.max()),residual=float(res.sum()/a.sum()))


def audit(ctl):
    report=ctl.audit()
    stats=torch.stack(ctl.stats).reshape(30,3,4)
    energies=stats[:,:,:2].sum(0)
    report['layer_removed']=(1-energies[:,1]/energies[:,0].clamp_min(1e-20)).tolist()
    report['injection_energy']=float(energies[:,0].sum())
    return report
