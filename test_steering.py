"""CPU smoke test for steering, with synthetic features and no model downloads."""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from steering import LAYERS, Control, audit


def test(rank):
    torch.manual_seed(17)
    blocks = [torch.nn.Identity() for _ in range(15)]
    pipe = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=blocks))
    fields = {l: torch.randn(30, 4, 12) for l in LAYERS}
    weight = torch.tensor([0., .25, .75, 1.])
    anchor = {l: F.normalize(torch.randn(12), dim=0) for l in LAYERS}
    basis = {l: torch.linalg.qr(torch.randn(12, 2)).Q[:, :rank] for l in LAYERS}
    w = weight.view(-1, 1)
    with Control(pipe, fields, weight, anchor, basis) as ctl:
        for step in range(30):
            for l in LAYERS:
                h = torch.randn(4, 4, 12)
                _, edited = blocks[l]((None, h))
                assert torch.equal(edited[:3], h[:3])
                delta = edited[3] - h[3]
                assert delta[0].abs().max() == 0
                x = fields[l][step]
                regional = (x*w).sum(0)/w.sum()
                scale = h[2].square().mean().sqrt() * 12**.5
                d = (.65*x + .35*regional)*w + .035*scale*anchor[l]*(1.65*w).clamp(max=1)
                q = basis[l]
                residual = d @ (torch.eye(12)-q@q.T)
                lengths = (1-w)*residual.norm(dim=1,keepdim=True) + w*d.norm(dim=1,keepdim=True)
                torch.testing.assert_close(delta, F.normalize(residual,dim=1)*lengths,
                                           atol=2e-6, rtol=2e-5)
    assert all(not block._forward_hooks for block in blocks)
    print("rank", rank, audit(ctl))


if __name__ == "__main__":
    for rank in range(3):
        test(rank)
