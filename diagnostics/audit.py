"""Reproduce supplementary tables from archived numeric records (Python + NumPy)."""
from pathlib import Path
import csv, json, collections
import numpy as np

ROOT = Path(__file__).resolve().parent
def read(f):
    return json.loads((ROOT / f).read_text(encoding="utf-8"))

def ci(x):
    x = x[np.isfinite(x)]
    draws = np.random.default_rng(2026).choice(x, (10000, len(x)), replace=True)
    return np.r_[x.mean(), np.quantile(draws.mean(1), [.025,.975])]

def probe():
    scores = read("attributes.json")
    assert len(scores)==565 and sum(map(len,scores.values()))==882
    # Each array has axes (protected attribute, source/C/E, observed/alt1/alt2).
    margins = [(x[:,:,0]-x[:,:,1:].max(-1))*100 for x in
               (np.asarray(scores[k]) for k in sorted(scores))]
    for v in [np.array([x.mean(0) for x in margins]),100*np.array([(x>0).mean(0) for x in margins])]:
        print("Source, C, E:",v.mean(0),"E - C mean, lower, upper:",ci(v[:,2]-v[:,1]))
    print("Attribute hits:",(np.concatenate(margins)>0).sum(0))

def tables():
    with (ROOT/"metrics.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    metrics=list(rows[0])[3:]
    assert len(rows)==3500
    def matrix(mode, cat=None):
        values={r["id"]:[float(r[m] or "nan") for m in metrics] for r in rows
            if r["mode"]==mode and (cat is None or r["category"]==cat)}
        return np.array([values[k] for k in sorted(values)])
    print(metrics)
    for mode in ("direct","mask","no_basis","no_anchor","full"):
        print(mode, np.nanmean(matrix(mode),0))
    for cat in sorted({x["category"] for x in rows}):
        v=matrix("full",cat)
        print(cat, len(v), np.isfinite(v[:,1]).sum(), np.nanmean(v,0),
              (v[:,-1]-matrix("mask",cat)[:,-1]).mean())
    scores=read("sensitivity.json")
    assert len(scores)==20
    def sample(mode):
        return np.array([[scores[k][mode][m] for m in metrics] for k in sorted(scores)],dtype=float)
    for mode in ("s000","s015","s025","full","s045","s055","no_recovery","fixed","mid"):
        a=sample(mode)
        ref=sample("s000" if mode.startswith("s") or mode=="full" else "full")
        print(mode,np.nanmean(a,0),"Edit CLIP & LPIPS differences",ci(a[:,-1]-ref[:,-1]),ci(a[:,2]-ref[:,2]))

if __name__=="__main__":
    probe()
    tables()
