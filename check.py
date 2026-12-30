"""CPU-only verification of cached selections and aggregate results."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from protocol import ROOT, INPUT, METRICS, load, select


def check_inputs():
    cases = load(INPUT/"cases.json")
    plans, anchors, pairs = [load(INPUT/(n+".json")) for n in ("plans","anchors","pairs")]
    ids = {r["id"] for r in cases}
    assert len(ids) == len(cases) == 700
    assert ids == plans.keys() == pairs.keys() == anchors.keys()
    pool = defaultdict(list)
    for r in load(INPUT/"verification.json"):
        order = sorted(range(3), key=lambda i: -r["scores"][i])
        assert r["winner"] == order[0]
        assert abs(r["margin"] - (r["scores"][order[0]]-r["scores"][order[1]])) < 1e-6
        winners = [max(range(3), key=lambda i: r["scores_two"][i][j]) for j in (0,1)]
        assert r["agree"] == all(i == order[0] for i in winners)
        pool[r["id"]].append(r)
    assert pool.keys() == ids
    for k in ids:
        assert len(anchors[k]) == 4 and len(plans[k]["factors"]) == 5
        assert select(plans[k], pool[k]) == pairs[k], k
    ranks = Counter(map(len, pairs.values()))
    assert ranks == {0:135, 1:248, 2:317}
    print("700 plans, 2800 CLIP decisions, 700 anchors. Basis ranks:", dict(ranks))
    return ids


def summarize(rows, reference):
    expected = [6.22,31.19,21.29,13.58,93.18,25.65,22.21]
    for name, goal in zip(METRICS, expected):
        vals = [float(r[name]) for r in rows if r[name] not in ("",None)]
        assert all(map(math.isfinite, vals))
        avg = mean(vals) if vals else None
        if reference:
            assert len(vals) == (556 if "unedit" in name else 700)
            assert round(avg,2) == goal
        print(name, len(vals), "n/a" if avg is None else format(avg,".6f"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, help="Aggregate new scores instead of reference data")
    p.add_argument("--limit", type=int, default=700)
    args = p.parse_args()
    ids = check_inputs()
    if args.out:
        assert 1 <= args.limit <= 700
        rows = [load(args.out/"scores"/(x["id"]+".json"))
                for x in load(INPUT/"cases.json")[:args.limit]]
    else:
        with (ROOT/"reference.csv").open(encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 700 and {r["id"] for r in rows} == ids
    summarize(rows, args.out is None)
