"""Dataset bindings and verification logic. No model imports."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
METRICS = ("structure_distance", "psnr_unedit_part", "lpips_unedit_part",
           "mse_unedit_part", "ssim_unedit_part", "clip_similarity_target_image",
           "clip_similarity_target_image_edit_part")


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def save(p, value):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(p)


def select(plan, checks):
    # Factor 1 is the requested edit. Only factors 2 through 5 are eligible.
    pool = sorted(checks, key=lambda x: x["j"])
    assert [x["j"] for x in pool] == [2, 3, 4, 5]
    valid = [x for x in pool if x["agree"] and x["winner"] == 0 and x["margin"] >= .01]
    chosen = sorted(valid, key=lambda x: -x["margin"])[:2]
    pairs = []
    for x in pool:
        if x in chosen:
            f = plan["factors"][x["j"]-1]
            p, q, r = [plan["scene"]+". "+f["template"].format(v)+"." for v in f["values"]]
            pairs.append([p, q, p, r])
    return pairs


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pie", type=Path, required=True, help="PIE-Bench root")
    parser.add_argument("--models", type=Path, required=True, help="Local weights root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=700)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--fresh", action="store_true", help="Use pairs produced by verify.py")
    args = parser.parse_args()
    if not (0 <= args.shard < args.shards <= args.limit <= 700):
        parser.error("Require 0 <= shard < shards <= limit <= 700")
    for k in ("pie", "models", "out"):
        setattr(args, k, getattr(args, k).resolve())
    args.out.mkdir(exist_ok=True, parents=True)
    cases = load(INPUT/"cases.json")[:args.limit][args.shard::args.shards]
    mapping = load(args.pie/"mapping_file.json")
    for case in cases:
        case["image"] = str(args.pie/"annotation_images"/mapping[case["id"]]["image_path"])
        if not Path(case["image"]).is_file():
            raise FileNotFoundError(case["image"])
    return args, cases
