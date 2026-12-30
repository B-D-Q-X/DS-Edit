"""Optional runner for the 20-image controlled study. Use one output directory per variant."""
import sys
from pathlib import Path
import json
import runpy

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import protocol
strengths = dict(s000=0., s015=.015, s025=.025, full=.035, s045=.045, s055=.055,
                 no_recovery=.035, fixed=.035, mid=.035, no_basis=.035)
if len(sys.argv)<3 or sys.argv[1] not in strengths or sys.argv[2] not in ("generate","score"):
    raise SystemExit("Usage: python diagnostics/replay.py VARIANT generate|score --pie ... --models ... --out ...")
variant, action = sys.argv[1:3]
del sys.argv[1:3]
options = protocol.options

def selected_cases():
    args, cases = options()
    if args.fresh or args.limit!=700:
        raise ValueError("Use cached inputs and omit --limit.")
    if variant != "no_basis":
        selected = protocol.load(here/"sensitivity.json")
        cases = [r for r in cases if r["id"] in selected]
    return args, cases

protocol.options = selected_cases
if action == "generate":
    import steering
    if variant == "mid":
        steering.LAYERS = (6,12,18)
    class Variant(steering.Control):
        anchor_coeff = strengths[variant]

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.recover = variant != "no_recovery"
    steering.Control = Variant
    load = protocol.load
    def read_variant(path):
        result = load(path)
        if path != protocol.INPUT/"pairs.json":
            return result
        if variant == "no_basis":
            return {k:[] for k in result}
        if variant == "fixed":
            contrasts = [("smooth metal","rusty metal"),("plastic","wooden"),("glossy","matte"),
                         ("round","square"),("wide","narrow"),("tall","short"),
                         ("against a plain wall","in a forest"),("in a studio","on a street"),
                         ("on a plain floor","on patterned tiles")]
            bank = [[f"A photograph of a {c} {a} {n}" if i<6 else f"A photograph of a {c} {n} {a}"
                     for c,n in (("blue","vase"),("white","chair")) for a in pair]
                    for i,pair in enumerate(contrasts)]
            return {k:bank for k in result}
        return result
    protocol.load = read_variant

runpy.run_path(str(here.parent/(action+".py")),run_name="__main__")
