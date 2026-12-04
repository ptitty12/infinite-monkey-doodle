"""Progress bars for the marathon: per round, how much is scored and how long is left.
Usage: python scripts/progress.py   (rate assumed 33,000 drawings/s; add ~4 min of CLIP per pen slice)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from marathon import DEFAULT, MD  # noqa: E402

RATE = 33_000


def bar(f, w=30):
    f = max(0.0, min(1.0, f))
    return "[" + "#" * int(f * w) + "-" * (w - int(f * w)) + f"] {f * 100:5.1f}%"


def hms(s):
    h = s / 3600
    return f"{h:6.1f} h" if h < 48 else f"{h / 24:6.1f} days"


plan = json.loads((MD / "plan.json").read_text()) if (MD / "plan.json").exists() else DEFAULT
done, bf = {}, {}
for p in plan["pens"]:
    f = ROOT / "runs" / "hunt" / p / "state.json"
    st = json.loads(f.read_text()) if f.exists() else {}
    done[p] = st.get("done", 0)
    cf = st.get("classes_from", st.get("done", 0))
    bf[p] = max(0, cf - st.get("bf_done", 0)) if "classes_from" in st else st.get("done", 0)
backfill = sum(bf.values())
print(f"Scored so far: {sum(done.values()):,} drawings ({backfill:,} still to back-score for categories)\n")
cum = backfill / RATE
prev = None
for r, base in enumerate(plan["rounds"], 1):
    tgt = {p: int(base * plan["weights"].get(p, 1)) for p in plan["pens"]}
    need = sum(max(0, tgt[p] - done[p]) for p in plan["pens"])
    total = sum(tgt.values())
    lo = sum(prev.values()) if prev else 0
    got = sum(min(done[p], tgt[p]) for p in plan["pens"]) - lo
    secs = need / RATE + (r == 1) * 0 + len(plan["pens"]) * 240
    if r == 1:
        secs += backfill / RATE
    if need == 0 and not (r == 1 and backfill):
        secs = 0
    cum += secs - (backfill / RATE if r == 1 else 0)
    cum_r = cum + (backfill / RATE)
    print(f"Round {r}: {base / 1e6:>6,.0f}M per pen ({total / 1e9:5.2f}B total)  {bar(got / max(total - lo, 1))}"
          f"  left {hms(secs)}  done by ~{hms(cum_r)} from now")
    prev = tgt
