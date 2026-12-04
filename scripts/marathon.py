"""Keep every pen hunting for as long as the machine is left alone.

Work is done in rounds. In round r each pen is brought up to rounds[r] * weight(pen)
drawings (hunt.py, which resumes from its checkpoint). After each pen's slice:
  mine.py          CLIP on the pen's per-category leaderboards (results/deep/)
  monkey_check.py  CLIP + stability on the pen's monkey leaderboard (results/monkey/)
  build_gallery.py, build_site.py   so site/ data is always current
Every --live-every seconds a thread rebuilds the live status page (scripts/live.py) and pushes it
to the `live` branch on GitHub, so progress can be followed from any browser.
The plan is re-read before every slice, so pens, weights and rounds can be changed
while it runs. Stop: create runs/STOP (the running hunt checkpoints and exits, then
the marathon exits), or simply kill it: every checkpoint is atomic, at most ~30 s is lost.

Usage: python scripts/marathon.py
Plan: runs/marathon/plan.json (written with the defaults below on first run)
Progress: runs/marathon/progress.jsonl (one record per finished slice)
"""
import argparse
import json
import subprocess
import threading
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from drawwalk.configs import CONFIGS  # noqa: E402

DEFAULT = {
    "rounds": [50_000_000, 200_000_000, 500_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000, 10_000_000_000],
    # monkey-productive pens first within each round
    "pens": ["rorschach_lift", "sprout_mirror", "rorschach", "curl_lift", "sprout", "curl", "primitives_mirror",
             "smooth", "lift", "strokes_smooth", "short", "baseline", "persistent", "strokes_straight", "primitives"],
    "weights": {"rorschach_lift": 2, "rorschach": 2, "sprout_mirror": 2},
    "monkey_top": 20000,
}
MD = ROOT / "runs" / "marathon"
ACTIVITY = {"step": "site"}
LIVE_LOCK = threading.Lock()
STOP = ROOT / "runs" / "STOP"
PY = sys.executable


def plan():
    f = MD / "plan.json"
    if not f.exists():
        MD.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(DEFAULT, indent=1))
    return json.loads(f.read_text())


def state(pen):
    f = ROOT / "runs" / "hunt" / pen / "state.json"
    return json.loads(f.read_text()) if f.exists() else None


def needs(pen, target):
    st = state(pen)
    if st is None:
        return True
    backfill_pending = "classes_from" not in st or st["bf_done"] < st["classes_from"]
    return st["done"] < target or backfill_pending


def run(args, label):
    t = time.time()
    r = subprocess.run([PY] + args, cwd=ROOT)
    if r.returncode not in (0, 3):
        print(f"[marathon] ERROR {label} exited {r.returncode}", flush=True)
    return r.returncode, time.time() - t


def total_done():
    return sum((state(p) or {}).get("done", 0) for p in CONFIGS)


def stay_awake():
    """Ask Windows not to idle-sleep while this process runs (released automatically when it exits)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def report(running=True):
    """Rebuild and push the live status page; never lets a failure stop the hunt."""
    try:
        import live
        with LIVE_LOCK:
            live.build(dict(ACTIVITY), running=running)
            if not live.publish():
                print("[marathon] live status push failed (will retry)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[marathon] live status failed: {type(e).__name__} (will retry)", flush=True)


def reporter(every):
    while True:
        report()
        time.sleep(every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-every", type=float, default=600, help="seconds between live status pushes; 0 = off")
    args = ap.parse_args()
    if STOP.exists():
        STOP.unlink()
    stay_awake()
    if args.live_every > 0:
        threading.Thread(target=reporter, args=(args.live_every,), daemon=True).start()
    try:
        hunt_loop()
    finally:
        if args.live_every > 0:
            ACTIVITY.clear()
            report(running=False)


def hunt_loop():
    print(f"[marathon] start; {total_done():,} drawings already scored across all pens", flush=True)
    r = 0
    while True:
        P = plan()
        if r >= len(P["rounds"]):
            print("[marathon] every round finished", flush=True)
            return
        base = P["rounds"][r]
        for pen in P["pens"]:
            P = plan()  # pick up edits between slices
            if pen not in CONFIGS or pen not in P["pens"]:
                continue
            target = int(base * P["weights"].get(pen, 1))
            if not needs(pen, target):
                continue
            ACTIVITY.update(step="hunt", pen=pen, target=target)
            code, secs = run(["scripts/hunt.py", "--pen", pen, "--n", str(target)], f"hunt {pen}")
            if code == 3 or STOP.exists():
                print("[marathon] stopped (runs/STOP)", flush=True)
                return
            if code != 0:
                # e.g. Windows shutting down for an update: every child then fails at once, and carrying on
                # would mark every remaining slice done. Stop; rerunning resumes from the checkpoints.
                print("[marathon] stopped: the hunt failed; run marathon.py again to resume", flush=True)
                return
            ACTIVITY.update(step="mine")
            run(["scripts/mine.py", "--pens", pen], f"mine {pen}")
            ACTIVITY.update(step="monkey")
            run(["scripts/monkey_check.py", "--pens", pen, "--top", str(P["monkey_top"])], f"monkey_check {pen}")
            ACTIVITY.update(step="site")
            run(["scripts/build_gallery.py"], "build_gallery")
            run(["scripts/build_site.py"], "build_site")
            st = state(pen)
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "round": r + 1, "pen": pen, "done": st["done"],
                   "hunt_seconds": round(secs), "total_all_pens": total_done()}
            with open(MD / "progress.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[marathon] round {r + 1} slice done: {pen} at {st['done']:,} "
                  f"({secs / 3600:.1f} h); all pens {rec['total_all_pens']:,}", flush=True)
            if STOP.exists():
                print("[marathon] stopped (runs/STOP)", flush=True)
                return
        print(f"[marathon] ROUND {r + 1} complete (base {base:,}); all pens {total_done():,}", flush=True)
        r += 1


if __name__ == "__main__":
    main()
