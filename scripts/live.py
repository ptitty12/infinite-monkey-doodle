"""Live status of the long hunt as a page anyone can open: the `live` branch of the GitHub repo.

build() writes runs/live/README.md (status, per-pen table, best monkeys so far, best drawing
per category) plus its images; publish() commits that folder as a single parentless commit and
force-pushes it to refs/heads/live, so the branch never grows a history and main is untouched.
marathon.py calls both every few minutes; run this script directly to refresh once.

Only progress lines and drawings go out: no local paths, no tracebacks.
Usage: python scripts/live.py [--no-push]
       python scripts/live.py --final   # the finished hunt's page, results/README.md on main
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from drawwalk import gallery  # noqa: E402
from drawwalk.configs import CONFIGS, SHAPE_PENS  # noqa: E402

LIVE = ROOT / "runs" / "live"
RATE = 33000  # drawings/s, for estimates when no measured rate is available


def state(pen):
    f = ROOT / "runs" / "hunt" / pen / "state.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def fmt_dur(s):
    s = max(0, int(s))
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d}d {h}h" if d else f"{h}h {m:02d}m" if h else f"{m}m"


def remaining(st, target):
    if st is None:
        return target
    bf = max(0, st.get("classes_from", st["done"]) - st.get("bf_done", 0)) if "classes_from" in st else st["done"]
    return max(0, target - st["done"]) + bf


def monkey_sheet(path, n=24):
    from monkey_check import read_candidates
    cands = read_candidates(ROOT / "results" / "monkey")
    if not cands:
        return 0, {}
    per_pen = {}
    for c in cands:
        if c["clip_rank"] == 1:
            per_pen[c["pen"]] = per_pen.get(c["pen"], 0) + 1
    best = [c for c in cands if c["clip_rank"] == 1 and c["pen"] not in SHAPE_PENS]
    best.sort(key=lambda c: -c["joint"])
    best = best[:n]
    if best:
        tl = [gallery.tiles(CONFIGS[c["pen"]], [c["index"]], size=200)[0] for c in best]
        caps = [f"{c['pen'][:14]}\n#{c['index']:,}" for c in best]
        gallery.contact_sheet(tl, caps, 4, cap_h=34, fsize=14).save(path)
    return len(best), per_pen


def describe(a, states):
    """a = {"step": hunt|mine|monkey|site, "pen": ..., "target": ...} from marathon.py -> one sentence."""
    pen, st = a.get("pen"), states.get(a.get("pen"))
    if a["step"] == "hunt":
        if st is None:
            return f"starting the `{pen}` pen."
        if "classes_from" in st and st["bf_done"] < st["classes_from"]:
            return (f"rescoring `{pen}`'s first {st['classes_from']:,} drawings for every category "
                    f"({st['bf_done'] / st['classes_from']:.0%} done, about "
                    f"{fmt_dur((st['classes_from'] - st['bf_done']) / RATE)} left).")
        t = a["target"]
        return (f"drawing and scoring with `{pen}`: {st['done']:,} of {t:,} ({st['done'] / t:.0%}), "
                f"about {fmt_dur((t - st['done']) / RATE)} left in this slice.")
    if a["step"] == "mine":
        return f"CLIP is checking `{pen}`'s new best-per-category drawings."
    if a["step"] == "monkey":
        return f"CLIP is checking `{pen}`'s 20,000 most monkey-like drawings."
    return "rebuilding the gallery."


def hunt_dates():
    """First and last day a slice actually ran (slices that hunted for under a minute are skipped)."""
    f = ROOT / "runs" / "marathon" / "progress.jsonl"
    if not f.exists():
        return None, None
    recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    real = [r["time"][:10] for r in recs if r["hunt_seconds"] >= 60]
    return (real[0], real[-1]) if real else (None, None)


def build(activity=None, running=True, final=False):
    """Live page: runs/live/README.md plus copies of its images (pushed to the `live` branch).
    final=True: results/README.md on main, linking the images where they already are in the repo."""
    out = ROOT / "results" if final else LIVE
    out.mkdir(parents=True, exist_ok=True)

    def place(src, name):
        """-> the page's link to src: a copy next to the live page, or a relative link on main."""
        if not src.exists():
            return None
        if final:
            return os.path.relpath(src, out).replace(os.sep, "/")
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return name

    plan_f = ROOT / "runs" / "marathon" / "plan.json"
    plan = json.loads(plan_f.read_text()) if plan_f.exists() else {"pens": list(CONFIGS), "rounds": [0], "weights": {}}
    pens = [p for p in plan["pens"] if p in CONFIGS]
    states = {p: state(p) for p in pens}
    # current round: the first round in which some pen still has work
    rnd, left = len(plan["rounds"]), 0
    for r, base in enumerate(plan["rounds"]):
        left = sum(remaining(states[p], int(base * plan["weights"].get(p, 1))) for p in pens)
        if left > 0:
            rnd = r
            break
    total = sum(s["done"] for s in states.values() if s)
    deep = {}
    if (ROOT / "results" / "deep" / "summary.json").exists():
        deep = json.loads((ROOT / "results" / "deep" / "summary.json").read_text())
    sheet = ROOT / "results" / "monkey" / "best_both_models.png" if final else LIVE / "monkeys.png"
    n_monk, clip_monkeys = monkey_sheet(sheet)
    monkeys = place(sheet, "monkeys.png") if n_monk else None
    per_cat = place(ROOT / "results" / "deep" / "sheet_all.png", "best_per_category.png")
    land = ROOT / "site" / "landing" / "monkey.png"
    landing = None
    if land.exists() and final:
        landing = place(land, "")
    elif land.exists():
        Image.open(land).resize((512, 512), Image.LANCZOS).save(LIVE / "landing.png", optimize=True)
        landing = "landing.png"
    sheets = {p: place(ROOT / "results" / "deep" / f"sheet_{p}.png", f"sheets/{p}.png") for p in pens}

    now = time.strftime("%Y-%m-%d %H:%M %Z")
    if final:
        d0, d1 = hunt_dates()
        L = ["# Hunt results", "",
             f"**Finished.** {total:,} random drawings scored{f' between {d0} and {d1}' if d0 else ''}, "
             f"at about {RATE:,} per second on one GPU. Pens ran in rounds, the most monkey-productive first, "
             f"so they got the most drawings; the hunt was stopped during round {rnd + 1} of {len(plan['rounds'])}.", "",
             "Every drawing regenerates exactly from its pen and number (see [PENS.md](../PENS.md)). "
             "Nothing here has been judged by people yet.", ""]
    else:
        L = ["# Draw Walk: live status", ""]
        if running:
            L.append(f"**Running.** Updated {now}. This page refreshes about every 10 minutes; if the time above is "
                     f"more than 20 minutes old, the hunt is not running (computer asleep, closed or stopped).")
        else:
            L.append(f"**Stopped** at {now}. Everything is checkpointed; it resumes where it left off when restarted.")
        L.append("")
        if activity and running:
            L.append(f"Now: {describe(activity, states)}")
            L.append("")
        if rnd < len(plan["rounds"]):
            base = plan["rounds"][rnd]
            L.append(f"Round {rnd + 1} of {len(plan['rounds'])}: every pen to {base:,} drawings "
                     f"(x2 for {', '.join(k for k, v in plan['weights'].items() if v == 2)}). "
                     f"About {fmt_dur(left / RATE)} of GPU time left in this round, plus a few minutes of CLIP "
                     f"checks per pen.")
        L += ["", f"**{total:,} drawings scored so far**, at about {RATE:,} per second.", ""]
    L += ["## Best monkeys" if final else "## Best monkeys so far", "",
          "Random-walk pens only, ranked by how sure both models are (the sketch classifier and CLIP, which must "
          "independently pick monkey out of 345 labels). Not yet judged by people.", ""]
    L += [f"![best monkeys]({monkeys})" if monkeys else "_No checked candidates yet._", ""]
    if landing:
        L += ["Current pick for the landing page (`rorschach_lift`, a mirrored random walk):", "",
              f'<img src="{landing}" width="300" alt="current landing-page monkey">', ""]
    head = ["Pen", "Drawings"] + ([] if final else ["This round"]) + [
        "Monkey >= 0.99", "Best monkey p", "CLIP also says monkey", "Both models agree (other things)", "Categories"]
    L += ["## Every pen", "", "| " + " | ".join(head) + " |",
          "|---|" + "---:|" * (len(head) - 1)]
    for p in pens:
        s = states[p]
        tgt = int(plan["rounds"][min(rnd, len(plan["rounds"]) - 1)] * plan["weights"].get(p, 1))
        name = f"[{p}]({sheets[p]})" if sheets[p] else p
        if p in SHAPE_PENS:
            name += " (shapes)"
        lead = [name, f"{s['done']:,}" if s else "0"] + ([] if final else [f"{tgt:,}"])
        if s is None:
            L.append("| " + " | ".join(lead + [""] * 5) + " |")
            continue
        if not final and "classes_from" in s and s["bf_done"] < s["classes_from"]:
            lead[1] += f" (rescoring {s['bf_done'] / s['classes_from']:.0%})"
        d = deep.get(p, {})
        L.append("| " + " | ".join(lead + [f"{s['counts']['0.99']:,}", f"{s['max_p']:.4f}",
                                            str(clip_monkeys.get(p, "")), str(d.get("agree_concrete", "")),
                                            str(d.get("categories_with_agreement", ""))]) + " |")
    L += ["", "Pen names link to that pen's best drawing per category. \"CLIP also says monkey\" counts, among the "
          "pen's 20,000 most monkey-like drawings, those CLIP ranks monkey first.", ""]
    L += ["## Best drawing per category" if final else "## Best drawing per category so far", "",
          "Across all pens: the classifier's label, confirmed as CLIP's own first choice. Unreviewed.", "",
          f"![best per category]({per_cat})" if per_cat else "_Not mined yet._", ""]
    if final:
        L += ["How it was run: [README](../README.md#the-monkey-hunt). Pens are fixed in PENS.md before they are scored; "
              "the models only sort what the pens made."]
        (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        return
    log = ROOT / "logs" / "marathon.log"
    if log.exists():
        lines = [x for x in log.read_text(errors="replace").splitlines() if x.startswith("[")][-12:]
        L += ["## Recent log", "", "```", *lines, "```", ""]
    repo = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    repo = repo.removesuffix(".git") if repo.startswith("https://") else ""
    L += [f"Code and method: [main branch]({repo}/tree/main). Pens are fixed in PENS.md before they are scored; the "
          "models only sort what the pens made."]
    (LIVE / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def git(*a, check=True):
    return subprocess.run(["git", *a], cwd=LIVE, capture_output=True, text=True, check=check).stdout.strip()


def publish():
    if not (LIVE / ".git").exists():
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        git("init", "-q")
        git("remote", "add", "origin", url)
    git("add", "-A")
    tree = git("write-tree")
    commit = git("commit-tree", tree, "-m", "Live status " + time.strftime("%Y-%m-%d %H:%M"))
    git("update-ref", "refs/heads/live", commit)
    r = subprocess.run(["git", "push", "-q", "-f", "origin", f"{commit}:refs/heads/live"], cwd=LIVE,
                       capture_output=True, text=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--stopped", action="store_true")
    ap.add_argument("--final", action="store_true", help="write the finished hunt's page to results/README.md (main)")
    args = ap.parse_args()
    if args.final:
        build(final=True)
        print("wrote results/README.md")
        return
    build(running=not args.stopped)
    if not args.no_push:
        print("pushed" if publish() else "push failed")


if __name__ == "__main__":
    main()
