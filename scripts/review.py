"""Blind review of finalists, mixed with negative and positive controls.

  make   build shuffled, unlabeled tile grids + a hidden answer key
  score  compare a reviewer's blind answers with the key

Tiles come from: walk finalists (top concrete + top abstract + top by real-sketch
percentile, from each --runs), uniformly random walks (negative controls) and
real held-out Quick, Draw! sketches (positive controls). Reviewers see only a
number per tile. An answers file maps tile number -> {"see": [up to 3 names], "conf": 0|1|2}
(0 = nothing recognisable, 1 = weak / could be, 2 = clearly that). A tile counts
as "recognised" when the classifier's label (or the true label for real sketches)
is one of the reviewer's names, written before the key was opened.

Usage:
  python scripts/review.py make --runs baseline smooth --per-run 30
  python scripts/review.py score --answers results/review/answers_claude.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import gallery, pens  # noqa: E402
from drawwalk.configs import ABSTRACT  # noqa: E402

RDIR = ROOT / "results" / "review"  # overridden by --tag


def norm(s):
    return s.strip().lower().replace("_", " ").replace("-", " ")


def make(args):
    global RDIR
    RDIR = ROOT / "results" / args.tag
    rng = np.random.default_rng(args.seed)
    excluded = {}
    for kp in args.exclude_key or []:
        for it in json.loads(Path(kp).read_text()):
            if "index" in it:
                excluded.setdefault(it["run"], set()).add(it["index"])
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    items = []  # dicts: kind, run, index / cal_idx, label, prob
    strata = {}
    for run in args.runs:
        res = ROOT / "results" / run
        meta = json.loads((ROOT / "runs" / run / "run_meta.json").read_text())
        seen = set(excluded.get(run, set()))

        def take(lst, n, max_per_label=2, kind="finalist"):
            got, per = 0, {}
            for r in lst:
                if got >= n:
                    break
                if r["index"] in seen or per.get(r["label"], 0) >= max_per_label:
                    continue
                seen.add(r["index"])
                per[r["label"]] = per.get(r["label"], 0) + 1
                items.append({"kind": kind, "run": run, "index": r["index"], "label": r["label"], "prob": r["prob"],
                              "real_pctl": r["real_sketch_percentile"], "config": meta["config"]})
                got += 1

        conc = json.loads((res / "top100_concrete.json").read_text())
        take(conc, args.per_run)
        take(json.loads((res / "top100_concrete_by_real_pctl.json").read_text()), args.per_run // 3, kind="finalist_pctl")
        take([r for r in json.loads((res / "top100.json").read_text()) if r["label"] in ABSTRACT], args.per_run // 6,
             kind="finalist_abstract")
        S = np.load(ROOT / "runs" / run / "scores.npz")
        c1 = S["top5"][:, 0].astype(int)
        p1 = np.exp(S["lp5"][:, 0].astype(np.float64))
        for i in rng.choice(np.setdiff1d(np.arange(len(S["steps"])), np.array(sorted(seen), dtype=np.int64)),
                            args.random_per_run, replace=False):
            items.append({"kind": "random_walk", "run": run, "index": int(i), "label": classes[c1[i]],
                          "prob": float(p1[i]), "config": meta["config"]})
        # stratified sample: uniformly random walks among all with p >= 0.9 for a concrete class
        concrete = np.array([c not in ABSTRACT for c in classes])[c1]
        stratum = np.flatnonzero((p1 >= 0.9) & concrete)
        avail = np.setdiff1d(stratum, np.array(sorted(seen), dtype=np.int64))
        for i in rng.choice(avail, min(args.stratum_per_run, len(avail)), replace=False):
            items.append({"kind": "stratum_p90", "run": run, "index": int(i), "label": classes[c1[i]],
                          "prob": float(p1[i]), "config": meta["config"]})
        strata[run] = {"n_walks": int(len(p1)), "n_p90_concrete": int(len(stratum))}
    z = dict(np.load(ROOT / "data" / "qd_cal_strokes.npz"))  # load once (npz access is lazy)
    used_cal = {it["cal_idx"] for kp in args.exclude_key or [] for it in json.loads(Path(kp).read_text()) if "cal_idx" in it}
    for j in rng.choice(np.setdiff1d(np.arange(len(z["y"])), np.array(sorted(used_cal), dtype=np.int64)), args.real, replace=False):
        items.append({"kind": "real_sketch", "cal_idx": int(j), "label": classes[int(z["y"][j])]})
    perm = rng.permutation(len(items))
    items = [items[k] for k in perm]
    RDIR.mkdir(parents=True, exist_ok=True)
    tiles = []
    for it in items:
        if it["kind"] == "real_sketch":
            a, b = z["offsets"][it["cal_idx"]], z["offsets"][it["cal_idx"] + 1]
            t = gallery.strokes_tiles(z["pts"][a:b], z["newstroke"][a:b], np.array([0, b - a]), size=args.size)[0]
        else:
            cfg = pens.config_from_dict(it["config"])
            t = gallery.tiles(cfg, [it["index"]], size=args.size)[0]
        tiles.append(t)
    per = args.grid_cols * args.grid_rows
    for g in range(0, len(tiles), per):
        caps = [f"#{k + 1}" for k in range(g, min(g + per, len(tiles)))]
        gallery.contact_sheet(tiles[g:g + per], caps, args.grid_cols, cap_h=22, fsize=16).save(
            RDIR / f"grid_{g // per + 1:02d}.png")
    for k, it in enumerate(items):
        it["tile"] = k + 1
        it.pop("config", None)
    (RDIR / "key.json").write_text(json.dumps(items, indent=1))
    (RDIR / "strata.json").write_text(json.dumps(strata, indent=1))
    kinds = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"{len(items)} tiles in {(len(tiles) + per - 1) // per} grids -> {RDIR}  composition: {kinds}")


def score(args):
    global RDIR
    RDIR = ROOT / "results" / args.tag
    key = json.loads((RDIR / "key.json").read_text())
    ans = json.loads(Path(args.answers).read_text())
    rows = []
    for it in key:
        a = ans.get(str(it["tile"]), {"see": [], "conf": 0})
        names = [norm(s) for s in a.get("see", [])][:3]
        match = norm(it["label"]) in names and a.get("conf", 0) >= 1
        rows.append({**it, "reviewer_see": a.get("see", []), "reviewer_conf": a.get("conf", 0), "match": bool(match),
                     "saw_something": a.get("conf", 0) >= 1, "match_clear": bool(match and a.get("conf", 0) >= 2)})
    groups = {}
    for r in rows:
        g = r["kind"] if r["kind"] in ("real_sketch", "random_walk") else f"{r['kind']}:{r['run']}"
        groups.setdefault(g, []).append(r)
    summ = {}
    for g, rs in sorted(groups.items()):
        n = len(rs)
        summ[g] = {"n": n, "saw_something": sum(r["saw_something"] for r in rs) / n,
                   "named_classifier_label": sum(r["match"] for r in rs) / n,
                   "named_label_clearly": sum(r["match_clear"] for r in rs) / n}
    out = {"answers_file": str(Path(args.answers).name), "groups": summ, "tiles": rows}
    dest = RDIR / f"scored_{Path(args.answers).stem}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))
    for r in rows:
        if r["kind"] not in ("real_sketch",) and r["match"]:
            print("MATCH", r["tile"], r["run"], r["index"], r["label"], r["reviewer_see"], r["reviewer_conf"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--runs", nargs="+", default=["baseline"])
    m.add_argument("--per-run", type=int, default=30)
    m.add_argument("--random-per-run", type=int, default=10)
    m.add_argument("--stratum-per-run", type=int, default=8)
    m.add_argument("--real", type=int, default=20)
    m.add_argument("--size", type=int, default=150)
    m.add_argument("--grid-cols", type=int, default=6)
    m.add_argument("--grid-rows", type=int, default=4)
    m.add_argument("--seed", type=int, default=99)
    m.add_argument("--tag", default="review", help="output folder under results/")
    m.add_argument("--exclude-key", nargs="*", help="key.json files whose tiles must not be reused")
    s = sub.add_parser("score")
    s.add_argument("--answers", required=True)
    s.add_argument("--tag", default="review")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
