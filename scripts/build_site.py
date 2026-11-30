"""Package results into site/data.json for the published results page.

Contains: the 40-tile human blind test (a fixed subset of the review tiles),
headline numbers per run, galleries (tile PNGs as data URIs), the best walk per
category for the baseline, classifier / CLIP / robustness / review summaries.

Usage: python scripts/build_site.py --runs baseline short persistent smooth
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import gallery, pens, walks  # noqa: E402
from drawwalk.configs import ABSTRACT, CONFIGS  # noqa: E402

DESCRIPTIONS = {
    "baseline": "8 directions, 4 px steps, 20-500 steps (the brief's baseline)",
    "short": "same pen, only 5-60 steps",
    "persistent": "80% chance to keep going the same way",
    "smooth": "continuous heading, gentle random turns (~25 deg per 3 px)",
}


def png_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tiles_for(run, indices, size):
    meta = json.loads((ROOT / "runs" / run / "run_meta.json").read_text())
    cfg = pens.config_from_dict(meta["config"])
    return [png_uri(t) for t in gallery.tiles(cfg, indices, size=size)], cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["baseline", "short", "persistent", "smooth"])
    ap.add_argument("--test-size", type=int, default=40)
    args = ap.parse_args()
    out = {"runs": {}, "descriptions": DESCRIPTIONS}
    res = ROOT / "results"
    out["classifier"] = {k: v for k, v in json.loads((res / "classifier_report.json").read_text()).items()
                         if k in ("n_real_sketches", "top1", "top3", "ece", "temperature", "precision_at", "reliability")}
    out["benchmark"] = json.loads((res / "benchmark.json").read_text())
    clip_ref = res / "clip_real_reference.json"
    out["clip_real"] = json.loads(clip_ref.read_text()) if clip_ref.exists() else None
    rob_ref = res / "robustness_real_reference.json"
    out["robust_real"] = json.loads(rob_ref.read_text()) if rob_ref.exists() else None

    for run in args.runs:
        d = res / run
        s = json.loads((d / "summary.json").read_text())
        r = {"summary": {k: s[k] for k in ("n_walks", "p1_max", "p1_quantiles", "thresholds", "n_classes_ever_top1",
                                           "top_predicted_classes", "top_classes_at_p>=0.9", "by_steps",
                                           "winner_overall", "winner_concrete", "winner_concrete_by_real_pctl",
                                           "timing_s", "config")}}
        clip = json.loads((d / "clip_check.json").read_text()) if (d / "clip_check.json").exists() else None
        r["clip"] = clip
        cp = np.load(d / "clip_pools.npz") if (d / "clip_pools.npz").exists() else None
        rank = {}
        if cp is not None:
            for pool in ("top_all", "top_concrete"):
                for i, rk in zip(cp[f"{pool}_idx"], cp[f"{pool}_rank"]):
                    rank[int(i)] = int(rk)
        stab = {}
        if (d / "robustness.json").exists():
            rb = json.loads((d / "robustness.json").read_text())
            for name in ("top100", "top100_concrete", "top100_concrete_by_real_pctl", "best_per_class"):
                for e in rb.get(name, []):
                    stab[e["index"]] = e["stability_mean"]
            r["robust"] = {name: float(np.median([e["stability_mean"] for e in rb[name]]))
                           for name in ("top100", "top100_concrete", "best_per_class") if name in rb}

        def gal(name, n, size):
            recs = json.loads((d / f"{name}.json").read_text())[:n]
            imgs, _ = tiles_for(run, [x["index"] for x in recs], size)
            return [{"img": im, "label": x["label"], "prob": x["prob"], "steps": x["steps"], "index": x["index"],
                     "pctl": x["real_sketch_percentile"], "top5": x["top5"], "clip_rank": rank.get(x["index"]),
                     "stability": stab.get(x["index"])} for im, x in zip(imgs, recs)]

        r["top_concrete"] = gal("top100_concrete", 24 if run == "baseline" else 12, 160)
        r["top_overall"] = gal("top100", 12, 160)
        if run == "baseline":
            r["best_per_class"] = gal("best_per_class", 345, 96)
            wc = pens.config_from_dict(s["config"])
            r["winner_canvas"] = png_uri(gallery.canvas_tiles(wc, [s["winner_concrete"]["index"]], size=480, line_width=2.2)[0])
            r["winner_overall_canvas"] = png_uri(gallery.canvas_tiles(wc, [s["winner_overall"]["index"]], size=480, line_width=2.2)[0])
        out["runs"][run] = r

    # blind test: fixed subset of the review tiles
    key = json.loads((res / "review" / "key.json").read_text())
    rng = np.random.default_rng(2026)
    pick = []
    for run in args.runs:
        fin = sorted([k for k in key if k["kind"] == "finalist" and k["run"] == run], key=lambda k: -k["prob"])
        pick += fin[:6]
        pick += [k for k in key if k["kind"] == "random_walk" and k["run"] == run][:2]
    pick += [k for k in key if k["kind"] == "real_sketch"][:args.test_size - len(pick)]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    z = dict(np.load(ROOT / "data" / "qd_cal_strokes.npz"))
    test = []
    for n, k in enumerate(pick):
        if k["kind"] == "real_sketch":
            a, b = z["offsets"][k["cal_idx"]], z["offsets"][k["cal_idx"] + 1]
            img = gallery.strokes_tiles(z["pts"][a:b], z["newstroke"][a:b], np.array([0, b - a]), size=240)[0]
        else:
            img = gallery.tiles(CONFIGS[k["run"]], [k["index"]], size=240)[0]
        test.append({"id": f"t{k['tile']}", "img": png_uri(img), "kind": k["kind"], "run": k.get("run"),
                     "label": k["label"], "prob": k.get("prob"), "index": k.get("index")})
    out["test"] = test
    rounds = {}
    for tag in ("review", "review2"):
        f = res / tag / "scored_answers_claude.json"
        if f.exists():
            rounds[tag] = json.loads(f.read_text())
    out["review_rounds"] = {k: v["groups"] for k, v in rounds.items()}
    if (res / "review_estimates.json").exists():
        out["review"] = json.loads((res / "review_estimates.json").read_text())
    hits = [t for v in rounds.values() for t in v["tiles"] if t["kind"] != "real_sketch" and t["match"]]
    hits.sort(key=lambda t: (-t["reviewer_conf"], t["run"]))
    out["review_matches"] = [{"img": png_uri(gallery.tiles(CONFIGS[t["run"]], [t["index"]], size=200)[0]),
                              "run": t["run"], "index": t["index"], "label": t["label"], "prob": t["prob"],
                              "steps": int(len(pens.generate_one(CONFIGS[t["run"]], t["index"])[0]) - 1),
                              "said": t["reviewer_see"], "conf": t["reviewer_conf"]} for t in hits]
    # monkey hunt
    mdir = res / "monkey"
    if (mdir / "pilot.json").exists():
        M = {"pilot": json.loads((mdir / "pilot.json").read_text())}
        fin = mdir / "finalists.json"
        if fin.exists():
            F = json.loads(fin.read_text())
            M["note"] = F.get("page_note", "")
            best = [i for i in F["items"] if i.get("show_on_results", True)][:12]
            for i in best:
                i["img"] = png_uri(gallery.tiles(CONFIGS[i["pen"]], [i["index"]], size=220)[0])
            M["best"] = best
        hs = ROOT / "runs" / "hunt"
        from drawwalk.configs import SHAPE_PENS
        hunts = [json.loads(p.read_text()) for p in hs.glob("*/state.json")]
        hunts = [h for h in hunts if h["pen"] not in SHAPE_PENS]
        if hunts:
            h = max(hunts, key=lambda x: x["done"])
            M["hunt"] = {"pen": h["pen"], "searched": h["done"], "max_p": h["max_p"], "counts": h["counts"]}
        out["monkey"] = M
    (ROOT / "site").mkdir(exist_ok=True)
    (ROOT / "site" / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"site/data.json {len(json.dumps(out)) / 1e6:.2f} MB, {len(test)} test tiles")


if __name__ == "__main__":
    main()
