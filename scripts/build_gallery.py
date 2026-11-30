"""Package the recognisable-drawings gallery into site/gallery.json.

Tiers (each included when its source file exists):
  monkeys    best monkey candidates from the hunts (results/monkey/finalists.json)
  confirmed  walks named correctly in blind review (results/review*/scored_answers_claude.json)
  curated    picked by eye, not blind, from the two-model pool (results/coherence/curated.json)
  agree      CNN >= 0.9 and CLIP's top choice is the same label (results/coherence/candidates.json)
"""
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import gallery  # noqa: E402
from drawwalk.configs import CONFIGS  # noqa: E402

SIZE = 200


def png_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def with_images(items):
    by_pen = {}
    for it in items:
        by_pen.setdefault(it["pen"], []).append(it)
    for pen, its in by_pen.items():
        tl = gallery.tiles(CONFIGS[pen], [i["index"] for i in its], size=SIZE)
        for it, t in zip(its, tl):
            it["img"] = png_uri(t)
    return items


def main():
    res = ROOT / "results"
    tiers = []
    mf = res / "monkey" / "finalists.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        tiers.append({"id": "monkeys", "title": "Monkey hunt", "note": m["note"], "items": with_images(m["items"])})
    conf = []
    for tag in ("review", "review2"):
        f = res / tag / "scored_answers_claude.json"
        if f.exists():
            for t in json.loads(f.read_text())["tiles"]:
                if t["kind"] != "real_sketch" and t["match"]:
                    conf.append({"pen": t["run"], "index": t["index"], "label": t["label"], "cnn_p": t["prob"],
                                 "verdict": "clearly" if t["reviewer_conf"] == 2 else "maybe",
                                 "note": "Blind reviewer said: " + ", ".join(t["reviewer_see"])})
    conf.sort(key=lambda x: x["verdict"] != "clearly")
    if conf:
        tiers.append({"id": "confirmed", "title": "Named in blind review", "items": with_images(conf),
                      "note": "Shown without labels among controls; the reviewer named the same object the classifier "
                              "did. The strongest evidence here, from a single AI reviewer (Claude)."})
    cf = res / "coherence" / "curated.json"
    if cf.exists():
        c = json.loads(cf.read_text())
        tiers.append({"id": "curated", "title": "Picked by eye", "note": c["note"], "items": with_images(c["items"])})
    af = res / "coherence" / "candidates.json"
    if af.exists():
        cands = [x for x in json.loads(af.read_text()) if x["clip_rank"] == 1]
        cands.sort(key=lambda x: -x["lift"])
        per, items = {}, []
        for x in cands:
            k = (x["run"], x["label"])
            if per.get(k, 0) >= 4:
                continue
            per[k] = per.get(k, 0) + 1
            items.append({"pen": x["run"], "index": x["index"], "label": x["label"], "cnn_p": x["cnn_p"],
                          "clip_rank": 1})
            if len(items) >= 300:
                break
        tiers.append({"id": "agree", "title": "Both models agree", "items": with_images(items),
                      "note": f"The sketch classifier scored it 90% or more and CLIP, an unrelated model, also ranked "
                              f"that label first out of 345 ({len(cands):,} such drawings; the 300 most distinctive shown, "
                              f"at most 4 per pen and label). Unreviewed: many are still not convincing."})
    deep = [f for f in sorted((res / "deep").glob("*.json")) if f.name != "summary.json"] if (res / "deep").exists() else []
    if deep:
        from drawwalk.configs import ABSTRACT
        rows, searched = [], 0
        for f in deep:
            d = json.loads(f.read_text())
            searched += d["searched"]
            rows += [x for x in d["items"] if x["label"] not in ABSTRACT]
        rows.sort(key=lambda x: -x["clip_p"])
        per_pl, per_l, items = {}, {}, []
        for x in rows:
            k = (x["pen"], x["label"])
            if per_pl.get(k, 0) >= 2 or per_l.get(x["label"], 0) >= 8:
                continue
            per_pl[k] = per_pl.get(k, 0) + 1
            per_l[x["label"]] = per_l.get(x["label"], 0) + 1
            items.append({"pen": x["pen"], "index": x["index"], "label": x["label"], "cnn_p": x["cnn_p"],
                          "clip_rank": 1, "clip_p": x["clip_p"]})
            if len(items) >= 360:
                break
        tiers.append({"id": "deep", "title": "Deep hunt", "items": with_images(items),
                      "note": f"From the long hunts ({searched:,} drawings so far). For every pen and category the "
                              f"classifier keeps its 500 surest drawings; CLIP then has to pick the same label out of "
                              f"345 on its own. Shown: CLIP's most confident agreements ({len(rows):,} in all), at most "
                              f"2 per pen and label. Unreviewed."})
    out = {"lede":"Every drawing here came from a pen moving at random. Nothing was drawn on purpose; the models and "
                   "the reviewer only sorted what the pens made. Mark the ones you think really look like the object.",
           "tiers": tiers}
    (ROOT / "site" / "gallery.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"site/gallery.json {len(json.dumps(out)) / 1e6:.2f} MB; tiers: " + ", ".join(f"{t['id']} {len(t['items'])}" for t in tiers))


if __name__ == "__main__":
    main()
