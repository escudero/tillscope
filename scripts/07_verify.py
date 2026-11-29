"""Step 7: the camera as a check on the self-checkout. The customer scans the products; the
camera compares what it sees with the scanned items and raises an alarm when something on the
checkout was not rung up.

RPC has no scan records, so they are simulated from the annotations of each checkout:
  honest   the right list of products
  omit     one product left out (it was not scanned)
  swap     one product scanned as a product of another group (ticket switching)
Every distinct product of a checkout makes one omit case and one swap case.

How the alarm works: each item the camera keeps (step 4 rules) must be explained, either by a
scanned unit or as a left-over box. The cost of an explanation is its suspicion:
  scanned unit  best similarity to any product - similarity to that unit's product
                (0 when the camera's best guess was scanned)
  left over     best similarity - an offset, for a box the detector is sure of that does not lie
                inside another box (an extra product); 0 for any other box (a piece, a double)
The cheapest explanation of the whole checkout is found with the Hungarian method, and the alarm
score is its most suspicious item. Scanned units the camera did not see are ignored: a hidden
product that was paid for is no fraud.

The left-over rule and the alarm thresholds (for 1%, 5% and 10% false alarms) are chosen on
validation; the numbers are on test. It also runs on the annotated boxes (perfect detection) to
show what detection costs.

Writes data/output/verify.json (verify_<detector>.json for another detector, see step 2).

  python scripts/07_verify.py
"""
import importlib
import itertools
import json
import random
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import out_file, supercategory, write_json
from tray import Matcher, ground_truth, inside, iou, read_tray, selection

tray_scores = importlib.import_module("04_recognize").tray_scores

# --- parameters -------------------------------------------------------------------------------
FALSE_ALARM = [0.01, 0.05, 0.10]       # share of honest checkouts that may raise an alarm
GRID_OFFSET = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]   # a left-over item's suspicion: best similarity
                                                    # minus this offset
GRID_DET_MIN = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]   # ... only when the detector is this sure of it
GRID_INSIDE_MAX = [0.3, 0.5, 0.7, 1.01]   # ... and it lies less than this much inside another box
TUNE_AT = [0.02, 0.04, 0.06, 0.08, 0.10]  # the rule that catches the most fraud on average at
                                          # these false-alarm rates (validation has only 90
                                          # honest checkouts: one rate alone is too noisy)
SEED = 0
# -----------------------------------------------------------------------------------------------


def receipts(products, rng):
    """(kind, the scanned products, the product that was not paid for) for one checkout."""
    out = [("honest", list(products), None)]
    group = {p: supercategory(p) for p in range(200)}
    for p in sorted(set(products)):
        r = list(products)
        r.remove(p)
        out.append(("omit", r, p))
        q = rng.choice([c for c in range(200) if group[c] != group[p]])
        out.append(("swap", r + [q], p))
    return out


def alarm_score(c, receipt, rule):
    """c: one checkout as the camera read it. Each item is explained either by a scanned unit
    (cost: best similarity - similarity to that unit) or as left over (cost: best similarity -
    offset, only for an item the detector is sure of and that does not lie inside another box; else 0).
    The cheapest explanation of the whole checkout (Hungarian); the alarm score is its most
    suspicious item."""
    scores = c["scores"]
    n = len(scores)
    if not n:
        return -np.inf
    top = scores.max(1)
    loose = (c["det"] >= rule["det_min"]) & (c["inside"] < rule["inside_max"])
    left = np.where(loose, np.maximum(0.0, top - rule["offset"]), 0.0)
    cost = np.full((n, len(receipt) + n), 1e9)
    cost[:, :len(receipt)] = top[:, None] - scores[:, receipt]
    cost[np.arange(n), len(receipt) + np.arange(n)] = left
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].max())


def inside_max(boxes):
    return np.array([max([inside(a, b) for j, b in enumerate(boxes) if j != i], default=0.0)
                     for i, a in enumerate(boxes)])


def checkouts(matcher, cfg, split, perfect):
    """{offset: {"scores", "det", "inside", "boxes", "row"}}: the items the camera keeps."""
    gt = ground_truth(split)
    out = {}
    if perfect:                                         # the annotated boxes
        s, meta = matcher.meta("gt")
        sc, meta = matcher.scores("gt", s == split), meta[s == split]
        for o in map(int, np.unique(meta[:, 0])):
            boxes = gt[o]["bbox"]
            out[o] = {"scores": sc[meta[:, 0] == o], "det": np.ones(len(boxes)),
                      "inside": inside_max(boxes), "boxes": boxes, "row": gt[o]}
        return out
    for o, (dets, sc) in tray_scores(matcher, split).items():
        items = read_tray(dets, sc, cfg["det_score"], cfg["sim_min"], cfg["contain"],
                          cfg["dup_iou"])
        idx = [next(i for i, d in enumerate(dets) if d[:4] == it["box"]) for it in items]
        boxes = [it["box"] for it in items]
        out[o] = {"scores": sc[idx], "det": np.array([it["det"] for it in items]),
                  "inside": inside_max(boxes), "boxes": boxes, "row": gt[o]}
    return out


def seen(c, p):
    """Did the camera keep a box on (one of) the unpaid product's instances?"""
    row = c["row"]
    return any(iou(b, gb) >= 0.5 for gb, k in zip(row["bbox"], row["category"]) if k == p
               for b in c["boxes"])


def cases(data, rule):
    rng = random.Random(SEED)
    rows = []
    for o, c in sorted(data.items()):
        for kind, receipt, p in receipts(c["row"]["category"], rng):
            rows.append({"offset": o, "kind": kind, "product": p,
                         "score": alarm_score(c, receipt, rule)})
    return rows


def caught(rows, thr, kind):
    r = [x["score"] >= thr for x in rows if x["kind"] == kind]
    return float(np.mean(r)) if r else float("nan")


def thresholds(rows):
    honest = np.array([x["score"] for x in rows if x["kind"] == "honest"])
    return {a: float(np.quantile(honest, 1 - a, method="higher")) + 1e-9 for a in FALSE_ALARM}


def run(matcher, cfg, perfect, level):
    val = checkouts(matcher, cfg, "validation", perfect)
    best = None
    for off, dm, im in itertools.product(GRID_OFFSET, GRID_DET_MIN, GRID_INSIDE_MAX):
        rule = {"offset": off, "det_min": dm, "inside_max": im}
        rows = cases(val, rule)
        honest = np.array([x["score"] for x in rows if x["kind"] == "honest"])
        got = np.mean([caught(rows, np.quantile(honest, 1 - a, method="higher") + 1e-9, k)
                       for a in TUNE_AT for k in ("omit", "swap")])
        if best is None or got > best[0]:
            best = (got, rule)
    rule = best[1]
    thr = thresholds(cases(val, rule))

    test = checkouts(matcher, cfg, "test", perfect)
    rows = cases(test, rule)
    res = {"rule": rule, "thresholds": thr, "levels": {}}
    for lv in (None, "easy", "medium", "hard"):
        sub = [x for x in rows if lv is None or level[x["offset"]] == lv]
        res["levels"][lv or "all"] = {
            f"{a:.0%}": {"false_alarm": caught(sub, t, "honest"),
                         "omit_caught": caught(sub, t, "omit"),
                         "swap_caught": caught(sub, t, "swap")}
            for a, t in thr.items()}
    honest = np.array([x["score"] for x in rows if x["kind"] == "honest"])
    res["curve"] = [{"false_alarm": caught(rows, t, "honest"),
                     "omit_caught": caught(rows, t, "omit"),
                     "swap_caught": caught(rows, t, "swap")}
                    for t in np.unique(honest) + 1e-9]
    # the same, with the threshold set on test itself: for comparing models, not a real setting
    res["at_test_rate"] = {}
    for a in FALSE_ALARM:
        t = float(np.quantile(honest, 1 - a, method="higher")) + 1e-9
        res["at_test_rate"][f"{a:.0%}"] = {k: caught(rows, t, k) for k in ("honest", "omit", "swap")}
    for kind in ("omit", "swap"):     # fraud the camera could not see: the product not detected
        vis = [x for x in rows if x["kind"] == kind and seen(test[x["offset"]], x["product"])]
        res[f"{kind}_visible"] = len(vis) / sum(x["kind"] == kind for x in rows)
        res[f"{kind}_caught_when_visible_5%"] = caught(vis, thr[0.05], kind)
    return res


def main():
    cfg = json.loads(out_file("config").read_text())
    sel = selection()
    level = {o: lv for s in sel["trays"].values() for lv, offs in s.items() for o in offs}
    matcher = Matcher(cfg["models"], full=cfg["full"], norm=cfg["norm"])
    out = {"models": cfg["models"], "full": cfg["full"]}
    for name, perfect in (("pipeline", False), ("annotated_boxes", True)):
        res = run(matcher, cfg, perfect, level)
        out[name] = res
        print(f"\n## {name}: {res['rule']}")
        print("| false alarms (validation target) | level | false alarms | omit caught | "
              "swap caught |\n|---|---|---|---|---|")
        for lv, by in res["levels"].items():
            for a, r in by.items():
                print(f"| {a} | {lv} | {r['false_alarm']:.1%} | {r['omit_caught']:.1%} | "
                      f"{r['swap_caught']:.1%} |")
        for a, r in res["at_test_rate"].items():
            print(f"threshold set on test for {a}: false alarms {r['honest']:.1%}, "
                  f"omit caught {r['omit']:.1%}, swap caught {r['swap']:.1%}")
        for k in ("omit_visible", "omit_caught_when_visible_5%", "swap_visible",
                  "swap_caught_when_visible_5%"):
            print(f"{k}: {res[k]:.1%}")
    write_json(out_file("verify"), out)


if __name__ == "__main__":
    main()
