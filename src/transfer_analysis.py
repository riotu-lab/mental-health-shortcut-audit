#!/usr/bin/env python
"""Level 3 of the framework: is an external loss due to changed behaviour or to a changed class mix?

1. Prevalence-standardised transfer gap (Table 7 of the paper). The confusion rates C[k, c] = P(predicted c | true k)
   on the external collection give recall, precision and F1 at ANY class proportions q:
       R_c = C[c, c],  P_c(q) = q_c C[c, c] / sum_k q_k C[k, c],  F_c(q) = 2 P_c R_c / (P_c + R_c).
   Comparing q = external with q = in-domain proportions separates the two causes.
2. Agreement between the in-domain and the external ranking of the encoders (Fig. 5): Spearman's rho with a
   permutation p-value.

From the published tables (MentalRoBERTa, the best external encoder):
    python src/transfer_analysis.py --results results
From stored predictions (every encoder with external predictions):
    python src/transfer_analysis.py --results results --results_dir runs/main --out_csv analysis/audit/prevalence_gap.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import re

import numpy as np

CLASSES = ["ADHD", "Asperger's", "Depression", "PTSD"]                       # classes present in the external collection
N_EXTERNAL = np.array([41354, 7746, 113539, 6271], float)
N_IN_DOMAIN = np.array([1820, 1090, 1222, 1197], float)                      # five-class test set without OCD


def standardise(C, col, q):
    """C: rows = true class (external classes), columns = predicted class; col: column of each true class."""
    q = np.asarray(q, float) / np.sum(q)
    recall = np.array([C[i, c] for i, c in enumerate(col)])
    predicted = np.array([(q * C[:, c]).sum() for c in col])
    precision = q * recall / predicted
    f1 = 2 * precision * recall / (precision + recall)
    return recall, precision, f1


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report(model, C, col, f1_in):
    rows = {}
    for tag, n in (("external mix", N_EXTERNAL), ("in-domain mix", N_IN_DOMAIN)):
        r, p, f = standardise(C, col, n)
        rows[tag] = (n / n.sum(), r, p, f)
    print(f"\n{model}: external performance at two class mixes (%)")
    print(f"{'class':12s}{'recall':>8s}" + "".join(f"{t + ' ' + m:>24s}" for t in ("ext.", "in-d.")
                                                 for m in ("share", "precision", "F1")) + f"{'in-domain F1':>14s}")
    e, i = rows["external mix"], rows["in-domain mix"]
    for k, c in enumerate(CLASSES):
        print(f"{c:12s}{100 * e[1][k]:8.1f}" + "".join(f"{100 * v:24.1f}" for v in
              (e[0][k], e[2][k], e[3][k], i[0][k], i[2][k], i[3][k])) + f"{f1_in[k]:14.1f}")
    print(f"{'mean':12s}{100 * e[1].mean():8.1f}{'':24s}{100 * e[2].mean():24.1f}{100 * e[3].mean():24.1f}{'':24s}"
          f"{100 * i[2].mean():24.1f}{100 * i[3].mean():24.1f}{np.mean(f1_in):14.1f}")
    behaviour, mix = np.mean(f1_in) - 100 * i[3].mean(), 100 * (i[3].mean() - e[3].mean())
    print(f"gap {behaviour + mix:.1f} = changed behaviour {behaviour:.1f} + changed class mix {mix:.1f}")
    return {"Model": model, "external_macro_f1": 100 * e[3].mean(), "at_in_domain_mix": 100 * i[3].mean(),
            "in_domain_macro_f1_4": float(np.mean(f1_in)), "changed_behaviour": behaviour, "changed_class_mix": mix}


def published(results):
    rows = read(os.path.join(results, "audit", "external_destination.csv"))
    cols = [c for c in rows[0] if c]
    C = np.array([[float(r[c]) for c in cols] for r in rows]) / 100
    per = next(r for r in read(os.path.join(results, "audit", "external_per_class.csv")) if r["Model"] == "MentalRoBERTa")
    return [report("MentalRoBERTa", C, [cols.index(c) for c in CLASSES], [float(per[f"{c}: in-domain"]) for c in CLASSES])]


def from_predictions(results_dir):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analyze as A
    import mh_common as M
    runs = A.load_runs(results_dir)
    runs = runs[(runs["condition"] == "mh5") & (runs["kind"] == "transformer")]
    out = []
    for model, g in runs.groupby("model", sort=False):
        labels = [M.DISPLAY[x] for x in g["labels"].iloc[0]]
        mats = []
        for d in g["dir"]:
            if not os.path.exists(os.path.join(d, "external_predictions.csv.gz")):
                continue
            p = A.preds(d, "external")
            cm = np.zeros((len(labels), len(labels)))
            np.add.at(cm, (p["y_true"].values, p["y_pred"].values), 1)
            cm = cm[[labels.index(c) for c in CLASSES]]
            mats.append(cm / cm.sum(1, keepdims=True))
        if mats:
            f1 = [100 * g["per_class"].map(lambda pc, k=k: pc[k]["f1"]).mean()
                  for k in (g["labels"].iloc[0][labels.index(c)] for c in CLASSES)]
            out.append(report(A.short(model), np.mean(mats, axis=0), [labels.index(c) for c in CLASSES], f1))
    return out


def rank_agreement(results, n_perm, seed=1):
    num = lambda s: float(re.match(r"-?[\d.]+", s).group(0))
    ext = read(os.path.join(results, "main", "tables", "external.csv"))
    sets = {c: [(float(r["in_domain_f1"]), float(r["external_f1"])) for r in ext if r["condition"] == c]
            for c in ("mh5", "mh6-real")}
    e = {r["Model"]: num(r["External macro-F1"])
         for r in read(os.path.join(results, "audit", "external_normal_rate_mh6-real-flat.csv"))}
    i = {r["Model"]: float(r["macro_f1"]) for r in read(os.path.join(results, "extra", "tables", "control_shortcut.csv"))
         if r["condition"] == "mh6-real-flat"}
    sets["mh6-real-flat"] = [(i[m], e[m]) for m in e]
    rng = np.random.default_rng(seed)
    print("\nIn-domain against external macro-F1, 12 encoders")
    for name, pts in sets.items():
        a, b = (np.argsort(np.argsort([p[k] for p in pts])).astype(float) for k in (0, 1))
        a, b = a - a.mean(), b - b.mean()
        rho = (a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum())
        hits = 0
        for _ in range(0, n_perm, 50000):
            m = min(50000, n_perm)
            perm = rng.permuted(np.tile(b, (m, 1)), axis=1)
            hits += int((np.abs(perm @ a) >= abs((a * b).sum()) - 1e-9).sum())
        print(f"  {name:14s} n = {len(pts)}  rho = {rho:6.3f}  p = {(1 + hits) / (1 + n_perm):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder with the published result tables")
    ap.add_argument("--results_dir", help="folder with the stored runs (external_predictions.csv.gz); default: published table")
    ap.add_argument("--out_csv")
    ap.add_argument("--permutations", type=int, default=1_000_000)
    a = ap.parse_args()
    rows = from_predictions(a.results_dir) if a.results_dir else published(a.results)
    if a.out_csv and rows:
        os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
        with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    rank_agreement(a.results, a.permutations)
