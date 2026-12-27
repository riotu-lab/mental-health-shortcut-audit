#!/usr/bin/env python
"""Cue dropout against established debiasing methods (five-class task, BERT and RoBERTa, three seeds).

Reads the cue-dropout runs (group `robust`: plain, cue dropout 0.5, fully masked) and the new runs (group `debias`:
product of experts, group DRO, word dropout). All runs share the same test posts, so every comparison is paired.

Writes to --out_dir:
  debias_table.csv/.tex         macro-F1 on unmodified, masked and external posts, accuracy on posts that name no
                                condition, training time
  debias_runs.csv               one row per run: scores on the three sets of posts, accuracy on posts that name no
                                condition, training time, epochs and software versions
  debias_comparisons.csv        cue dropout minus every other method: difference, 95% paired-bootstrap CI, p-value
                                (Holm-corrected over the methods and encoders within each test view)
  debias_summary.md             both tables and the consistency checks

Example
  python debias_analysis.py --robust_dir results_robust --debias_dir results_debias --data_dir data_v2 \
      --out_dir analysis_debias
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import analyze as A
import mh_common as C

NAMES = {"mh5": "Plain", "mh5-cuedrop0.50": "Cue dropout", "mh5-cuedrop1.00": "Fully masked",
         "mh5-poe": "Product of experts", "mh5-groupdro": "Group DRO", "mh5-worddrop": "Word dropout"}
NEEDS = {"Plain": "--", "Cue dropout": "list of label words", "Fully masked": "list of label words",
         "Product of experts": "bias-only model", "Group DRO": "group label per post", "Word dropout": "--"}
VIEWS = [("test", "f_plain", "Unmodified test"), ("testmasked", "f_masked", "Masked test")]
SILENT = "No condition named (accuracy)"
CUE = "Cue dropout"


def ms(v, scale=100):
    v = np.asarray(v, float) * scale
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def compare(a, b, which, boot):
    """Difference in seed-averaged macro-F1 (a - b) with a paired bootstrap over test posts, in points."""
    ids, y, P, _ = A.aligned(pd.concat([a, b]), which)
    K, W, n = len(a["labels"].iloc[0]), boot.weights(ids), len(a)
    d = 100 * (A.macro_f1_boot(y, P[:n], K, W).mean(0) - A.macro_f1_boot(y, P[n:], K, W).mean(0))
    point = 100 * (np.mean([A.macro_f1_point(y, p, K) for p in P[:n]]) - np.mean([A.macro_f1_point(y, p, K) for p in P[n:]]))
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5), p


def compare_accuracy(a, b, keep, boot):
    """The same comparison for the accuracy on the unmodified test posts whose identifiers are in `keep`."""
    ids, y, P, _ = A.aligned(pd.concat([a, b]), "test")
    use = np.isin(ids, list(keep))
    W, right, n = boot.weights(ids[use]), (P[:, use] == y[use]).astype(np.float32), len(a)
    gain = 100 * (right[:n].mean(0) - right[n:].mean(0))    # per post: seed-averaged accuracy of a minus that of b
    d = (W @ gain) / W.sum(1)
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
    return float(gain.mean()), np.percentile(d, 2.5), np.percentile(d, 97.5), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robust_dir", default="runs/extra")
    ap.add_argument("--debias_dir", default="runs/debias")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="analysis/debias")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    runs = pd.concat([A.load_runs(a.robust_dir, dedup=False), A.load_runs(a.debias_dir, dedup=False)], ignore_index=True)
    runs = runs[runs["exp_group"].isin(["robust", "debias"]) & runs["condition"].isin(NAMES)].copy()
    runs = runs.drop_duplicates(["model", "condition", "seed"])
    runs["Training"] = runs["condition"].map(NAMES)
    raw = [json.load(open(os.path.join(d, "results.json"))) for d in runs["dir"]]
    runs["f_plain"] = [r["metrics"]["test"]["macro_f1"] for r in raw]
    runs["f_masked"] = [r["metrics"].get("test_masked", {}).get("macro_f1", np.nan) for r in raw]
    runs["f_ext"] = [(r["metrics"].get("external") or {}).get("macro_f1", np.nan) for r in raw]

    # --- checks: same data, same software, all seeds present
    notes = []
    for label, key in (("data (posts.parquet)", lambda r: r["data"].get("posts_sha256")),
                       ("Transformers", lambda r: r["env"].get("transformers")), ("PyTorch", lambda r: r["env"].get("torch")),
                       ("test posts", lambda r: r["metrics"]["test"]["n"])):
        seen = {}
        for r in raw:
            seen.setdefault(str(key(r)), set()).add(r["run"]["exp_group"])
        notes.append(f"- {label}: identical in all runs ({next(iter(seen))[:16]})" if len(seen) == 1 else
                     f"- **WARNING, {label} differ between runs:** " + "; ".join(f"{k[:16]} ({', '.join(sorted(v))})" for k, v in seen.items()))
    counts = runs.groupby(["model", "Training"])["seed"].nunique()
    short_of = counts[counts < counts.max()]
    notes.append(f"- seeds per cell: {counts.max()} in every cell" if short_of.empty else
                 "- **WARNING, seeds missing:** " + "; ".join(f"{A.short(m)} {t}: {n}" for (m, t), n in short_of.items()))
    gaps = runs["val_gap"].fillna(0)
    notes.append(f"- largest validation consistency gap: {gaps.max():.4f} (should be below 0.005)")

    # --- posts that name no condition
    posts = C.load_posts(a.data_dir)
    t = posts[(posts["source"] == "mh") & (posts["split"] == "test")]
    rx = C.class_cue_regexes()
    silent = set(t.loc[[not any(r.search(x) for r in rx.values()) for x in t["text"]], "post_id"])

    def silent_acc(d):
        p = A.preds(d)
        p = p[p["post_id"].isin(silent)]
        return (p["y_true"] == p["y_pred"]).mean()

    runs["acc_silent"] = [silent_acc(d) for d in runs["dir"]]
    order = [v for v in NAMES.values()]
    boot, table, comp = A.Boot(a.bootstrap, 12345), [], []
    for model in [m for m in ("bert-base-uncased", "roberta-base") if (runs["model"] == m).any()] or list(runs["model"].unique()):
        g = runs[runs["model"] == model]
        for tr in order:
            x = g[g["Training"] == tr]
            if x.empty:
                continue
            table.append({"Model": A.short(model), "Training": tr, "Needs": NEEDS[tr], "Seeds": len(x),
                          "Unmodified test": ms(x["f_plain"]), "Masked test": ms(x["f_masked"]), "External": ms(x["f_ext"]),
                          "Accuracy, no condition named": ms(x["acc_silent"]),
                          "Training time (min)": f"{x['train_time_min'].mean():.1f}"})
        cue = g[g["Training"] == CUE]
        for tr in order:
            x = g[g["Training"] == tr]
            if tr == CUE or x.empty or cue.empty:
                continue
            for which, _, name in VIEWS:
                d, lo, hi, p = compare(cue, x, which, boot)
                comp.append({"Test": name, "Model": A.short(model), "Cue dropout minus": tr, "delta": d, "lo": lo, "hi": hi, "p": p})
            d, lo, hi, p = compare_accuracy(cue, x, silent, boot)
            comp.append({"Test": SILENT, "Model": A.short(model), "Cue dropout minus": tr, "delta": d, "lo": lo, "hi": hi, "p": p})
    table, comp = pd.DataFrame(table), pd.DataFrame(comp)
    if len(comp):
        comp["p_holm"] = np.nan
        for name in comp["Test"].unique():
            k = comp["Test"] == name
            comp.loc[k, "p_holm"] = A.holm(comp.loc[k, "p"].tolist())
        views = [name for _, _, name in VIEWS] + [SILENT]
        comp = comp.sort_values(["Test", "Model"], kind="stable", key=lambda c: c.map(views.index) if c.name == "Test" else c)
    table.to_csv(os.path.join(a.out_dir, "debias_table.csv"), index=False)
    comp.round(4).to_csv(os.path.join(a.out_dir, "debias_comparisons.csv"), index=False)
    runs["transformers"], runs["torch"] = [r["env"].get("transformers") for r in raw], [r["env"].get("torch") for r in raw]
    per_run = runs.rename(columns={"exp_group": "group", "f_plain": "macro_f1_unmodified", "f_masked": "macro_f1_masked",
                                   "f_ext": "macro_f1_external", "acc_silent": "accuracy_no_condition_named"})
    per_run = per_run[["group", "condition", "Training", "model", "seed", "macro_f1_unmodified", "macro_f1_masked",
                       "macro_f1_external", "accuracy_no_condition_named", "train_time_min", "epochs_run", "best_epoch",
                       "val_gap", "transformers", "torch"]].sort_values(["model", "condition", "seed"])
    per_run.round(6).to_csv(os.path.join(a.out_dir, "debias_runs.csv"), index=False)

    shown = comp.assign(**{"Δ [95% CI]": [f"{d:+.2f} [{l:.2f}, {h:.2f}]" for d, l, h in zip(comp["delta"], comp["lo"], comp["hi"])],
                           "p (Holm)": [f"{p:.3f}" for p in comp["p_holm"]]}) if len(comp) else comp
    shown = shown[["Test", "Model", "Cue dropout minus", "Δ [95% CI]", "p (Holm)"]] if len(comp) else shown
    n_silent = len(silent)
    md = ["# Cue dropout against established debiasing methods\n",
          "Macro-F1 in %, mean ± SD over seeds. Masked test: label words masked at test time. External: independent "
          f"collection. Accuracy is on the {n_silent:,} test posts that name no condition.\n", A.to_md(table), "\n## Paired comparisons\n",
          "Positive differences favour cue dropout. Macro-F1 points on unmodified and masked posts, accuracy points on the "
          "posts that name no condition. 95% paired-bootstrap intervals; Holm correction within each test view.\n",
          A.to_md(shown), "\n## Checks\n", "\n".join(notes), ""]
    open(os.path.join(a.out_dir, "debias_summary.md"), "w", encoding="utf-8").write("\n".join(md))

    esc = lambda s: str(s).replace("%", "\\%").replace("_", "\\_").replace(" ± ", " $\\pm$ ")  # noqa: E731
    tex, last = ["\\begin{tabular}{@{}lllcccc@{}}", "\\toprule",
                 "Model & Training & Needs & Unmodified test & Masked test & External & Accuracy \\\\", "\\midrule"], None
    for _, r in table.iterrows():
        if last not in (None, r["Model"]):
            tex.append("\\addlinespace")
        tex.append(" & ".join(esc(v) for v in ("" if r["Model"] == last else r["Model"], r["Training"], r["Needs"], r["Unmodified test"],
                                               r["Masked test"], r["External"], r["Accuracy, no condition named"])) + " \\\\")
        last = r["Model"]
    open(os.path.join(a.out_dir, "debias_table.tex"), "w", encoding="utf-8").write("\n".join(tex + ["\\bottomrule", "\\end{tabular}", ""]))
    print("\n".join(md))
    print(f"wrote {a.out_dir}/debias_summary.md, debias_table.csv/.tex, debias_comparisons.csv and debias_runs.csv")


if __name__ == "__main__":
    main()
