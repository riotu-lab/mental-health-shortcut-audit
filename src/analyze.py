#!/usr/bin/env python
"""Aggregate every run into paper-ready tables with uncertainty and significance tests.

For each (condition, model):
  * mean and SD of test macro-F1 across seeds (training variability)
  * 95% bootstrap CI of the seed-averaged macro-F1 (test-sampling variability; 2,000 resamples)
Paired comparisons (same test posts) use a paired bootstrap on the seed-averaged macro-F1 difference
and McNemar's test on seed-ensembled predictions; p-values are Holm-corrected within each family.

Outputs (in --out_dir):
  tables/*.csv and *.tex   main results, per-class F1, model comparisons, upvote, masking, control/shortcut,
                           efficiency, external, data flow and split counts
  figures/upvote_curve.png/pdf
  summary.md               all tables in one Markdown file
  all_runs.csv             one row per run
  stats_methods.txt        a paragraph describing the statistics, for the Methods section

Example
  python analyze.py --results_dir runs/main --data_dir data/processed --out_dir analysis/main
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import mh_common as C

SHORT = {
    "roberta-base": "RoBERTa", "bert-base-uncased": "BERT", "distilbert-base-uncased": "DistilBERT",
    "albert-base-v2": "ALBERT", "dmis-lab_biobert-v1.1": "BioBERT",
    "microsoft_BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBERT",
    "emilyalsentzer_Bio_ClinicalBERT": "Bio_ClinicalBERT", "medicalai_ClinicalBERT": "ClinicalBERT (medicalai)",
    "mental_mental-bert-base-uncased": "MentalBERT", "mental_mental-roberta-base": "MentalRoBERTa",
    "microsoft_deberta-v3-base": "DeBERTa-v3", "mnaylor_psychbert-cased": "PsychBERT",
    "answerdotai_ModernBERT-base": "ModernBERT", "tfidf-logreg": "TF-IDF + LR", "length-only-logreg": "Length-only LR",
}
DOMAIN_PAIRS = [
    ("roberta-base", "mental_mental-roberta-base"), ("bert-base-uncased", "mental_mental-bert-base-uncased"),
    ("bert-base-uncased", "dmis-lab_biobert-v1.1"),
    ("bert-base-uncased", "microsoft_BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"),
    ("bert-base-uncased", "emilyalsentzer_Bio_ClinicalBERT"), ("distilbert-base-uncased", "medicalai_ClinicalBERT"),
    ("bert-base-uncased", "mnaylor_psychbert-cased"),
]


def short(slug):
    return SHORT.get(slug, slug)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_runs(results_dir: str, dedup: bool = True) -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(results_dir, "**", "results.json"), recursive=True):
        with open(p) as f:
            r = json.load(f)
        run, m = r["run"], r["metrics"]
        t = m["test"]
        row = {
            "dir": os.path.dirname(p), "kind": run.get("kind"), "model": run["model_slug"], "seed": run["seed"],
            "condition": run["condition"], "task": run["task"], "control_kind": run.get("control_kind"),
            "selection": run.get("selection", "all"), "tau": run.get("tau"), "mask": run.get("mask_terms", False),
            "exp_group": run.get("exp_group"), "labels": run["labels"],
            "macro_f1": t["macro_f1"], "accuracy": t["accuracy"], "macro_precision": t["macro_precision"],
            "macro_recall": t["macro_recall"], "weighted_f1": t["weighted_f1"], "mcc": t["mcc"],
            "roc_auc": t.get("roc_auc_macro_ovr"), "invalid_rate": t.get("invalid_prediction_rate", 0.0),
            "control_vs_mh_auc": t.get("control_vs_mh_auc"), "test_n": t["n"],
            "per_class": t["per_class"],
            "train_n": r.get("data", {}).get("train_n"), "base_train_n": r.get("data", {}).get("base_train_n"),
            "retention": r.get("data", {}).get("retention_vs_base_train"),
            "val_gap": m.get("val_consistency_gap"),
        }
        tr, ef = r.get("training", {}), r.get("efficiency", {})
        row.update({"train_time_min": (tr.get("train_runtime_s") or np.nan) / 60, "epochs_run": tr.get("epochs_run"),
                    "best_epoch": tr.get("best_epoch"), "params_m": (ef.get("params_total") or np.nan) / 1e6,
                    "params_nonemb_m": (ef.get("params_non_embedding") or np.nan) / 1e6,
                    "posts_per_s": ef.get("test_posts_per_s"),
                    "latency_ms": (ef.get("latency") or {}).get("batch1_latency_ms_median"),
                    "peak_train_mem_gb": ef.get("peak_train_mem_gb")})
        cc = m.get("test_crosscontrol")
        if cc:
            row["cross_kind"] = cc.get("control_kind_tested")
            row["cross_normal_recall"] = cc["per_class"][C.CONTROL_LABEL]["recall"]
            row["cross_macro_f1"] = cc["macro_f1"]
            row["cross_control_vs_mh_auc"] = cc.get("control_vs_mh_auc")
        ex = m.get("external")
        if ex:
            row["external_macro_f1"], row["external_n"] = ex["macro_f1"], ex["n"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no results.json under {results_dir}")
    # the same plain run can exist in two groups (e.g. control_flat and era): keep the dedicated group's copy
    df = df.assign(_era=(df["exp_group"] == "era")).sort_values(["_era", "dir"], kind="stable").drop(columns="_era")
    dup = df.duplicated(["condition", "model", "seed"], keep="first")
    if dup.any() and dedup:
        print(f"note: {int(dup.sum())} runs appear in two groups (condition, model, seed); keeping the non-era copy")
        df = df[~dup]
    bad = df["val_gap"].fillna(0) > 0.005
    if bad.any():
        print(f"WARNING: {int(bad.sum())} runs failed the val consistency check: {df.loc[bad, 'dir'].tolist()}")
    return df.reset_index(drop=True)


_PRED_CACHE: Dict[str, pd.DataFrame] = {}


def preds(run_dir: str, which: str = "test") -> pd.DataFrame:
    key = run_dir + which
    if key not in _PRED_CACHE:
        _PRED_CACHE[key] = C.load_predictions(os.path.join(run_dir, f"{which}_predictions.csv.gz"))
    return _PRED_CACHE[key]


# ----------------------------------------------------------------------------
# Bootstrap machinery
# ----------------------------------------------------------------------------
class Boot:
    """Multinomial bootstrap weights shared by every run evaluated on the same test posts (=> paired)."""

    def __init__(self, B: int, seed: int):
        self.B, self.seed, self.cache = B, seed, {}

    def weights(self, post_ids: np.ndarray) -> np.ndarray:
        key = hash(tuple(post_ids))
        if key not in self.cache:
            rng = np.random.default_rng(self.seed)
            n = len(post_ids)
            self.cache[key] = rng.multinomial(n, np.full(n, 1.0 / n), size=self.B).astype(np.float32)
        return self.cache[key]


def macro_f1_boot(y: np.ndarray, P: np.ndarray, K: int, W: np.ndarray) -> np.ndarray:
    """y (n,), P (R, n) predictions of R runs, W (B, n) weights -> (R, B) macro-F1 per run per resample."""
    out = []
    for p in P:
        p = np.where(p < 0, K, p)
        idx = y * (K + 1) + p
        onehot = np.zeros((len(y), K * (K + 1)), dtype=np.float32)
        onehot[np.arange(len(y)), idx] = 1
        cm = (W @ onehot).reshape(-1, K, K + 1)
        tp = cm[:, np.arange(K), np.arange(K)]
        true = cm.sum(2)
        pred = cm.sum(1)[:, :K]
        denom = true + pred
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
        out.append(f1.mean(1))
    return np.stack(out)


def macro_f1_point(y, p, K):
    from sklearn.metrics import f1_score
    return f1_score(y, p, labels=list(range(K)), average="macro", zero_division=0)


def aligned(runs: pd.DataFrame, which="test"):
    """Stack predictions of several runs on their common post_ids."""
    frames = [preds(d, which) for d in runs["dir"]]
    common = set(frames[0]["post_id"])
    for f in frames[1:]:
        common &= set(f["post_id"])
    ids = np.array(sorted(common))
    y, P, probs = None, [], []
    for f in frames:
        f = f.set_index("post_id").loc[ids]
        y = f["y_true"].values if y is None else y
        P.append(f["y_pred"].values)
        pc = [c for c in f.columns if c.startswith("p_")]
        probs.append(f[pc].values if pc else None)
    return ids, y, np.stack(P), probs


def ensemble_pred(P: np.ndarray, probs: List[Optional[np.ndarray]]) -> np.ndarray:
    if all(p is not None for p in probs):
        return np.mean(probs, axis=0).argmax(1)
    out = []
    for col in P.T:  # majority vote; ties -> smallest label
        v, c = np.unique(col, return_counts=True)
        out.append(v[np.argmax(c)])
    return np.array(out)


def mcnemar(y, a, b) -> float:
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n = n01 + n10
    if n == 0:
        return 1.0
    if n < 25:
        k = min(n01, n10)
        return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return math.erfc(math.sqrt(chi2 / 2))


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def summarise(runs: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    rows = []
    for (cond, model), g in runs.groupby(["condition", "model"], sort=False):
        K = len(g["labels"].iloc[0])
        ids, y, P, _ = aligned(g)
        W = boot.weights(ids)
        bs = macro_f1_boot(y, P, K, W).mean(0)
        f = g["macro_f1"].values
        rows.append({
            "condition": cond, "model": model, "Model": short(model), "kind": g["kind"].iloc[0], "seeds": len(g),
            "macro_f1": f.mean(), "macro_f1_sd": f.std(ddof=1) if len(f) > 1 else np.nan,
            "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
            "accuracy": g["accuracy"].mean(), "macro_precision": g["macro_precision"].mean(),
            "macro_recall": g["macro_recall"].mean(), "weighted_f1": g["weighted_f1"].mean(), "mcc": g["mcc"].mean(),
            "roc_auc": g["roc_auc"].mean(), "invalid_rate": g["invalid_rate"].mean(), "test_n": int(g["test_n"].iloc[0]),
            "train_n": g["train_n"].mean(),
        })
    return pd.DataFrame(rows).sort_values(["condition", "macro_f1"], ascending=[True, False])


def compare(runs_a, runs_b, boot: Boot) -> Dict:
    both = pd.concat([runs_a, runs_b])
    ids, y, P, probs = aligned(both)
    K = len(runs_a["labels"].iloc[0])
    W = boot.weights(ids)
    na = len(runs_a)
    fa = macro_f1_boot(y, P[:na], K, W).mean(0)
    fb = macro_f1_boot(y, P[na:], K, W).mean(0)
    d = fa - fb
    point = np.mean([macro_f1_point(y, p, K) for p in P[:na]]) - np.mean([macro_f1_point(y, p, K) for p in P[na:]])
    p_boot = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
    ea, eb = ensemble_pred(P[:na], probs[:na]), ensemble_pred(P[na:], probs[na:])
    return {"delta": point, "delta_lo": np.percentile(d, 2.5), "delta_hi": np.percentile(d, 97.5),
            "p_boot": p_boot, "p_mcnemar": mcnemar(y, ea, eb), "n_common": len(ids)}


def fam(rows: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_boot_holm"] = holm(df["p_boot"].tolist())
        df["p_mcnemar_holm"] = holm(df["p_mcnemar"].tolist())
    return df


def model_comparisons(runs, summ, boot):
    out = []
    for cond, s in summ.groupby("condition"):
        if "-upvote" in cond or "-matched" in cond:
            continue
        g = runs[runs["condition"] == cond]
        best = s.iloc[0]["model"]
        rows = []
        for m in s["model"]:
            if m == best:
                continue
            r = compare(g[g["model"] == best], g[g["model"] == m], boot)
            rows.append({"condition": cond, "family": "vs best", "A": short(best), "B": short(m), **r})
        for a, b in DOMAIN_PAIRS:
            if (g["model"] == a).any() and (g["model"] == b).any():
                r = compare(g[g["model"] == a], g[g["model"] == b], boot)
                rows.append({"condition": cond, "family": "general vs domain", "A": short(a), "B": short(b), **r})
        if rows:
            df = pd.DataFrame(rows)
            parts = [fam(df[df["family"] == f].to_dict("records")) for f in df["family"].unique()]
            out.append(pd.concat(parts))
    return pd.concat(out) if out else pd.DataFrame()


def upvote_table(runs, boot):
    rows = []
    up = runs[runs["selection"].isin(["upvote_filter", "size_matched_random"]) & ~runs["mask"] & (runs["task"] == "mh5")]
    base = runs[(runs["condition"] == "mh5")]
    for model in sorted(up["model"].unique()):
        b = base[base["model"] == model]
        if len(b):
            rows.append({"model": model, "Model": short(model), "tau": 0.80, "train_n": b["train_n"].mean(),
                         "retention": 1.0, "filtered_f1": b["macro_f1"].mean(),
                         "filtered_sd": b["macro_f1"].std(ddof=1) if len(b) > 1 else np.nan})
        for tau in sorted(up.loc[up["model"] == model, "tau"].dropna().unique()):
            f = up[(up["model"] == model) & (up["tau"] == tau) & (up["selection"] == "upvote_filter")]
            m = up[(up["model"] == model) & (up["tau"] == tau) & (up["selection"] == "size_matched_random")]
            row = {"model": model, "Model": short(model), "tau": tau}
            if len(f):
                row.update({"train_n": f["train_n"].mean(), "retention": f["retention"].mean(),
                            "filtered_f1": f["macro_f1"].mean(),
                            "filtered_sd": f["macro_f1"].std(ddof=1) if len(f) > 1 else np.nan})
            if len(m):
                row.update({"matched_f1": m["macro_f1"].mean(),
                            "matched_sd": m["macro_f1"].std(ddof=1) if len(m) > 1 else np.nan})
            if len(f) and len(m):
                r = compare(f, m, boot)
                row.update({"d_filt_vs_matched": r["delta"], "d_fm_lo": r["delta_lo"], "d_fm_hi": r["delta_hi"],
                            "p_fm": r["p_boot"]})
            if len(f) and len(b):
                r = compare(f, b, boot)
                row.update({"d_filt_vs_base": r["delta"], "d_fb_lo": r["delta_lo"], "d_fb_hi": r["delta_hi"],
                            "p_fb": r["p_boot"]})
            rows.append(row)
    df = pd.DataFrame(rows)
    for col in ("p_fm", "p_fb"):
        if col in df and df[col].notna().any():
            mask = df[col].notna()
            df.loc[mask, col + "_holm"] = holm(df.loc[mask, col].tolist())
    return df


def mask_table(runs, boot):
    rows = []
    for cond in sorted(runs.loc[runs["mask"], "condition"].unique()):
        unmasked_cond = cond.replace("-masked", "")
        for model in sorted(runs.loc[runs["condition"] == cond, "model"].unique()):
            a = runs[(runs["condition"] == unmasked_cond) & (runs["model"] == model)]
            b = runs[(runs["condition"] == cond) & (runs["model"] == model)]
            if len(a) and len(b):
                r = compare(a, b, boot)
                rows.append({"condition": unmasked_cond, "Model": short(model), "unmasked_f1": a["macro_f1"].mean(),
                             "masked_f1": b["macro_f1"].mean(), **r})
    return fam(rows)


def control_table(runs):
    g = runs[runs["task"] == "mh6"].copy()
    if g.empty:
        return pd.DataFrame()
    g["normal_f1"] = g["per_class"].map(lambda pc: pc[C.CONTROL_LABEL]["f1"])
    g["mh_avg_f1"] = g["per_class"].map(lambda pc: np.mean([pc[l]["f1"] for l in C.MH_LABELS]))
    agg = {"normal_f1": "mean", "mh_avg_f1": "mean", "macro_f1": "mean"}
    for c in ("cross_normal_recall", "cross_macro_f1", "control_vs_mh_auc", "cross_control_vs_mh_auc"):
        if c in g:
            agg[c] = "mean"
    t = g.groupby(["condition", "model"]).agg(agg).reset_index()
    t.insert(2, "Model", t["model"].map(short))
    return t.drop(columns="model")


def perclass_table(runs, cond):
    g = runs[runs["condition"] == cond]
    if g.empty:
        return pd.DataFrame()
    labels = g["labels"].iloc[0]
    rows = []
    for model, gg in g.groupby("model"):
        row = {"Model": short(model)}
        for l in labels:
            v = gg["per_class"].map(lambda pc: pc[l]["f1"]).values
            row[C.DISPLAY[l]] = v.mean()
            row[C.DISPLAY[l] + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        row["macro"] = gg["macro_f1"].mean()
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("macro", ascending=False)
    sup = {"Model": "Support (test posts)"}
    for l in labels:  # max over runs: LLM runs may use a --limit subsample of the test set
        sup[C.DISPLAY[l]] = int(g["per_class"].map(lambda pc: pc[l]["support"]).max())
    return pd.concat([df, pd.DataFrame([sup])], ignore_index=True)


def efficiency_table(runs):
    g = runs[(runs["condition"] == "mh5") & (runs["kind"] == "transformer")]
    if g.empty:
        return pd.DataFrame()
    cols = ["params_m", "params_nonemb_m", "train_time_min", "epochs_run", "best_epoch", "posts_per_s", "latency_ms",
            "peak_train_mem_gb", "macro_f1"]
    t = g.groupby("model")[cols].mean().reset_index()
    t.insert(0, "Model", t["model"].map(short))
    return t.drop(columns="model").sort_values("macro_f1", ascending=False)


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def pct(x, d=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(no runs)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def to_tex(df: pd.DataFrame, caption: str, label: str) -> str:
    esc = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")  # noqa
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             r"\small", r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join("" if (isinstance(v, float) and np.isnan(v)) else esc(v) for v in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


class Writer:
    def __init__(self, out_dir):
        self.dir = os.path.join(out_dir, "tables")
        os.makedirs(self.dir, exist_ok=True)
        self.md = []

    def add(self, name, raw: pd.DataFrame, pretty: pd.DataFrame, caption: str):
        raw.to_csv(os.path.join(self.dir, f"{name}.csv"), index=False)
        with open(os.path.join(self.dir, f"{name}.tex"), "w") as f:
            f.write(to_tex(pretty, caption, f"tab:{name}"))
        self.md.append(f"## {caption}\n\n" + to_md(pretty))


def pretty_summary(s):
    out = pd.DataFrame({
        "Model": s["Model"], "Seeds": s["seeds"],
        "Macro-F1": [f"{pct(m)} ± {pct(sd)}" if not np.isnan(sd) else pct(m) for m, sd in zip(s["macro_f1"], s["macro_f1_sd"])],
        "95% CI": [f"[{pct(a)}, {pct(b)}]" for a, b in zip(s["ci_lo"], s["ci_hi"])],
        "Macro-P": s["macro_precision"].map(pct), "Macro-R": s["macro_recall"].map(pct),
        "Accuracy": s["accuracy"].map(pct), "Weighted-F1": s["weighted_f1"].map(pct),
        "MCC": s["mcc"].map(lambda x: f"{x:.3f}"), "ROC-AUC": s["roc_auc"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}"),
    })
    if s["invalid_rate"].fillna(0).gt(0).any():
        out["Invalid"] = s["invalid_rate"].map(pct)
    if s["test_n"].nunique() > 1:  # e.g. an LLM evaluated on a stratified subsample
        out["Test n"] = s["test_n"].map(lambda x: f"{x:,}")
    return out


def plot_upvote(up: pd.DataFrame, out_dir: str):
    if up.empty or "matched_f1" not in up:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(up["Model"].unique())
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.0), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        g = up[up["Model"] == m].sort_values("tau")
        ax.errorbar(g["tau"], 100 * g["filtered_f1"], yerr=100 * g["filtered_sd"].fillna(0), marker="o", capsize=3,
                    label="upvote filter")
        gm = g.dropna(subset=["matched_f1"])
        b = g[g["tau"] == 0.80]
        xs = list(b["tau"]) + list(gm["tau"])
        ys = list(100 * b["filtered_f1"]) + list(100 * gm["matched_f1"])
        es = list(100 * b["filtered_sd"].fillna(0)) + list(100 * gm["matched_sd"].fillna(0))
        ax.errorbar(xs, ys, yerr=es, marker="s", linestyle="--", capsize=3, label="random, same size")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("upvote-ratio threshold (training data)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test macro-F1 (%)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, "figures", f"upvote_curve.{ext}"), dpi=200)


STATS_TEXT = """Statistical analysis. Each configuration was trained with {seeds} random seeds; we report the mean and
standard deviation of test macro-F1 across seeds. Because all models are evaluated on the same held-out test posts,
we quantified test-sampling uncertainty with a non-parametric bootstrap over test posts ({B} resamples): for each
resample we recomputed macro-F1 for every seed and averaged across seeds, and report the 2.5th and 97.5th
percentiles as a 95% confidence interval. Pairwise differences were assessed with a paired bootstrap on the same
resamples (two-sided p-value) and with McNemar's test on seed-ensembled predictions (averaged class probabilities).
p-values were adjusted with the Holm procedure within each family of comparisons (all models vs. the best model;
general vs. domain-specific counterparts; upvote filtering vs. size- and class-matched random subsamples;
masked vs. unmasked input).
"""


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="runs/main")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="analysis/main")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    runs = load_runs(a.results_dir)
    flat = runs.drop(columns=["per_class", "labels"])
    flat.to_csv(os.path.join(a.out_dir, "all_runs.csv"), index=False)
    print(f"{len(runs)} runs, {runs['condition'].nunique()} conditions, {runs['model'].nunique()} models")
    boot = Boot(a.bootstrap, a.seed)
    W = Writer(a.out_dir)

    # data tables
    for fname, cap in (("split_summary.csv", "Posts per class and split"),
                       ("data_flow.csv", "Data flow: posts remaining after each processing step")):
        p = os.path.join(a.data_dir, fname)
        if os.path.exists(p):
            d = pd.read_csv(p)
            W.add(fname[:-4], d, d, cap)

    summ = summarise(runs, boot)
    for cond in summ["condition"].unique():
        s = summ[summ["condition"] == cond]
        W.add(f"results_{cond}", s, pretty_summary(s), f"Test results, condition {cond} (mean ± SD over seeds; "
                                                         f"95% bootstrap CI; n = {s['test_n'].max():,} test posts)")
    for cond in ("mh5", "mh6-real", "mh6-synthetic"):
        pc = perclass_table(runs, cond)
        if not pc.empty:
            pretty = pc[[c for c in pc.columns if not c.endswith("_sd")]].copy()
            for c in pretty.columns[1:]:
                pretty[c] = [("" if pd.isna(v) else (str(int(v)) if pretty["Model"].iloc[i].startswith("Support")
                                                     else pct(v))) for i, v in enumerate(pretty[c])]
            W.add(f"perclass_{cond}", pc, pretty, f"Per-class F1 (%), condition {cond}, mean over seeds")

    cmp_ = model_comparisons(runs, summ, boot)
    if not cmp_.empty:
        pretty = pd.DataFrame({"Condition": cmp_["condition"], "Family": cmp_["family"], "A": cmp_["A"], "B": cmp_["B"],
                               "ΔF1 (A−B)": cmp_["delta"].map(pct),
                               "95% CI": [f"[{pct(x)}, {pct(y)}]" for x, y in zip(cmp_["delta_lo"], cmp_["delta_hi"])],
                               "p (bootstrap, Holm)": cmp_["p_boot_holm"].map(fmt_p),
                               "p (McNemar, Holm)": cmp_["p_mcnemar_holm"].map(fmt_p)})
        W.add("model_comparisons", cmp_, pretty, "Paired comparisons of macro-F1 between models")

    up = upvote_table(runs, boot)
    if not up.empty:
        for c in ("train_n", "retention", "filtered_f1", "filtered_sd", "matched_f1", "matched_sd",
                  "d_filt_vs_matched", "d_fm_lo", "d_fm_hi", "p_fm_holm", "d_filt_vs_base", "d_fb_lo", "d_fb_hi",
                  "p_fb_holm"):
            if c not in up:
                up[c] = np.nan
        mean_sd = lambda m, s: "" if pd.isna(m) else (pct(m) if pd.isna(s) else f"{pct(m)} ± {pct(s)}")  # noqa
        delta = lambda d, l, h: "" if pd.isna(d) else f"{pct(d)} [{pct(l)}, {pct(h)}]"  # noqa
        pretty = pd.DataFrame({
            "Model": up["Model"], "τ": up["tau"].map(lambda t: f"{t:.2f}"),
            "Train posts": up["train_n"].map(lambda x: "" if pd.isna(x) else f"{x:,.0f}"),
            "Retained": up["retention"].map(lambda x: pct(x, 1)),
            "Filtered F1": [mean_sd(m, s) for m, s in zip(up["filtered_f1"], up["filtered_sd"])],
            "Random same-size F1": [mean_sd(m, s) for m, s in zip(up["matched_f1"], up["matched_sd"])],
            "Δ filt−random [CI]": [delta(*x) for x in zip(up["d_filt_vs_matched"], up["d_fm_lo"], up["d_fm_hi"])],
            "p (Holm)": up["p_fm_holm"].map(fmt_p),
            "Δ filt−τ0.80 [CI]": [delta(*x) for x in zip(up["d_filt_vs_base"], up["d_fb_lo"], up["d_fb_hi"])],
            "p (Holm) ": up["p_fb_holm"].map(fmt_p),
        })
        W.add("upvote", up, pretty, "Upvote-ratio filtering of training data vs. size- and class-matched random "
                                    "subsamples (fixed test set)")
        plot_upvote(up, a.out_dir)

    mk = mask_table(runs, boot)
    if not mk.empty:
        pretty = pd.DataFrame({"Model": mk["Model"], "Unmasked F1": mk["unmasked_f1"].map(pct),
                               "Masked F1": mk["masked_f1"].map(pct), "Δ": mk["delta"].map(pct),
                               "95% CI": [f"[{pct(x)}, {pct(y)}]" for x, y in zip(mk["delta_lo"], mk["delta_hi"])],
                               "p (Holm)": mk["p_boot_holm"].map(fmt_p)})
        W.add("masking", mk, pretty, "Effect of masking condition names, medications and subreddit mentions")

    ct = control_table(runs)
    if not ct.empty:
        pretty = ct.copy()
        for c in pretty.columns:
            if c not in ("condition", "Model"):
                pretty[c] = pretty[c].map(lambda x: "" if pd.isna(x) else (f"{x:.3f}" if "auc" in c else pct(x)))
        pretty = pretty.rename(columns={
            "condition": "Trained with", "normal_f1": "Normal F1", "mh_avg_f1": "Avg F1, 5 MH classes",
            "macro_f1": "Macro-F1 (6)", "cross_normal_recall": "Normal recall, other control type",
            "cross_macro_f1": "Macro-F1, other control type", "control_vs_mh_auc": "Control-vs-MH AUC",
            "cross_control_vs_mh_auc": "Control-vs-MH AUC, other type"})
        W.add("control_shortcut", ct, pretty, "Normal class: in-distribution F1, recall on the OTHER control type, "
                                              "and control-vs-MH AUC (length-only baseline exposes length shortcuts)")

    ef = efficiency_table(runs)
    if not ef.empty:
        pretty = ef.copy()
        for c in pretty.columns[1:]:
            pretty[c] = pretty[c].map(lambda x: "" if pd.isna(x) else (pct(x) if c == "macro_f1" else f"{x:.1f}"))
        W.add("efficiency", ef, pretty, "Efficiency (mh5): parameters (M), training time (min), epochs, inference "
                                        "throughput (posts/s), batch-1 latency (ms), peak training memory (GB)")

    if "external_macro_f1" in runs and runs["external_macro_f1"].notna().any():
        ex = runs.dropna(subset=["external_macro_f1"]).groupby(["condition", "model"]).agg(
            external_f1=("external_macro_f1", "mean"), sd=("external_macro_f1", "std"), n=("external_n", "first"),
            in_domain_f1=("macro_f1", "mean")).reset_index()
        ex.insert(2, "Model", ex["model"].map(short))
        pretty = ex.drop(columns="model").copy()
        for c in ("external_f1", "sd", "in_domain_f1"):
            pretty[c] = pretty[c].map(pct)
        W.add("external", ex, pretty, "External validation: macro-F1 on an independent dataset vs. in-domain test")

    with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
        f.write("# Results summary\n\nAll scores are percentages; macro-F1 is the primary metric.\n\n" + "\n".join(W.md))
    tr = runs[(runs["kind"] == "transformer") & (runs["condition"] == "mh5")]
    seeds = int(tr.groupby("model").size().max()) if len(tr) else 1
    text = STATS_TEXT.format(seeds=seeds, B=a.bootstrap)
    if seeds == 1:
        text = text.replace("1 random seeds", "a single random seed")
    with open(os.path.join(a.out_dir, "stats_methods.txt"), "w") as f:
        f.write(text)
    print(f"wrote {a.out_dir}/summary.md, tables/, figures/")


if __name__ == "__main__":
    main()
