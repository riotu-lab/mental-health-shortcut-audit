#!/usr/bin/env python
"""Shortcut-and-reliability audit computed from the stored predictions.

Sections 1-6 need NO new training: they reuse the saved test/external predictions of the main grid.
Sections 7-8 and the format-neutral results read the extra grid
(run_grid.py --groups control_flat,control_synthetic_flat,era,robust --results_dir runs/extra).

  1. Cue stratification   accuracy on posts that name their own condition / only another one / none
  2. Calibration          ECE, Brier, NLL and selective prediction (accuracy at 90/80/50% coverage),
                          in-domain vs external data
  3. Ensembles            do domain models add anything? probability-averaged ensembles, error overlap, oracle
  4. External breakdown   per-class F1 in-domain vs external; where external posts are sent
  5. Upvote / length      is a post's upvote ratio or length related to how well it is classified?
  6. Era cues             pandemic/year vocabulary in MH vs control posts, and its link to Normal errors
  7. Cue dropout          plain vs cue-dropout vs masked training on plain / masked / external test sets
  8. Era masking          Normal-class results with pandemic vocabulary removed
  9. Formatting           line breaks and blank lines per source (the title-format shortcut)

Example
  python audit_analysis.py --results_dir runs/main --robust_dir runs/extra --data_dir data/processed \
      --out_dir analysis/audit
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

import analyze as A
import mh_common as C

GENERAL = ["roberta-base", "bert-base-uncased", "distilbert-base-uncased", "albert-base-v2", "microsoft_deberta-v3-base"]
DOMAIN = ["dmis-lab_biobert-v1.1", "microsoft_BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
          "emilyalsentzer_Bio_ClinicalBERT", "medicalai_ClinicalBERT", "mental_mental-bert-base-uncased",
          "mental_mental-roberta-base", "mnaylor_psychbert-cased"]
pct = A.pct


def has_file(run_dir, which):
    return os.path.exists(os.path.join(run_dir, f"{which}_predictions.csv.gz"))


def prob_cols(df):
    return [c for c in df.columns if c.startswith("p_")]


def mean_sd(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return ""
    return f"{pct(v.mean())} ± {pct(v.std(ddof=1))}" if len(v) > 1 else pct(v.mean())


# ----------------------------------------------------------------------------
# 1. cue stratification
# ----------------------------------------------------------------------------
def cue_strata(posts):
    rx = C.class_cue_regexes()
    t = posts[(posts["source"] == "mh") & (posts["split"] == "test")][["post_id", "label", "text", "upvote_ratio",
                                                                         "n_words"]].copy()
    own, other = [], []
    for lab, text in zip(t["label"], t["text"]):
        own.append(bool(rx[lab].search(text)))
        other.append(any(r.search(text) for k, r in rx.items() if k != lab))
    t["stratum"] = np.where(own, "names own condition", np.where(other, "names only another condition",
                                                                 "names no condition"))
    return t.drop(columns="text")


def section_cues(runs, strata):
    order = ["names own condition", "names only another condition", "names no condition"]
    counts = strata["stratum"].value_counts()
    rows = []
    for cond, tag in (("mh5", ""), ("mh5-masked", " (trained and tested masked)")):
        g = runs[runs["condition"] == cond]
        for model, gg in g.groupby("model", sort=False):
            acc = {s: [] for s in order + ["all"]}
            for d in gg["dir"]:
                p = A.preds(d).merge(strata[["post_id", "stratum"]], on="post_id")
                ok = p["y_true"] == p["y_pred"]
                acc["all"].append(ok.mean())
                for s in order:
                    acc[s].append(ok[p["stratum"] == s].mean())
            rows.append({"Model": A.short(model) + tag, "All test posts": pct(np.mean(acc["all"])),
                         **{f"{s} (n={counts.get(s, 0):,}, {100 * counts.get(s, 0) / len(strata):.0f}%)":
                            pct(np.mean(acc[s])) for s in order}, "_sort": -np.mean(acc["all"]), "_c": cond})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["_c", "_sort"]).drop(columns=["_sort", "_c"])


# ----------------------------------------------------------------------------
# 2. calibration and selective prediction
# ----------------------------------------------------------------------------
def reliability(y, P, n_bins=15):
    conf, pred = P.max(1), P.argmax(1)
    ok = (pred == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(ok[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(ok[order]) / np.arange(1, len(y) + 1)
    out = {"acc": ok.mean(), "ece": ece, "brier": ((P - onehot) ** 2).sum(1).mean(),
           "nll": -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean(), "aurc": (1 - cum_acc).mean(),
           "mean_conf": conf.mean()}
    for c in (0.9, 0.8, 0.5):
        out[f"acc@{int(c * 100)}"] = cum_acc[max(1, int(round(c * len(y)))) - 1]
    return out


def section_calibration(runs, cond):
    rows = []
    for model, g in runs[runs["condition"] == cond].groupby("model", sort=False):
        for which, name in (("test", "in-domain"), ("external", "external")):
            ms = []
            for d in g["dir"]:
                if not has_file(d, which):
                    continue
                p = A.preds(d, which)
                pc = prob_cols(p)
                if pc:
                    ms.append(reliability(p["y_true"].values, p[pc].values))
            if ms:
                m = pd.DataFrame(ms).mean()
                rows.append({"Model": A.short(model), "Data": name, "Accuracy": pct(m["acc"]),
                             "Mean confidence": pct(m["mean_conf"]), "ECE": pct(m["ece"]),
                             "Brier": f"{m['brier']:.3f}", "NLL": f"{m['nll']:.3f}",
                             "Acc @90% cov.": pct(m["acc@90"]), "Acc @80% cov.": pct(m["acc@80"]),
                             "Acc @50% cov.": pct(m["acc@50"]), "AURC": f"{m['aurc']:.4f}", "_a": -m["acc"]})
    df = pd.DataFrame(rows)
    return df if df.empty else df.sort_values(["Data", "_a"], ascending=[False, True]).drop(columns="_a")


# ----------------------------------------------------------------------------
# 3. ensembles and complementarity
# ----------------------------------------------------------------------------
def section_ensembles(runs, cond, boot):
    g = runs[(runs["condition"] == cond) & runs["kind"].isin(["transformer", "baseline"])]
    g = g[g["model"] != "length-only-logreg"]
    if g.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    K = len(g["labels"].iloc[0])
    ids = None
    for d in g["dir"]:
        s = set(A.preds(d)["post_id"])
        ids = s if ids is None else ids & s
    ids = np.array(sorted(ids))
    y, ens, single = None, {}, {}
    for model, gg in g.groupby("model", sort=False):
        ps = []
        for d in gg["dir"]:
            p = A.preds(d).set_index("post_id").loc[ids]
            y = p["y_true"].values
            ps.append(p[prob_cols(p)].values)
        ens[model] = np.mean(ps, axis=0)
        single[model] = np.mean([f1_score(y, q.argmax(1), average="macro") for q in ps])
    tf = [m for m in ens if m != "tfidf-logreg"]
    f1 = lambda P: f1_score(y, P.argmax(1), average="macro", labels=list(range(K)))  # noqa: E731
    best = max(tf, key=lambda m: f1(ens[m]))
    gen, dom = [m for m in tf if m in GENERAL], [m for m in tf if m in DOMAIN]
    combos = [(f"{A.short(best)}: single model (mean of seeds)", None),
              (f"{A.short(best)}: seed ensemble [reference]", [best])]
    if len(gen) > 1:
        combos.append((f"General models ({len(gen)})", gen))
    if len(dom) > 1:
        combos.append((f"Domain models ({len(dom)})", dom))
    if gen and dom:
        bg, bd = max(gen, key=lambda m: f1(ens[m])), max(dom, key=lambda m: f1(ens[m]))
        combos.append((f"{A.short(bg)} + {A.short(bd)} (best general + best domain)", [bg, bd]))
    if len(tf) > 2:
        combos.append((f"All transformers ({len(tf)})", tf))
    if "tfidf-logreg" in ens:
        combos.append((f"{A.short(best)} + TF-IDF", [best, "tfidf-logreg"]))
        combos.append((f"All transformers + TF-IDF ({len(tf) + 1})", tf + ["tfidf-logreg"]))
    W = boot.weights(ids)
    ref = ens[best].argmax(1)
    ref_b = A.macro_f1_boot(y, ref[None], K, W)[0]
    rows = []
    for name, members in combos:
        if members is None:
            rows.append({"System": name, "Macro-F1": pct(single[best]), "Δ vs reference [95% CI]": "", "p": ""})
            continue
        P = np.mean([ens[m] for m in members], axis=0).argmax(1)
        row = {"System": name, "Macro-F1": pct(f1_score(y, P, average="macro")), "Δ vs reference [95% CI]": "", "p": ""}
        if members != [best]:
            d = A.macro_f1_boot(y, P[None], K, W)[0] - ref_b
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
            row["Δ vs reference [95% CI]"] = (f"{pct(f1_score(y, P, average='macro') - f1(ens[best]))} "
                                              f"[{pct(np.percentile(d, 2.5))}, {pct(np.percentile(d, 97.5))}]")
            row["p"] = A.fmt_p(p)
        rows.append(row)
    # error overlap between seed-ensembled models
    err = {m: ens[m].argmax(1) != y for m in ens}
    names = list(ens)
    J = pd.DataFrame(index=[A.short(m) for m in names], columns=[A.short(m) for m in names], dtype=float)
    for a in names:
        for b in names:
            u = (err[a] | err[b]).sum()
            J.loc[A.short(a), A.short(b)] = (err[a] & err[b]).sum() / u if u else 1.0
    E = np.stack([err[m] for m in tf])
    stats = {"n": int(len(y)), "all_models_wrong": float(E.all(0).mean()), "any_model_wrong": float(E.any(0).mean()),
             "oracle_accuracy": float(1 - E.all(0).mean()), "best_accuracy": float(1 - err[best].mean()),
             "mean_pairwise_error_jaccard": float(np.mean([J.iloc[i, j] for i in range(len(names))
                                                           for j in range(len(names)) if i < j]))}
    if gen and dom:
        stats["best_general_errors_fixed_by_best_domain"] = float((err[bg] & ~err[bd]).sum() / max(1, err[bg].sum()))
        stats["best_domain_errors_fixed_by_best_general"] = float((err[bd] & ~err[bg]).sum() / max(1, err[bd].sum()))
    return pd.DataFrame(rows), J.round(3), stats


# ----------------------------------------------------------------------------
# 4. external per-class breakdown
# ----------------------------------------------------------------------------
def section_external(runs, cond):
    g = runs[(runs["condition"] == cond) & (runs["kind"] == "transformer")]
    rows, dest = [], None
    for model, gg in g.groupby("model", sort=False):
        labels = gg["labels"].iloc[0]
        fs, ns, dists = [], None, []
        for d in gg["dir"]:
            if not has_file(d, "external"):
                continue
            p = A.preds(d, "external")
            present = sorted(p["y_true"].unique())
            _, _, f, s = precision_recall_fscore_support(p["y_true"], p["y_pred"], labels=present, zero_division=0)
            fs.append(dict(zip(present, f)))
            ns = dict(zip(present, s))
            dists.append(pd.crosstab(p["y_true"], p["y_pred"], normalize="index"))
        if not fs:
            continue
        row = {"Model": A.short(model)}
        for c in sorted(fs[0]):
            ind = gg["per_class"].map(lambda pc: pc[labels[c]]["f1"]).mean()
            row[f"{C.DISPLAY[labels[c]]}: in-domain"] = pct(ind)
            row[f"{C.DISPLAY[labels[c]]}: external (n={ns[c]:,})"] = pct(np.mean([f[c] for f in fs]))
        row["_m"] = -np.mean([np.mean(list(f.values())) for f in fs])
        rows.append(row)
        if dest is None or row["_m"] < dest[0]:
            m = sum(dists) / len(dists)
            m.index = [C.DISPLAY[labels[i]] for i in m.index]
            m.columns = [C.DISPLAY[labels[i]] if 0 <= i < len(labels) else "invalid" for i in m.columns]
            dest = (row["_m"], A.short(model), (100 * m).round(1))
    df = pd.DataFrame(rows)
    return (df if df.empty else df.sort_values("_m").drop(columns="_m")), dest


def section_external_normal(runs, cond="mh6-real"):
    rows = []
    for model, gg in runs[(runs["condition"] == cond) & (runs["kind"] == "transformer")].groupby("model", sort=False):
        k = gg["labels"].iloc[0].index(C.CONTROL_LABEL)
        r = [np.mean(A.preds(d, "external")["y_pred"] == k) for d in gg["dir"] if has_file(d, "external")]
        if r:
            rows.append({"Model": A.short(model), "External MH posts labelled Normal (%)": mean_sd(r),
                         "External macro-F1": mean_sd(gg["external_macro_f1"].dropna())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. upvote ratio / length vs correctness
# ----------------------------------------------------------------------------
def section_upvote_length(runs, strata):
    g = runs[(runs["condition"] == "mh5") & (runs["kind"] == "transformer")]
    if g.empty:
        return pd.DataFrame(), pd.DataFrame()
    ok = None
    for d in g["dir"]:
        p = A.preds(d).set_index("post_id")
        c = (p["y_true"] == p["y_pred"]).astype(float)
        ok = c if ok is None else ok.add(c, fill_value=0)
    t = strata.set_index("post_id").join((ok / len(g)).rename("acc"), how="inner")
    t["upvote bin"] = pd.cut(t["upvote_ratio"], [0.799, 0.85, 0.90, 0.95, 1.0],
                             labels=["0.80-0.85", "0.85-0.90", "0.90-0.95", "0.95-1.00"])
    t["length quartile"] = pd.qcut(t["n_words"], 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
    out = []
    for col in ("upvote bin", "length quartile"):
        a = t.groupby(col, observed=True).agg(n=("acc", "size"), accuracy=("acc", "mean"),
                                              median_words=("n_words", "median")).reset_index()
        a["accuracy"] = a["accuracy"].map(pct)
        out.append(a)
    return out[0], out[1]


# ----------------------------------------------------------------------------
# 6. era cues (no training needed)
# ----------------------------------------------------------------------------
def section_era_free(posts, runs, cond="mh6-real"):
    t = posts[posts["split"] == "test"].copy()
    t["era"] = t["text"].map(C.has_era_terms)
    share = t.groupby("source")["era"].agg(["mean", "size"]).reset_index()
    share.columns = ["Source", "Posts with an era term (%)", "Test posts"]
    share["Posts with an era term (%)"] = share["Posts with an era term (%)"].map(lambda x: pct(x, 1))
    rows = []
    g = runs[(runs["condition"] == cond) & (runs["kind"] == "transformer")]
    for model, gg in g.groupby("model", sort=False):
        k = gg["labels"].iloc[0].index(C.CONTROL_LABEL)
        r = {"mh_era": [], "mh_no": [], "c_era": [], "c_no": []}
        for d in gg["dir"]:
            p = A.preds(d).merge(t[["post_id", "era"]], on="post_id")
            mh, ct = p[p["y_true"] != k], p[p["y_true"] == k]
            r["mh_era"].append((mh.loc[mh["era"], "y_pred"] == k).mean())
            r["mh_no"].append((mh.loc[~mh["era"], "y_pred"] == k).mean())
            r["c_era"].append((ct.loc[ct["era"], "y_pred"] != k).mean())
            r["c_no"].append((ct.loc[~ct["era"], "y_pred"] != k).mean())
        m = {k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")) for k, v in r.items()}
        rows.append({"Model": A.short(model),
                     "MH → Normal, post has era term": pct(m["mh_era"]),
                     "MH → Normal, no era term": pct(m["mh_no"]),
                     "Normal → MH, post has era term": pct(m["c_era"]),
                     "Normal → MH, no era term": pct(m["c_no"])})
    return share, pd.DataFrame(rows)


def format_table(posts):
    t = posts[posts["split"] == "test"]
    rows = []
    for src, g in t.groupby("source"):
        rows.append({"Source": src, "Posts with a line break (%)": pct(g["text"].str.contains("\n").mean(), 1),
                     "Posts with a blank line (%)": pct(g["text"].str.contains("\n\n").mean(), 1),
                     "Line breaks per post (mean)": f"{g['text'].str.count(chr(10)).mean():.2f}",
                     "Test posts": len(g)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 7-8. robust grid
# ----------------------------------------------------------------------------
def load_metrics(run_dir):
    with open(os.path.join(run_dir, "results.json")) as f:
        r = json.load(f)
    return r["metrics"], r["run"]


def section_cue_dropout(rob, boot):
    g = rob[rob["exp_group"] == "robust"].copy()
    if g.empty:
        return pd.DataFrame()
    info = [load_metrics(d) for d in g["dir"]]
    g["p"] = [r.get("cue_dropout") or 0.0 for _, r in info]
    g["f_plain"] = [m["test"]["macro_f1"] for m, _ in info]
    g["f_masked"] = [m.get("test_masked", {}).get("macro_f1", np.nan) for m, _ in info]
    g["f_ext"] = [(m.get("external") or {}).get("macro_f1", np.nan) for m, _ in info]
    name = {0.0: "Plain", 1.0: "Fully masked"}
    rows = []
    for model, gm in g.groupby("model", sort=False):
        base = gm[gm["p"] == 0.0]
        for p, gp in sorted(gm.groupby("p"), key=lambda x: x[0]):
            row = {"Model": A.short(model), "Training": name.get(p, f"Cue dropout p={p:.2f}"), "Seeds": len(gp),
                   "Plain test": mean_sd(gp["f_plain"]), "Masked test": mean_sd(gp["f_masked"].dropna()),
                   "External": mean_sd(gp["f_ext"].dropna())}
            for which, col, lab in (("test", "f_plain", "Δ plain [CI], p"), ("testmasked", "f_masked", "Δ masked [CI], p")):
                row[lab] = ""
                if p != 0.0 and len(base) and all(has_file(d, which) for d in list(gp["dir"]) + list(base["dir"])):
                    both = pd.concat([gp, base])
                    ids, y, P, _ = A.aligned(both, which)
                    K, W = len(gp["labels"].iloc[0]), boot.weights(ids)
                    d = A.macro_f1_boot(y, P[:len(gp)], K, W).mean(0) - A.macro_f1_boot(y, P[len(gp):], K, W).mean(0)
                    pv = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
                    row[lab] = (f"{pct(gp[col].mean() - base[col].mean())} [{pct(np.percentile(d, 2.5))}, "
                                f"{pct(np.percentile(d, 97.5))}], {A.fmt_p(pv)}")
            row["Δ external"] = "" if p == 0.0 or base["f_ext"].isna().all() else pct(gp["f_ext"].mean() - base["f_ext"].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def section_era_runs(rob):
    g = rob[rob["exp_group"] == "era"]
    rows = []
    for model, gm in g.groupby("model", sort=False):
        for cond, gp in gm.groupby("condition", sort=False):
            ms = [load_metrics(d)[0] for d in gp["dir"]]
            nf = lambda m, key: m[key]["per_class"][C.CONTROL_LABEL]  # noqa: E731
            trained = "Era terms masked" if cond.endswith("-eramasked") else "Plain"
            rows.append({"Model": A.short(model), "Training": trained, "Test": "as trained", "Seeds": len(gp),
                         "Macro-F1 (6)": mean_sd([m["test"]["macro_f1"] for m in ms]),
                         "Normal F1": mean_sd([nf(m, "test")["f1"] for m in ms]),
                         "Normal precision": mean_sd([nf(m, "test")["precision"] for m in ms]),
                         "Normal recall": mean_sd([nf(m, "test")["recall"] for m in ms])})
            if all("test_eramasked" in m for m in ms):
                rows.append({"Model": A.short(model), "Training": trained, "Test": "era terms masked", "Seeds": len(gp),
                             "Macro-F1 (6)": mean_sd([m["test_eramasked"]["macro_f1"] for m in ms]),
                             "Normal F1": mean_sd([nf(m, "test_eramasked")["f1"] for m in ms]),
                             "Normal precision": mean_sd([nf(m, "test_eramasked")["precision"] for m in ms]),
                             "Normal recall": mean_sd([nf(m, "test_eramasked")["recall"] for m in ms])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="runs/main")
    ap.add_argument("--robust_dir", default="runs/extra", help="extra grid (robust, era groups); optional")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="analysis/audit")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    posts = C.load_posts(a.data_dir)
    runs = A.load_runs(a.results_dir)
    rob = A.load_runs(a.robust_dir, dedup=False) if a.robust_dir and os.path.isdir(a.robust_dir) else None
    if rob is not None and len(rob):   # format-neutral 6-class runs live in the extra grid; analyse them with the rest
        # plain format-neutral runs come from control_flat and from the era group (its non-era-masked arm)
        flat = rob[rob["condition"].str.contains("-flat") & ~rob["condition"].str.contains("eramasked")]
        flat = flat.assign(_era=(flat["exp_group"] == "era")).sort_values("_era", kind="stable").drop(columns="_era")
        flat = flat.drop_duplicates(["condition", "model", "seed"], keep="first")
        if len(flat):  # keep the main grid's copy if a run exists in both directories (e.g. baselines)
            runs = pd.concat([runs, flat], ignore_index=True).drop_duplicates(["condition", "model", "seed"], keep="first")
    boot = A.Boot(a.bootstrap, 12345)
    md = ["# Shortcut and reliability audit\n\nAll scores are percentages unless stated.\n"]

    def emit(title, df, name, note=""):
        if df is None or len(df) == 0:
            return
        df.to_csv(os.path.join(a.out_dir, f"{name}.csv"), index=("jaccard" in name or "destination" in name))
        shown = df.reset_index().rename(columns={"index": ""}) if ("jaccard" in name or "destination" in name) else df
        md.append(f"## {title}\n\n{note}\n\n{A.to_md(shown)}")
        print(f"  wrote {name}.csv ({len(df)} rows)")

    strata = cue_strata(posts)
    emit("1. Accuracy by explicit condition mention (5-class test set)", section_cues(runs, strata), "cue_strata",
         "Posts are grouped by whether their text names their own condition (name, jargon or medication), only "
         "another condition, or none. A large gap between the first and last column means the classifier leans on "
         "self-labelling rather than on how the experience is described.")
    six = [c for c in ("mh6-real", "mh6-real-flat") if (runs["condition"] == c).any()]
    for cond in ["mh5"] + six:
        emit(f"2. Calibration and selective prediction, {cond}", section_calibration(runs, cond), f"calibration_{cond}",
             "ECE = expected calibration error (15 bins). 'Acc @80% cov.' = accuracy when the model answers only its "
             "80% most confident posts. External = independent Reddit collection (no OCD class).")
    ens, J, stats = section_ensembles(runs, "mh5", boot)
    note = ""
    if stats:
        note = (f"n = {stats['n']:,} test posts. Best single system accuracy {pct(stats['best_accuracy'])}; oracle "
                f"(at least one transformer correct) {pct(stats['oracle_accuracy'])}; every transformer wrong on "
                f"{pct(stats['all_models_wrong'])} of posts; mean pairwise Jaccard overlap of error sets "
                f"{stats['mean_pairwise_error_jaccard']:.2f}.")
        if "best_general_errors_fixed_by_best_domain" in stats:
            note += (f" The best domain model corrects {pct(stats['best_general_errors_fixed_by_best_domain'])} of the "
                     f"best general model's errors; the reverse figure is "
                     f"{pct(stats['best_domain_errors_fixed_by_best_general'])}.")
        C.write_json_atomic(os.path.join(a.out_dir, "complementarity.json"), stats)
    emit("3. Ensembles and complementarity (5-class test set)", ens, "ensembles", note)
    emit("3b. Jaccard overlap of error sets between systems", J, "error_jaccard")
    ext, dest = section_external(runs, "mh5")
    emit("4. Per-class F1: in-domain vs external data (5-class models)", ext, "external_per_class",
         "External 'Asperger's' posts come from r/autism, a different community from the training subreddit.")
    if dest:
        emit(f"4b. Where external posts are sent ({dest[1]}; rows = true class, % of row)", dest[2],
             "external_destination")
    for cond in six:
        emit(f"4c. Six-class models on external mental-health posts, {cond}", section_external_normal(runs, cond),
             f"external_normal_rate_{cond}", "A model trained with a Normal class can send unfamiliar mental-health "
             "posts to Normal. '-flat' = titles dropped and whitespace flattened in every source.")
    up, ln = section_upvote_length(runs, strata)
    emit("5. Accuracy by upvote ratio of the test post (all transformers, 5-class)", up, "accuracy_by_upvote",
         "If upvote ratio measured label quality, accuracy should rise with it.")
    emit("5b. Accuracy by post length", ln, "accuracy_by_length")
    share, eraerr = section_era_free(posts, runs, six[-1] if six else "mh6-real")
    emit("6. Pandemic / year vocabulary in the test posts", share, "era_term_share",
         "Controls end in April 2020; mental-health posts run to the end of 2021.")
    emit(f"6b. Normal-class errors by presence of an era term ({six[-1] if six else 'mh6-real'})", eraerr, "era_errors")
    fmt = format_table(posts)
    emit("9. Formatting differences between sources (test posts)", fmt, "format_by_source",
         "Mental-health posts are stored as title + blank line + body; controls and external posts have no title.")

    if rob is not None and len(rob):
        emit("7. Cue dropout: training with condition terms masked in a fraction of posts", section_cue_dropout(rob, boot),
             "cue_dropout", "Macro-F1, mean ± SD over seeds. Plain test = unmodified posts; Masked test = condition "
             "terms removed at test time; External = independent collection. Δ is relative to plain training "
             "(paired bootstrap).")
        emit("8. Era masking (6-class, real controls)", section_era_runs(rob), "era_masking",
             "If Normal-class scores survive masking pandemic vocabulary and years, the date gap is not what "
             "separates controls from mental-health posts.")
    with open(os.path.join(a.out_dir, "audit_summary.md"), "w") as f:
        f.write("\n".join(md))
    print(f"wrote {a.out_dir}/audit_summary.md")


if __name__ == "__main__":
    main()
