#!/usr/bin/env python
"""Non-transformer baselines on exactly the same splits and conditions as train_eval.py (CPU only).

  tfidf-logreg        word 1-2-gram TF-IDF + multinomial logistic regression (C tuned on val macro-F1).
  length-only-logreg  logistic regression on post length alone. If this separates the Normal class,
                      the Normal class is a length shortcut, not a mental-health signal.

Writes results.json + test_predictions.csv.gz in the same format as train_eval.py, under
<out_dir>/baselines/<condition>/<model>/seed<k>/ so analyze.py picks them up automatically.

Example
  python baselines.py --data_dir data/processed --out_dir runs/main --conditions all
"""
from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import mh_common as C
from train_eval import build_splits


def log(msg):
    print(f"[baselines {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def length_features(df):
    w = np.log1p(df["n_words"].values.astype(float))
    c = np.log1p(df["n_chars"].values.astype(float))
    return np.c_[w, c, w ** 2, c ** 2, c - w]


def fit_select(make, Xtr, ytr, Xva, yva, grid, n_labels):
    best = None
    for Cv in grid:
        clf = make(Cv).fit(Xtr, ytr)
        f = f1_score(yva, clf.predict(Xva), average="macro", labels=list(range(n_labels)), zero_division=0)
        if best is None or f > best[0]:
            best = (f, Cv, clf)
    return best


def run_one(posts, cond, model_name, seed, out_root, posts_sha):
    ns = SimpleNamespace(task=cond["task"], control_kind=cond.get("control_kind") or "real",
                         mask_terms=cond.get("mask", False), upvote_min=cond.get("upvote_min"),
                         text_view="flat" if cond.get("flat") else "as_prepared",
                         size_matched_to=cond.get("size_matched_to"), max_train_n=None, max_eval_n=None, seed=seed)
    labels, train, val, test, cross, selection, tau, data_info = build_splits(ns, posts)
    condition = C.condition_name(ns.task, ns.control_kind if ns.task == "mh6" else None, selection, tau, ns.mask_terms,
                                 flat=ns.text_view == "flat")
    out_dir = os.path.join(out_root, "baselines", condition, model_name, f"seed{seed}")
    if os.path.exists(os.path.join(out_dir, "results.json")):
        log(f"skip {condition}/{model_name}/seed{seed} (done)")
        return
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    K = len(labels)
    if model_name == "tfidf-logreg":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=300_000, sublinear_tf=True,
                              strip_accents="unicode")
        Xtr = vec.fit_transform(train["text"])
        Xva, Xte = vec.transform(val["text"]), vec.transform(test["text"])
        tx = vec.transform
        make = lambda Cv: LogisticRegression(C=Cv, max_iter=3000, class_weight="balanced")  # noqa: E731
        grid = [0.5, 2.0, 8.0, 32.0]
    else:
        sc = StandardScaler().fit(length_features(train))
        Xtr, Xva, Xte = (sc.transform(length_features(d)) for d in (train, val, test))
        tx = lambda d: sc.transform(length_features(d))  # noqa: E731
        make = lambda Cv: LogisticRegression(C=Cv, max_iter=2000, class_weight="balanced")  # noqa: E731
        grid = [0.1, 1.0, 10.0]
    fval, Cbest, clf = fit_select(make, Xtr, train["y"].values, Xva, val["y"].values, grid, K)
    fit_time = time.time() - t0
    t1 = time.time()
    probs = clf.predict_proba(Xte)
    inf_time = time.time() - t1
    pred = probs.argmax(1)
    metrics = {"val": {"macro_f1": float(fval)},
               "test": C.compute_all_metrics(test["y"].values, pred, labels, probs)}
    if ns.task == "mh6":
        is_ctrl = (test["y"].values == labels.index(C.CONTROL_LABEL)).astype(int)
        metrics["test"]["control_vs_mh_auc"] = float(roc_auc_score(is_ctrl, probs[:, -1]))
    C.save_predictions(os.path.join(out_dir, "test_predictions.csv.gz"), test["post_id"], test["y"], pred, probs, labels)
    if cross is not None:
        other, cdf = cross
        Xc = tx(cdf["text"]) if model_name == "tfidf-logreg" else tx(cdf)
        cp = clf.predict_proba(Xc)
        m = C.compute_all_metrics(cdf["y"].values, cp.argmax(1), labels, cp)
        m["control_kind_tested"] = other
        is_ctrl = (cdf["y"].values == labels.index(C.CONTROL_LABEL)).astype(int)
        m["control_vs_mh_auc"] = float(roc_auc_score(is_ctrl, cp[:, -1]))
        metrics["test_crosscontrol"] = m
        C.save_predictions(os.path.join(out_dir, "crosscontrol_predictions.csv.gz"), cdf["post_id"], cdf["y"],
                           cp.argmax(1), cp, labels)
    result = {
        "run": {"model": model_name, "model_slug": model_name, "seed": seed, "task": ns.task,
                "control_kind": ns.control_kind if ns.task == "mh6" else None, "selection": selection, "tau": tau,
                "mask_terms": bool(ns.mask_terms), "condition": condition, "exp_group": "baselines",
                "labels": labels, "kind": "baseline"},
        "data": {**data_info, "posts_sha256": posts_sha},
        "training": {"C_selected": Cbest, "C_grid": grid, "class_weight": "balanced", "fit_time_s": fit_time,
                     "selection_metric": "val macro-F1"},
        "efficiency": {"test_posts_per_s": len(test) / max(inf_time, 1e-9)},
        "metrics": metrics, "env": C.env_info(),
    }
    C.write_json_atomic(os.path.join(out_dir, "results.json"), result)
    extra = f" control-vs-MH AUC {metrics['test']['control_vs_mh_auc']:.3f}" if ns.task == "mh6" else ""
    log(f"{condition:<22} {model_name:<20} seed{seed}: macro-F1 {metrics['test']['macro_f1']:.4f}{extra} "
        f"({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="runs/main")
    ap.add_argument("--models", default="tfidf-logreg,length-only-logreg")
    ap.add_argument("--conditions", default="all", help="all, or comma list of: main,control,upvote,mask")
    ap.add_argument("--taus", default="0.85,0.90,0.95")
    ap.add_argument("--seeds", default="42,1337,2025", help="seeds for the size-matched random subsamples")
    a = ap.parse_args()

    posts = C.load_posts(a.data_dir)
    sha = C.file_sha256(os.path.join(a.data_dir, "posts.parquet"))
    sources = set(posts["source"])
    want = {"main", "control", "upvote", "mask"} if a.conditions == "all" else set(a.conditions.split(","))
    taus = [float(t) for t in a.taus.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    conds = []
    if "main" in want:
        conds.append(({"task": "mh5"}, [0]))
    if "control" in want:
        for kind in ("real", "synthetic"):
            if f"control_{kind}" in sources:
                conds.append(({"task": "mh6", "control_kind": kind}, [0]))
                conds.append(({"task": "mh6", "control_kind": kind, "flat": True}, [0]))
    if "upvote" in want and posts["upvote_ratio"].notna().any():
        for t in taus:
            conds.append(({"task": "mh5", "upvote_min": t}, [0]))
            conds.append(({"task": "mh5", "size_matched_to": t}, seeds))
    if "mask" in want:
        conds.append(({"task": "mh5", "mask": True}, [0]))
    for model in a.models.split(","):
        for cond, ss in conds:
            if model == "length-only-logreg" and (cond.get("upvote_min") or cond.get("size_matched_to") or cond.get("mask")):
                continue  # length baseline only matters for the main/control comparison
            for s in ss:
                run_one(posts, cond, model, s, a.out_dir, sha)


if __name__ == "__main__":
    main()
