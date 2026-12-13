#!/usr/bin/env python
"""Rebuild the dataset from the raw Reddit dump with a fully documented pipeline.

Pipeline:
  * one script produces every count reported in the paper (data_flow.csv, split_summary.csv)
  * cleaning, bot and template removal, minimum length
  * exact / normalised / near-duplicate removal, including cross-posts that carry different labels
  * user-disjoint train/val/test splits (no author appears in more than one split)
  * real control posts (non-mental-health subreddits), length-matched; optionally a synthetic control set
  * upvote_ratio is kept per post so upvote filtering can be applied to TRAINING data only later

Outputs (in --out_dir):
  posts.parquet        one row per post: post_id, source, label, text, n_words, n_chars, upvote_ratio, created_utc, group_id, split
  data_flow.csv/json   rows remaining after every step, per source and class (data-flow table)
  split_summary.csv    class counts and lengths per split
  split_ids.csv        post_id / source / label / split - release this, not the text
  control_report.json  length statistics of MH vs control posts before/after length matching
  prepare_config.json  arguments, library versions, raw-data fingerprint

Example:
  python prepare_data.py \
      --raw solomonk/reddit_mental_health_posts \
      --control_real "data/raw/controls/*.csv" \
      --control_synthetic data_pre/reddit_mental_health_posts.csv --synthetic_filter status=normal \
      --out_dir data/processed
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import mh_common as C

TEXT_CANDIDATES = ["text", "post", "body", "selftext", "content", "statement"]
TITLE_CANDIDATES = ["title"]
AUTHOR_CANDIDATES = ["author", "user", "username", "author_name"]
SUB_CANDIDATES = ["subreddit", "community"]
TIME_CANDIDATES = ["created_utc", "created", "date", "timestamp"]
ID_CANDIDATES = ["id", "post_id", "name"]


def log(msg: str) -> None:
    print(f"[prepare {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def read_table(path_or_name: str, hf_split: str = "train") -> pd.DataFrame:
    paths = sorted(glob.glob(path_or_name)) if any(ch in path_or_name for ch in "*?[") else [path_or_name]
    if len(paths) == 1 and not os.path.exists(paths[0]):
        # treat as a Hugging Face dataset name
        from datasets import load_dataset
        log(f"loading Hugging Face dataset {path_or_name} (split={hf_split})")
        return load_dataset(path_or_name, split=hf_split).to_pandas()
    frames = []
    for p in paths:
        if p.endswith(".parquet"):
            df = pd.read_parquet(p)
        elif p.endswith(".jsonl"):
            df = pd.read_json(p, lines=True)
        elif p.endswith(".json"):
            df = pd.read_json(p)
        else:
            df = pd.read_csv(p, low_memory=False)
        df["__file"] = os.path.basename(p)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no files match {path_or_name}")
    return pd.concat(frames, ignore_index=True)


def pick(df: pd.DataFrame, candidates: List[str], override: Optional[str] = None) -> Optional[str]:
    if override:
        if override not in df.columns:
            raise KeyError(f"column {override!r} not found; available: {list(df.columns)}")
        return override
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def to_epoch(series: pd.Series) -> pd.Series:
    if series is None:
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return (dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype(float)


# ----------------------------------------------------------------------------
# Flow bookkeeping
# ----------------------------------------------------------------------------
class Flow:
    def __init__(self):
        self.rows: List[Dict] = []

    def add(self, source: str, step: str, df: pd.DataFrame, label_col: str = "label"):
        rec = {"source": source, "step": step, "n": int(len(df))}
        if label_col in df.columns:
            for k, v in df[label_col].value_counts().items():
                rec[f"n_{k}"] = int(v)
        self.rows.append(rec)
        log(f"{source:<18} {step:<55} n={len(df):>8,}")

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows).fillna(0)
        for c in df.columns:
            if c.startswith("n"):
                df[c] = df[c].astype(int)
        return df


# ----------------------------------------------------------------------------
# Dedup
# ----------------------------------------------------------------------------
def drop_exact_duplicates(df: pd.DataFrame, flow: Flow, source: str) -> pd.DataFrame:
    df = df.copy()
    df["_key"] = df["text"].map(C.dedup_key)
    n_labels = df.groupby("_key")["label"].transform("nunique")
    cross = n_labels > 1
    df = df[~cross]
    flow.add(source, "drop posts duplicated under different labels (cross-posts)", df)
    sort_cols = ["created_utc"] if "created_utc" in df.columns and df["created_utc"].notna().any() else []
    if sort_cols:
        df = df.sort_values(sort_cols, kind="stable")
    df = df.drop_duplicates("_key", keep="first").drop(columns="_key")
    flow.add(source, "drop remaining exact/normalised duplicates (keep earliest)", df)
    return df


def drop_near_duplicates(df: pd.DataFrame, threshold: float, flow: Flow, source: str,
                         num_perm: int = 64, shingle: int = 5) -> pd.DataFrame:
    if threshold <= 0:
        return df
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        log("WARNING: datasketch not installed - skipping near-duplicate removal (pip install datasketch)")
        return df
    t0 = time.time()
    df = df.reset_index(drop=True)
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    sigs = []
    for i, text in enumerate(df["text"].values):
        toks = text.lower().split()
        sh = {" ".join(toks[j:j + shingle]) for j in range(max(1, len(toks) - shingle + 1))}
        m = MinHash(num_perm=num_perm, seed=1)
        if hasattr(m, "update_batch"):
            m.update_batch([s.encode("utf-8") for s in sh])
        else:
            for s in sh:
                m.update(s.encode("utf-8"))
        sigs.append(m)
        lsh.insert(str(i), m)
    # union-find over LSH candidate pairs
    parent = list(range(len(df)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, m in enumerate(sigs):
        for j in lsh.query(m):
            j = int(j)
            if j != i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(len(df))])
    df["_cluster"] = roots
    n_lab = df.groupby("_cluster")["label"].transform("nunique")
    df = df[n_lab == 1]
    flow.add(source, f"drop near-duplicate clusters spanning labels (MinHash J>={threshold})", df)
    if "created_utc" in df.columns and df["created_utc"].notna().any():
        df = df.sort_values("created_utc", kind="stable")
    df = df.drop_duplicates("_cluster", keep="first").drop(columns="_cluster")
    flow.add(source, f"drop remaining near-duplicates (MinHash J>={threshold})", df)
    log(f"near-duplicate pass took {time.time() - t0:.0f}s")
    return df


# ----------------------------------------------------------------------------
# Common cleaning for one source
# ----------------------------------------------------------------------------
def build_text(df: pd.DataFrame, text_col: str, title_col: Optional[str], use_title: bool) -> pd.Series:
    body = df[text_col].map(C.clean_text)
    if use_title and title_col:
        title = df[title_col].map(C.clean_text)
        return (title + "\n\n" + body).str.strip()
    return body


def hash_author(a, salt: str) -> Optional[str]:
    if C.isna(a):
        return None
    a = str(a).strip()
    if a == "" or a.lower() in ("[deleted]", "[removed]", "none", "nan", "deleted"):
        return None
    return hashlib.sha256((salt + a).encode("utf-8")).hexdigest()[:16]


def standardise(df: pd.DataFrame, source: str, args, flow: Flow, label_series: pd.Series,
                text_override: Optional[str] = None, title_override: Optional[str] = None) -> pd.DataFrame:
    text_col = pick(df, TEXT_CANDIDATES, text_override)
    if text_col is None:
        raise KeyError(f"{source}: no text column found among {TEXT_CANDIDATES}; columns: {list(df.columns)}")
    title_col = pick(df, TITLE_CANDIDATES, title_override)
    author_col = pick(df, AUTHOR_CANDIDATES)
    time_col = pick(df, TIME_CANDIDATES)
    id_col = pick(df, ID_CANDIDATES)
    sub_col = pick(df, SUB_CANDIDATES)
    log(f"{source}: text={text_col} title={title_col} author={author_col} time={time_col} id={id_col} subreddit={sub_col}")

    out = pd.DataFrame({"label": label_series.values}, index=df.index)
    out["raw_text"] = df[text_col].values
    out["raw_title"] = df[title_col].values if title_col else ""
    out["author_raw"] = df[author_col].values if author_col else None
    out["created_utc"] = to_epoch(df[time_col]).values if time_col else np.nan
    out["subreddit_raw"] = df[sub_col].astype(str).str.lower().values if sub_col else ""
    out["upvote_ratio"] = df["upvote_ratio"].astype(float).values if "upvote_ratio" in df.columns else np.nan
    if id_col:
        out["post_id"] = (source + ":" + df[id_col].astype(str)).values
    else:
        out["post_id"] = [f"{source}:{i}" for i in range(len(df))]
    flow.add(source, "loaded", out)

    out = out[~out["raw_text"].map(C.is_removed)]
    flow.add(source, "drop missing, empty, [removed] or [deleted] bodies", out)

    if args.drop_bots and author_col:
        a = out["author_raw"].astype(str).str.strip()
        bot = a.str.lower().eq("automoderator") | a.str.contains(r"(?i)bot$", regex=True)
        out = out[~bot]
        flow.add(source, "drop bot accounts (AutoModerator, *bot)", out)

    out["text"] = build_text(out, "raw_text", "raw_title" if title_col else None, args.text_fields == "title_body")
    out["n_chars"] = out["text"].str.len()
    out["n_words"] = out["text"].map(C.word_count)
    out = out[(out["n_chars"] >= args.min_chars) & (out["n_words"] > 2)]
    flow.add(source, f"drop posts shorter than {args.min_chars} characters after cleaning", out)

    if args.drop_templated:
        # templated / auto-responses: identical opening 12 words shared by many posts
        opening = out["text"].str.lower().str.split().str[:12].str.join(" ")
        counts = opening.map(opening.value_counts())
        out = out[~((counts >= args.drop_templated) & (out["n_words"] >= 12))]
        flow.add(source, f"drop templated posts (same first 12 words in >= {args.drop_templated} posts)", out)

    out["group_id"] = out["author_raw"].map(lambda a: hash_author(a, args.author_salt))
    missing = out["group_id"].isna()
    out.loc[missing, "group_id"] = "post:" + out.loc[missing, "post_id"].astype(str)
    out["has_author"] = ~missing
    out["source"] = source
    return out


# ----------------------------------------------------------------------------
# Controls
# ----------------------------------------------------------------------------
def length_match_sample(ctrl: pd.DataFrame, ref_words: np.ndarray, n: int, seed: int, n_bins: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    edges = np.unique(np.quantile(ref_words, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.digitize(ctrl["n_words"].values, edges[1:-1])
    ref_bins = np.digitize(ref_words, edges[1:-1])
    target = np.bincount(ref_bins, minlength=len(edges) - 1) / len(ref_words) * n
    chosen = []
    for b, t in enumerate(np.round(target).astype(int)):
        idx = np.flatnonzero(bins == b)
        take = min(t, len(idx))
        if take:
            chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    remaining = n - len(chosen)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(len(ctrl)), np.array(chosen, dtype=int))
        if len(pool):
            chosen.extend(rng.choice(pool, size=min(remaining, len(pool)), replace=False).tolist())
    return ctrl.iloc[sorted(chosen)]


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.union1d(a, b)
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def process_control(spec: str, kind: str, args, flow: Flow, mh_ref: pd.DataFrame,
                    mh_keys: set, report: Dict) -> Optional[pd.DataFrame]:
    source = f"control_{kind}"
    raw = read_table(spec)
    filt = args.synthetic_filter if kind == "synthetic" else args.real_filter
    if filt:
        col, val = filt.split("=", 1)
        if col not in raw.columns:
            raise KeyError(f"{source}: filter column {col!r} not found")
        raw = raw[raw[col].astype(str).str.lower() == val.lower()]
    df = standardise(raw, source, args, flow, pd.Series([C.CONTROL_LABEL] * len(raw), index=raw.index),
                     text_override=args.real_text_col if kind == "real" else args.synthetic_text_col,
                     title_override=args.real_title_col if kind == "real" else None)
    if df["subreddit_raw"].astype(bool).any():
        df = df[~df["subreddit_raw"].isin(C.MH_SUBREDDITS_EXCLUDE)]
        flow.add(source, "drop posts from mental-health subreddits", df)
    if args.control_exclude_mh_terms:
        df = df[~df["text"].map(C.has_condition_terms)]
        flow.add(source, "drop control posts that mention a condition term", df)
    df = drop_exact_duplicates(df, flow, source)
    df = df[~df["text"].map(C.dedup_key).isin(mh_keys)]
    flow.add(source, "drop control posts identical to a mental-health post", df)
    if df.empty:
        log(f"WARNING: {source} is empty after filtering")
        return None

    ref = mh_ref["n_words"].values
    rep = {"pool_size": int(len(df)), "pool_median_words": float(df["n_words"].median()),
           "mh_median_words": float(np.median(ref)), "ks_pool_vs_mh": ks_stat(df["n_words"].values, ref)}
    n = min(args.control_n, len(df))
    if args.control_match_length:
        df = length_match_sample(df, ref, n, args.seed)
        how = "length-matched sample"
    else:
        df = df.sample(n=n, random_state=args.seed)
        how = "random sample"
    rep.update({"sampled": int(len(df)), "sampling": how, "sample_median_words": float(df["n_words"].median()),
                "ks_sample_vs_mh": ks_stat(df["n_words"].values, ref)})
    if rep["ks_sample_vs_mh"] > 0.1:
        log(f"WARNING: {source} length distribution still differs from MH posts (KS={rep['ks_sample_vs_mh']:.2f}); "
            "report this and the length-only baseline in the paper")
    report[source] = rep
    flow.add(source, f"{how} of {n} control posts", df)
    return df


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
def stratified_group_split(strata: np.ndarray, groups: np.ndarray, test_frac: float, val_frac: float,
                           seed: int) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold
    split = np.array(["train"] * len(strata), dtype=object)
    k_test = max(2, int(round(1 / test_frac)))
    sgkf = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(np.zeros(len(strata)), strata, groups))
    split[test_idx] = "test"
    rest = np.flatnonzero(split != "test")
    k_val = max(2, int(round((1 - test_frac) / val_frac)))
    sgkf2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed + 1)
    _, val_rel = next(sgkf2.split(np.zeros(len(rest)), strata[rest], groups[rest]))
    split[rest[val_rel]] = "val"
    return split


def temporal_split(times: np.ndarray, test_frac: float, val_frac: float) -> np.ndarray:
    order = np.argsort(times, kind="stable")
    n = len(times)
    split = np.array(["train"] * n, dtype=object)
    n_test, n_val = int(round(n * test_frac)), int(round(n * val_frac))
    split[order[n - n_test:]] = "test"
    split[order[n - n_test - n_val:n - n_test]] = "val"
    return split


def random_split(strata: np.ndarray, test_frac: float, val_frac: float, seed: int) -> np.ndarray:
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(strata))
    tr, te = train_test_split(idx, test_size=test_frac, stratify=strata, random_state=seed)
    tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), stratify=strata[tr], random_state=seed)
    split = np.array(["train"] * len(strata), dtype=object)
    split[te], split[va] = "test", "val"
    return split


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="solomonk/reddit_mental_health_posts",
                    help="HF dataset name or local csv/parquet/jsonl (glob allowed) with the raw Reddit posts")
    ap.add_argument("--hf_split", default="train")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--text_fields", choices=["title_body", "body"], default="title_body",
                    help="model input text; the paper must state which one is used")
    ap.add_argument("--min_chars", type=int, default=50)
    ap.add_argument("--base_upvote", type=float, default=0.80, help="keep MH posts with upvote_ratio >= this")
    ap.add_argument("--no_drop_bots", dest="drop_bots", action="store_false")
    ap.add_argument("--drop_templated", type=int, default=20,
                    help="drop posts whose first 12 words are shared by >= N posts (0 disables)")
    ap.add_argument("--near_dup_jaccard", type=float, default=0.9, help="MinHash Jaccard threshold; 0 disables")
    ap.add_argument("--split_strategy", choices=["auto", "user", "temporal", "random"], default="auto",
                    help="auto = user-disjoint if authors exist, else temporal, else random")
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--author_salt", default="mh-v2-splits", help="salt for hashing author names; the default reproduces the published splits")
    # controls
    ap.add_argument("--control_real", default=None, help="csv/parquet/glob of REAL non-mental-health Reddit posts")
    ap.add_argument("--real_text_col", default=None)
    ap.add_argument("--real_title_col", default=None)
    ap.add_argument("--real_filter", default=None, help="optional col=value filter for the real control file(s)")
    ap.add_argument("--control_synthetic", default=None, help="optional file with synthetic 'normal' posts (e.g. generated by a language model)")
    ap.add_argument("--synthetic_text_col", default=None)
    ap.add_argument("--synthetic_filter", default="status=normal")
    ap.add_argument("--control_n", type=int, default=20000)
    ap.add_argument("--no_control_match_length", dest="control_match_length", action="store_false")
    ap.add_argument("--no_control_exclude_mh_terms", dest="control_exclude_mh_terms", action="store_false")
    args = ap.parse_args()

    # fail fast on missing control files, before the (slow) Hugging Face download
    for spec in (args.control_real, args.control_synthetic):
        if spec and not (glob.glob(spec) if any(ch in spec for ch in "*?[") else os.path.exists(spec)):
            sys.exit(f"control file(s) not found: {spec!r} (paths are relative to {os.getcwd()})")
    os.makedirs(args.out_dir, exist_ok=True)
    flow = Flow()
    t0 = time.time()

    # ---------------- mental-health posts ----------------
    raw = read_table(args.raw, args.hf_split)
    raw.columns = [c.lower() for c in raw.columns]
    fingerprint = {"raw_source": args.raw, "raw_rows": int(len(raw)), "raw_columns": list(raw.columns)}
    if "subreddit" not in raw.columns:
        sys.exit("raw data has no 'subreddit' column")
    label = raw["subreddit"].astype(str).str.lower().map(C.SUBREDDIT_TO_LABEL)
    unknown = raw.loc[label.isna(), "subreddit"].value_counts().to_dict()
    if unknown:
        log(f"dropping rows from unexpected subreddits: {unknown}")
    raw, label = raw[label.notna()], label[label.notna()]
    if "body" not in raw.columns:
        sys.exit("raw data has no 'body' column")
    mh = standardise(raw, "mh", args, flow, label, text_override="body",
                     title_override="title" if "title" in raw.columns else None)
    mh = drop_exact_duplicates(mh, flow, "mh")
    mh = drop_near_duplicates(mh, args.near_dup_jaccard, flow, "mh")
    if mh["upvote_ratio"].notna().any():
        mh = mh[mh["upvote_ratio"] >= args.base_upvote]
        flow.add("mh", f"keep upvote_ratio >= {args.base_upvote:.2f} (base pool)", mh)
    else:
        log("WARNING: no upvote_ratio column - upvote experiments will not be possible")
    mh_keys = set(mh["text"].map(C.dedup_key))

    # ---------------- controls ----------------
    report: Dict = {}
    parts = [mh]
    if args.control_real:
        df = process_control(args.control_real, "real", args, flow, mh, mh_keys, report)
        if df is not None:
            parts.append(df)
    if args.control_synthetic:
        df = process_control(args.control_synthetic, "synthetic", args, flow, mh, mh_keys, report)
        if df is not None:
            parts.append(df)
    allp = pd.concat(parts, ignore_index=True)

    # ---------------- splits ----------------
    strategy = args.split_strategy
    mh_has_author = bool(mh["has_author"].mean() > 0.5)
    if strategy == "auto":
        strategy = "user" if mh_has_author else ("temporal" if mh["created_utc"].notna().all() else "random")
    strata = (allp["source"] + "|" + allp["label"]).values
    if strategy == "user":
        allp["split"] = stratified_group_split(strata, allp["group_id"].values, args.test_frac, args.val_frac, args.seed)
    elif strategy == "temporal":
        split = np.empty(len(allp), dtype=object)
        for src, idx in allp.groupby("source").groups.items():
            idx = np.asarray(list(idx))
            t = allp.loc[idx, "created_utc"].values
            if np.isnan(t).any():
                split[idx] = random_split(strata[idx], args.test_frac, args.val_frac, args.seed)
            else:
                split[idx] = temporal_split(t, args.test_frac, args.val_frac)
        allp["split"] = split
    else:
        log("WARNING: random post-level split - the same user can appear in train and test")
        allp["split"] = random_split(strata, args.test_frac, args.val_frac, args.seed)
    log(f"split strategy: {strategy}")

    # leakage checks
    g_split = allp[allp["has_author"]].groupby("group_id")["split"].nunique()
    n_shared = int((g_split > 1).sum())
    keys = allp["text"].map(C.dedup_key)
    dup_across = int(allp.assign(_k=keys).groupby("_k")["split"].nunique().gt(1).sum())
    log(f"authors appearing in more than one split: {n_shared}; texts duplicated across splits: {dup_across}")

    # ---------------- write ----------------
    cols = ["post_id", "source", "label", "text", "n_words", "n_chars", "upvote_ratio", "created_utc",
            "group_id", "has_author", "split"]
    posts = allp[cols].reset_index(drop=True)
    posts_path = os.path.join(args.out_dir, "posts.parquet")
    posts.to_parquet(posts_path, index=False)
    posts[["post_id", "source", "label", "split"]].to_csv(os.path.join(args.out_dir, "split_ids.csv"), index=False)

    fl = flow.frame()
    fl.to_csv(os.path.join(args.out_dir, "data_flow.csv"), index=False)
    C.write_json_atomic(os.path.join(args.out_dir, "data_flow.json"), fl.to_dict(orient="records"))

    summ = posts.pivot_table(index=["source", "label"], columns="split", values="post_id", aggfunc="count",
                             fill_value=0)
    summ = summ.reindex(columns=["train", "val", "test"], fill_value=0)
    summ["total"] = summ.sum(axis=1)
    summ["pct_of_source"] = (100 * summ["total"] / summ.groupby(level=0)["total"].transform("sum")).round(2)
    lens = posts.groupby(["source", "label"])["n_words"].agg(median_words="median", mean_words="mean")
    summ = summ.join(lens.round(1))
    summ.to_csv(os.path.join(args.out_dir, "split_summary.csv"))
    print("\n" + summ.to_string() + "\n")

    # date ranges: controls from a different era than the MH posts are another possible shortcut
    for src, g in posts.groupby("source"):
        t = g["created_utc"].dropna()
        if len(t):
            q = pd.to_datetime(t.quantile([0.0, 0.5, 1.0]).values, unit="s", utc=True).strftime("%Y-%m-%d").tolist()
            report.setdefault("date_ranges", {})[src] = {"min": q[0], "median": q[1], "max": q[2]}
            log(f"{src}: posts dated {q[0]} .. {q[2]} (median {q[1]})")
    report["split_strategy"] = strategy
    report["authors_in_multiple_splits"] = n_shared
    report["texts_duplicated_across_splits"] = dup_across
    report["mh_posts_with_author"] = float(mh["has_author"].mean())
    C.write_json_atomic(os.path.join(args.out_dir, "control_report.json"), report)
    C.write_json_atomic(os.path.join(args.out_dir, "prepare_config.json"),
                        {"args": vars(args), "fingerprint": fingerprint, "env": C.env_info(),
                         "posts_sha256": C.file_sha256(posts_path), "masking_patterns": C.condition_pattern_listing(),
                         "runtime_s": round(time.time() - t0, 1)})
    log(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
