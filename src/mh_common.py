"""Shared helpers for the mental-health classification pipeline.

Used by prepare_data.py, train_eval.py, baselines.py, analyze.py and audit_analysis.py,
so that cleaning, keyword masking, label order, metrics and result files are
identical across every experiment.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import platform
import re
import socket
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------
MH_LABELS: List[str] = ["adhd", "aspergers", "depression", "ocd", "ptsd"]
CONTROL_LABEL = "normal"
DISPLAY = {
    "adhd": "ADHD",
    "aspergers": "Asperger's",
    "depression": "Depression",
    "ocd": "OCD",
    "ptsd": "PTSD",
    "normal": "Normal",
}
# subreddit name (lower-cased) -> canonical label
SUBREDDIT_TO_LABEL = {
    "adhd": "adhd",
    "aspergers": "aspergers",
    "depression": "depression",
    "ocd": "ocd",
    "ptsd": "ptsd",
}
# Mental-health subreddits that must never be used as "control" posts.
MH_SUBREDDITS_EXCLUDE = {
    "adhd", "adhdwomen", "adhd_programmers", "aspergers", "autism", "aspergirls", "autisminwomen",
    "depression", "depression_help", "depressed", "suicidewatch", "ocd", "ptsd", "cptsd",
    "anxiety", "socialanxiety", "healthanxiety", "bipolar", "bipolarreddit", "bpd",
    "schizophrenia", "eatingdisorders", "edanonymous", "addiction", "alcoholism",
    "mentalhealth", "mentalillness", "lonely", "offmychest", "trueoffmychest", "selfharm",
    "covid19_support", "therapy", "askatherapist", "psychiatry", "traumatoolbox",
}


def task_labels(task: str) -> List[str]:
    if task == "mh5":
        return list(MH_LABELS)
    if task == "mh6":
        return list(MH_LABELS) + [CONTROL_LABEL]
    raise ValueError(f"unknown task {task!r} (expected mh5 or mh6)")


# ----------------------------------------------------------------------------
# Text cleaning
# ----------------------------------------------------------------------------
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_MD_LINK_RE = re.compile(r"\[([^\]]{0,300})\]\((?:https?://|www\.|/)[^)\s]*\)")
_ZW_RE = re.compile("[​‌‍⁠﻿\xa0]")
_MD_PREFIX_RE = re.compile(r"(?m)^[ \t]{0,3}(?:#{1,6}|>+)[ \t]*")
_MD_MARKS_RE = re.compile(r"(\*\*|__|~~|\^|`{1,3})")
_SPACES_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")
REMOVED_MARKERS = ("[removed]", "[deleted]", "[deleted by user]", "[removed by reddit]")


def isna(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def clean_text(s) -> str:
    """Remove URLs, Reddit markdown and HTML entities; keep emoticons and ! ? punctuation."""
    if isna(s):
        return ""
    s = html.unescape(str(s))
    s = _ZW_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub(" ", s)
    s = _MD_PREFIX_RE.sub("", s)
    s = _MD_MARKS_RE.sub("", s)
    s = s.replace("\r", "\n")
    s = _SPACES_RE.sub(" ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = _NL_RE.sub("\n\n", s)
    return s.strip()


def is_removed(s) -> bool:
    if isna(s):
        return True
    t = str(s).strip().lower()
    return t == "" or any(t.startswith(m) for m in REMOVED_MARKERS)


def dedup_key(s: str) -> str:
    """Normalised key for exact-duplicate detection (case, punctuation and spacing ignored)."""
    t = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def word_count(s: str) -> int:
    return len(s.split())


# ----------------------------------------------------------------------------
# Condition-term masking (leakage ablation)
# ----------------------------------------------------------------------------
# Explicit condition names, community jargon, subreddit mentions, and condition-
# specific medications/therapies. Masking them tests whether models learn how
# people write about their experience or simply spot the condition's name.
_CONDITION_PATTERNS = {
    "adhd": [r"a\.?d\.?h\.?d", r"add/adhd", r"attention[\s-]*deficit(?:[\s/-]*hyperactivity)?(?:\s+disorder)?",
             r"hyperactivity(?:\s+disorder)?", r"adderall", r"ritalin", r"vyvanse", r"concerta", r"elvanse",
             r"methylphenidate", r"dexedrine", r"dextroamphetamine", r"lisdexamfetamine", r"strattera",
             r"atomoxetine", r"focalin", r"stimulant\s+medications?"],
    "ocd": [r"o\.?c\.?d", r"obsessive[\s-]*compulsive(?:\s+disorder)?", r"pure[\s-]?o", r"[rhpg]ocd",
            r"exposure\s+(?:and\s+)?response\s+prevention", r"fluvoxamine", r"luvox", r"clomipramine", r"anafranil"],
    "ptsd": [r"c[\s-]?ptsd", r"ptsd", r"ptss", r"post[\s-]*traumatic(?:\s+stress)?(?:\s+disorder)?", r"emdr", r"prazosin"],
    "depression": [r"depression", r"depressed", r"depressive", r"mdd", r"major\s+depressive(?:\s+disorder)?",
                   r"dysthymi[ac]", r"anti[\s-]?depressants?", r"ssris?", r"snris?", r"sertraline", r"zoloft",
                   r"fluoxetine", r"prozac", r"escitalopram", r"lexapro", r"citalopram", r"celexa", r"bupropion",
                   r"wellbutrin", r"venlafaxine", r"effexor", r"duloxetine", r"cymbalta", r"mirtazapine", r"remeron"],
    "aspergers": [r"asperg[ae]r(?:['’]?s)?(?:\s+syndrome)?", r"aspies?", r"autis(?:m|tic|ts?)", r"asd",
                  r"on\s+the\s+(?:autism\s+)?spectrum", r"neurotypicals?", r"neurodivergen(?:t|ce|cy)", r"neurodiverse"],
    "subreddit": [r"/?r/[a-z0-9_]+"],
}
_MASK_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(p for ps in _CONDITION_PATTERNS.values() for p in ps) + r")(?![a-z0-9])",
    re.I,
)
MASK_TOKEN = "[REDACTED]"


def mask_condition_terms(s: str) -> str:
    return _MASK_RE.sub(MASK_TOKEN, s)


def has_condition_terms(s: str) -> bool:
    return _MASK_RE.search(s) is not None


# Era cues: the control posts (2018 - Apr 2020) and the mental-health posts (2019 - 2021) come from
# different periods, so pandemic vocabulary and explicit years could give the Normal class away.
_ERA_PATTERNS = [
    r"covid(?:[\s-]?19)?", r"corona(?:virus)?", r"sars[\s-]?cov[\s-]?2", r"pandemic", r"lock[\s-]?downs?",
    r"quarantin(?:e|ed|es|ing)", r"self[\s-]?isolat(?:e|ed|ing|ion)", r"social(?:ly)?[\s-]distanc(?:e|ed|ing)",
    r"stay[\s-]at[\s-]home(?:\s+orders?)?", r"shelter[\s-]in[\s-]place", r"vaccin(?:e|es|ated|ation|ations)",
    r"(?:un)?vaxx?(?:ed)?", r"booster\s+shots?", r"pfizer", r"moderna", r"omicron", r"delta\s+variant",
    r"mask\s+mandates?", r"furlough(?:ed)?", r"stimulus\s+checks?", r"remote\s+(?:learning|school)",
    r"zoom\s+(?:calls?|meetings?|class(?:es)?)", r"20(?:1[89]|2[0-2])",
]
_ERA_RE = re.compile(r"(?<![a-z0-9])(?:" + "|".join(_ERA_PATTERNS) + r")(?![a-z0-9])", re.I)


def flatten_post(text: str, source: str) -> str:
    """Format-neutral view: drop the Reddit title of mental-health posts (controls and external posts have none)
    and collapse all whitespace, so line breaks and the title cannot reveal where a post came from."""
    if source == "mh" and "\n\n" in text:
        text = text.split("\n\n", 1)[1]
    return " ".join(text.split())


def mask_era_terms(s: str) -> str:
    return _ERA_RE.sub(MASK_TOKEN, s)


def has_era_terms(s: str) -> bool:
    return _ERA_RE.search(s) is not None


def class_cue_regexes() -> Dict[str, "re.Pattern"]:
    """One compiled regex per mental-health class (its names, jargon and medications)."""
    return {k: re.compile(r"(?<![a-z0-9])(?:" + "|".join(v) + r")(?![a-z0-9])", re.I)
            for k, v in _CONDITION_PATTERNS.items() if k != "subreddit"}


def condition_pattern_listing() -> Dict[str, List[str]]:
    """Returned so the exact masking list can be reported (see the paper's appendix)."""
    d = {k: list(v) for k, v in _CONDITION_PATTERNS.items()}
    d["era"] = list(_ERA_PATTERNS)
    return d


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def compute_all_metrics(y_true: Sequence[int], y_pred: Sequence[int], label_names: Sequence[str],
                        probs: Optional[np.ndarray] = None, present_labels_only: bool = False) -> Dict:
    """Macro-F1 is the primary metric. Predictions of -1 (e.g. unparseable LLM output) count as errors.

    present_labels_only: average macro/weighted scores only over classes that occur in y_true
    (for external sets that lack a class, e.g. no OCD posts).
    """
    from sklearn.metrics import (accuracy_score, confusion_matrix, matthews_corrcoef,
                                 precision_recall_fscore_support, roc_auc_score)

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    C = len(label_names)
    labels = list(range(C))
    avg_labels = sorted(set(y_true.tolist())) if present_labels_only else labels
    out: Dict = {"n": int(len(y_true)), "averaged_over": [label_names[i] for i in avg_labels]}
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=avg_labels, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(p), float(r), float(f)
    y_pred_mcc = np.where(y_pred < 0, C, y_pred)
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred_mcc))
    out["invalid_prediction_rate"] = float(np.mean(y_pred < 0))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class"] = {
        label_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i in labels
    }
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred_mcc, labels=labels + ([C] if (y_pred < 0).any() else [])).tolist()
    out["confusion_matrix_labels"] = list(label_names) + (["<invalid>"] if (y_pred < 0).any() else [])
    if probs is not None and len(np.unique(y_true)) == C and C > 1:
        try:
            out["roc_auc_macro_ovr"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
        except ValueError:
            pass
    return out


# ----------------------------------------------------------------------------
# Files and run metadata
# ----------------------------------------------------------------------------
def condition_name(task: str, control_kind: Optional[str] = None, selection: str = "all",
                   tau: Optional[float] = None, mask: bool = False, cue_dropout: Optional[float] = None,
                   era_mask: bool = False, flat: bool = False, debias: str = "none") -> str:
    """Human-readable experimental condition; analyze.py groups and pairs runs by this string."""
    name = task if task == "mh5" else f"mh6-{control_kind}"
    if flat:
        name += "-flat"
    if selection == "upvote_filter":
        name += f"-upvote{tau:.2f}"
    elif selection == "size_matched_random":
        name += f"-matched{tau:.2f}"
    if mask:
        name += "-masked"
    if cue_dropout:
        name += f"-cuedrop{cue_dropout:.2f}"
    if era_mask:
        name += "-eramasked"
    if debias and debias != "none":
        name += f"-{debias}"
    return name


def model_slug(name: str) -> str:
    if os.path.isdir(name):  # local checkpoint directory
        return os.path.basename(os.path.normpath(name))
    return name.replace("/", "_")


def save_predictions(path: str, post_ids, y_true, y_pred, probs: Optional[np.ndarray], label_names) -> None:
    df = pd.DataFrame({"post_id": list(post_ids), "y_true": np.asarray(y_true, int), "y_pred": np.asarray(y_pred, int)})
    if probs is not None:
        for i, n in enumerate(label_names):
            df[f"p_{n}"] = np.asarray(probs)[:, i].astype(np.float32)
    df.to_csv(path, index=False, compression="gzip")


def load_predictions(path: str) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip")


def write_json_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def env_info() -> Dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "host": socket.gethostname(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    for mod in ("torch", "transformers", "sklearn", "pandas", "numpy", "accelerate", "tokenizers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def load_posts(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "posts.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run prepare_data.py first")
    return pd.read_parquet(path)


def select_task_frame(posts: pd.DataFrame, task: str, control_kind: Optional[str]) -> pd.DataFrame:
    """Rows used by a task. MH test posts are identical in mh5 and mh6."""
    mh = posts[posts["source"] == "mh"]
    if task == "mh5":
        return mh.copy()
    src = f"control_{control_kind}"
    ctrl = posts[posts["source"] == src]
    if ctrl.empty:
        raise ValueError(f"no rows with source={src!r} in posts.parquet - did prepare_data.py get that control set?")
    return pd.concat([mh, ctrl], ignore_index=True)
