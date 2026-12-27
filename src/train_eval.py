#!/usr/bin/env python
"""Fine-tune ONE transformer on ONE condition with ONE seed, then evaluate on the fixed test set.

Everything the paper reports for a run is written to <out_dir>/results.json; test-set predictions
(with probabilities) go to <out_dir>/test_predictions.csv.gz so analyze.py can compute bootstrap CIs
and paired significance tests across seeds, models and conditions.

Conditions
  --task mh5                       5 mental-health classes
  --task mh6 --control_kind real   + Normal class from real non-MH subreddits (or 'synthetic')
  --upvote_min 0.90                train only on train posts with upvote_ratio >= 0.90 (val/test unchanged)
  --size_matched_to 0.90           random train subsample with the SAME size and class counts as the 0.90 filter
  --mask_terms                     replace condition names / meds / subreddit mentions with [REDACTED]

Example
  CUDA_VISIBLE_DEVICES=0 python train_eval.py --model roberta-base --task mh5 --seed 42 \
      --out_dir runs/main/main/mh5/roberta-base/seed42
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import shutil
import time
import traceback

import numpy as np
import pandas as pd

import mh_common as C


def log(msg: str) -> None:
    print(f"[train_eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task", choices=["mh5", "mh6"], default="mh5")
    ap.add_argument("--control_kind", choices=["real", "synthetic"], default="real")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upvote_min", type=float, default=None)
    ap.add_argument("--size_matched_to", type=float, default=None)
    ap.add_argument("--mask_terms", action="store_true")
    ap.add_argument("--cue_dropout", type=float, default=None,
                    help="mask condition terms in this fraction of TRAIN and VAL posts (test stays unmasked); "
                         "1.0 = train fully masked. A simple mitigation for keyword reliance.")
    ap.add_argument("--text_view", choices=["as_prepared", "flat"], default="as_prepared",
                    help="flat: drop titles of mental-health posts and collapse whitespace in ALL sources "
                         "(train, val, test, cross-control, external), removing formatting differences between "
                         "mental-health posts and controls")
    ap.add_argument("--mask_era_terms", action="store_true",
                    help="mask pandemic vocabulary and explicit years in all splits (era-shortcut check)")
    ap.add_argument("--debias", choices=["none", "poe", "groupdro", "worddrop"], default="none",
                    help="alternatives to cue dropout, see debias_methods.py")
    ap.add_argument("--select_masked", type=float, default=None,
                    help="mask condition terms in this fraction of VAL posts only. 0.5 gives exactly the validation "
                         "posts that cue dropout 0.5 uses with the same seed, so all methods are selected alike")
    ap.add_argument("--dro_step", type=float, default=0.01, help="group DRO: step size of the group weights")
    ap.add_argument("--word_dropout", type=float, default=0.3, help="word dropout: probability of dropping a word")
    ap.add_argument("--eval_views", action="store_true",
                    help="also score the trained model on the test set with condition terms masked "
                         "(test_masked) and with era terms masked (test_eramasked)")
    # optimisation (defaults = the configuration used in the paper)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2, help="early-stopping patience in epochs (val macro-F1)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup_frac", type=float, default=0.10)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--class_weights", choices=["balanced", "none"], default="balanced",
                    help="balanced: w_c = N / (K * N_c) computed on the training split")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_group_by_length", dest="group_by_length", action="store_false")
    # external evaluation
    ap.add_argument("--external_csv", default=None,
                    help="csv (glob allowed) with text+label columns from another source; macro-F1 is averaged "
                         "over the classes present in it")
    ap.add_argument("--external_text_col", default="text")
    ap.add_argument("--external_label_col", default="label")
    ap.add_argument("--external_label_map", default="autism:aspergers,asd:aspergers",
                    help="comma list src:dst applied (case-insensitive) before matching task labels")
    # misc
    ap.add_argument("--keep_model", action="store_true", help="save the best model (otherwise deleted to save disk)")
    ap.add_argument("--max_train_n", type=int, default=None, help="debug: cap training posts")
    ap.add_argument("--max_eval_n", type=int, default=None, help="debug: cap val/test posts")
    ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop after N optimiser steps")
    ap.add_argument("--latency_posts", type=int, default=200, help="posts timed one-by-one for latency (0 = skip)")
    ap.add_argument("--exp_group", default="", help="free-text group name stored in results.json")
    return ap.parse_args()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def build_splits(args, posts: pd.DataFrame):
    df = C.select_task_frame(posts, args.task, args.control_kind if args.task == "mh6" else None)
    labels = C.task_labels(args.task)
    lab2id = {l: i for i, l in enumerate(labels)}
    df = df[df["label"].isin(labels)].copy()
    df["y"] = df["label"].map(lab2id).astype(int)
    flat = getattr(args, "text_view", "as_prepared") == "flat"
    if flat:
        df["text"] = [C.flatten_post(t, s) for t, s in zip(df["text"], df["source"])]
        df["n_words"] = df["text"].map(C.word_count)
    if args.mask_terms:
        df["text"] = df["text"].map(C.mask_condition_terms)
    era = bool(getattr(args, "mask_era_terms", False))
    if era:
        df["text"] = df["text"].map(C.mask_era_terms)

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    base_train = train
    selection, tau = "all", None
    if args.upvote_min is not None and args.size_matched_to is not None:
        raise SystemExit("use either --upvote_min or --size_matched_to, not both")
    if args.upvote_min is not None or args.size_matched_to is not None:
        tau = args.upvote_min if args.upvote_min is not None else args.size_matched_to
        is_mh = train["source"] == "mh"
        keep_mh = train[is_mh & (train["upvote_ratio"] >= tau)]
        if args.upvote_min is not None:
            selection = "upvote_filter"
            train = pd.concat([keep_mh, train[~is_mh]])
        else:
            selection = "size_matched_random"
            rng = np.random.default_rng(args.seed + 7919)
            target = keep_mh["label"].value_counts()
            parts = []
            for lab, n in target.items():
                pool = train[is_mh & (train["label"] == lab)]
                parts.append(pool.iloc[rng.choice(len(pool), size=int(n), replace=False)])
            train = pd.concat(parts + [train[~is_mh]])
    if args.max_train_n and len(train) > args.max_train_n:
        train = train.sample(n=args.max_train_n, random_state=args.seed)
    if args.max_eval_n:
        val = val.sample(n=min(len(val), args.max_eval_n), random_state=0)
        test = test.sample(n=min(len(test), args.max_eval_n), random_state=0)
    train = train.sample(frac=1.0, random_state=args.seed)
    p_drop = getattr(args, "cue_dropout", None)
    if p_drop:
        if args.mask_terms:
            raise SystemExit("--cue_dropout and --mask_terms are alternatives")
        train, val = train.copy(), val.copy()
        for k, part in enumerate((train, val)):  # test is left untouched
            rng = np.random.default_rng(args.seed + 4242 + k)
            hit = rng.random(len(part)) < p_drop
            part.loc[hit, "text"] = part.loc[hit, "text"].map(C.mask_condition_terms)
    p_sel = getattr(args, "select_masked", None)
    if p_sel:
        if p_drop or args.mask_terms:
            raise SystemExit("--select_masked is for runs whose training posts are not masked")
        val = val.copy()
        hit = np.random.default_rng(args.seed + 4242 + 1).random(len(val)) < p_sel  # same draw as cue dropout
        val.loc[hit, "text"] = val.loc[hit, "text"].map(C.mask_condition_terms)

    info = {
        "train_n": int(len(train)), "val_n": int(len(val)), "test_n": int(len(test)),
        "base_train_n": int(len(base_train)),
        "retention_vs_base_train": float(len(train) / max(1, len(base_train))),
        "train_class_counts": {l: int((train["y"] == i).sum()) for i, l in enumerate(labels)},
        "test_class_counts": {l: int((test["y"] == i).sum()) for i, l in enumerate(labels)},
        "train_median_words": float(train["n_words"].median()),
        "val_test_fixed": True, "cue_dropout": p_drop, "select_masked": p_sel, "era_masked": era, "text_view": "flat" if flat else "as_prepared",
    }
    if tau is not None:
        info["train_upvote_min_mh"] = float(train.loc[train["source"] == "mh", "upvote_ratio"].min())
    cross = None
    if args.task == "mh6":
        other = "synthetic" if args.control_kind == "real" else "real"
        oc = posts[(posts["source"] == f"control_{other}") & (posts["split"] == "test")].copy()
        if len(oc):
            oc["y"] = lab2id[C.CONTROL_LABEL]
            if flat:
                oc["text"] = [C.flatten_post(t, s) for t, s in zip(oc["text"], oc["source"])]
            if args.mask_terms:
                oc["text"] = oc["text"].map(C.mask_condition_terms)
            if era:
                oc["text"] = oc["text"].map(C.mask_era_terms)
            cross = (other, pd.concat([test[test["source"] == "mh"], oc]))
    return labels, train, val, test, cross, selection, tau, info


def load_external(args, labels, posts):
    paths = sorted(glob.glob(args.external_csv)) if any(ch in args.external_csv for ch in "*?[") else [args.external_csv]
    ext = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    m = {}
    for pair in (args.external_label_map or "").split(","):
        if ":" in pair:
            a, b = pair.split(":", 1)
            m[a.strip().lower()] = b.strip().lower()
    lab = ext[args.external_label_col].astype(str).str.lower().str.strip().map(lambda x: m.get(x, x))
    lab2id = {l: i for i, l in enumerate(labels)}
    ext = ext.assign(label=lab)
    dropped = ext.loc[~ext["label"].isin(lab2id), "label"].value_counts().to_dict()
    ext = ext[ext["label"].isin(lab2id)].copy()
    ext["text"] = ext[args.external_text_col].map(C.clean_text)
    if args.text_view == "flat":
        ext["text"] = ext["text"].map(lambda t: C.flatten_post(t, "external"))
    ext = ext[ext["text"].str.len() >= 20]
    # an external post identical to ANY post in our data (any split) is not external - drop it
    ours = set(posts["text"].map(C.dedup_key))
    keys = ext["text"].map(C.dedup_key)
    overlap = int(keys.isin(ours).sum())
    ext = ext[~keys.isin(ours)].drop_duplicates(subset="text")
    dropped["_overlap_with_our_data"] = overlap
    if args.mask_terms:
        ext["text"] = ext["text"].map(C.mask_condition_terms)
    ext["y"] = ext["label"].map(lab2id).astype(int)
    ext["post_id"] = ["ext:%d" % i for i in range(len(ext))]
    return ext, dropped


class TokenizedDataset:
    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = list(map(int, labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def tokenize(tokenizer, texts, labels, max_length):
    enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=False)
    enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    return TokenizedDataset(enc, labels)


# ----------------------------------------------------------------------------
# Model / trainer helpers (compatible with transformers 4.3x - 5.x)
# ----------------------------------------------------------------------------
def load_model(name, labels):
    from transformers import AutoModelForSequenceClassification
    # ignore_mismatched_sizes: checkpoints that already carry a classification head (e.g. sentiment
    # models) get a freshly initialised head with the right number of labels
    kw = dict(num_labels=len(labels), id2label={i: l for i, l in enumerate(labels)},
              label2id={l: i for i, l in enumerate(labels)}, ignore_mismatched_sizes=True)
    try:
        return AutoModelForSequenceClassification.from_pretrained(name, **kw), {}
    except (OSError, ValueError) as e:
        if "flax" not in str(e).lower():
            raise
        log("only Flax weights found - converting with from_flax=True (needs `pip install flax`, transformers<5)")
        return AutoModelForSequenceClassification.from_pretrained(name, from_flax=True, **kw), {"from_flax": True}


def load_tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:  # e.g. sentencepiece missing for DeBERTa-v3
        log(f"fast tokenizer failed ({e}); retrying with use_fast=False")
        return AutoTokenizer.from_pretrained(name, use_fast=False)


def make_training_args(args, ckpt_dir, warmup_steps, precision):
    from transformers import TrainingArguments
    params = inspect.signature(TrainingArguments.__init__).parameters
    kw = dict(
        output_dir=ckpt_dir, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, weight_decay=args.weight_decay,
        lr_scheduler_type="linear", warmup_steps=warmup_steps, max_grad_norm=args.max_grad_norm,
        optim="adamw_torch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, logging_strategy="steps", logging_steps=50,
        report_to="none", seed=args.seed, data_seed=args.seed, dataloader_num_workers=args.num_workers,
        bf16=(precision == "bf16"), fp16=(precision == "fp16"),
        disable_tqdm=True, save_only_model=True, remove_unused_columns=False,
    )
    kw["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    # length-grouped batching (big speed-up with dynamic padding); renamed in transformers 5
    if "group_by_length" in params:
        kw["group_by_length"] = args.group_by_length
    elif "train_sampling_strategy" in params:
        kw["train_sampling_strategy"] = "group_by_length" if args.group_by_length else "random"
    dropped = [k for k in kw if k not in params]
    for k in dropped:
        kw.pop(k)
    if dropped:
        log(f"TrainingArguments in this transformers version lacks {dropped} - skipped")
    return TrainingArguments(**kw)


def make_trainer(model, targs, train_ds, val_ds, tokenizer, collator, class_weights, compute_metrics, patience,
                 debias=None):
    import torch
    from transformers import EarlyStoppingCallback, Trainer

    weight = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None

    class WeightedCETrainer(Trainer):
        def _get_train_sampler(self, *a, **k):
            if debias is not None and debias.sampler is not None:
                return debias.sampler
            return super()._get_train_sampler(*a, **k)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
            labels = inputs.pop("labels")
            extra = {k: inputs.pop(k) for k in ("bias", "group") if k in inputs}
            outputs = model(**inputs)
            logits = outputs.logits
            if debias is not None and model.training:
                w = weight.to(logits.device) if weight is not None else None
                loss = debias.loss(logits, labels, w, **extra)
            else:
                w = weight.to(logits.device, logits.dtype) if weight is not None else None
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    params = inspect.signature(Trainer.__init__).parameters
    kw = dict(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator,
              compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)])
    kw["processing_class" if "processing_class" in params else "tokenizer"] = tokenizer
    trainer = WeightedCETrainer(**kw)
    # our loss is already a per-batch mean; make sure Trainer still divides by grad-accumulation steps
    trainer.model_accepts_loss_kwargs = False
    return trainer


def eval_metrics_fn(n_labels):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    def fn(eval_pred):
        logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        y = eval_pred.label_ids
        p = logits.argmax(-1)
        return {"macro_f1": f1_score(y, p, average="macro", labels=list(range(n_labels)), zero_division=0),
                "weighted_f1": f1_score(y, p, average="weighted", labels=list(range(n_labels)), zero_division=0),
                "accuracy": accuracy_score(y, p), "mcc": matthews_corrcoef(y, p)}
    return fn


def predict(model, ds, collator, batch_size, precision):
    """Order-preserving inference (Trainer.predict may reorder samples when length grouping is on).

    Posts are batched longest-first for speed and the probabilities are written back to their
    original positions, so row i of the output always belongs to row i of the dataset.
    """
    import torch
    device = next(model.parameters()).device
    lengths = np.array([len(x) for x in ds.enc["input_ids"]])
    order = np.argsort(-lengths, kind="stable")
    probs = np.zeros((len(ds), model.config.num_labels), dtype=np.float64)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            batch = collator([{k: v for k, v in ds[int(i)].items() if k != "labels"} for i in idx])
            batch = {k: v.to(device) for k, v in batch.items()}
            if dtype is not None and device.type == "cuda":
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(**batch).logits
            else:
                logits = model(**batch).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return probs, time.time() - t0


def measure_latency(model, tokenizer, texts, max_length, n, precision):
    import contextlib
    import torch
    if n <= 0 or len(texts) == 0:
        return None
    device = next(model.parameters()).device
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    amp = (lambda: torch.autocast("cuda", dtype=dtype)) if (dtype is not None and device.type == "cuda") \
        else contextlib.nullcontext
    model.eval()
    times = []
    with torch.no_grad():
        for t in list(texts)[: n + 5]:
            enc = tokenizer(t, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with amp():
                model(**enc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    times = np.array(times[5:]) * 1000  # drop warm-up
    if len(times) == 0:
        return None
    return {"batch1_latency_ms_median": float(np.median(times)), "batch1_latency_ms_p90": float(np.percentile(times, 90)),
            "n_posts": int(len(times)), "precision": precision, "device": str(device)}


# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "results.json")
    err_path = os.path.join(args.out_dir, "error.json")
    if os.path.exists(err_path):
        os.remove(err_path)
    t_start = time.time()
    try:
        run(args, res_path, t_start)
    except Exception as e:
        C.write_json_atomic(err_path, {"error": repr(e), "traceback": traceback.format_exc(), "args": vars(args)})
        log(f"FAILED: {e!r}")
        raise


def run(args, res_path, t_start):
    import torch
    from transformers import DataCollatorWithPadding, set_seed

    set_seed(args.seed)
    posts = C.load_posts(args.data_dir)
    labels, train, val, test, cross, selection, tau, data_info = build_splits(args, posts)
    condition = C.condition_name(args.task, args.control_kind if args.task == "mh6" else None, selection, tau,
                                 args.mask_terms, args.cue_dropout, args.mask_era_terms, args.text_view == "flat",
                                 args.debias)
    log(f"{args.model} | {condition} | seed {args.seed} | train {len(train)} val {len(val)} test {len(test)}")

    cuda = torch.cuda.is_available()
    if cuda and torch.cuda.device_count() > 1 and "LOCAL_RANK" not in os.environ:
        raise SystemExit(f"{torch.cuda.device_count()} GPUs visible: Trainer would use DataParallel and multiply the "
                         "effective batch size. Run one job per GPU (run_grid.py does this) or set "
                         "CUDA_VISIBLE_DEVICES=<one id>.")
    precision = args.precision
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if cuda else "fp32"

    # class weights on the training split: w_c = N / (K * N_c)
    counts = np.bincount(train["y"].values, minlength=len(labels)).astype(float)
    if args.class_weights == "balanced":
        cw = (counts.sum() / (len(labels) * np.maximum(counts, 1))).tolist()
    else:
        cw = None

    tokenizer = load_tokenizer(args.model)
    t_tok = time.time()
    train_ds = tokenize(tokenizer, train["text"], train["y"], args.max_length)
    val_ds = tokenize(tokenizer, val["text"], val["y"], args.max_length)
    test_ds = tokenize(tokenizer, test["text"], test["y"], args.max_length)
    trunc = float(np.mean([len(x) >= args.max_length for x in test_ds.enc["input_ids"]]))
    log(f"tokenised in {time.time() - t_tok:.0f}s; {trunc:.1%} of test posts truncated at {args.max_length} tokens")

    debias = None
    if args.debias != "none":
        import debias_methods as D
        debias = D.Debias(args, tokenizer, train, val, test, labels, train_ds)
        train_ds = debias.train_ds
        log(f"debiasing: {debias.info}")

    set_seed(args.seed)  # classifier-head initialisation depends on the seed
    model, load_info = load_model(args.model, labels)
    n_params = int(sum(p.numel() for p in model.parameters()))
    emb = model.get_input_embeddings()
    n_emb = int(sum(p.numel() for p in emb.parameters())) if emb is not None else 0

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_frac * total_steps))
    ckpt_dir = os.path.join(args.out_dir, "_checkpoints")
    shutil.rmtree(ckpt_dir, ignore_errors=True)  # stale checkpoints from an interrupted run
    targs = make_training_args(args, ckpt_dir, warmup_steps, precision)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if precision != "fp32" else None)
    trainer = make_trainer(model, targs, train_ds, val_ds, tokenizer, collator, cw,
                           eval_metrics_fn(len(labels)), args.patience, debias)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_out = trainer.train()
    train_time = time.time() - t0
    peak_train_mem = torch.cuda.max_memory_allocated() / 1e9 if cuda else None

    hist = trainer.state.log_history
    evals = [h for h in hist if "eval_macro_f1" in h]
    best = max(evals, key=lambda h: h["eval_macro_f1"]) if evals else {}
    epochs_run = max([h.get("epoch", 0) for h in hist] + [0])

    model = trainer.model  # best checkpoint (load_best_model_at_end)
    pred = lambda ds: predict(model, ds, collator, args.eval_batch_size, precision)  # noqa: E731
    val_probs, _ = pred(val_ds)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    test_probs, test_time = pred(test_ds)
    peak_inf_mem = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
    test_pred = test_probs.argmax(1)

    metrics = {
        "val": C.compute_all_metrics(val["y"].values, val_probs.argmax(1), labels, val_probs),
        "test": C.compute_all_metrics(test["y"].values, test_pred, labels, test_probs),
    }
    # consistency check: our re-evaluation of the best checkpoint must reproduce the Trainer's logged val score
    if best.get("eval_macro_f1") is not None:
        gap = abs(metrics["val"]["macro_f1"] - best["eval_macro_f1"])
        metrics["val_consistency_gap"] = gap
        if gap > 0.005:
            log(f"WARNING: val macro-F1 {metrics['val']['macro_f1']:.4f} differs from Trainer log "
                f"{best['eval_macro_f1']:.4f} - check checkpoint loading / prediction order")
    C.save_predictions(os.path.join(args.out_dir, "test_predictions.csv.gz"), test["post_id"], test["y"],
                       test_pred, test_probs, labels)

    if cross is not None:
        other, cdf = cross
        cds = tokenize(tokenizer, cdf["text"], cdf["y"], args.max_length)
        cprobs, _ = pred(cds)
        m = C.compute_all_metrics(cdf["y"].values, cprobs.argmax(1), labels, cprobs)
        m["control_kind_tested"] = other
        metrics["test_crosscontrol"] = m
        C.save_predictions(os.path.join(args.out_dir, "crosscontrol_predictions.csv.gz"), cdf["post_id"], cdf["y"],
                           cprobs.argmax(1), cprobs, labels)
        log(f"cross-control ({other}) Normal recall: {m['per_class'][C.CONTROL_LABEL]['recall']:.3f}")

    ext_info = None
    if args.external_csv:
        ext, dropped = load_external(args, labels, posts)
        if ext.empty:
            raise SystemExit(f"external set is empty after label mapping / overlap removal: {dropped}")
        eds = tokenize(tokenizer, ext["text"], ext["y"], args.max_length)
        eprobs, _ = pred(eds)
        metrics["external"] = C.compute_all_metrics(ext["y"].values, eprobs.argmax(1), labels, None,
                                                    present_labels_only=True)
        if "normal" in labels:  # how often a 6-class model calls an external mental-health post "Normal"
            metrics["external"]["predicted_normal_rate"] = float(np.mean(eprobs.argmax(1) == labels.index("normal")))
        ext_info = {"path": args.external_csv, "n": int(len(ext)), "dropped_labels": dropped}
        C.save_predictions(os.path.join(args.out_dir, "external_predictions.csv.gz"), ext["post_id"], ext["y"],
                           eprobs.argmax(1), eprobs, labels)

    if args.eval_views:  # same model, same test posts, cues removed at test time only
        views = []
        if not args.mask_terms:
            views.append(("test_masked", "testmasked", C.mask_condition_terms))
        if not args.mask_era_terms:
            views.append(("test_eramasked", "testeramasked", C.mask_era_terms))
        for key, fname, fn in views:
            vds = tokenize(tokenizer, test["text"].map(fn), test["y"], args.max_length)
            vp, _ = pred(vds)
            metrics[key] = C.compute_all_metrics(test["y"].values, vp.argmax(1), labels, vp)
            C.save_predictions(os.path.join(args.out_dir, f"{fname}_predictions.csv.gz"), test["post_id"], test["y"],
                               vp.argmax(1), vp, labels)
            log(f"view {key}: macro-F1 {metrics[key]['macro_f1']:.4f} (plain test {metrics['test']['macro_f1']:.4f})")

    latency = measure_latency(model, tokenizer, test["text"].values, args.max_length, args.latency_posts, precision)

    result = {
        "run": {"model": args.model, "model_slug": C.model_slug(args.model), "seed": args.seed, "task": args.task,
                "control_kind": args.control_kind if args.task == "mh6" else None, "selection": selection,
                "tau": tau, "mask_terms": bool(args.mask_terms), "cue_dropout": args.cue_dropout,
                "era_mask": bool(args.mask_era_terms), "text_view": args.text_view, "debias": args.debias,
                "condition": condition,
                "exp_group": args.exp_group, "labels": labels, "kind": "transformer"},
        "data": {**data_info, "data_dir": os.path.abspath(args.data_dir),
                 "posts_sha256": C.file_sha256(os.path.join(args.data_dir, "posts.parquet")),
                 "test_truncated_frac": trunc, "external": ext_info},
        "training": {
            "epochs_max": args.epochs, "epochs_run": float(epochs_run), "patience_epochs": args.patience,
            "best_epoch": best.get("epoch"), "best_val_macro_f1": best.get("eval_macro_f1"),
            "lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size,
            "grad_accum": args.grad_accum, "effective_batch": args.batch_size * args.grad_accum,
            "warmup_steps": warmup_steps, "total_steps_planned": total_steps, "max_length": args.max_length,
            "scheduler": "linear", "optimizer": "AdamW (torch)", "max_grad_norm": args.max_grad_norm,
            "precision": precision, "loss": "cross-entropy",
            "class_weights": {"scheme": args.class_weights, "formula": "w_c = N / (K * N_c)" if cw else None,
                              "values": dict(zip(labels, cw)) if cw else None},
            "debias": debias.record() if debias is not None else None,
            "selection_metric": "val macro-F1", "group_by_length": args.group_by_length, "load_info": load_info,
            "train_runtime_s": train_time, "train_samples_per_s": train_out.metrics.get("train_samples_per_second"),
        },
        "efficiency": {"params_total": n_params, "params_embedding": n_emb, "params_non_embedding": n_params - n_emb,
                       "test_inference_s": test_time, "test_posts_per_s": len(test_ds) / max(test_time, 1e-9),
                       "eval_batch_size": args.eval_batch_size, "peak_train_mem_gb": peak_train_mem,
                       "peak_inference_mem_gb": peak_inf_mem, "latency": latency},
        "metrics": metrics,
        "env": C.env_info(),
        "args": vars(args),
        "wall_time_s": time.time() - t_start,
    }
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(hist, f, indent=1, default=str)

    if args.keep_model:
        trainer.save_model(os.path.join(args.out_dir, "model"))
        tokenizer.save_pretrained(os.path.join(args.out_dir, "model"))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    C.write_json_atomic(res_path, result)
    t = metrics["test"]
    log(f"DONE {args.model} | {condition} | seed {args.seed} | test macro-F1 {t['macro_f1']:.4f} "
        f"acc {t['accuracy']:.4f} | {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
