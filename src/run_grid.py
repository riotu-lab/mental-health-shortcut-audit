#!/usr/bin/env python
"""Run the whole experiment grid as a resumable job queue over several GPUs.

Each job is one `train_eval.py` call (one model x condition x seed) running on one GPU.
Finished jobs (results.json present) are skipped, so the script can be stopped and restarted.
Jobs are ordered seed-major, so after the first pass every model/condition has one seed.

Groups
  main               mh5, all models
  control            mh6 with REAL controls, all models; also tested on synthetic controls
  control_synthetic  mh6 with synthetic controls; also tested on real controls
  upvote             upvote filter vs size-matched random subsample, tau in {0.85, 0.90, 0.95}
                     (tau = 0.80 is the 'main' run)
  mask               mh5 with condition terms masked                   (leakage ablation)
  robust             plain vs cue-dropout vs masked training, scored on plain / masked / external test
  control_flat       6-class real controls, titles dropped + whitespace flattened (format-neutral)
  control_synthetic_flat same with synthetic controls
  era                6-class (format-neutral): does pandemic vocabulary give the Normal class away?
  debias             alternatives to cue dropout: product of experts, group DRO, word dropout (debias_methods.py)
  extra              optional models that need a recent transformers (ModernBERT; not in the paper)

Examples
  python run_grid.py --gpus 0,1,2,3 --groups main,control,control_synthetic,upvote,mask
  python run_grid.py --gpus 0 --groups main --models distilbert-base-uncased --seeds 42 \
      --extra_args "--epochs 1 --max_train_n 2000" --results_dir runs/smoke      # smoke test
  python run_grid.py --dry_run                                                         # list jobs
"""
from __future__ import annotations

import argparse
import os
import queue
import shlex
import subprocess
import sys
import threading
import time

import mh_common as C

PAPER_MODELS = [
    "roberta-base", "bert-base-uncased", "distilbert-base-uncased", "albert-base-v2",
    "dmis-lab/biobert-v1.1", "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "emilyalsentzer/Bio_ClinicalBERT", "medicalai/ClinicalBERT",
    "mental/mental-bert-base-uncased", "mental/mental-roberta-base",
]
# PsychBERT ships Flax weights only: convert it once with scripts/convert_psychbert.py
NEW_MODELS = ["microsoft/deberta-v3-base", "models_local/mnaylor_psychbert-cased"]
EXTRA_MODELS = ["answerdotai/ModernBERT-base"]  # needs transformers >= 4.48
UPVOTE_MODELS = ["roberta-base", "mental/mental-roberta-base", "dmis-lab/biobert-v1.1",
                 "emilyalsentzer/Bio_ClinicalBERT", "distilbert-base-uncased"]
UPVOTE_TAUS = [0.85, 0.90, 0.95]
MASK_MODELS = ["roberta-base", "mental/mental-roberta-base", "bert-base-uncased"]
ROBUST_MODELS = ["roberta-base", "bert-base-uncased"]
DEBIAS_METHODS = ["poe", "groupdro", "worddrop"]
ERA_MODELS = ["roberta-base", "distilbert-base-uncased"]
SYNTH_MODELS = ["roberta-base", "mental/mental-roberta-base", "distilbert-base-uncased"]


def build_jobs(a):
    all_models = a.models or (PAPER_MODELS + NEW_MODELS)
    jobs = []

    def add(group, model, seed, task="mh5", control_kind=None, selection="all", tau=None, mask=False,
            cue_dropout=None, era=False, views=False, flat=False, debias="none"):
        cond = C.condition_name(task, control_kind, selection, tau, mask, cue_dropout, era, flat, debias)
        out = os.path.join(a.results_dir, group, cond, C.model_slug(model), f"seed{seed}")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_eval.py")
        cmd = [sys.executable, script, "--model", model, "--data_dir", a.data_dir, "--out_dir", out,
               "--task", task, "--seed", str(seed), "--exp_group", group]
        if control_kind:
            cmd += ["--control_kind", control_kind]
        if selection == "upvote_filter":
            cmd += ["--upvote_min", f"{tau:.2f}"]
        elif selection == "size_matched_random":
            cmd += ["--size_matched_to", f"{tau:.2f}"]
        if mask:
            cmd += ["--mask_terms"]
        if cue_dropout:
            cmd += ["--cue_dropout", f"{cue_dropout:.2f}"]
        if era:
            cmd += ["--mask_era_terms"]
        if views:
            cmd += ["--eval_views"]
        if flat:
            cmd += ["--text_view", "flat"]
        if debias != "none":  # selected on the same half-masked validation posts as cue dropout
            cmd += ["--debias", debias, "--select_masked", "0.50"]
        if a.external_csv and group in ("main", "control", "robust", "era", "control_flat", "debias"):
            cmd += ["--external_csv", a.external_csv, "--external_text_col", a.external_text_col,
                    "--external_label_col", a.external_label_col]
        cmd += shlex.split(a.extra_args)
        jobs.append({"group": group, "cond": cond, "model": model, "seed": seed, "out": out, "cmd": cmd})

    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    for seed in a.seeds:
        for g in groups:
            if g == "main":
                for m in all_models:
                    add(g, m, seed)
            elif g == "control":
                for m in all_models:
                    add(g, m, seed, task="mh6", control_kind="real")
            elif g == "control_synthetic":
                for m in (a.models or SYNTH_MODELS):
                    add(g, m, seed, task="mh6", control_kind="synthetic")
            elif g == "upvote":
                for m in (a.upvote_models or a.models or UPVOTE_MODELS):
                    for tau in a.taus:
                        add(g, m, seed, selection="upvote_filter", tau=tau)
                        add(g, m, seed, selection="size_matched_random", tau=tau)
            elif g == "mask":
                for m in (a.models or MASK_MODELS):
                    add(g, m, seed, mask=True)
            elif g == "robust":   # plain vs cue dropout vs fully masked training; 3 test views each
                for m in (a.models or ROBUST_MODELS):
                    for p in (None, 0.5, 1.0):
                        add(g, m, seed, cue_dropout=p, views=True)
            elif g == "debias":
                for m in (a.models or ROBUST_MODELS):
                    for d in DEBIAS_METHODS:
                        add(g, m, seed, views=True, debias=d)
            elif g == "era":      # 6-class, real controls, format-neutral text: plain vs era-masked training
                for m in (a.models or ERA_MODELS):
                    add(g, m, seed, task="mh6", control_kind="real", views=True, flat=True)
                    add(g, m, seed, task="mh6", control_kind="real", era=True, flat=True)
            elif g == "control_flat":            # 6-class with real controls, format-neutral text
                for m in all_models:
                    add(g, m, seed, task="mh6", control_kind="real", flat=True)
            elif g == "control_synthetic_flat":  # synthetic controls, format-neutral text
                for m in (a.models or SYNTH_MODELS):
                    add(g, m, seed, task="mh6", control_kind="synthetic", flat=True)
            elif g == "extra":
                for m in EXTRA_MODELS:
                    add(g, m, seed)
            else:
                raise SystemExit(f"unknown group {g!r}")
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    ap.add_argument("--jobs_per_gpu", type=int, default=1, help="2 is usually fine for base models on an 80GB A100")
    ap.add_argument("--groups", default="main,control,control_synthetic,upvote,mask")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[42, 1337, 2025])
    ap.add_argument("--models", type=lambda s: s.split(","), default=None, help="override model list for all groups")
    ap.add_argument("--upvote_models", type=lambda s: s.split(","), default=None)
    ap.add_argument("--taus", type=lambda s: [float(x) for x in s.split(",")], default=UPVOTE_TAUS)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--results_dir", default="runs/main")
    ap.add_argument("--extra_args", default="", help="appended to every train_eval.py call, e.g. \"--epochs 4\"")
    ap.add_argument("--external_csv", default=None)
    ap.add_argument("--external_text_col", default="text")
    ap.add_argument("--external_label_col", default="label")
    ap.add_argument("--retry_failed", action="store_true", help="rerun jobs that left an error.json")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    if not a.dry_run and not os.path.exists(os.path.join(a.data_dir, "posts.parquet")):
        raise SystemExit(f"{a.data_dir}/posts.parquet not found - run prepare_data.py first "
                         "(or pass --data_dir). No jobs started.")
    jobs = build_jobs(a)
    todo, done, failed = [], 0, 0
    for j in jobs:
        if os.path.exists(os.path.join(j["out"], "results.json")):
            done += 1
        elif os.path.exists(os.path.join(j["out"], "error.json")) and not a.retry_failed:
            failed += 1
        else:
            todo.append(j)
    print(f"{len(jobs)} jobs: {done} done, {failed} failed earlier (use --retry_failed), {len(todo)} to run")
    if a.dry_run:
        try:
            for j in todo:
                print(" ".join(shlex.quote(c) for c in j["cmd"]))
        except BrokenPipeError:  # e.g. piped into `head`
            sys.stderr.close()
        return

    q: "queue.Queue[dict]" = queue.Queue()
    for j in todo:
        q.put(j)
    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0, "t0": time.time()}

    def worker(gpu: str):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            os.makedirs(j["out"], exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false")
            t0 = time.time()
            with open(os.path.join(j["out"], "stdout.log"), "w") as logf:
                rc = subprocess.call(j["cmd"], env=env, stdout=logf, stderr=subprocess.STDOUT)
            with lock:
                stats["ok" if rc == 0 else "fail"] += 1
                n = stats["ok"] + stats["fail"]
                el = time.time() - stats["t0"]
                eta = el / n * (len(todo) - n) / 3600
                print(f"[gpu {gpu}] {'OK  ' if rc == 0 else 'FAIL'} {j['group']}/{j['cond']}/{j['model']}/seed{j['seed']} "
                      f"({(time.time() - t0) / 60:.1f} min) | {n}/{len(todo)} | ETA {eta:.1f} h", flush=True)

    threads = []
    for gpu in a.gpus.split(","):
        for _ in range(a.jobs_per_gpu):
            t = threading.Thread(target=worker, args=(gpu.strip(),), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    print(f"finished: {stats['ok']} ok, {stats['fail']} failed (see error.json / stdout.log in each run dir)")


if __name__ == "__main__":
    main()
