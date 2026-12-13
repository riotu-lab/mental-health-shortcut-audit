#!/usr/bin/env python
"""Convert PsychBERT (mnaylor/psychbert-cased, Flax weights only) to a local PyTorch checkpoint.

`from_pretrained(..., from_flax=True)` can silently leave the weights uninitialised in recent
Transformers versions (the model is built on the meta device before the Flax weights are copied).
This script builds the PyTorch model on the CPU, copies the Flax weights explicitly, checks that
a weight tensor matches the Flax checkpoint exactly, runs a fill-mask sanity check and saves the
result to models_local/mnaylor_psychbert-cased, the path run_grid.py uses for PsychBERT.

Needs flax and jax only for this one-off conversion:
    pip install flax jax
    python scripts/convert_psychbert.py
    pip uninstall -y flax jax jaxlib     # optional, afterwards
"""
import argparse
import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, BertConfig, BertForMaskedLM, pipeline
from transformers.modeling_flax_pytorch_utils import load_flax_checkpoint_in_pytorch_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="mnaylor/psychbert-cased")
    ap.add_argument("--out_dir", default="models_local/mnaylor_psychbert-cased")
    a = ap.parse_args()

    config = BertConfig.from_pretrained(a.repo)
    flax_path = hf_hub_download(a.repo, "flax_model.msgpack")
    with torch.device("cpu"):
        model = BertForMaskedLM(config)
    before = model.bert.embeddings.word_embeddings.weight.detach().clone()
    model = load_flax_checkpoint_in_pytorch_model(model, flax_path)
    after = model.bert.embeddings.word_embeddings.weight.detach()
    if torch.allclose(before, after):
        raise SystemExit("conversion failed: the word embeddings were not changed by the Flax weights")

    # exact check against the Flax checkpoint
    from flax.serialization import msgpack_restore
    with open(flax_path, "rb") as f:
        state = msgpack_restore(f.read())
    state = state.get("params", state)
    flax_emb = np.asarray(state["bert"]["embeddings"]["word_embeddings"]["embedding"])
    if not np.allclose(flax_emb, after.numpy(), atol=1e-6):
        raise SystemExit("conversion failed: word embeddings differ from the Flax checkpoint")
    print("weights copied and verified against the Flax checkpoint")

    tok = AutoTokenizer.from_pretrained(a.repo)
    fill = pipeline("fill-mask", model=model, tokenizer=tok, device=-1)
    for text in ("I was diagnosed with [MASK] last year.", "My therapist suggested I try [MASK] therapy."):
        print(text, "->", [p["token_str"] for p in fill(text, top_k=5)])

    os.makedirs(a.out_dir, exist_ok=True)
    model.save_pretrained(a.out_dir, safe_serialization=True)
    tok.save_pretrained(a.out_dir)
    print(f"saved to {a.out_dir}")


if __name__ == "__main__":
    main()
