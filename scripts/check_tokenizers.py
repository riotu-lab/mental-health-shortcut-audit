#!/usr/bin/env python
"""Level 1 of the framework, tokenizer visibility check: which encoders can see a line break?

A formatting property can only become a shortcut if it changes the token sequence. For every encoder of the study this
script encodes short constructed texts (no Reddit text) with a line break or a blank line between two sentences and the
same texts with a space in its place, and compares the sequences. No GPU and no model weights are needed.

    python scripts/check_tokenizers.py                 # the 12 encoders of the paper
    python scripts/check_tokenizers.py org/model ...   # any other Hugging Face identifiers

MentalBERT and MentalRoBERTa are gated: accept their terms on the Hub and log in first.
"""
import sys

from transformers import AutoTokenizer, logging

logging.set_verbosity_error()
ENCODERS = {
    "BERT": "bert-base-uncased", "DistilBERT": "distilbert-base-uncased", "RoBERTa": "roberta-base",
    "ALBERT": "albert-base-v2", "DeBERTa-v3": "microsoft/deberta-v3-base", "BioBERT": "dmis-lab/biobert-v1.1",
    "PubMedBERT": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "Bio_ClinicalBERT": "emilyalsentzer/Bio_ClinicalBERT", "ClinicalBERT": "medicalai/ClinicalBERT",
    "MentalBERT": "mental/mental-bert-base-uncased", "MentalRoBERTa": "mental/mental-roberta-base",
    "PsychBERT": "mnaylor/psychbert-cased"}
TEXTS = [("A short title", "This is the body of the post. It has two sentences."),
         ("How do you plan a week?", "I keep a list on paper and tick things off."),
         ("Looking for advice", "First paragraph here.")]


def visible(tok, sep):
    """Share of the texts whose token sequence changes when `sep` is replaced by a space."""
    return sum(tok(a + sep + b)["input_ids"] != tok(a + " " + b)["input_ids"] for a, b in TEXTS) / len(TEXTS)


if __name__ == "__main__":
    models = {m: m for m in sys.argv[1:]} or ENCODERS
    print(f"{'encoder':18s}{'line break visible':>20s}{'blank line visible':>20s}")
    for name, ident in models.items():
        try:
            tok = AutoTokenizer.from_pretrained(ident)
        except Exception as e:                          # gated or offline: report it and go on
            print(f"{name:18s}  not available ({type(e).__name__})")
            continue
        print(f"{name:18s}{visible(tok, chr(10)):20.0%}{visible(tok, chr(10) * 2):20.0%}")
