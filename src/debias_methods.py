"""Three established alternatives to cue dropout, trained with the recipe of train_eval.py.

poe        Product of experts (Clark et al. 2019, He et al. 2019). A bias-only model that sees nothing but the label
           words of a post is fitted first. The encoder is then trained on the sum of its logits and the log-probabilities
           of the bias-only model, so it gains little from what the label words already explain. The bias-only model is
           dropped at test time.
groupdro   Group distributionally robust optimisation (Sagawa et al. 2020). Groups = class x (names its own condition
           or not), i.e. 10 groups; group-balanced sampling; the loss follows the groups that are currently worst
           (exponentiated-gradient weights, step size 0.01).
worddrop   Word dropout (Iyyer et al. 2015). Every word of a training post is dropped with probability 0.3, drawn again
           each time the post is used. It needs no list of label words.

Cue dropout needs a list of label words, the product of experts a bias-only model, group DRO a group label for every
training post, and word dropout nothing.
"""
from __future__ import annotations

import numpy as np
import torch

import mh_common as C

METHODS = ("poe", "groupdro", "worddrop")


def cue_terms(text: str) -> list:
    """The label words of a post, exactly the strings that masking would replace."""
    return [" ".join(m.group(0).lower().split()) for m in C._MASK_RE.finditer(text)]


def names_own_condition(texts, y, labels) -> np.ndarray:
    rx = C.class_cue_regexes()
    return np.array([rx[labels[c]].search(t) is not None for t, c in zip(texts, y)])


def fit_bias_only(texts, y, seed: int, folds: int = 5):
    """Logistic regression on the label words alone. Returns out-of-fold probabilities for the training posts, so that
    the bias-only model is not overconfident on posts it was fitted on, and the model fitted on all of them."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    texts, y = np.asarray(texts, dtype=object), np.asarray(y)
    model = make_pipeline(CountVectorizer(analyzer=cue_terms, binary=True, min_df=2),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    probs = cross_val_predict(model, texts, y, cv=cv, method="predict_proba")
    return probs, model.fit(texts, y)


class ExtraFieldDataset:
    """A tokenised dataset whose items carry one more field (bias log-probabilities or a group index)."""

    def __init__(self, base, name, values):
        self.base, self.enc, self.labels, self.name, self.values = base, base.enc, base.labels, name, values

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return {**self.base[i], self.name: self.values[i]}


class WordDropDataset:
    """Drops whole words (all their sub-word tokens) with probability p; special tokens always stay."""

    def __init__(self, base, word_ids, p):
        self.base, self.enc, self.labels, self.word_ids, self.p = base, base.enc, base.labels, word_ids, p

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item, w = self.base[i], self.word_ids[i]
        n = max(w) + 1
        if n <= 0:
            return item
        keep_word = (torch.rand(n) >= self.p).tolist()   # torch RNG: different in every worker and epoch
        if not any(keep_word):
            return item
        keep = [k for k, x in enumerate(w) if x < 0 or keep_word[x]]
        return {k: ([v[j] for j in keep] if isinstance(v, list) else v) for k, v in item.items()}


class GroupBalancedSampler(torch.utils.data.Sampler):
    """Each epoch draws len(groups) posts with replacement, every group being equally likely, and then groups posts of
    similar length as the Trainer does for the other runs."""

    def __init__(self, groups, lengths, batch_size, seed, by_length=True):
        self.groups, self.lengths, self.batch, self.seed = np.asarray(groups), list(lengths), batch_size, seed
        self.by_length, self.epoch = by_length, 0
        self.weights = torch.as_tensor(1.0 / np.bincount(self.groups)[self.groups], dtype=torch.double)

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1000 + self.epoch)
        self.epoch += 1
        idx = torch.multinomial(self.weights, len(self.groups), replacement=True, generator=g).tolist()
        if self.by_length:
            mega = self.batch * max(1, min(len(idx) // (self.batch * 4), 50))
            idx = [i for s in range(0, len(idx), mega)
                   for i in sorted(idx[s:s + mega], key=lambda k: -self.lengths[k])]
        return iter(idx)


class Debias:
    """What make_trainer needs: the training set, an optional sampler, the training loss and a record for results.json."""

    def __init__(self, args, tokenizer, train, val, test, labels, train_ds):
        self.method, self.sampler, self.train_ds, self.q = args.debias, None, train_ds, None
        self.info = {"method": args.debias}
        K, y = len(labels), train["y"].values
        if args.debias == "poe":
            probs, bias_only = fit_bias_only(train["text"], y, args.seed)
            self.train_ds = ExtraFieldDataset(train_ds, "bias", np.log(np.clip(probs, 1e-6, 1.0)).tolist())
            scores = {name: C.compute_all_metrics(yy, pp, labels)["macro_f1"] for name, yy, pp in (
                ("train_out_of_fold", y, probs.argmax(1)),
                ("test", test["y"].values, bias_only.predict(np.asarray(test["text"], dtype=object))))}
            self.info.update(bias_only_macro_f1=scores, bias_only_features=len(bias_only[0].vocabulary_))
        elif args.debias == "groupdro":
            groups = 2 * y + names_own_condition(train["text"], y, labels)
            groups = np.unique(groups, return_inverse=True)[1]
            self.G, self.eta = int(groups.max()) + 1, args.dro_step
            self.train_ds = ExtraFieldDataset(train_ds, "group", groups.tolist())
            self.sampler = GroupBalancedSampler(groups, [len(x) for x in train_ds.enc["input_ids"]], args.batch_size,
                                                args.seed, args.group_by_length)
            self.info.update(groups=self.G, group_sizes=np.bincount(groups).tolist(), step_size=self.eta)
        elif args.debias == "worddrop":
            if not getattr(tokenizer, "is_fast", False):
                raise SystemExit("word dropout needs a fast tokenizer (word boundaries)")
            enc = tokenizer(list(train["text"]), truncation=True, max_length=args.max_length, padding=False)
            words = [[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(train))]
            self.train_ds = WordDropDataset(train_ds, words, args.word_dropout)
            self.info.update(word_dropout=args.word_dropout)

    def loss(self, logits, labels, weight, bias=None, group=None):
        ce = torch.nn.functional.cross_entropy
        logits = logits.float()
        if self.method == "poe":          # softmax(logits + log b) is the normalised product of the two experts
            return ce(logits + bias.to(logits), labels, weight=weight)
        if self.method == "groupdro":     # groups are sampled equally often, so no class weights
            each = ce(logits, labels, reduction="none")
            member = torch.nn.functional.one_hot(group, self.G).to(each)
            by_group = (member.T @ each) / member.sum(0).clamp(min=1)
            if self.q is None:
                self.q = torch.full((self.G,), 1.0 / self.G).to(each)
            with torch.no_grad():
                q = self.q * torch.exp(self.eta * by_group)
                self.q = q / q.sum()
            return (self.q * by_group).sum()
        return ce(logits, labels, weight=weight)

    def record(self):
        if self.q is not None:
            self.info["final_group_weights"] = [round(float(x), 5) for x in self.q]
        return self.info
