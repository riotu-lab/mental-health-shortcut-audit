"""Data figures of the paper (Figs. 3-7), drawn from the tables in results/.

Run from this folder:  python make_figs.py [--results ../results] [--out .]
Fig1.pdf (audit framework) and Fig2.pdf (study design) are drawn with LaTeX:
    pdflatex fig_framework.tex   and   pdflatex fig_design.tex
Figure width: 174 mm; lettering 8-9 pt, sans serif (Arial, Helvetica or Liberation Sans).
Groups differ in marker shape or hatching as well as in colour.
"""
import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, INK, INK2, GRID = "#1f6fc4", "#d95f1e", "#1a8a6b", "#191919", "#555555", "#e4e4e4"
WIDTH = 174 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.cal": "Liberation Sans",
    "hatch.linewidth": 0.6})

BREAK_KEEPERS = ("RoBERTa", "MentalRoBERTa")        # their tokenizer encodes line breaks


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name(s):
    return s.replace(" (medicalai)", "")


def num(s):
    return float(re.match(r"-?[\d.]+", s).group(0))


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def letter(ax, s, dx=0.0, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom", ha="left")


def fig_cues(R):
    """Fig. 3: accuracy by explicit condition mention."""
    rows = read(os.path.join(R, "audit", "cue_strata.csv"))
    cols = list(rows[0])
    own, other, none = cols[2], cols[3], cols[4]
    plain = [r for r in rows if "masked" not in r["Model"] and "Length" not in r["Model"]]
    masked = [r for r in rows if "masked" in r["Model"]]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.25), gridspec_kw={"width_ratios": [2.0, 1]})
    spec = [(own, BLUE, "o", "Names own condition (61%)"), (none, ORANGE, "D", "Names no condition (37%)"),
            (other, GREEN, "s", "Names only another condition (3%)")]
    for ax, data in zip(axes, (plain, masked)):
        y = np.arange(len(data))[::-1]
        for col, c, m, lab in spec:
            ax.scatter([float(r[col]) for r in data], y, s=26, color=c, marker=m, edgecolor="white", linewidth=0.7,
                       zorder=3, label=lab)
        ax.set_yticks(y)
        ax.set_yticklabels([name(re.sub(r" \(trained.*", "", r["Model"])) for r in data])
        ax.set_xlim(46, 101)
        ax.set_xticks(range(50, 101, 10))
        ax.set_ylim(-0.7, len(data) - 0.3)
        ax.set_xlabel("Accuracy (%)")
        grid(ax)
    letter(axes[0], "a", -0.33)
    letter(axes[1], "b", -0.52)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=1.2)
    return fig


def fig_format(R):
    """Fig. 4: title-format shortcut, original against format-neutral text."""
    ext = {k: {name(r["Model"]): num(r["External MH posts labelled Normal (%)"])
               for r in read(os.path.join(R, "audit", f"external_normal_rate_{k}.csv"))}
           for k in ("mh6-real", "mh6-real-flat")}
    syn = {}
    for k, folder in (("mh6-real", "main"), ("mh6-real-flat", "extra")):
        syn[k] = {name(r["Model"]): 100 * float(r["cross_normal_recall"])
                  for r in read(os.path.join(R, folder, "tables", "control_shortcut.csv")) if r["condition"] == k}
    order = sorted(ext["mh6-real"], key=lambda m: (m not in BREAK_KEEPERS, -ext["mh6-real"][m]
                                                   if m in BREAK_KEEPERS else -ext["mh6-real-flat"][m]))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, d, lab, xmax in ((axes[0], syn, "Synthetic control posts labelled Normal (%)", 101),
                             (axes[1], ext, "External condition posts labelled Normal (%)", 50)):
        a, b = d["mh6-real"], d["mh6-real-flat"]
        ax.axhspan(y[1] - 0.5, y[0] + 0.5, color="#efefef", zorder=0, linewidth=0)
        for yi, m in zip(y, order):
            ax.plot([a[m], b[m]], [yi, yi], color="#b9b9b9", lw=1.1, zorder=1)
        ax.scatter([a[m] for m in order], y, s=38, facecolor="none", edgecolor=BLUE, marker="o", linewidth=1.6,
                   zorder=4, label="Original text")       # open, so that it stays visible where the two coincide
        ax.scatter([b[m] for m in order], y, s=24, color=ORANGE, marker="D", linewidth=0, zorder=3,
                   label="Format-neutral text")
        ax.set_xlim(-0.02 * xmax, xmax)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xlabel(lab)
        grid(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order)
    letter(axes[0], "a", -0.37)
    letter(axes[1], "b", -0.06)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=1.6)
    return fig


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def rankings(R):
    """In-domain and external macro-F1 (%) of the 12 encoders in the three settings."""
    ext = read(os.path.join(R, "main", "tables", "external.csv"))
    out = {"mh5": {name(r["Model"]): (100 * float(r["in_domain_f1"]), 100 * float(r["external_f1"]))
                   for r in ext if r["condition"] == "mh5"},
           "mh6-real": {name(r["Model"]): (100 * float(r["in_domain_f1"]), 100 * float(r["external_f1"]))
                        for r in ext if r["condition"] == "mh6-real"}}
    e = {name(r["Model"]): num(r["External macro-F1"])
         for r in read(os.path.join(R, "audit", "external_normal_rate_mh6-real-flat.csv"))}
    i = {name(r["Model"]): 100 * float(r["macro_f1"])
         for r in read(os.path.join(R, "extra", "tables", "control_shortcut.csv")) if r["condition"] == "mh6-real-flat"}
    out["mh6-real-flat"] = {m: (i[m], e[m]) for m in e}
    return out


def fig_ranking(R):
    """Fig. 5: do in-domain scores rank the encoders as external scores do?"""
    d = rankings(R)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55))
    for ax, key, s in zip(axes, ("mh5", "mh6-real", "mh6-real-flat"), "abc"):
        pts = d[key]
        rho = spearman([p[0] for p in pts.values()], [p[1] for p in pts.values()])
        for keep, c, m, sz in ((False, BLUE, "o", 26), (True, ORANGE, "D", 32)):
            sel = [p for n, p in pts.items() if (n in BREAK_KEEPERS) == keep]
            ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=sz, color=c, marker=m, edgecolor="white",
                       linewidth=0.7, zorder=3,
                       label="Tokenizer keeps line breaks" if keep else "Other encoders")
        if key == "mh6-real":
            for n in BREAK_KEEPERS:
                ax.annotate(n, pts[n], xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8,
                            color=INK)
        ax.margins(0.12)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.16 * (hi - lo))
        ax.text(0.03, 0.97, f"$\\rho$ = {rho:.2f}".replace("-", "\u2212"), transform=ax.transAxes, va="top", ha="left",
                fontsize=9, color=INK)
        ax.set_xlabel("In-domain macro-F1 (%)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2 if key == "mh6-real" else 1))
        grid(ax, "both")
        letter(ax, s, -0.2)
    axes[0].set_ylabel("External macro-F1 (%)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.0)
    return fig


def fig_external(R):
    """Fig. 6: per-class F1 in-domain and externally."""
    rows = read(os.path.join(R, "audit", "external_per_class.csv"))
    dest = read(os.path.join(R, "audit", "external_destination.csv"))
    recall = {r[""]: float(r[r[""]]) for r in dest}
    cls = ["ADHD", "Asperger's", "Depression", "PTSD"]
    cols = list(rows[0])
    ind = {c: [float(r[f"{c}: in-domain"]) for r in rows] for c in cls}
    ext = {c: [float(r[next(k for k in cols if k.startswith(f"{c}: external"))]) for r in rows] for c in cls}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    x, w = np.arange(4), 0.34
    for off, data, c, hatch, lab in ((-w / 2 - 0.012, ind, BLUE, None, "In-domain test set"),
                                     (w / 2 + 0.012, ext, "#f3a67c", "////", "External collection")):
        ax.bar(x + off, [np.mean(data[k]) for k in cls], w, color=c, hatch=hatch, edgecolor="white" if hatch is None
               else "#8c3a0c", linewidth=0.6, label=lab, zorder=2)
        for i, k in enumerate(cls):
            ax.plot([x[i] + off] * 2, [min(data[k]), max(data[k])], color=INK, lw=1.0, zorder=3)
            top = max(data[k])
            if hatch and abs(recall[k] - top) < 8:      # keep the value clear of the recall mark
                top = max(top, recall[k])
            ax.text(x[i] + off, top + 2, f"{np.mean(data[k]):.1f}", ha="center", fontsize=8, color=INK)
    ax.scatter(x + w / 2 + 0.012, [recall[k] for k in cls], marker="_", s=170, color=INK, zorder=4, lw=1.8,
               label="External recall of MentalRoBERTa")
    ax.set_xticks(x)
    ax.set_xticklabels(cls, fontsize=9)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("F1 (%)")
    grid(ax, "y")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(t) for t in ("In-domain test set", "External collection", "External recall of MentalRoBERTa")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", frameon=False, ncol=3,
              bbox_to_anchor=(0.5, 1.0), handletextpad=0.5)
    fig.tight_layout()
    return fig


def fig_upvote(R):
    """Fig. 7: upvote filter against size-matched random subsets."""
    rows = [r for r in read(os.path.join(R, "main", "tables", "upvote.csv")) if r["d_filt_vs_matched"]]
    models = ["RoBERTa", "MentalRoBERTa", "DistilBERT", "BioBERT", "Bio_ClinicalBERT", "TF-IDF + LR"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    style = {0.85: (BLUE, "o"), 0.90: (ORANGE, "D"), 0.95: (GREEN, "s")}
    y = np.arange(len(models))[::-1]
    for yi, m in zip(y, models):
        for k, tau in enumerate((0.85, 0.90, 0.95)):
            r = next(q for q in rows if name(q["Model"]) == m and abs(float(q["tau"]) - tau) < 1e-6)
            c, mk = style[tau]
            yy = yi + (1 - k) * 0.24
            ax.plot([100 * float(r["d_fm_lo"]), 100 * float(r["d_fm_hi"])], [yy, yy], color=c, lw=1.3)
            ax.scatter([100 * float(r["d_filt_vs_matched"])], [yy], color=c, marker=mk, s=24, edgecolor="white",
                       linewidth=0.6, zorder=3, label=f"$\\tau$ = {tau:.2f}" if yi == y[0] else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_ylim(-0.55, len(models) - 0.45)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("Macro-F1, upvote-filtered minus size-matched random training set (points)")
    grid(ax)
    ax.legend(loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2)
    fig.tight_layout()
    return fig


FIGS = {"Fig3": fig_cues, "Fig4": fig_format, "Fig5": fig_ranking, "Fig6": fig_external, "Fig7": fig_upvote}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join("..", "results"))
    ap.add_argument("--out", default=".")
    ap.add_argument("--formats", default="pdf")
    a = ap.parse_args()
    for k, fn in FIGS.items():
        fig = fn(a.results)
        for ext in a.formats.split(","):
            fig.savefig(os.path.join(a.out, f"{k}.{ext}"), dpi=200)
        plt.close(fig)
        print("saved", k)
