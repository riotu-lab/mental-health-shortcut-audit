"""Figures of the paper, drawn from the numbers in results/ (values copied from results/main/summary.md,
results/extra/summary.md and results/audit/audit_summary.md). Run from this folder: python make_figs.py
fig_pipeline.pdf is drawn separately with LaTeX: pdflatex fig_pipeline.tex
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)

# ---------------- Fig: title-format shortcut ----------------
models = ["RoBERTa", "MentalRoBERTa", "DeBERTa-v3", "BioBERT", "PsychBERT", "ALBERT", "BERT", "MentalBERT",
          "PubMedBERT", "ClinicalBERT", "Bio_ClinicalBERT", "DistilBERT"]
orig = dict(zip(models, [44.36, 42.42, 3.45, 3.49, 2.76, 3.32, 3.00, 2.57, 3.72, 4.06, 2.85, 3.32]))
flat = dict(zip(models, [14.59, 12.89, 17.51, 14.37, 13.15, 11.81, 11.31, 10.53, 10.52, 9.04, 8.29, 7.37]))
syn_o = dict(zip(models, [97.27, 94.38, 36.85, 26.97, 13.63, 16.70, 18.08, 19.37, 16.47, 19.58, 11.30, 14.92]))
syn_f = dict(zip(models, [10.88, 10.28, 14.23, 12.58, 13.62, 12.73, 18.68, 24.75, 14.72, 10.58, 11.67, 10.75]))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
y = np.arange(len(models))[::-1]
for ax, (a, b, title, xmax) in zip(axes, [(orig, flat, "External mental-health posts labelled Normal (%)", 50),
                                          (syn_o, syn_f, "Synthetic control posts labelled Normal (%)", 100)]):
    for yi, m in zip(y, models):
        ax.plot([a[m], b[m]], [yi, yi], color="#cfcfcf", lw=1.2, zorder=1)
    ax.scatter([a[m] for m in models], y, s=30, color=BLUE, marker="o", zorder=3, edgecolor="white", linewidth=0.8,
               label="Original text (title + body)")
    ax.scatter([b[m] for m in models], y, s=30, color=ORANGE, marker="D", zorder=3, edgecolor="white", linewidth=0.8,
               label="Format-neutral text")
    ax.set_xlim(0, xmax); ax.set_xlabel(title); grid(ax)
    ax.axhspan(y[1] - 0.5, y[0] + 0.5, color="#f3f3f3", zorder=0)
axes[0].set_yticks(y); axes[0].set_yticklabels(models)
axes[0].legend(loc="lower right", frameon=False, fontsize=7.5)
axes[0].text(orig["RoBERTa"] + 1, y[0], "44.4", va="center", fontsize=7, color=INK)
axes[0].text(flat["RoBERTa"] + 1, y[0] - 0.35, "14.6", va="center", fontsize=7, color=INK)
axes[1].text(syn_o["RoBERTa"] - 1, y[0] + 0.38, "97.3", va="center", ha="right", fontsize=7, color=INK)
fig.tight_layout(); fig.savefig("fig_format_shortcut.pdf")

# ---------------- Fig: condition-mention strata ----------------
m2 = ["DeBERTa-v3", "MentalRoBERTa", "RoBERTa", "BERT", "MentalBERT", "ALBERT", "PsychBERT", "DistilBERT", "BioBERT",
      "PubMedBERT", "Bio_ClinicalBERT", "ClinicalBERT", "TF-IDF + LR"]
own = [98.14, 98.13, 98.15, 98.12, 98.09, 97.91, 97.91, 98.13, 98.26, 98.06, 98.10, 97.81, 96.65]
other = [57.58, 55.89, 57.07, 56.06, 55.72, 53.20, 57.07, 55.72, 57.58, 55.39, 53.37, 52.86, 51.01]
none = [80.82, 80.43, 79.76, 78.96, 78.94, 78.46, 78.19, 77.83, 76.92, 76.53, 76.20, 75.48, 74.79]
mk = ["RoBERTa", "MentalRoBERTa", "BERT", "TF-IDF + LR"]
mown = [86.79, 87.06, 85.90, 81.57]; mnone = [81.12, 81.17, 80.22, 75.81]; mother = [61.11, 64.14, 64.98, 67.68]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]; yy = np.arange(len(m2))[::-1]
ax.scatter(own, yy, s=26, color=BLUE, marker="o", label="Names own condition (61%)", zorder=3, edgecolor="white", lw=0.8)
ax.scatter(none, yy, s=26, color=ORANGE, marker="D", label="Names no condition (37%)", zorder=3, edgecolor="white", lw=0.8)
ax.scatter(other, yy, s=26, color=AQUA, marker="s", label="Names only another condition (3%)", zorder=3, edgecolor="white", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(m2); ax.set_xlim(45, 100); ax.set_xlabel("Accuracy (%), five-class test posts")
ax.set_title("Trained and tested on original text", fontsize=8, color=INK, loc="left"); grid(ax)
ax = axes[1]; y3 = np.arange(len(mk))[::-1]
ax.scatter(mown, y3, s=26, color=BLUE, marker="o", zorder=3, edgecolor="white", lw=0.8)
ax.scatter(mnone, y3, s=26, color=ORANGE, marker="D", zorder=3, edgecolor="white", lw=0.8)
ax.scatter(mother, y3, s=26, color=AQUA, marker="s", zorder=3, edgecolor="white", lw=0.8)
ax.set_yticks(y3); ax.set_yticklabels(mk); ax.set_xlim(45, 100); ax.set_ylim(-0.7, len(mk) - 0.3)
ax.set_xlabel("Accuracy (%)"); ax.set_title("Trained and tested masked", fontsize=8, color=INK, loc="left"); grid(ax)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("fig_cue_strata.pdf")

# ---------------- Fig: upvote filter vs matched random ----------------
up = {  # model: [(tau, delta, lo, hi)]
 "RoBERTa": [(0.85, -0.17, -0.48, 0.15), (0.90, 0.48, 0.14, 0.80), (0.95, -0.14, -0.48, 0.20)],
 "MentalRoBERTa": [(0.85, -0.04, -0.34, 0.28), (0.90, -0.31, -0.64, -0.00), (0.95, -0.02, -0.36, 0.31)],
 "DistilBERT": [(0.85, -0.15, -0.47, 0.17), (0.90, -0.08, -0.44, 0.25), (0.95, 0.21, -0.13, 0.58)],
 "BioBERT": [(0.85, -0.12, -0.46, 0.20), (0.90, 0.27, -0.10, 0.61), (0.95, -0.24, -0.57, 0.08)],
 "Bio_ClinicalBERT": [(0.85, 0.28, -0.09, 0.66), (0.90, 0.17, -0.21, 0.52), (0.95, 0.32, -0.02, 0.68)],
 "TF-IDF + LR": [(0.85, 0.12, -0.18, 0.44), (0.90, -0.04, -0.40, 0.34), (0.95, -0.22, -0.60, 0.17)],
}
fig, ax = plt.subplots(figsize=(7.2, 2.9))
cols = {0.85: BLUE, 0.90: ORANGE, 0.95: AQUA}; marks = {0.85: "o", 0.90: "D", 0.95: "s"}
names = list(up); yb = np.arange(len(names))[::-1]
for yi, n in zip(yb, names):
    for k, (t, d, lo, hi) in enumerate(up[n]):
        yy_ = yi + (1 - k) * 0.22
        ax.plot([lo, hi], [yy_, yy_], color=cols[t], lw=1.4, solid_capstyle="round")
        ax.scatter([d], [yy_], color=cols[t], marker=marks[t], s=24, zorder=3, edgecolor="white", lw=0.7,
                   label=f"$\\tau$ = {t:.2f}" if yi == yb[0] else None)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(yb); ax.set_yticklabels(names); ax.set_xlim(-1.0, 1.0)
ax.set_xlabel("Macro-F1 difference, upvote-filtered minus size-matched random training set (points, 95% CI)")
grid(ax); ax.legend(loc="lower center", frameon=False, fontsize=7.5, ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("fig_upvote.pdf")

# ---------------- Fig: in-domain vs external per class (5-class encoders) ----------------
cls = ["ADHD", "Asperger's\n(r/autism externally)", "Depression", "PTSD"]
ind = {"ADHD": [93.06,92.55,92.91,92.31,93.12,92.33,92.31,92.29,92.30,92.48,92.43,91.95],
       "Asp": [85.35,83.97,84.42,84.43,85.01,83.65,83.34,82.70,82.75,82.86,81.88,82.00],
       "Dep": [85.10,84.58,85.30,83.94,85.58,83.91,83.64,83.09,83.74,84.17,83.07,82.31],
       "PTSD": [88.74,88.81,88.86,88.78,89.25,87.67,88.54,87.21,88.09,87.90,87.35,86.42]}
ext = {"ADHD": [90.22,89.36,89.99,89.17,88.59,88.20,87.92,88.64,88.04,88.69,87.74,87.21],
       "Asp": [66.35,64.91,67.48,62.83,62.77,58.74,59.32,57.30,56.68,56.38,56.17,58.61],
       "Dep": [92.77,92.57,92.01,92.23,92.09,91.27,90.56,90.99,90.55,90.20,90.14,89.71],
       "PTSD": [65.44,67.49,63.42,66.45,62.80,66.01,64.52,64.74,64.51,62.23,63.29,61.74]}
recall = [86.7, 89.7, 88.0, 91.2]
fig, ax = plt.subplots(figsize=(7.2, 2.8))
x = np.arange(4); w = 0.34
keys = ["ADHD", "Asp", "Dep", "PTSD"]
mi = [np.mean(ind[k]) for k in keys]; me = [np.mean(ext[k]) for k in keys]
ax.bar(x - w/2 - 0.01, mi, w, color=BLUE, label="In-domain test set", zorder=2)
ax.bar(x + w/2 + 0.01, me, w, color=ORANGE, label="External collection", zorder=2)
for i, k in enumerate(keys):
    ax.plot([x[i] - w/2 - 0.01] * 2, [min(ind[k]), max(ind[k])], color=INK, lw=0.9, zorder=3)
    ax.plot([x[i] + w/2 + 0.01] * 2, [min(ext[k]), max(ext[k])], color=INK, lw=0.9, zorder=3)
    ax.text(x[i] + w/2 + 0.01, max(ext[k]) + 1.5, f"{me[i]:.1f}", ha="center", fontsize=7, color=INK)
    ax.text(x[i] - w/2 - 0.01, max(ind[k]) + 1.5, f"{mi[i]:.1f}", ha="center", fontsize=7, color=INK)
    ax.scatter([x[i] + w/2 + 0.01], [recall[i]], marker="_", s=160, color=INK, zorder=4, lw=1.6,
               label="External recall (MentalRoBERTa)" if i == 0 else None)
ax.set_xticks(x); ax.set_xticklabels(cls); ax.set_ylim(0, 100); ax.set_ylabel("F1 (%)")
grid(ax, "y"); ax.legend(loc="lower center", frameon=False, fontsize=7.5, ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("fig_external.pdf")
print("ok")
