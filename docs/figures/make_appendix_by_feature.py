"""Appendix Figure A5 (version 11): the gap C (later level minus first stretch) by feature and family in the four versions, with model-based 95%
intervals (M2p). Positive: the first stretch is further from the own pattern than later ones. Data: outputs/tables/followups/followup_W11a_table.csv
(the same numbers as supporting Table S9). Real data only. ACL full width (6.3 in), text 7 points or more.
Run: python docs/figures/make_appendix_by_feature.py"""
from pathlib import Path
import sys
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402

TAB = HERE.parents[1] / "outputs" / "tables" / "followups"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": P.EDGE, "axes.linewidth": 0.6,
                     "xtick.color": P.MUTED, "ytick.color": P.MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
FAM = {"function_words": "Function words", "part_of_speech": "Parts of speech", "lexical_sophistication": "Word commonness",
       "speech_rate": "Speaking rate", "disfluency": "Um and uh (disfluency)", "interaction": "Yeah and okay (interaction)"}
FEAT = {"i_rate": '"I"', "we_rate": '"we"', "you_rate": '"you"', "pronoun_rate": "pronouns", "preposition_rate": "prepositions",
        "auxiliary_rate": "auxiliary verbs", "negation_rate": "negations", "conjunction_rate": "conjunctions", "noun_rate": "nouns",
        "verb_rate": "verbs", "adverb_rate": "adverbs", "log_word_freq": "word commonness", "speech_rate": "speaking rate",
        "filler_rate": '"um" and "uh" rate', "um_ratio": '"um" ratio', "assent_rate": '"yeah" and "okay"'}
SERIES = [("G0", "Opening bin\n(clock time)"), ("G4", "Opening bin,\ntopic fixed"), ("P0", "First stretch,\nin order"), ("P1", "Every position,\nin order")]
rows = [("mean_over_features", "all", "Mean of 16 features", "mean")] + [("family", k, v, "family") for k, v in FAM.items()] + \
       [("feature", k, v, "feature") for k, v in FEAT.items()]
w = pl.read_csv(TAB / "followup_W11a_table.csv", null_values=["nan"])
H = 6.0
fig, axs = plt.subplots(1, 4, figsize=(6.3, H), sharey=True)
fig.subplots_adjust(left=0.25, right=0.99, top=0.875, bottom=0.095, wspace=0.12)
ys = []
y = 0.0
for i in range(len(rows)):
    ys.append(y)
    y += 1.0
    if i in (0, 6):  # a gap after the mean and after the last family
        y += 0.6
for ax, (s, title) in zip(axs, SERIES):
    for (rt, name, label, kind), yy in zip(rows, ys):
        r = w.filter((pl.col("series") == s) & (pl.col("row_type") == rt) & (pl.col("name") == name))
        if r.height == 0:
            continue
        r = r.row(0, named=True)
        col = P.OWN if kind != "feature" else P.MUTED
        ax.plot([r["C_lo_M2p"], r["C_hi_M2p"]], [yy, yy], color=col, lw=1.6 if kind != "feature" else 1.0, solid_capstyle="butt")
        ax.plot([r["C"]], [yy], "o", color=col, ms=3.4 if kind != "feature" else 2.6)
    ax.axvline(0, color=P.INK, lw=0.6)
    ax.set_xlim(-0.25, 0.42)
    ax.set_xticks([-0.2, 0, 0.2, 0.4]); ax.set_xticklabels(["-0.2", "0", "0.2", "0.4"])
    ax.grid(axis="x", color=P.GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=7.5, weight="bold", color=P.INK, pad=4)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(ys)
axs[0].set_yticklabels([lbl for _, _, lbl, _ in rows], color=P.INK)
for t, (_, _, _, kind) in zip(axs[0].get_yticklabels(), rows):
    if kind != "feature":
        t.set_weight("bold")
axs[0].set_ylim(ys[-1] + 0.8, -0.8)
fig.text(0.62, 0.03, "C = later level minus first stretch; right of 0: the first stretch is further from the own pattern\nbars: 95% intervals", color=P.INK, fontsize=7.5, ha="center", va="center", linespacing=1.15)
fig.text(0.01, 0.985, "Counted in order, the gap C sits in function words, parts of speech and word commonness;\n\"um\" and \"uh\" and \"yeah\" and \"okay\" go the other way", va="top", linespacing=1.15,
         fontsize=8, weight="bold", color=P.INK)
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"appendix_by_feature.{ext}", dpi=300, facecolor="white")
