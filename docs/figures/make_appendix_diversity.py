"""Appendix figure: one dot per person. How a person sounds in one call (up) against their average in their other calls (across).
Dots along the diagonal = the person sounds the same from call to call; a wide spread along it = people differ a lot.
Strangers (CANDOR). Data: outputs/tables/followups/followup_E_call_pairs.csv (src/followup_e_pairs.py) and the consistency r from
followup_E_people_differ.csv (follow-up E, added after the main results). Drawn at the final ACL full width (6.3 in), text 7 points or more.
Run: python docs/figures/make_appendix_diversity.py"""
from pathlib import Path
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402

TAB = HERE.parents[1] / "outputs" / "tables" / "followups"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": P.EDGE, "axes.linewidth": 0.6,
                     "xtick.color": P.MUTED, "ytick.color": P.MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})

PANELS = [("speech_rate", "Speaking rate", "words per minute"), ("filler_rate", "um and uh", "per 100 words"),
          ("assent_rate", "yeah, okay", "per 100 words"), ("i_rate", "the word \u201cI\u201d", "per 100 words")]
pairs = pl.read_csv(TAB / "followup_E_call_pairs.csv")
tab = pl.read_csv(TAB / "followup_E_people_differ.csv").filter((pl.col("corpus") == "candor") & (pl.col("level") == "feature"))

fig = plt.figure(figsize=(6.3, 2.4))
W, X0, GAP = 0.18, 0.085, 0.045
for k, (f, title, unit) in enumerate(PANELS):
    ax = fig.add_axes([X0 + k * (W + GAP), 0.29, W, W * 6.3 / 2.4])
    d = pairs.filter(pl.col("feature") == f)
    x, y = d["other_calls_mean"].to_numpy(), d["one_call"].to_numpy()
    if f == "filler_rate":                       # per 1,000 words in the table; shown per 100 words like the other word rates
        x, y = x / 10, y / 10
    both = np.r_[x, y]
    lo, hi = np.percentile(both, [0.5, 99.5])
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], color=P.EDGE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(x, y, s=4.5, color=P.OWN, alpha=0.4, linewidths=0, zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10])); ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    r = tab.filter(pl.col("name") == f)["consistency_r_mean"][0]
    q = tab.filter(pl.col("name") == f).row(0, named=True)
    p10, p90 = q["p10"] / (10 if f == "filler_rate" else 1), q["p90"] / (10 if f == "filler_rate" else 1)
    yb = lo + (hi - lo) * 0.045
    ax.plot([p10, p90], [yb, yb], color=P.INK, lw=1.0, solid_capstyle="butt", zorder=4)
    for v in (p10, p90):
        ax.plot([v, v], [yb - (hi - lo) * 0.018, yb + (hi - lo) * 0.018], color=P.INK, lw=1.0, zorder=4)
    ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8, weight="bold", color=P.INK,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_title(title, loc="left", fontsize=8, weight="bold", color=P.INK, pad=11)
    ax.text(0, 1.03, unit, transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=P.MUTED)
    if k == 0:
        ax.set_ylabel("in one call", color=P.INK, labelpad=2)
fig.text(0.5, 0.146, "average in their other calls", ha="center", va="center", fontsize=7.5, color=P.INK)
fig.text(0.5, 0.083, "Each dot is one person; the bar marks where 8 in 10 people fall. A dot on the dashed line sounds exactly the same in both.", ha="center", va="center", fontsize=7.5, color=P.SLATE if hasattr(P, "SLATE") else P.MUTED)
fig.text(0.5, 0.025, "r = how well one call predicts the same person's other calls (1 = perfectly, 0 = not at all)", ha="center", va="center", fontsize=7.5, color=P.MUTED)
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"appendix_diversity.{ext}", dpi=300, facecolor="white")
