"""Hero figure (page 1): a. one dot per person (speaking rate): people differ and keep their place from call to call;
b. how strongly a 250-word stretch follows the person's own pattern, by minute into the call, against the same stretches in shuffled
minute order: almost as high from the first stretch as later. Strangers (CANDOR). Data: outputs/tables/followups/followup_E_call_pairs.csv and
followup_E_people_differ.csv (follow-up E, added after the main results); outputs/tables/followups/followup_W4_series.csv and followup_W4_ratio_contrast.csv (series G0, corrected fitter, model-based band M2p; version 11). Real data only. Drawn at the final ACL full width (6.3 in), text 7 points or more. Run: python docs/figures/make_fig1_hero.py"""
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

TAB = HERE.parents[1] / "outputs" / "tables"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": P.EDGE, "axes.linewidth": 0.6,
                     "xtick.color": P.MUTED, "ytick.color": P.MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
import textwrap
H = 3.3
BOTIN = 1.3   # room under the panels for the notes
fig = plt.figure(figsize=(6.3, H))
axa = fig.add_axes([0.085, BOTIN / H, 0.255, 0.255 * 6.3 / H])
axb = fig.add_axes([0.475, BOTIN / H, 0.505, 0.255 * 6.3 / H])
def note(y_in, text, width=125):
    for i, line in enumerate(textwrap.wrap(text, width)):
        fig.text(0.085, (y_in - 0.15 * i) / H, line, ha="left", va="center", fontsize=7, color=P.INK)

# ---- a. speaking rate, one dot per person
pairs = pl.read_csv(TAB / "followups" / "followup_E_call_pairs.csv").filter(pl.col("feature") == "speech_rate")
q = pl.read_csv(TAB / "followups" / "followup_E_people_differ.csv").filter(
    (pl.col("corpus") == "candor") & (pl.col("level") == "feature") & (pl.col("name") == "speech_rate")).row(0, named=True)
x, y = pairs["other_calls_mean"].to_numpy(), pairs["one_call"].to_numpy()
lo, hi = np.percentile(np.r_[x, y], [0.5, 99.5])
pad = (hi - lo) * 0.06
lo, hi = lo - 3 * pad, hi + pad
axa.plot([lo, hi], [lo, hi], color=P.EDGE, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.scatter(x, y, s=4.5, color=P.OWN, alpha=0.4, linewidths=0, zorder=2)
yb = lo + (hi - lo) * 0.08
axa.plot([q["p10"], q["p90"]], [yb, yb], color=P.INK, lw=1.0, solid_capstyle="butt", zorder=4)
for v in (q["p10"], q["p90"]):
    axa.plot([v, v], [yb - (hi - lo) * 0.018, yb + (hi - lo) * 0.018], color=P.INK, lw=1.0, zorder=4)
axa.text(q["p90"] + (hi - lo) * 0.03, yb, f"8 in 10 people:\n{q['p10']:.0f} to {q['p90']:.0f}", ha="left", va="center", fontsize=7, color=P.INK, linespacing=1.05)
axa.plot([0.62, 0.70], [0.30, 0.30], transform=axa.transAxes, color=P.EDGE, lw=0.7, ls=(0, (3, 2)), clip_on=False)
axa.text(0.72, 0.30, "same in\nboth calls", transform=axa.transAxes, ha="left", va="center", fontsize=7, color=P.MUTED, linespacing=1.05)
axa.set_xlim(lo, hi); axa.set_ylim(lo, hi); axa.set_aspect("equal", adjustable="box")
axa.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10])); axa.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
axa.text(0.04, 0.96, f"r = {q['consistency_r_mean']:.2f}", transform=axa.transAxes, ha="left", va="top", fontsize=8, weight="bold",
         color=P.INK, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)
axa.set_xlabel("average in their other calls\n(words per minute)", color=P.INK, linespacing=1.1)
axa.set_ylabel("in one call (words per minute)", color=P.INK, labelpad=2)
axa.set_title("a  People differ and stay the same", loc="left", fontsize=8, weight="bold", color=P.INK, pad=8)
note(0.58, width=150, text=f"a: One dot is one person ({len(pairs)} people). Bar: where 8 in 10 people fall. r: how well one call predicts the person's other calls.")
# ---- b. the match over the call with its band (W4 series G0, mean of 16 features, 1,000 model-based draws, M2p)
gs = pl.read_csv(TAB / "followups" / "followup_W4_series.csv", null_values=["nan"]).filter(
    (pl.col("series") == "G0") & (pl.col("row_type") == "mean_over_features") & (pl.col("curve") == "self_match")).sort("bin")
rc = pl.read_csv(TAB / "followups" / "followup_W4_ratio_contrast.csv", null_values=["nan"]).filter(
    (pl.col("series") == "G0") & (pl.col("row_type") == "mean_over_features")).row(0, named=True)
t = gs["minute_start"].to_numpy() + 1.5
own, blo, bhi = gs["coefficient"].to_numpy(), gs["lo"].to_numpy(), gs["hi"].to_numpy()
later = rc["later_level"]
axb.fill_between(t, blo, bhi, color=P.OWN, alpha=0.18, lw=0, zorder=2)
axb.plot([t[1] - 1.5, 33], [later, later], color=P.EDGE, lw=0.7, zorder=1)
axb.text(33, later + 0.015, f"later level {later:.2f}", color=P.MUTED, ha="right", va="bottom", fontsize=7)
axb.plot(t, own, color=P.OWN, lw=1.8, marker="o", ms=3.2, zorder=3)
axb.set_xlim(0, 33); axb.set_ylim(0, 1.0)
axb.set_xticks([0, 10, 20, 30]); axb.set_yticks([0, 0.5, 1.0]); axb.set_yticklabels(["0", "0.5", "1"])
axb.set_xlabel("minutes into the call", color=P.INK)
axb.set_ylabel("how closely a stretch follows\nthe person's own pattern", color=P.INK, labelpad=2, linespacing=1.1)
axb.text(33, 0.97, "1  as far from average as the own pattern", color=P.MUTED, ha="right", va="top", fontsize=7.5)
axb.text(33, 0.03, "0  no link to the person's own pattern", color=P.MUTED, ha="right", va="bottom", fontsize=7.5)
axb.text(0.3, 0.64, f"opening bin {own[0]:.2f},\n{rc['ratio']:.2f} of the later level\n(interval {rc['ratio_lo']:.2f} to {rc['ratio_hi']:.2f})", fontsize=7.5, color=P.INK, ha="left", va="top", linespacing=1.1)
axb.set_title("b  They largely sound like themselves from the first stretch", loc="left", fontsize=8, weight="bold", color=P.INK, pad=8)
note(0.32, width=138, text="b: Mean of the 16 features in each 3-minute bin, 688 people; later level: bins 1 to 10; band: 95% interval (1,000 draws from the fitted model). 1 = a stretch as far above or below average as the own pattern, 0 = no link. First turn of each call not included.")
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"fig1_hero.{ext}", dpi=300, facecolor="white")
