"""Supporting Figure S1 (Appendix Figure A4 until version 10): what a gradual build-up would look like in simulated data with a planted answer (one panel, ACL full width, text 7 points or more).
Lines: expected match for a planted constant own pattern and for a planted build-up (simulated data with a planted answer, real layout), and the
real data (mean of the 16 features, first stretch to 30 minutes). Data: outputs/tables/followups/followup_I_observed_vs_expected.csv
(mean_over_features, all calls, no person-call term). The simulated lines never appear in Figures 3 to 5. Run: python docs/figures/make_appendix_planted.py"""
from pathlib import Path
import sys
import textwrap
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
ev = pl.read_csv(TAB / "followup_I_observed_vs_expected.csv", null_values=["nan"]).filter(
    (pl.col("row_type") == "mean_over_features") & (pl.col("calls_group") == 0) & (~pl.col("person_call_term"))).sort("bin")
t = ev["minute_start"].to_numpy() + 1.5
obs, con, bu = ev["observed"].to_numpy(), ev["expected_constant"].to_numpy(), ev["expected_buildup"].to_numpy()
H, BOTIN = 3.5, 1.15
fig = plt.figure(figsize=(6.3, H))
ax = fig.add_axes([0.12, BOTIN / H, 0.84, (H - BOTIN - 0.75) / H])
ax.fill_between(t, ev["expected_constant_lo"].to_numpy(), ev["expected_constant_hi"].to_numpy(), color=P.MUTED, alpha=0.15, lw=0)
ax.fill_between(t, ev["expected_buildup_lo"].to_numpy(), ev["expected_buildup_hi"].to_numpy(), color=P.INK, alpha=0.10, lw=0)
ax.plot(t, con, color=P.MUTED, lw=1.2, ls=(0, (3, 2)), marker="s", ms=2.8, zorder=3)
ax.plot(t, bu, color=P.INK, lw=1.2, ls=(0, (3, 2)), marker="^", ms=3.2, zorder=3)
ax.plot(t, obs, color=P.OWN, lw=1.8, marker="o", ms=3.2, zorder=4)
ax.set_xlim(0, 33); ax.set_ylim(0, 1.0)
ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"])
ax.set_xlabel("minutes into the call", color=P.INK)
ax.set_ylabel("how closely a stretch follows\nthe person's own pattern", color=P.INK, labelpad=2, linespacing=1.1)
ax.text(33, 0.30, f"simulated data, planted build-up: {bu[0]:.2f} in the opening bin, {bu[4:].mean():.2f} from minute 12", color=P.INK, ha="right", va="center", fontsize=7.5)
ax.text(33, 0.93, f"simulated data, planted constant own pattern: {con[0]:.2f} in the opening bin", color=P.MUTED, ha="right", va="bottom", fontsize=7.5)
ax.annotate(f"real data: {obs[0]:.2f} in the opening bin", xy=(t[0], obs[0]), xytext=(14, 0.55), color=P.OWN, ha="left", va="center", fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color=P.OWN, lw=0.6, shrinkB=3))
fig.text(0.10, (H - 0.14) / H, "A gradual build-up would start far lower than the real opening bin", ha="left", va="center", fontsize=8, weight="bold", color=P.INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=P.INK, lw=1.2, ls=(0, (3, 2)), marker="^", ms=3.2), Line2D([], [], color=P.MUTED, lw=1.2, ls=(0, (3, 2)), marker="s", ms=2.8),
     Line2D([], [], color=P.OWN, lw=1.8, marker="o", ms=3.2)]
fig.legend(h, ["simulated: planted build-up", "simulated: planted constant pattern", "real data (not simulated)"], loc="upper left", borderaxespad=0,
           bbox_to_anchor=(0.095, (H - 0.30) / H), ncol=3, frameon=False, fontsize=7.5, handlelength=2.6, columnspacing=1.2)
note = ("Mean of the 16 features per 3-minute bin. Dashed lines with bands: expected match in simulated data with a planted answer on the real layout "
        "(200 datasets per setting; band: 2.5th to 97.5th percentile over datasets). Solid line: real data (688 people), the same series as in Figure 3b.")
for i, line in enumerate(textwrap.wrap(note, 125)):
    fig.text(0.10, (0.50 - 0.15 * i) / H, line, ha="left", va="center", fontsize=7, color=P.INK)
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"appendix_planted.{ext}", dpi=300, facecolor="white")
