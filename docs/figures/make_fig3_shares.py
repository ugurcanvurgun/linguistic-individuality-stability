"""Figure 3 (paper): who holds the weight. Share of the variation in each feature family that belongs to the person, the partner,
the conversation and noise, for strangers (CANDOR, whole calls, 500-word stretches). Data: outputs/tables/table2_variance_shares.csv
(main run). Drawn at the final ACL full width (6.3 in), text 7 points or more. Run: python docs/figures/make_fig3_shares.py"""
from pathlib import Path
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402

plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": P.EDGE,
                     "axes.linewidth": 0.6, "xtick.color": P.MUTED, "xtick.major.width": 0.6, "xtick.major.size": 2.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
d = pl.read_csv(HERE.parents[1] / "outputs" / "tables" / "table2_variance_shares.csv", null_values=["nan"]).filter(pl.col("setting") == "strangers")
NAMES = {"speech_rate": "speaking rate", "disfluency": "um and uh", "interaction": "yeah, okay",
         "lexical_sophistication": "word commonness", "part_of_speech": "parts of speech", "function_words": "function words"}
GROUPS = [("pace and fillers", ["speech_rate", "disfluency", "interaction"]), ("word choice", ["lexical_sophistication", "part_of_speech", "function_words"])]
rows = {r["family"]: r for r in d.to_dicts()}
trait = pl.read_csv(HERE.parents[1] / "outputs" / "tables" / "exp1_trait_state.csv", null_values=["nan"]).filter(pl.col("window_words") == 500)
feats12 = sorted(trait.filter(pl.col("corpus") == "sporc")["feature"].unique().to_list())
assert len(feats12) == 12
def row12(corpus, subset):
    x = trait.filter((pl.col("corpus") == corpus) & (pl.col("subset") == subset) & pl.col("feature").is_in(feats12))
    assert x.height == 12
    return dict(person_share_mean=x["person_share"].mean(), partner_share_mean=(x["partner_share"].mean() if corpus == "candor" else None),
                conversation_share_mean=x["conversation_share"].mean(), noise_share_mean=x["window_share"].mean(), features=12)
rows["same12_strangers"] = row12("candor", "all")
rows["same12_guest"] = row12("sporc", "guest")
rows["same12_solo"] = row12("sporc", "solo")
NAMES.update({"same12_strangers": "strangers on video calls", "same12_guest": "podcast host with a guest", "same12_solo": "podcast host alone"})
for fam in rows:
    assert abs(rows[fam]["person_share_mean"] + (rows[fam]["partner_share_mean"] or 0) + rows[fam]["conversation_share_mean"] + rows[fam]["noise_share_mean"] - 1) < 1e-3, fam

# vertical layout: a heading row above each group
pos, y = {}, 0.0
heads = []
for g, fams in GROUPS:
    heads.append((y, g)); y += 1.0
    for f in (fams if fams[0].startswith("same12") else sorted(fams, key=lambda f: -rows[f]["person_share_mean"])):
        pos[f] = y; y += 1.0
    y += 0.25
n = y
import textwrap
H3 = 3.15
fig = plt.figure(figsize=(6.3, H3))
ax = fig.add_axes([0.23, 0.62 / H3, 0.55, 1.90 / H3])
COL = [("person_share_mean", P.OWN), ("partner_share_mean", P.PARTNER), ("conversation_share_mean", P.CALL_LIGHT), ("noise_share_mean", P.RESIDUAL)]
for f, yy in pos.items():
    left = 0.0
    for key, col in COL:
        v = rows[f][key]
        if v is None:
            continue
        ax.barh(yy, v, left=left, height=0.62, color=col, edgecolor="white" if key != "noise_share_mean" else P.EDGE, linewidth=0.5 if key != "noise_share_mean" else 0.4)
        if key == "noise_share_mean" and v >= 0.07:
            ax.text(left + v / 2, yy, f"{v * 100:.0f}%", ha="center", va="center", fontsize=7, color=P.INK)
        left += v
    ax.text(0.012, yy, f"{rows[f]['person_share_mean'] * 100:.0f}%", ha="left", va="center", color="white", fontsize=7.5, weight="bold")
    ps = rows[f]["partner_share_mean"]
    ax.text(1.035, yy, "not measured" if ps is None else f"{ps * 100:.0f}%", ha="left", va="center", color=P.MUTED if ps is None else P.PARTNER_TEXT, fontsize=7.5, weight="bold")
    ax.text(1.18, yy, f"{rows[f]['conversation_share_mean'] * 100:.0f}%", ha="left", va="center", color=P.INK, fontsize=7.5, weight="bold")
ax.set_yticks(list(pos.values())); ax.set_yticklabels([NAMES[f] for f in pos], color=P.INK, fontsize=7.5)
ax.tick_params(axis="y", length=0)
for yy, g in heads:
    ax.text(-0.02, yy - 0.02, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, weight="bold", color=P.INK)
ax.set_xlim(0, 1); ax.set_ylim(n - 0.6, -0.5)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("share of the variation", color=P.INK)
ax.text(1.035, heads[0][0] - 0.02, "partner", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, weight="bold", color=P.PARTNER_TEXT)
ax.text(1.18, heads[0][0] - 0.02, "this one call", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, weight="bold", color=P.INK)
# key
fig.legend(handles=[Patch(fc=c, ec=P.EDGE if c == P.RESIDUAL else c, lw=0.4, label=l) for l, c in
                    [("the person", P.OWN), ("the partner", P.PARTNER), ("this one call", P.CALL_LIGHT), ("left over (one stretch to the next)", P.RESIDUAL)]],
           loc="upper left", bbox_to_anchor=(0.05, (H3 - 0.26) / H3), ncol=4, frameon=False, fontsize=7.5, handlelength=1.1, columnspacing=1.6, handletextpad=0.5)
fig.text(0.05, (H3 - 0.13) / H3, "The person holds most of the weight for pace and fillers; the partner holds at most 6%", ha="left", va="center", fontsize=8, weight="bold", color=P.INK)
nf = {r["family"]: r["features"] for r in d.to_dicts()}
note = "Share of the variation in 500-word stretches; 688 people (686 for speaking rate). Features per family: 1, 2, 1, 1, 3, 8."
for i, line in enumerate(textwrap.wrap(note, 125)):
    fig.text(0.05, (0.12 - 0.15 * i) / H3, line, ha="left", va="center", fontsize=7, color=P.INK)
assert nf["speech_rate"] == 1 and nf["disfluency"] == 2 and nf["interaction"] == 1 and nf["lexical_sophistication"] == 1 and nf["part_of_speech"] == 3 and nf["function_words"] == 8
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"fig3_shares.{ext}", dpi=300, facecolor="white")
