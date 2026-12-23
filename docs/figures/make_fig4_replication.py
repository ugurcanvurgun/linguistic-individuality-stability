"""Figure 4 (paper): the second dataset. a. How closely a 250-word stretch follows the person's own pattern, by minute, mean over the
12 text features that both datasets have: strangers on video calls (CANDOR), podcast hosts with a guest and hosts alone (SPoRC);
podcast openings (minutes 0 to 3) are left out by design, strangers aligned. b. How consistent a person is from one call (or
episode) to another, feature by feature, for the same 12 features. Data: outputs/tables/exp3_candor_aligned_curves.csv,
exp3_curves.csv, exp1_trait_state.csv (people counts), outputs/tables/followups/followup_E_people_differ.csv (consistency r).
Drawn at the final ACL full width (6.3 in), text 7 points or more. Run: python docs/figures/make_fig4_replication.py"""
from pathlib import Path
import sys
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402

TAB = HERE.parents[1] / "outputs" / "tables"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": P.EDGE, "axes.linewidth": 0.6,
                     "xtick.color": P.MUTED, "ytick.color": P.MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
cols = ["corpus", "subset", "feature", "curve", "bin", "minute_start", "coefficient"]
FEATS = sorted(pl.read_csv(TAB / "exp3_candor_aligned_curves.csv")["feature"].unique().to_list()) + ["assent_rate"]   # the 12 text features and yeah, okay (added after the main results)
# callers: the main-run curve (Figure 1b) from minute 3 on, for the shared features
aligned = pl.read_csv(TAB / "exp2_curves.csv").filter((pl.col("corpus") == "candor") & (pl.col("subset") == "all") & (pl.col("variant") == "main") &
                                                      (pl.col("start_bin") == 0) & (pl.col("bin") >= 1) & pl.col("feature").is_in(FEATS)).select(cols)
pod = pl.concat([pl.read_csv(TAB / "exp3_curves.csv").filter(pl.col("variant") == "main").select(cols),
                 pl.read_csv(TAB / "followups" / "followup_assent_sporc_exp3_curves.csv").select(cols).with_columns(pl.col("minute_start").cast(pl.Float64), pl.col("coefficient").cast(pl.Float64), pl.col("bin").cast(pl.Int64))])
trait = pl.read_csv(TAB / "exp1_trait_state.csv", null_values=["nan"]).filter(pl.col("window_words") == 500)
E = pl.concat([pl.read_csv(TAB / "followups" / "followup_E_people_differ.csv").filter(pl.col("level") == "feature").select(["corpus", "name", "consistency_r_mean"]),
               pl.read_csv(TAB / "followups" / "followup_assent_sporc_E.csv").filter(pl.col("source") == "followup (SPoRC)").select(["corpus", "name", "consistency_r_mean"])]).unique(subset=["corpus", "name"])

def mean_curve(df):
    d = df.filter(pl.col("curve") == "self_match").group_by("bin").agg(pl.col("coefficient").mean().alias("m"), pl.col("minute_start").first().alias("t"),
                                                                        pl.len().alias("n")).sort("bin")
    assert d["n"].min() == 13
    return d["t"].to_numpy() + 1.5, d["m"].to_numpy()

def people(corpus, subset):
    return int(trait.filter((pl.col("corpus") == corpus) & (pl.col("subset") == subset))["people"].max())

import textwrap
RANGE = {}
H4 = 3.25
fig = plt.figure(figsize=(6.3, H4))
ax = fig.add_axes([0.085, 1.05 / H4, 0.36, 1.5 / H4])
ax.axvspan(0, 3, color=P.GRID, lw=0)
ax.text(1.5, 0.5, "minutes 0 to 3\nnot shown", rotation=90, ha="center", va="center", fontsize=7, color=P.MUTED, linespacing=1.05)
for name, df, mk, col, z, fill in [("hosts alone", pod.filter(pl.col("subset") == "solo"), "^", P.HOSTS, 3, True),
                                   ("hosts with a guest", pod.filter(pl.col("subset") == "guest"), "s", P.HOSTS, 5, False),
                                   ("strangers", aligned, "o", P.OWN, 4, True)]:
    t, own = mean_curve(df)
    RANGE[name] = f"{own.min():.2f} to {own.max():.2f}"
    ax.plot(t, own, color=col, lw=1.4, marker=mk, ms=(2.8 if name == "strangers" else 4.8), mfc=col if fill else "white", mec=col, mew=1.0, zorder=z)
ax.set_xlim(0, 33); ax.set_ylim(0, 1.0)
ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"])
ax.set_xlabel("minutes into the call", color=P.INK)
ax.set_ylabel("how closely a stretch follows\nthe person's own pattern", color=P.INK, labelpad=2, linespacing=1.1)
ax.text(33, 0.03, "0  no link to the person\u2019s own pattern", color=P.MUTED, ha="right", va="bottom", fontsize=7.5)
ax.set_title("a  No build-up in either dataset, from minute 3 on", loc="left", fontsize=8, weight="bold", color=P.INK, pad=5)
fig.text(0.085, 3.13 / H4, f"\u25cf strangers ({people('candor', 'all')} people): {RANGE['strangers']}", ha="left", va="center", fontsize=7.5, color=P.OWN)
fig.text(0.085, 2.97 / H4, f"\u25a1 hosts with a guest ({people('sporc', 'guest')}): {RANGE['hosts with a guest']}   \u25b2 hosts alone ({people('sporc', 'solo'):,}): {RANGE['hosts alone']}", ha="left", va="center", fontsize=7.5, color=P.HOSTS)
# b. consistency, feature by feature
NAMES = {"adverb_rate": "adverbs", "auxiliary_rate": "auxiliary verbs", "conjunction_rate": "conjunctions", "i_rate": "\u201cI\u201d", "log_word_freq": "word commonness",
         "negation_rate": "negations", "noun_rate": "nouns", "preposition_rate": "prepositions", "pronoun_rate": "pronouns", "verb_rate": "verbs",
         "we_rate": "\u201cwe\u201d", "you_rate": "\u201cyou\u201d", "assent_rate": "\u201cyeah\u201d, \u201cokay\u201d"}
c = E.filter(pl.col("corpus") == "candor").select(["name", pl.col("consistency_r_mean").alias("c")])
s = E.filter(pl.col("corpus") == "sporc").select(["name", pl.col("consistency_r_mean").alias("s")])
j = s.join(c, on="name").sort("c")
assert j.height == 13
ax2 = fig.add_axes([0.66, 1.05 / H4, 0.32, 1.5 / H4])
for yy, r in enumerate(j.to_dicts()):
    ax2.plot([r["c"], r["s"]], [yy, yy], color=P.LIGHT, lw=1.0, zorder=1)
    ax2.plot(r["c"], yy, "o", ms=3.8, color=P.OWN, zorder=3)
    ax2.plot(r["s"], yy, "o", ms=3.8, color=P.HOSTS, zorder=3)
ax2.set_yticks(range(13)); ax2.set_yticklabels([NAMES[n] for n in j["name"]], color=P.INK, fontsize=7.5)
ax2.tick_params(axis="y", length=0)
ax2.set_xlim(0.3, 1.0)  # axis starts at 0.3 (said in the note)
ax2.set_ylim(-0.7, 12.7)
ax2.set_xticks([0.4, 0.6, 0.8, 1.0]); ax2.set_xticklabels(["0.4", "0.6", "0.8", "1"])
ax2.set_xlabel("how well one call predicts the others (r)", color=P.INK)
ax2.set_title("b  Hosts higher on all 13", loc="left", fontsize=8, weight="bold", color=P.INK, pad=5)
rs, rc = j["s"].to_numpy(), j["c"].to_numpy()
fig.text(0.66, 3.13 / H4, f"\u25cf strangers: r {rc.min():.2f} to {rc.max():.2f}", ha="left", va="center", fontsize=7.5, color=P.OWN)
fig.text(0.66, 2.97 / H4, f"\u25cf podcast hosts (1,860): r {rs.min():.2f} to {rs.max():.2f}", ha="left", va="center", fontsize=7.5, color=P.HOSTS)
assert (rs > rc).all()
notes = [
 "a: Mean of the 13 shared features in each 3-minute bin; minutes 0 to 3 not shown for anyone.",
 "b: r = how well one call predicts the person\u2019s others; axis starts at 0.3; hosts: both settings pooled; the two groups are not matched.",
]
y = 0.42
for n in notes:
    fig.text(0.085, y / H4, n, ha="left", va="center", fontsize=7, color=P.INK)
    y -= 0.2
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"fig4_replication.{ext}", dpi=300, facecolor="white")
