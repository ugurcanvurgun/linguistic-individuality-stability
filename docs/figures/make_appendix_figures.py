"""Figures for the appendix of docs/archive/sample_abstract.md ("How the statistics work, in plain terms").
Every picture either (a) shows real numbers read from files in outputs/tables/ (and pilot_v2/ for the simulation checks), or (b) is a pure
diagram with no numbers drawn as data, marked "DIAGRAM" on the picture. No made-up data points or curves are drawn anywhere.
  A0 map, A2 how an own pattern is built, A4 crossed model, A9 settings layout .... diagrams (A1 has a diagram part, its shares are real)
  A1  real shares of the variation of three features      outputs/tables/exp1_trait_state.csv
  A3  real slopes of one feature, per 3-minute bin        outputs/tables/exp2_curves.csv; cell counts: outputs/tables/followups/appendix_A3_slope_example.csv
  A5  real own-pattern curve against the real shuffled-order curve   exp2_curves.csv, exp2_summary.csv
  A6  rise with 95% interval for each of the 16 features  exp2_summary.csv
  A7  recovery check, Experiments 1 and 4 (real simulation results)   pilot_v2/simulation_exp1.csv, simulation_exp4.csv
  A8  drop-outs: simulation (R6) and the real Experiment 4 result   pilot_v2/simulation_exp4.csv, exp4_practice.csv
  A10 reliability by number of conversations and minutes   exp5_how_much.csv
  A11 smallest rise the method finds (simulation)          followups/followup_A_smallest_rise.csv
  A12 weight split per 3-minute bin and family             followups/followup_B_real_split_by_family.csv
  A13 redundancy of the 16 features                        followups/followup_C_*.csv
  A14 how fast the own pattern appears                     followups/followup_D_feature_estimates.csv
  A15 people stay the same from call to call               followups/followup_E_call_pairs.csv, followup_E_people_differ.csv
  A16 topic control                                        exp2_curves.csv, exp2_summary.csv, followups/followup_topic_exp2_curves.csv, followup_topic_exp2_summary.csv
Colors come from docs/figures/palette.py. Title states the finding, subtitle names the data, footer names the source table.
The A3 cell table is rebuilt from data/derived/main_candor_windows.parquet when that file is present (numbers only: counts per cell, no ids).
Run: .venv/bin/python docs/figures/make_appendix_figures.py  -> docs/figures/appendix/*.png"""
from pathlib import Path
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402
TAB = ROOT / "outputs" / "tables"
FUP = TAB / "followups"
OUT = HERE / "appendix"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": P.EDGE, "axes.labelcolor": P.INK, "xtick.color": P.MUTED,
                     "ytick.color": P.MUTED, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.labelsize": 11})
FEATURES = {"adverb_rate": "adverbs", "assent_rate": "yeah, okay", "auxiliary_rate": "auxiliary verbs", "conjunction_rate": "conjunctions",
            "filler_rate": "um and uh", "i_rate": "the word \u201cI\u201d", "log_word_freq": "word commonness", "negation_rate": "negations (no, not)",
            "noun_rate": "nouns", "preposition_rate": "prepositions", "pronoun_rate": "pronouns", "speech_rate": "speaking rate",
            "um_ratio": "um versus uh", "verb_rate": "verbs", "we_rate": "the word \u201cwe\u201d", "you_rate": "the word \u201cyou\u201d"}
FAMILIES = {"function_words": "function words", "part_of_speech": "nouns, verbs, adverbs", "lexical_sophistication": "word commonness",
            "speech_rate": "speaking rate", "disfluency": "um and uh", "interaction": "yeah, okay"}
SRC_CURVES = "outputs/tables/exp2_curves.csv"


def rd(path):
    return pl.read_csv(path, infer_schema_length=None, null_values=["nan"])


def candor_curves(curve, table=None):
    d = rd(table or TAB / "exp2_curves.csv")
    return d.filter((pl.col("corpus") == "candor") & (pl.col("subset") == "all") & (pl.col("variant") == "main") & (pl.col("start_bin") == 0) &
                    (pl.col("curve") == curve))


def header(fig, text, sub):
    h = fig.get_size_inches()[1]
    fig.text(0.025, 1 - 0.14 / h, text, fontsize=15, weight="bold", color=P.INK, va="top", linespacing=1.15)
    n = text.count("\n") + 1
    fig.text(0.025, 1 - (0.14 + 0.29 * n + 0.08) / h, sub, fontsize=11, color=P.MUTED, va="top")


def footer(fig, text):
    fig.text(0.025, 0.012, text, fontsize=9, color=P.MUTED, va="bottom")


def tag(fig, text="DIAGRAM: no data are drawn here"):
    fig.text(0.975, 0.985, text, fontsize=9.5, weight="bold", color=P.MUTED, ha="right", va="top",
             bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=P.EDGE, lw=0.8))


def axes(fig, l, r, b_in=0.75, t_in=1.3):
    """Axes from fraction l to r of the width, b_in inches above the bottom and t_in inches below the top."""
    h = fig.get_size_inches()[1]
    return fig.add_axes([l, b_in / h, r - l, (h - t_in - b_in) / h])


def box(ax, x, y, w, h, text, fc="white", ec=P.LIGHT, color=P.INK, size=10.5, weight="normal", lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.012", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def arrow(ax, x0, y0, x1, y1, color=P.MUTED, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=lw))


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)


def grid_y(ax):
    ax.yaxis.grid(True, color=P.GRID, lw=0.8)
    ax.set_axisbelow(True)


# ================================================================ A0 map (diagram)
fig = plt.figure(figsize=(11, 5.8))
header(fig, "Five questions, one shared toolkit", "Each experiment asks one question; the same three checks guard all of them")
tag(fig)
ax = axes(fig, 0.02, 0.98, 0.45, 1.15); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
exps = [("1  Person and partner", "How much of a feature is the\nperson, the partner, the call?", "split variation into person /\npartner / conversation / stretch"),
        ("2  Minutes in a call", "Does it take time to\nsound like the person?", "one slope per 3-minute bin,\njoined into a curve"),
        ("3  A second dataset", "Podcast hosts, alone or with a\nguest: does the same hold?", "Experiment 2 curve for hosts,\nconsistency feature by feature"),
        ("4  Practice", "Does it get faster with each\nnew stranger?", "conversation number, plus\neach person's total calls"),
        ("5  How much is needed", "How many conversations give\na reliable picture?", "averaging rule from\nExperiment 1's layers")]
for i, (name, q, how) in enumerate(exps):
    x = 0.01 + i * 0.198
    box(ax, x, 0.45, 0.18, 0.47, "", ec=P.OWN if i == 1 else P.LIGHT, lw=2 if i == 1 else 1.2)
    ax.text(x + 0.09, 0.86, name, ha="center", va="center", fontsize=11, weight="bold", color=P.OWN if i == 1 else P.INK)
    ax.text(x + 0.09, 0.73, q, ha="center", va="center", fontsize=10, color=P.INK)
    ax.text(x + 0.09, 0.55, how, ha="center", va="center", fontsize=9.5, color=P.MUTED)
for k, t in [(0, "the measuring stick"), (1, "main result"), (2, "second dataset"), (3, "appendix"), (4, "appendix")]:
    ax.text(0.01 + 0.09 + k * 0.198, 0.97, t, ha="center", fontsize=10, color=P.OWN if k == 1 else P.MUTED)
for j, (name, what) in enumerate([("Shuffle check", "does the result vanish when time order is destroyed?"),
                                  ("Re-drawing people", "how sure are we? (intervals)"),
                                  ("Recovery check", "does the method find the answer planted in simulated numbers?")]):
    y = 0.25 - j * 0.11
    box(ax, 0.12, y, 0.2, 0.085, name, ec=P.EDGE, size=10.5, weight="bold")
    ax.text(0.34, y + 0.0425, what, va="center", fontsize=10.5, color=P.INK)
ax.text(0.12, 0.36, "Used by every experiment", fontsize=10.5, color=P.MUTED)
footer(fig, "Diagram of the study design. The results of each experiment are in the pictures that follow.")
save(fig, "A0_overview.png")

# ================================================================ A1 three layers: real shares on the layer diagram
ex1 = rd(TAB / "exp1_trait_state.csv").filter((pl.col("corpus") == "candor") & (pl.col("subset") == "all"))
sel = ["speech_rate", "filler_rate", "i_rate"]
rows = {f: ex1.filter(pl.col("feature") == f).row(0, named=True) for f in sel}
fig = plt.figure(figsize=(11, 6.2))
sr = rows["speech_rate"]
header(fig, f"Speaking rate belongs mostly to the person ({sr['person_share']:.0%}); the partner's pull is {sr['partner_share']:.0%}",
       "Share of each feature's variation held by each layer. CANDOR, strangers on video calls (688 people, 2,247 conversations), 500-word stretches.\n"
       "Left: the four layers (diagram). Right: the real shares of three features; bar length = share, the color is the layer")
ax = axes(fig, 0.02, 0.98, 0.5, 1.45); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
layers = [("the person", "person_share", P.OWN, "stays with them across all their conversations"),
          ("the partner", "partner_share", P.PARTNER, "the pull one partner has on anyone they talk to"),
          ("this conversation", "conversation_share", P.CONVERSATION, "everything specific to this call"),
          ("this single stretch", "window_share", P.RESIDUAL, "what is left: moment-to-moment noise")]
ax.text(0.01, 0.985, "diagram: the four layers", fontsize=10, color=P.MUTED, va="top", style="italic")
ax.text(0.45, 0.985, "real shares (0 to 1)", fontsize=10, color=P.MUTED, va="top", style="italic")
x0, sc = 0.47, 0.40           # bars start at x0; share 1.0 is sc wide
for i, (name, col, c, expl) in enumerate(layers):
    yt = 0.90 - i * 0.235
    ax.add_patch(plt.Rectangle((0.01, yt - 0.19), 0.012, 0.19, fc=c, ec=P.EDGE if c == P.RESIDUAL else "none", lw=0.8))
    ax.text(0.04, yt - 0.045, name, fontsize=12.5, weight="bold", color=P.INK, va="center")
    ax.text(0.04, yt - 0.125, expl, fontsize=10, color=P.MUTED, va="center")
    for j, f in enumerate(sel):
        v = rows[f][col]
        yb = yt - 0.01 - j * 0.058
        ax.add_patch(plt.Rectangle((x0, yb - 0.045), max(v * sc, 0.001), 0.045, color=c, lw=0, alpha=1, ec=P.EDGE if c == P.RESIDUAL else "none"))
        ax.text(x0 + max(v * sc, 0.001) + 0.008, yb - 0.0225, f"{v:.2f}  {FEATURES[f]}", fontsize=10.5, va="center", color=P.INK,
                weight="bold" if j == 0 else "normal")
    ax.plot([x0, x0], [yt - 0.19, yt], color=P.EDGE, lw=0.8)
footer(fig, "Source: outputs/tables/exp1_trait_state.csv (Experiment 1, mixed model, columns person_share, partner_share, conversation_share, window_share). "
            "The left side is a diagram.")
save(fig, "A1_three_layers.png")

# ================================================================ A2 own pattern from other calls (diagram)
fig = plt.figure(figsize=(11, 5.0))
header(fig, "Each stretch is compared with the person's average from their OTHER calls",
       "How an own pattern is built, drawn for an imaginary speaker, Maya. The partner's pattern is built the same way")
tag(fig)
ax = axes(fig, 0.02, 0.98, 0.45, 1.15); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
rows2 = [("Maya, call 1", 0.80, 7, False), ("Maya, call 2 (now)", 0.58, 9, True), ("Maya, call 3", 0.36, 6, False)]
for lab, y, n, now in rows2:
    ax.text(0.01, y + 0.045, lab, fontsize=10.5, color=P.OWN if now else P.INK, weight="bold" if now else "normal", va="center")
    for k in range(n):
        hl = now and k == 4
        box(ax, 0.17 + k * 0.042, y, 0.036, 0.09, "", fc=P.OWN if hl else ("white" if now else P.FAINT),
            ec=P.OWN if (hl or not now) else P.LIGHT, lw=1.6 if hl else 1)
ax.text(0.17 + 4 * 0.042 + 0.018, 0.56, "this stretch\n(250 words)", ha="center", va="top", fontsize=10, color=P.OWN)
ax.text(0.17, 0.97, "each box = 250 of Maya's own words, in time order", fontsize=10, color=P.MUTED)
box(ax, 0.62, 0.55, 0.17, 0.33, "Maya's own pattern\n= average of calls 1 and 3\n(call 2 left out)", ec=P.OWN, color=P.OWN, size=10.5)
arrow(ax, 0.47, 0.84, 0.615, 0.78, color=P.OWN); arrow(ax, 0.43, 0.40, 0.615, 0.62, color=P.OWN)
box(ax, 0.62, 0.10, 0.17, 0.3, "partner's pattern\n= average of the partner's\nother calls", ec=P.PARTNER, color=P.PARTNER_TEXT, size=10.5, ls=(0, (5, 3)))
ax.text(0.83, 0.72, "how closely does this\nstretch follow Maya's\nown pattern?\n-> match to own pattern", fontsize=10.5, color=P.OWN, va="center")
ax.text(0.83, 0.25, "and the partner's?\n-> match to partner", fontsize=10.5, color=P.PARTNER_TEXT, va="center")
ax.text(0.01, 0.12, "Why leave the call out?\nIncluding it would make every\nstretch look like the person\nfor free: it would be partly\ncompared with itself.",
        fontsize=10, color=P.MUTED, va="center")
footer(fig, "Diagram of the method, no data. The real match to own pattern, by minute, is in the next picture and in Figure 1b of the paper.")
save(fig, "A2_own_pattern.png")

# ================================================================ A3 slope per bin -> curve (real)
A3_FEATURE, A3_BINS = "i_rate", (0, 4, 9)
A3_CSV = FUP / "appendix_A3_slope_example.csv"
XE, YE = np.arange(-2, 2.01, 0.25), np.arange(-3, 5.01, 0.5)


def build_a3_cells():
    """Numbers-only 2-D counts of stretch value (z units) against own pattern (z units), CANDOR, 250-word stretches, main run,
    same data path as Experiment 2 (src/study_exps.exp2_task: build_w, z-score, leave-one-call-out own pattern). Values beyond the grid edge are
    counted in the edge cell. No ids are written."""
    sys.path.insert(0, str(ROOT / "src"))
    import exp2_minutes as e2
    f = A3_FEATURE
    d = pl.read_parquet(ROOT / "data" / "derived" / "main_candor_windows.parquet").filter(
        (pl.col("size") == 250) & pl.col(f).is_not_null() & pl.col(f).is_not_nan())
    people = sorted(set(d["person"].to_list()))
    pidx = {p: i for i, p in enumerate(people)}
    extra = {}
    partner = np.array([pidx[q] if q in pidx else extra.setdefault(q, len(people) + len(extra)) for q in d["partner"].to_list()])
    pin = np.array([q in pidx for q in d["partner"].to_list()])
    person = np.array([pidx[p] for p in d["person"].to_list()])
    cu = lambda a: np.unique(a, return_inverse=True)[1]
    W = e2.make_windows(person, cu(d["person"].to_numpy().astype(str) + d["conv"].to_numpy().astype(str)), cu(d["conv"].to_numpy()), partner, pin,
                        d["minute"].to_numpy(), 50, 10)
    bn = np.floor(d["minute"].to_numpy() / e2.BIN_MIN).astype(int)
    keep = (bn >= 0) & (bn <= W["n_bins"] - 1)
    y = d[f].to_numpy().astype(float)
    y = ((y - y.mean()) / y.std())[keep]
    own = e2.patterns(W, y)[0]
    out = []
    for b in A3_BINS:
        s = (W["bin"] == b) & np.isfinite(own)
        H, _, _ = np.histogram2d(np.clip(own[s], XE[0], XE[-1] - 1e-9), np.clip(y[s], YE[0], YE[-1] - 1e-9), bins=[XE, YE])
        for i in range(len(XE) - 1):
            for j in range(len(YE) - 1):
                if H[i, j] > 0:
                    out.append(dict(feature=f, bin=b, minute_start=3 * b, own_pattern_from=XE[i], own_pattern_to=XE[i + 1], stretch_value_from=YE[j],
                                    stretch_value_to=YE[j + 1], count=int(H[i, j]), label="numbers only: counts per cell, z units, no ids"))
    pl.DataFrame(out).write_csv(A3_CSV)


if (ROOT / "data" / "derived" / "main_candor_windows.parquet").exists():
    build_a3_cells()
cells = rd(A3_CSV)
cv = candor_curves("self_match").filter(pl.col("feature") == A3_FEATURE).sort("bin")
coef, se = cv["coefficient"].to_numpy(), cv["se"].to_numpy()
fig = plt.figure(figsize=(11, 5.1))
header(fig, f"A slope per 3-minute bin becomes a curve: for the word \u201cI\u201d the slope stays between {coef.min():.2f} and {coef.max():.2f}",
       "CANDOR, 688 people, 250-word stretches. z units: 0 is the average stretch, 1 is a typical distance from it. Left: each stretch's value against the\n"
       "person's own pattern (darker = more stretches). Right: the slope of every bin; the three circled bins (minutes 0-3, 12-15, 27-30) are the left panels")
cmap = LinearSegmentedColormap.from_list("own", ["white", P.OWN_TINT, P.OWN])
for j, b in enumerate(A3_BINS):
    ax = axes(fig, 0.055 + j * 0.205, 0.055 + j * 0.205 + 0.175, 0.8, 1.4)
    c = cells.filter(pl.col("bin") == b)
    H = np.zeros((len(XE) - 1, len(YE) - 1))
    ix = np.round((c["own_pattern_from"].to_numpy() - XE[0]) / 0.25).astype(int)
    iy = np.round((c["stretch_value_from"].to_numpy() - YE[0]) / 0.5).astype(int)
    H[ix, iy] = c["count"].to_numpy()
    ax.pcolormesh(XE, YE, np.ma.masked_equal(H, 0).T, cmap=cmap, vmin=0, vmax=np.percentile(H[H > 0], 98), rasterized=True)
    xc, yc = (XE[:-1] + XE[1:]) / 2, (YE[:-1] + YE[1:]) / 2
    n = H.sum(); mx = (H.sum(1) * xc).sum() / n; my = (H.sum(0) * yc).sum() / n
    xs = np.array([-1.6, 1.6]); ax.plot(xs, my + coef[b] * (xs - mx), color=P.INK, lw=2)
    ax.set_xlim(XE[0], XE[-1]); ax.set_ylim(YE[0], YE[-1]); ax.set_xticks([-2, 0, 2])
    ax.set_xlabel("person's own pattern", fontsize=10.5)
    if j == 0:
        ax.set_ylabel("this stretch (z units)", fontsize=10.5)
    else:
        ax.set_yticklabels([])
    ax.set_title(f"minutes {3 * b} to {3 * b + 3}", loc="left", fontsize=11, weight="bold", color=P.INK)
    ax.text(0.04, 0.96, f"slope {coef[b]:.2f}\n{int(n):,} stretches", transform=ax.transAxes, va="top", fontsize=10.5, color=P.INK,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
ax = axes(fig, 0.71, 0.97, 0.8, 1.4)
t = cv["minute_start"].to_numpy() + 1.5
ax.errorbar(t, coef, yerr=1.96 * se, fmt="none", ecolor=P.LIGHT, elinewidth=1.2, capsize=0, zorder=1)
ax.plot(t, coef, color=P.OWN, lw=2.2, marker="o", ms=4.5, zorder=3)
for b in A3_BINS:
    ax.plot(t[b], coef[b], "o", ms=9, mfc="none", mec=P.INK, mew=1.4, zorder=4)
ax.set_xlim(0, 33); ax.set_ylim(0, 1.05); ax.set_xlabel("minute in the call"); ax.set_ylabel("match to own pattern (the slope)")
ax.set_title("the slope of every bin", loc="left", fontsize=11, weight="bold", color=P.INK)
grid_y(ax)
footer(fig, "Sources: exp2_curves.csv (slopes, feature i_rate, curve self_match; light bars: 95% interval); followups/appendix_A3_slope_example.csv (cell counts).")
save(fig, "A3_slope_to_curve.png")

# ================================================================ A4 crossed model (diagram)
fig = plt.figure(figsize=(11, 5.0))
header(fig, "Because people meet several partners, the model can tell\na person's own pattern apart from the partner's pull",
       "Circles are people, lines are conversations. Maya (red), an imaginary speaker, talks with three different strangers")
tag(fig)
ax = fig.add_axes([0.02, 0.1, 0.5, 0.66]); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.25, 1.25)
k = 9
ang = np.linspace(0, 2 * np.pi, k, endpoint=False) + 0.3
pts = np.c_[np.cos(ang), np.sin(ang)]
edges = [(0, 2), (0, 4), (0, 6), (1, 3), (1, 5), (2, 7), (3, 8), (4, 8), (5, 7), (6, 1), (2, 5), (3, 6)]
for a_, b_ in edges:
    hl = 0 in (a_, b_)
    ax.plot(*zip(pts[a_], pts[b_]), color=P.OWN if hl else P.LIGHT, lw=2.4 if hl else 1.3, zorder=1)
for i, p in enumerate(pts):
    ax.add_patch(Circle(p, 0.13, fc=P.OWN if i == 0 else "white", ec=P.OWN if i == 0 else P.EDGE, lw=1.5, zorder=2))
ax.text(pts[0][0] + 0.18, pts[0][1] + 0.05, "Maya", fontsize=11, color=P.OWN, weight="bold")
ax2 = fig.add_axes([0.54, 0.1, 0.44, 0.66]); ax2.axis("off")
ax2.text(0, 0.98, "Every stretch belongs to three things at once:", fontsize=11, weight="bold", color=P.INK, va="top")
ax2.text(0, 0.86, "  a person      a partner      a conversation", fontsize=11, color=P.INK, va="top")
ax2.text(0, 0.70, "If Maya used \"I\" a lot with only one partner, that could be\nthe partner. Seen with three different partners, the part\n"
         "that follows her everywhere is hers.", fontsize=10.5, color=P.INK, va="top")
ax2.text(0, 0.40, "The model estimates all three at the same time\n(a \"mixed model\" with crossed person, partner and\n"
         "conversation parts). That is what makes each fit\nslow: thousands of linked unknowns are solved together.",
         fontsize=10.5, color=P.MUTED, va="top")
footer(fig, "Diagram of the model structure, no data.")
save(fig, "A4_crossed.png")

# ================================================================ A5 shuffle: real own-pattern curve against the real shuffled-order curve
own_c, shuf_c = candor_curves("self_match"), candor_curves("shuffled_order")
summ = rd(TAB / "exp2_summary.csv").filter((pl.col("corpus") == "candor") & (pl.col("subset") == "all") & (pl.col("variant") == "main") &
                                           (pl.col("start_bin") == 0) & (pl.col("curve") == "self_match"))
panels = [("mean of the 16 features", None), ("speaking rate", "speech_rate"), ("the word \u201cI\u201d", "i_rate"), ("pronouns", "pronoun_rate")]
fig = plt.figure(figsize=(11, 4.9))
pr = summ.filter(pl.col("feature") == "pronoun_rate").row(0, named=True)
header(fig, "The match over the call rises no more than the shuffled order gives; only pronouns rise more",
       "CANDOR, 688 people: how closely a stretch follows the person's own pattern by minute, real order against shuffled order (average over 1,000 shuffles)")
for j, (name, f) in enumerate(panels):
    ax = axes(fig, 0.055 + j * 0.2345, 0.055 + j * 0.2345 + 0.19, 0.75, 1.5)
    for cvv, kw in ((shuf_c, dict(color=P.SHUFFLED, lw=1.8, ls=(0, (1, 1.6)))), (own_c, dict(color=P.OWN, lw=2.4, marker="o", ms=4))):
        d = cvv if f is None else cvv.filter(pl.col("feature") == f)
        g = d.group_by("bin").agg(pl.col("coefficient").mean().alias("m"), pl.col("minute_start").first().alias("t"), pl.len().alias("n")).sort("bin")
        if f is None:
            assert g["n"].min() == 16
        ax.plot(g["t"].to_numpy() + 1.5, g["m"].to_numpy(), **kw)
    ax.set_xlim(0, 33); ax.set_ylim(0.3, 1.0); ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("minute in the call", fontsize=10.5)
    if j == 0:
        ax.set_ylabel("match to own pattern", fontsize=10.5)
        ax.text(33, 0.80, "own pattern,\nreal order", color=P.OWN, fontsize=9.5, ha="right", va="bottom", weight="bold")
        ax.text(33, 0.66, "shuffled\norder", color=P.MUTED, fontsize=9.5, ha="right", va="top")
    else:
        ax.set_yticklabels([])
        s = summ.filter(pl.col("feature") == f).row(0, named=True)
        ax.text(0.04, 0.05, f"rise {s['rise']:+.2f}\nshuffle p = {s['p_shuffle']:.3f}", transform=ax.transAxes, fontsize=10, color=P.INK, va="bottom",
                weight="bold" if s["detected"] else "normal")
    ax.set_title(name, loc="left", fontsize=11, weight="bold", color=P.INK)
    grid_y(ax)
footer(fig, "Sources: outputs/tables/exp2_curves.csv (curves self_match and shuffled_order, main run), outputs/tables/exp2_summary.csv (rise, p_shuffle). "
            "p: share of shuffles with a rise at least as large.")
save(fig, "A5_shuffle.png")

# ================================================================ A6 re-drawing people: forest plot of the rise per feature
s6 = summ.sort("rise")
fig = plt.figure(figsize=(11, 6.4))
header(fig, f"Only 1 of the 16 features rises: pronouns, by {pr['rise']:+.2f} (95% interval {pr['rise_lo']:.2f} to {pr['rise_hi']:.2f})",
       "CANDOR, 688 people. Rise from the first stretch to the later level, with the interval from re-drawing the people 1,000 times")
ax = axes(fig, 0.22, 0.95, 0.8, 1.3)
for i, r in enumerate(s6.iter_rows(named=True)):
    hit = bool(r["detected"])
    c = P.OWN if hit else P.EDGE
    ax.plot([r["rise_lo"], r["rise_hi"]], [i, i], color=c, lw=2.2 if hit else 1.6, solid_capstyle="butt")
    ax.plot(r["rise"], i, "o", ms=8 if hit else 6.5, color=c if hit else "white", mec=c, mew=1.5, zorder=3)
ax.axvline(0, color=P.INK, lw=1)
ax.set_yticks(range(16)); ax.set_yticklabels([FEATURES[f] for f in s6["feature"]], fontsize=12.5, color=P.INK)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=12.5)
ax.set_ylim(-0.7, 15.7); ax.set_xlim(-0.55, 0.55)
ax.set_xlabel("rise in the match to own pattern (0 = no rise)", fontsize=12.5)
ax.xaxis.grid(True, color=P.GRID, lw=0.8); ax.set_axisbelow(True)
ax.text(0.55, 1.6, "filled dot: interval above 0 and\nshuffle p at most 0.05 (hollow: not)", fontsize=12, color=P.OWN, ha="right", va="center")
footer(fig, "Source: outputs/tables/exp2_summary.csv (columns rise, rise_lo, rise_hi, detected; curve self_match, main run).")
save(fig, "A6_redraw.png")

# ================================================================ A7 recovery check (real simulation results)
s1 = rd(ROOT / "pilot_v2" / "simulation_exp1.csv").filter((pl.col("layout") == "candor") & (pl.col("parameter") == "between_person_share") &
                                                                   pl.col("setting").is_in(["typical", "low_between", "high_between", "no_between"]))
s1 = s1.sort("planted")
s4 = rd(ROOT / "pilot_v2" / "simulation_exp4.csv")


def s4v(setting, metric):
    return float(s4.filter((pl.col("setting") == setting) & (pl.col("metric") == metric))["value"][0])


fig = plt.figure(figsize=(11, 5.0))
header(fig, "Before real values are used, each method finds the answer planted in simulated numbers",
       "Simulation with a planted answer (real test results): simulated feature values on the real layout of people and calls, 200 datasets per setting")
ax = axes(fig, 0.07, 0.43, 0.85, 1.5)
ax.plot([0, 0.9], [0, 0.9], color=P.LIGHT, lw=1.2)
pl_, rc_ = s1["planted"].to_numpy(), s1["recovered"].to_numpy()
ax.scatter(pl_, rc_, s=60, color=P.OWN, zorder=3)
for p, r, (dx, dy) in zip(pl_, rc_, [(0.04, -0.04), (0.03, -0.06), (0.03, -0.06), (-0.02, -0.12)][:len(pl_)]):
    ax.text(p + dx, r + dy, f"planted {p:.2f}\nfound {r:.2f}", fontsize=10, color=P.INK)
ax.set_xlim(-0.05, 1.0); ax.set_ylim(-0.05, 1.0)
ax.set_xlabel("person share planted in the simulated data"); ax.set_ylabel("person share found (average)")
ax.set_title("Experiment 1: the person share", loc="left", fontsize=11.5, weight="bold", color=P.INK)
ax = axes(fig, 0.57, 0.96, 0.85, 1.5)
labs = ["change planted", "change planted,\nwith drop-outs", "no change", "no change,\nwith drop-outs"]
vals = [s4v("change", "change_detected_share_full_model"), s4v("attrition_change", "change_detected_share_full_model"),
        s4v("no_change", "false_detection_share_full_model"), s4v("attrition_no_change", "false_detection_share_full_model")]
ax.barh(range(4)[::-1], vals, color=[P.OWN, P.OWN, P.SHUFFLED, P.SHUFFLED], height=0.6)
for i, v in zip(range(4)[::-1], vals):
    ax.text(v + 0.02, i, f"{v * 100:.1f}%".replace(".0%", "%"), va="center", fontsize=11)
ax.set_yticks(range(4)[::-1]); ax.set_yticklabels(labs, fontsize=10.5, color=P.INK)
ax.set_xlim(0, 1.15); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0%", "50%", "100%"])
ax.set_xlabel("share of datasets where a change was reported (full model)")
ax.set_title("Experiment 4: practice effect", loc="left", fontsize=11.5, weight="bold", color=P.INK)
footer(fig, "Sources: pilot_v2/simulation_exp1.csv (between_person_share) and simulation_exp4.csv (full model). Rules: found at least 80%, false at most 10%.")
save(fig, "A7_planted_truth.png")

# ================================================================ A8 drop-outs: simulation and the real Experiment 4 result
e4 = rd(TAB / "exp4_practice.csv").sort("convnum_z_3plus")
n_out = int((e4["convnum_z_3plus"].abs() >= 1.96).sum())
n_neg = int((e4["convnum_z_3plus"] < 0).sum())
assert int(e4["people_3plus"].max()) == 424 and int(e4["people_5plus"].max()) == 125
q_rows = s4.filter((pl.col("setting") == "attrition_no_change") & (pl.col("metric").str.starts_with("detected_share_fast_without_total_calls")))
quick = float(q_rows["value"][0])
full = s4v("attrition_no_change", "false_detection_share_full_model")
fig = plt.figure(figsize=(11, 6.0))
header(fig, f"A quick method without the drop-out fix reports a practice effect in {quick:.0%} of datasets that have none;\nin the real data {n_out} of 16 features show one",
       "Left: simulation with a planted answer (real test results), drop-outs and no real change, 200 datasets. Right: real data, Experiment 4, CANDOR,\n"
       f"424 people with 3 or more calls (125 with 5 or more; speaking rate 383 and 105). {n_neg} of the 16 z values are negative; no effect is claimed")
ax = axes(fig, 0.07, 0.40, 0.85, 1.95)
ax.bar([0, 1], [quick, full], color=[P.SHUFFLED, P.OWN], width=0.55)
for i, v in enumerate([quick, full]):
    ax.text(i, v + 0.015, f"{v * 100:.1f}%".replace(".0%", "%"), ha="center", fontsize=12, weight="bold", color=P.INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["quick method,\nwithout the fix", "full model,\nwith the fix"], fontsize=10.5, color=P.INK)
ax.set_ylim(0, 0.75); ax.set_yticks([0, 0.25, 0.5, 0.75]); ax.set_yticklabels(["0%", "25%", "50%", "75%"])
ax.set_ylabel("datasets where a change was reported"); grid_y(ax)
ax.set_title("simulation: nobody changes", loc="left", fontsize=11.5, weight="bold", color=P.INK)
ax = axes(fig, 0.57, 0.96, 0.85, 1.95)
for i, r in enumerate(e4.iter_rows(named=True)):
    ax.plot(r["convnum_z_3plus"], i, "o", ms=7, color=P.OWN)
ax.axvline(0, color=P.INK, lw=1)
for v in (-1.96, 1.96):
    ax.axvline(v, color=P.EDGE, lw=1.2, ls=(0, (4, 3)))
ax.set_yticks(range(16)); ax.set_yticklabels([FEATURES[f] for f in e4["feature"]], fontsize=9.5, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(-3, 3); ax.set_ylim(-0.7, 15.7)
ax.set_xlabel("conversation-number coefficient, in standard errors (z)")
ax.text(0, 15.9, "dashed lines: z = -1.96 and 1.96", fontsize=9.5, color=P.MUTED, ha="center", va="bottom")
ax.set_title(f"real data: {n_out} of 16 features beyond the lines", loc="left", fontsize=11.5, weight="bold", color=P.INK, pad=22)
ax.xaxis.grid(True, color=P.GRID, lw=0.8); ax.set_axisbelow(True)
footer(fig, "Sources: pilot_v2/simulation_exp4.csv (setting attrition_no_change) and outputs/tables/exp4_practice.csv (convnum_z_3plus).")
save(fig, "A8_dropouts.png")

# ================================================================ A9 settings layout (diagram)
fig = plt.figure(figsize=(11, 4.6))
header(fig, "Podcast hosts are a second dataset: the same questions in a different setting",
       "Different people and a different setting, so the comparison supports the main result rather than proving it")
tag(fig)
ax = axes(fig, 0.02, 0.98, 0.5, 1.2); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
cols3 = [("callers", "people on video calls (CANDOR):\nstrangers, one new partner each call"),
         ("host with a guest", "a podcast host talking\nwith a guest (SPoRC)"),
         ("host alone", "a podcast host talking alone\nto an audience (SPoRC)")]
for i, (name, who) in enumerate(cols3):
    x = 0.04 + i * 0.32
    box(ax, x, 0.55, 0.27, 0.41, "", ec=P.LIGHT)
    ax.text(x + 0.135, 0.89, name, ha="center", fontsize=12.5, weight="bold", color=P.INK)
    ax.text(x + 0.135, 0.72, who, ha="center", va="center", fontsize=11, color=P.INK)
    ax.text(x + 0.135, 0.60, "measured: the speaker's own words", ha="center", fontsize=10.5, color=P.MUTED)
ax.text(0.04, 0.46, "Result: see paper Figure 4 (docs/figures/fig4_replication.png).", fontsize=11.5, weight="bold", color=P.OWN, va="top")
ax.text(0.04, 0.34, "Each point measures the speaker (a caller or a podcast host), never the partner or the guest. The first 3 minutes of every episode are left out\n"
        "(show openings), and only the features that suit both datasets are compared, one feature at a time. Hosts of solo shows and of guest shows\n"
        "are different people, so they are compared only within the same show category.", fontsize=10.5, color=P.MUTED, va="top")
footer(fig, "Diagram of the three settings, no data. The podcast results are in Figure 4 of the paper (docs/figures/fig4_replication.png).")
save(fig, "A9_settings.png")

# ================================================================ A10 how much is needed (real)
x5 = rd(TAB / "exp5_how_much.csv").filter(pl.col("row_type") == "median_over_features")


def rel(k, m):
    return float(x5.filter((pl.col("conversations") == k) & (pl.col("minutes") == m))["reliability"][0])


fig = plt.figure(figsize=(11, 5.4))
header(fig, f"Reliability is {rel(1, 3):.2f} for one 3-minute conversation and {rel(5, 30):.2f} for five 30-minute conversations",
       "CANDOR, 688 people. Left: a model projection from the variance layers of Experiment 1 (median over 16 features): how well an average\n"
       "over some conversations predicts the person's pattern. Right: the real-data check, averaging real conversations and predicting a held-out one")
ax = axes(fig, 0.07, 0.52, 0.85, 1.45)
for k in range(1, 6):
    d = x5.filter(pl.col("conversations") == k).sort("minutes")
    key = k in (1, 5)
    ax.plot(d["minutes"].to_numpy(), d["reliability"].to_numpy(), color=P.OWN if key else P.LIGHT, lw=2.6 if key else 1.8, marker="o", ms=4.5 if key else 3.5,
            zorder=3 if key else 2)
    if k in (1, 5):
        ax.text(33.6, d["reliability"].to_numpy()[-1], f"{k} conversation" + ("s" if k > 1 else ""), fontsize=10.5, va="center", color=P.OWN)
ax.text(33.6, 0.83, "2, 3, 4\nconversations", fontsize=10.5, va="center", color=P.MUTED)
for k, m, dx, dy in [(1, 3, 1.0, -0.06), (1, 30, -0.9, -0.075), (5, 30, -0.9, 0.04)]:
    v = rel(k, m)
    ax.plot(m, v, "o", ms=10, mfc="none", mec=P.INK, mew=1.4, zorder=4)
    ax.text(m + dx, v + dy, f"{v:.2f}", fontsize=11.5, weight="bold", color=P.INK)
ax.axhline(0.8, color=P.EDGE, lw=1, ls=(0, (3, 3)))
ax.text(3, 0.93, "dashed line 0.8 = steady enough for most uses", fontsize=10, color=P.MUTED)
ax.set_xlim(0, 33); ax.set_ylim(0, 1.02); ax.set_xlabel("minutes of speech taken from each conversation"); ax.set_ylabel("reliability (0 to 1), projected")
ax.set_xticks(range(3, 34, 6)); grid_y(ax)
ax.set_title("projection from the layers", loc="left", fontsize=11.5, weight="bold", color=P.INK)
fx = rd(TAB / "exp5_how_much.csv").filter((pl.col("row_type") == "feature")).drop_nulls(["resampled_correlation", "predicted_correlation"])
gap = float((fx["resampled_correlation"] - fx["predicted_correlation"]).abs().median())
ax = axes(fig, 0.76, 0.98, 0.85, 1.45)
ax.plot([0, 1], [0, 1], color=P.EDGE, lw=1, ls=(0, (3, 3)))
ax.scatter(fx["predicted_correlation"].to_numpy(), fx["resampled_correlation"].to_numpy(), s=9, color=P.OWN, alpha=0.35, linewidths=0)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("correlation predicted by the layers"); ax.set_ylabel("correlation, resampled real calls")
ax.set_title("real-data check", loc="left", fontsize=11.5, weight="bold", color=P.INK)
ax.text(0.97, 0.05, f"median gap {gap:.3f}\n({fx.height} feature cells)", transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=P.INK)
footer(fig, "Source: outputs/tables/exp5_how_much.csv (left: rows median_over_features, column reliability; right: rows feature, columns resampled_correlation and predicted_correlation).")
save(fig, "A10_how_much.png")

# ================================================================ A11 smallest rise the method finds (real simulation)
fa = rd(FUP / "followup_A_smallest_rise.csv").sort("r_built_in_rise")


def pct(v):
    t = f"{v * 100:.1f}%"
    return t.replace(".0%", "%") if v >= 0.1 else t


fig = plt.figure(figsize=(11, 5.1))
header(fig, f"A rise of 0.20 is found in {pct(fa['detected_share'][3])} of datasets, a rise of 0.10 in {pct(fa['detected_share'][2])}, a rise of 0.05 in {pct(fa['detected_share'][1])}",
       "Follow-up A, simulation with a planted answer (real test results): a rise of known size planted in simulated values on the real layout of people and calls,\n"
       f"200 datasets per bar. With no rise planted, a rise is wrongly reported in {pct(fa['detected_share'][0])}")
ax = axes(fig, 0.08, 0.62, 0.95, 1.5)
labs = ["no rise\nplanted", "rise 0.05\nplanted", "rise 0.10\nplanted", "rise 0.20\nplanted"]
ax.bar(range(4), fa["detected_share"].to_numpy(), color=[P.SHUFFLED, P.OWN, P.OWN, P.OWN], width=0.6)
for i, (v, lo, hi) in enumerate(zip(fa["detected_share"], fa["share_ci_low"], fa["share_ci_high"])):
    ax.plot([i, i], [lo, hi], color=P.INK, lw=1.2)
    ax.text(i, hi + 0.02, pct(v), fontsize=12, ha="center", va="bottom", color=P.INK, weight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(labs, color=P.INK, fontsize=10.5); ax.set_ylim(0, 1.1); ax.set_xlim(-0.6, 3.6)
ax.set_xlabel("rise planted in the simulated data"); ax.set_ylabel("share of datasets with a rise reported"); grid_y(ax)
ax2 = fig.add_axes([0.67, 0.15, 0.31, 0.58]); ax2.axis("off")
ax2.text(0, 0.95, "Thin lines: 95% interval of the share.\n\nThe first bar is the false-alarm rate (no rise\nplanted). The other three bars are the share of\ndatasets where the planted rise is found.\n\nSo \"no rise found\" means \"no rise larger than\nabout 0.10 to 0.20\": a rise of 0.10 is found in\n57%, a rise of 0.20 in 97.5%.", fontsize=10.5, color=P.INK, va="top")
footer(fig, "Source: outputs/tables/followups/followup_A_smallest_rise.csv (columns r_built_in_rise, detected_share, share_ci_low, share_ci_high).")
save(fig, "A11_smallest_rise.png")

# ================================================================ A12 weight split per 3-minute bin, by family (real)
fb = rd(FUP / "followup_B_real_split_by_family.csv")
order = ["speech_rate", "disfluency", "interaction", "function_words", "part_of_speech", "lexical_sophistication"]
pmax = fb["partner_share_mean"].max()
fig = plt.figure(figsize=(11, 7.0))
header(fig, f"The partner's share stays small in every family and every 3-minute bin (at most {pmax:.2f})",
       "CANDOR, strangers. Share of each family's variation held by the person, the partner, the conversation and the rest (this single stretch),\n"
       "one bar per 3-minute bin. The line under each title gives the partner share (the thin amber slice) over the family's 11 bins")
parts = [("person_share_mean", P.OWN), ("partner_share_mean", P.PARTNER), ("conversation_share_mean", P.CONVERSATION), ("residual_share_mean", P.RESIDUAL)]
for n_, fam in enumerate(order):
    r_, c_ = divmod(n_, 3)
    ax = axes(fig, 0.065 + c_ * 0.32, 0.065 + c_ * 0.32 + 0.265, [3.85, 1.35][r_], [1.55, 4.05][r_])
    d = fb.filter(pl.col("family") == fam).sort("bin")
    bot = np.zeros(d.height)
    for col, c in parts:
        v = d[col].to_numpy()
        ax.bar(d["bin"].to_numpy(), v, bottom=bot, color=c, width=0.8, ec="white", lw=0.4)
        bot += v
    ax.set_ylim(0, 1); ax.set_xlim(-0.6, 10.6); ax.set_xticks([0, 5, 10]); ax.set_xticklabels(["0-3", "15-18", "30-33"], fontsize=12); ax.tick_params(axis="y", labelsize=12)
    if c_ == 0:
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    else:
        ax.set_yticklabels([])
    if r_ == 1:
        ax.set_xlabel("minutes into the call", fontsize=12)
    ax.set_title(FAMILIES[fam] + f"  ({int(d['features'][0])} feature{'s' if d['features'][0] > 1 else ''})", loc="left", fontsize=12, weight="bold", color=P.INK, pad=22)
    pv = d["partner_share_mean"].to_numpy()
    ax.text(0, 1.025, f"partner share {pv.min():.2f} to {pv.max():.2f}, mean {pv.mean():.2f}", transform=ax.transAxes, fontsize=11.5, color=P.PARTNER_TEXT, weight="bold", va="bottom")
fig.text(0.065, 0.064, "bar colors:  ", fontsize=12, color=P.MUTED, va="center")
for i, (lab, c) in enumerate([("person", P.OWN), ("partner", P.PARTNER), ("conversation", P.CONVERSATION), ("this single stretch", P.RESIDUAL)]):
    fig.add_artist(plt.Rectangle((0.15 + i * 0.17, 0.052), 0.012, 0.024, transform=fig.transFigure, fc=c, ec=P.EDGE if c == P.RESIDUAL else "none"))
    fig.text(0.168 + i * 0.17, 0.064, lab, fontsize=12, color=P.INK, va="center")
footer(fig, "Source: outputs/tables/followups/followup_B_real_split_by_family.csv (follow-up B, added after the main results; a separate fit in every bin).")
save(fig, "A12_weight_split.png")

# ================================================================ A13 redundancy (real)
cc = rd(FUP / "followup_C_correlations.csv").filter(pl.col("corpus") == "candor")
us = rd(FUP / "followup_C_unique_share_and_loadings.csv").filter(pl.col("corpus") == "candor")
pa = rd(FUP / "followup_C_parallel_analysis.csv")
ncomp = {c: int(pa.filter((pl.col("corpus") == c) & pl.col("above")).height) for c in ("candor", "sporc")}
forder = ["speech_rate", "filler_rate", "um_ratio", "assent_rate", "i_rate", "we_rate", "you_rate", "pronoun_rate", "preposition_rate", "auxiliary_rate",
          "negation_rate", "conjunction_rate", "noun_rate", "verb_rate", "adverb_rate", "log_word_freq"]
fig = plt.figure(figsize=(11, 6.4))
offd = cc.filter(pl.col("feature") != pl.col("other_feature")).with_columns(pl.col("person_level_r").abs().alias("a")).sort("a", descending=True).row(0, named=True)
header(fig, f"Largest correlation between two features: {offd['person_level_r']:.2f} (nouns and word commonness).\n"
            f"Pronouns have the smallest unique share ({us.filter(pl.col('feature') == 'pronoun_rate')['unique_person_share'][0]:.2f}) because they contain I, we and you",
       "CANDOR, 685 people, own patterns. Left: unique share = the part of a feature's person-level variation that the other 15 features do not explain.\n"
       "Right: independent dimensions found by parallel analysis (components above what random data give)")
ax = axes(fig, 0.19, 0.66, 0.85, 1.55)
u = us.sort("unique_person_share")
cols = [P.EDGE if f == "pronoun_rate" else P.OWN for f in u["feature"]]
ax.barh(range(16), u["unique_person_share"].to_numpy(), color=cols, height=0.68)
for i, v in enumerate(u["unique_person_share"]):
    ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=11.5, color=P.INK)
ax.axvline(0.20, color=P.INK, lw=1.2, ls=(0, (4, 3)))
ax.text(0.215, 15.85, "0.20 line: a feature is flagged only below it and with r above 0.80 (none is)", fontsize=10.5, color=P.MUTED, ha="left", va="bottom")
ax.set_yticks(range(16)); ax.set_yticklabels([FEATURES[f] for f in u["feature"]], fontsize=12, color=P.INK); ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", labelsize=11.5)
ax.set_xlim(0, 1); ax.set_ylim(-0.7, 15.7); ax.set_xlabel("unique share (0 to 1)", fontsize=12); ax.xaxis.grid(True, color=P.GRID, lw=0.8); ax.set_axisbelow(True)
nfeat = {c: int(pa.filter(pl.col("corpus") == c)["component"].max()) for c in ("candor", "sporc")}
ax = axes(fig, 0.78, 0.97, 0.85, 1.55)
ax.bar([0, 1], [ncomp["candor"], ncomp["sporc"]], color=[P.OWN, P.HOSTS], width=0.6)
for i, c in enumerate(("candor", "sporc")):
    ax.text(i, ncomp[c] + 0.2, f"{ncomp[c]}", ha="center", fontsize=14, weight="bold", color=P.INK)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"CANDOR\n{nfeat['candor']} features", f"SPoRC\n{nfeat['sporc']} features"], fontsize=11.5, color=P.INK)
ax.set_ylim(0, 8); ax.set_yticks([0, 2, 4, 6, 8]); ax.tick_params(axis="y", labelsize=11.5); ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("independent dimensions", fontsize=12); grid_y(ax)
footer(fig, f"Sources: followups/followup_C_correlations.csv, _unique_share_and_loadings.csv, _parallel_analysis.csv (dimensions above chance: CANDOR {ncomp['candor']}, podcasts {ncomp['sporc']}).")
save(fig, "A13_redundancy.png")

# ================================================================ A14 how fast (real)
fd = rd(FUP / "followup_D_feature_estimates.csv")
undefined = fd.filter(pl.col("defined") == 0)["feature"].to_list()
fd = fd.filter(pl.col("defined") == 1).sort(["at_or_above_90pct_from_first_stretch", "words_to_90pct"], descending=[True, False])
nh = int(fd["at_or_above_90pct_from_first_stretch"].sum())
rest = fd.filter(pl.col("at_or_above_90pct_from_first_stretch") == 0)
fig = plt.figure(figsize=(11, 6.8))
header(fig, f"{fd.height} of 16 features have an estimate: {nh} are at 90% of their later level already in the first stretch;\n"
            f"the other {rest.height} need {int(rest['words_to_90pct'].min())} to {int(rest['words_to_90pct'].max())} of the person's own words",
       "CANDOR, 688 people. Own words until the match to own pattern is 90% of its later level, with 95% interval. A rough estimate.\n"
       "A stretch is 250 words; to see inside it, most features are also measured in pieces of 50 or 100 words, and speaking rate in 15-second pieces")
ax = axes(fig, 0.25, 0.95, 1.6, 1.6)
n = fd.height
for i, r in enumerate(fd.iter_rows(named=True)):
    y = n - 1 - i
    hollow = bool(r["at_or_above_90pct_from_first_stretch"])
    if r["interval_hi_words"] > r["interval_lo_words"]:
        ax.plot([r["interval_lo_words"], r["interval_hi_words"]], [y, y], color=P.LIGHT if hollow else P.EDGE, lw=2, solid_capstyle="butt", zorder=1)
    ax.plot(r["words_to_90pct"], y, "o", ms=9, mfc="white" if hollow else P.OWN, mec=P.OWN, mew=1.8, zorder=3)
ax.set_yticks(range(n)[::-1]); ax.set_yticklabels([FEATURES[f] + (" (15 s pieces)" if f == "speech_rate" else "") for f in fd["feature"]], fontsize=12, color=P.INK)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=12)
ax.set_xscale("log"); ax.set_xlim(20, 2500); ax.set_ylim(-0.7, n - 0.3)
ax.set_xticks([30, 100, 300, 1000]); ax.set_xticklabels(["30", "100", "300", "1,000"])
ax.set_xlabel("own words until 90% of the later level (log scale)", fontsize=12); ax.xaxis.grid(True, color=P.GRID, lw=0.8); ax.set_axisbelow(True)
fig.text(0.04, 0.10, "\u25cb hollow dot: already at 90% in the first piece      \u25cf filled dot: own words needed to reach 90%      \u2500 line: 95% interval (re-drawn people)",
         fontsize=11, color=P.OWN, va="center")
footer(fig, f"Source: followups/followup_D_feature_estimates.csv (follow-up D). "
            f"Left out: {', '.join(FEATURES[f] for f in undefined)} (estimate undefined: its later level is below the first stretch).")
save(fig, "A14_how_fast.png")

# ================================================================ A15 people stay the same (real)
pairs = rd(FUP / "followup_E_call_pairs.csv")
tab = rd(FUP / "followup_E_people_differ.csv").filter((pl.col("corpus") == "candor") & (pl.col("level") == "feature"))
PANELS = [("speech_rate", "Speaking rate", "words per minute"), ("filler_rate", "um and uh", "per 100 words"),
          ("assent_rate", "yeah, okay", "per 100 words"), ("i_rate", "the word \u201cI\u201d", "per 100 words")]
rr = {f: float(tab.filter(pl.col("name") == f)["consistency_r_mean"][0]) for f, _, _ in PANELS}
fig = plt.figure(figsize=(11, 5.8))
header(fig, f"People differ widely and stay the same from call to call: r is {rr['speech_rate']:.2f} for speaking rate and {rr['i_rate']:.2f} for the word \u201cI\u201d",
       "CANDOR, 685 people. One dot is one person: one call (up) against their average in their other calls (across). Bar: where 8 in 10 people fall")
for k, (f, ttl, unit) in enumerate(PANELS):
    ax = fig.add_axes([0.065 + k * 0.2400, 0.23, 0.2, 0.2 * 11 / 5.8])
    d = pairs.filter(pl.col("feature") == f)
    x, y = d["other_calls_mean"].to_numpy(), d["one_call"].to_numpy()
    q = tab.filter(pl.col("name") == f).row(0, named=True)
    p10, p90 = q["p10"], q["p90"]
    if f == "filler_rate":                     # per 1,000 words in the table; shown per 100 words like the other word rates
        x, y, p10, p90 = x / 10, y / 10, p10 / 10, p90 / 10
    lo, hi = np.percentile(np.r_[x, y], [0.5, 99.5]); pad = (hi - lo) * 0.06; lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], color=P.EDGE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.scatter(x, y, s=8, color=P.OWN, alpha=0.4, linewidths=0, zorder=2)
    yb = lo + (hi - lo) * 0.045
    ax.plot([p10, p90], [yb, yb], color=P.INK, lw=1.6, solid_capstyle="butt", zorder=4)
    for v in (p10, p90):
        ax.plot([v, v], [yb - (hi - lo) * 0.018, yb + (hi - lo) * 0.018], color=P.INK, lw=1.6, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.locator_params(nbins=4); ax.tick_params(labelsize=11.5)
    ax.text(0.04, 0.96, f"r = {rr[f]:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=12, weight="bold", color=P.INK,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_title(ttl, loc="left", fontsize=13, weight="bold", color=P.INK, pad=22)
    ax.text(0, 1.03, unit, transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color=P.MUTED)
    if k == 0:
        ax.set_ylabel("in one call", fontsize=12)
fig.text(0.5, 0.135, "average in their other calls", ha="center", fontsize=12, color=P.INK)
fig.text(0.5, 0.075, "A dot on the dashed line sounds exactly the same in both. r: how well one call predicts the same person's other calls\n(1 = perfectly, 0 = not at all). Black bar: where 8 in 10 people fall (10th to 90th percentile).",
         ha="center", va="center", fontsize=11.5, color=P.MUTED)
footer(fig, "Sources: outputs/tables/followups/followup_E_call_pairs.csv, followup_E_people_differ.csv (follow-up E; same data as Figure 1a of the paper).")
save(fig, "A15_people_differ.png")

# ================================================================ A16 topic control (real)
tc = rd(FUP / "followup_topic_exp2_curves.csv").filter((pl.col("corpus") == "candor") & (pl.col("curve") == "self_match"))
tg = tc.group_by("bin").agg(pl.col("coefficient_main").mean().alias("main"), pl.col("coefficient_topic").mean().alias("topic"), pl.col("minute_start").first().alias("t"),
                            pl.len().alias("n")).sort("bin")
assert tg["n"].min() == 16
ts = rd(FUP / "followup_topic_exp2_summary.csv").filter((pl.col("corpus") == "candor") & (pl.col("curve") == "self_match"))
rising = ts.filter(pl.col("detected_topic"))["feature"].to_list()
gap = float((tg["main"] - tg["topic"]).mean())
early = float(tg["topic"][2] - tg["topic"][0])
you_rise = float(ts.filter(pl.col("feature") == "you_rate")["rise_topic"][0])
fig = plt.figure(figsize=(11, 6.0))
header(fig, f"With topic in the model the curve is {gap:.2f} lower on average and climbs about {early:.2f} in the first 9 minutes;\na second feature, the you rate, rises ({you_rise:.2f})",
       "CANDOR, 688 people. Left: match to own pattern by minute, mean of the 16 features, without and with ten topic measures. Right: the rise of each feature")
ax = axes(fig, 0.075, 0.45, 0.9, 1.5)
t_ = tg["t"].to_numpy() + 1.5
ax.plot(t_, tg["main"].to_numpy(), color=P.OWN, lw=2.4, marker="o", ms=4.5)
ax.plot(t_, tg["topic"].to_numpy(), color=P.INK, lw=2, ls=(0, (5, 3)), marker="s", ms=4)
ax.text(33, 0.88, "without topic (main result)", color=P.OWN, fontsize=12, ha="right", va="bottom", weight="bold")
ax.text(33, 0.55, "with topic (dashed)", color=P.INK, fontsize=12, ha="right", va="top")
ax.set_xlim(0, 33); ax.set_ylim(0, 1.0); ax.set_xlabel("minute in the call", fontsize=12); ax.set_ylabel("match to own pattern", fontsize=12); grid_y(ax)
ax.tick_params(labelsize=12)
ax = axes(fig, 0.64, 0.97, 0.9, 1.5)
ts2 = ts.sort("rise_main")
for i, r in enumerate(ts2.iter_rows(named=True)):
    ax.plot([r["rise_main"], r["rise_topic"]], [i, i], color=P.LIGHT, lw=2, zorder=1)
    ax.plot(r["rise_main"], i, "o", ms=7, color=P.OWN, zorder=3)
    ax.plot(r["rise_topic"], i, "s", ms=6, color=P.INK, zorder=3)
ax.axvline(0, color=P.INK, lw=1)
ax.set_yticks(range(16)); ax.set_yticklabels([FEATURES[f] for f in ts2["feature"]], fontsize=11.5, color=P.INK); ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", labelsize=12)
ax.set_ylim(-0.7, 15.7); ax.set_xlabel("rise (0 = no rise)", fontsize=12); ax.xaxis.grid(True, color=P.GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("red circle: without topic\nblack square: with topic", loc="left", fontsize=12, color=P.MUTED)
footer(fig, "Sources: outputs/tables/followups/followup_topic_exp2_curves.csv (coefficient_main, coefficient_topic) and followup_topic_exp2_summary.csv "
            "(rise_main, rise_topic, detected_topic).")
save(fig, "A16_topic_control.png")

# ================================================================ A-extra: drop the A10 spare axes if any, report
print("written", sorted(p.name for p in OUT.glob("*.png")))
