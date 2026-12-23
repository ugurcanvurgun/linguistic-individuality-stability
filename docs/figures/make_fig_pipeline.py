"""Pipeline figure (paper, Section 4): how one result is produced and checked. Left to right: build the comparison (own pattern from other calls),
fit and refit (one real fit, 1,000 shuffled orders, 1,000 draws of new data from the fitted model, in every bin), decide (the rule for a rise); a band of checks
below (simulated data with a planted answer, rival explanations, second dataset) and the scale of the main run.
Every number comes from docs/paper_draft/compute_ledger.md (COMPUTED or LOGGED rows only): 2,001 = 1 + 1,000 + 1,000 fits per bin and curve;
704,352 = 352 bins x 2,001 (32 series of 11 bins, main analysis on the calls); more than 9 million fits (main run).
Drawn at the final ACL full width (6.3 in), text 7 points or more. Run: python docs/figures/make_fig_pipeline.py"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette as P  # noqa: E402
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
W, H = 6.3, 3.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc="white", ec=P.EDGE, lw=0.8, ls="-", z=2, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def text(x, y, s, fs=7.2, color=P.INK, weight="normal", ha="center", va="center", z=5, ls=1.15):
    ax.text(x, y, s, fontsize=fs, color=color, weight=weight, ha=ha, va=va, zorder=z, linespacing=ls)


def arrow(a, b, color=P.EDGE, lw=1.0, rad=0.0, ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=4))


def header(x, w, s, y=3.54):
    ax.text(x, y, s, fontsize=8, weight="bold", ha="left", va="baseline", color=P.INK, zorder=5)
    ax.plot([x, x + w], [y - 0.06, y - 0.06], color=P.EDGE, lw=0.8)


# ---- column geometry (inches)
c1x, c1w = 0.10, 1.86
c2x, c2w = 2.28, 2.04
c3x, c3w = 4.64, 1.56
top, bot = 3.38, 1.83
header(c1x, c1w, "1  Build the comparison")
header(c2x, c2w, "2  Fit it, again and again")
header(c3x, c3w, "3  Decide")

# ---- column 1: the stack of design choices
items = [("688 people, 2,247 calls", ["each in two or more calls"], 0.31),
         ("First call turn dropped", ["can hold time before the partner joined"], 0.31),
         ("Equal-length stretches", ["250 words each (500 for the shares)"], 0.31),
         ("Own pattern", ["the person's average over their", "other calls, never the call at hand"], 0.44)]
gap = 0.06
y = top
ys = []
for k, (t1, t2, bh) in enumerate(items):
    y -= bh
    own = k == 3
    box(c1x, y, c1w, bh, fc=P.OWN_TINT if own else P.FAINT, ec="#D9957F" if own else P.LIGHT, lw=0.9 if own else 0.7)
    text(c1x + 0.08, y + bh - 0.085, t1, fs=7.4, weight="bold", ha="left", color=P.OWN if own else P.INK)
    for m, line in enumerate(t2):
        text(c1x + 0.08, y + bh - 0.20 - 0.105 * m, line, fs=6.6, ha="left", color=P.MUTED if not own else "#6B2310")
    ys.append((y, bh))
    if k < len(items) - 1:
        arrow((c1x + c1w / 2, y - 0.003), (c1x + c1w / 2, y - gap + 0.003), color=P.EDGE, lw=0.9, ms=6)
    y -= gap
col_bottom = ys[-1][0]

# ---- column 2: model and the fan-out
mh = 0.40
my = top - mh
box(c2x, my, c2w, mh, fc=P.OWN, ec=P.OWN)
text(c2x + c2w / 2, my + mh - 0.12, "Crossed mixed model, refit in every bin", fs=7.4, weight="bold", color="white")
text(c2x + c2w / 2, my + 0.12, "person + partner + conversation + noise", fs=6.8, color="#F3DDD3")
arrow((c1x + c1w, ys[-1][0] + ys[-1][1] / 2), (c2x - 0.01, my + mh / 2 - 0.12), color=P.EDGE, lw=1.1, rad=0.0)
# three cards
cw, chh, cy = 0.60, 0.68, 2.15
cx = [c2x, c2x + cw + 0.12, c2x + 2 * (cw + 0.12)]
cards = [("1", "real\ndata", P.OWN_TINT, "#D9957F", P.OWN),
         ("1,000", "shuffled\nstretch order", P.GRID, P.SHUFFLED, "#5B4A3C"),
         ("1,000", "draws from\nfitted model", "#F7E3DB", P.CONVERSATION, "#8C2C14")]
for (n, lab, fc, ec, tc), x0 in zip(cards, cx):
    if n != "1":
        for k in (2, 1):
            box(x0 + 0.03 * k, cy - 0.03 * k, cw, chh, fc="white", ec=ec, lw=0.6, z=1)
    box(x0, cy, cw, chh, fc=fc, ec=ec, lw=0.9)
    text(x0 + cw / 2, cy + chh - 0.17, n, fs=11, weight="bold", color=tc)
    text(x0 + cw / 2, cy + 0.22, lab, fs=6.7, color=tc)
    arrow((c2x + c2w / 2, my - 0.005), (x0 + cw / 2, cy + chh + 0.015), color=P.EDGE, lw=0.9, ms=6)
text(c2x + c2w / 2, 1.98, "2,001 fits per bin", fs=8.2, weight="bold", color=P.INK)
text(c2x + c2w / 2, 1.86, "\u00d7 11 bins \u00d7 16 features \u00d7 2 patterns", fs=7.0, color=P.INK)
text(c2x + c2w / 2, 1.75, "= 704,352 fits for one analysis (calls only)", fs=7.0, color=P.INK)
arrow((c2x + c2w, my + mh / 2), (c3x - 0.01, my + mh / 2), color=P.EDGE, lw=1.1)

# ---- column 3: the rule
box(c3x, bot - 0.02, c3w, top - bot + 0.02, fc="white", ec=P.INK, lw=1.0)
text(c3x + c3w / 2, top - 0.20, "A feature rises or\nfalls only if", fs=7.6, weight="bold")
rules = ["its 95% interval\nlies on one side of 0", "the real change beats\nthe shuffled ones\n(p \u2264 0.05)", "then: a correction for\n16 tests raises the bar"]
for k, r in enumerate(rules):
    yy = (top - 0.60, top - 1.01, top - 1.38)[k]
    ax.add_patch(plt.Circle((c3x + 0.17, yy), 0.075, fc=P.OWN_TINT, ec=P.OWN, lw=0.8, zorder=4))
    text(c3x + 0.17, yy, str(k + 1), fs=6.8, weight="bold", color=P.OWN)
    text(c3x + 0.32, yy, r, fs=6.9, ha="left")

# ---- checks band
header(c1x, c3x + c3w - c1x, "Checks around every result", y=1.57)
checks = [("Does the method work?", "Simulated data with a planted answer: a planted gradual build-up is found in every dataset; a false-alarm check with nothing planted; pass rules fixed before the real run", P.GRID, P.EDGE, P.INK),
          ("Is it the topic?", "Ten topic directions added to every model, and the match series and the shares run again", P.GRID, P.EDGE, P.INK),
          ("Is it practice or drop-out?", "Conversation number, date and total calls as fixed terms (people with 3 or more calls), and a trend over conversations for each person", P.GRID, P.EDGE, P.INK),
          ("Does it hold elsewhere?", "Second dataset: 1,860 podcast hosts, the 13 features both datasets share, with the same pipeline", "#E3EEEE", P.HOSTS, P.HOSTS)]
n = len(checks)
gap2 = 0.09
cwid = (c3x + c3w - c1x - gap2 * (n - 1)) / n
by, bhh = 0.40, 1.04
import textwrap
for k, (ttl, body, fc, ec, tc) in enumerate(checks):
    x0 = c1x + k * (cwid + gap2)
    box(x0, by, cwid, bhh, fc=fc, ec=ec, lw=0.9)
    text(x0 + 0.07, by + bhh - 0.11, ttl, fs=7.3, weight="bold", ha="left", color=tc)
    text(x0 + 0.07, by + bhh - 0.23, "\n".join(textwrap.wrap(body, 30, break_on_hyphens=False)), fs=6.7, ha="left", va="top", color=P.INK)
# scale ribbon
box(c1x, 0.06, c3x + c3w - c1x, 0.27, fc=P.INK, ec=P.INK, r=0.05)
text(c1x + (c3x + c3w - c1x) / 2, 0.195, "The whole main run: more than 9 million model fits", fs=7.6, weight="bold", color="#F7F2EC")
for ext in ("png", "pdf", "svg"):
    fig.savefig(HERE / f"fig_pipeline.{ext}", dpi=300, facecolor="white")
