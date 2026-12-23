"""Figure 2 setup schematic (result-neutral), warm palette, drawn at the final ACL full width (6.3 in). Run: python make_fig2_setup.py
Dependencies: numpy, matplotlib. Exports PDF, SVG and 300-dpi PNG next to this file.
Warm palette, finding-style title, one label instead of three, no overlaps.
Shows the own-pattern comparison (same speaker, another call, another stranger) and the partner comparison. No results are depicted; all utterances and rates are examples, not data.
"""
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import TextArea, HPacker, VPacker, AnnotationBbox

OUT = Path(__file__).resolve().parent

# Warm palette. Own pattern = brick red (solid), partner = amber (dashed): they differ in lightness and line style,
# so they stay apart for color-blind readers and in grayscale.
BLUE = "#8C2C14"          # own pattern (name kept from the original script)
BLUE_BG = "#F3DDD3"
ORANGE = "#E3A72F"        # partner
ORANGE_TEXT = "#8A5A00"
ORANGE_BG = "#FFF6DC"
INK = "#2B2118"
SLATE = "#5B4A3C"
MUTED = "#8A7868"
GREY_LINE = "#D9CBBB"
CARD_BG = "#FFFAF4"
CARD_EDGE = "#EADBCB"
NEUTRAL_EDGE = "#B9A593"

FIG_W, FIG_H = 6.3, 3.5  # final ACL full width; all text 7 points or more
ASPECT = FIG_H / FIG_W  # preserve head proportions on non-square canvas

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


# Hand-drawn vector profiles in local coordinates.
# All instances of the speaker use identical geometry and neutral color.
def draw_head(ax, x, y, h, face="right", person="maya", zorder=4):
    def draw(start, curves, fill, edge="none", lw=0.8):
        pts = [start]
        codes = [MPath.MOVETO]
        for c in curves:
            pts.extend(c)
            codes.extend([MPath.CURVE4] * 3)
        pts.append(start)
        codes.append(MPath.CLOSEPOLY)
        pts = np.array(pts, float)
        if face == "left":
            pts[:, 0] = 1 - pts[:, 0]
        pts = pts * [h * ASPECT, h] + [x, y]
        ax.add_patch(
            PathPatch(
                MPath(pts, codes),
                fc=fill,
                ec=edge,
                lw=lw,
                joinstyle="round",
                zorder=zorder,
            )
        )

    skin = {"maya": "#EDE0D4", "a": "#F1E7DC", "b": "#E4CFBC"}[person]
    hair = {"maya": "#6B5A4E", "a": "#B8A798", "b": "#8E7B6C"}[person]
    draw(
        (0.04, 0.02),
        [
            ((0.10, 0.15), (0.30, 0.17), (0.36, 0.24)),
            ((0.40, 0.29), (0.39, 0.37), (0.33, 0.43)),
            ((0.15, 0.55), (0.13, 0.77), (0.24, 0.89)),
            ((0.36, 1.03), (0.62, 1.03), (0.76, 0.89)),
            ((0.82, 0.83), (0.83, 0.77), (0.83, 0.71)),
            ((0.83, 0.68), (0.94, 0.62), (0.95, 0.58)),
            ((0.95, 0.55), (0.88, 0.55), (0.86, 0.53)),
            ((0.85, 0.50), (0.90, 0.48), (0.86, 0.46)),
            ((0.83, 0.44), (0.86, 0.41), (0.82, 0.38)),
            ((0.78, 0.34), (0.69, 0.35), (0.66, 0.30)),
            ((0.62, 0.24), (0.66, 0.19), (0.73, 0.15)),
            ((0.82, 0.10), (0.88, 0.07), (0.91, 0.02)),
            ((0.62, 0.02), (0.28, 0.02), (0.04, 0.02)),
        ],
        skin,
        "#8A7868",
        0.75,
    )
    if person == "b":
        draw(
            (0.33, 0.43),
            [
                ((0.16, 0.53), (0.12, 0.76), (0.24, 0.90)),
                ((0.38, 1.04), (0.65, 1.04), (0.77, 0.89)),
                ((0.75, 0.83), (0.64, 0.80), (0.55, 0.77)),
                ((0.50, 0.71), (0.48, 0.62), (0.44, 0.57)),
                ((0.39, 0.52), (0.42, 0.46), (0.33, 0.43)),
            ],
            hair,
        )
    if person == "maya":
        draw(
            (0.27, 0.52),
            [
                ((0.08, 0.52), (0.06, 0.38), (0.16, 0.34)),
                ((0.28, 0.28), (0.36, 0.40), (0.34, 0.53)),
                ((0.32, 0.55), (0.30, 0.54), (0.27, 0.52)),
            ],
            hair,
        )
        draw(
            (0.33, 0.43),
            [
                ((0.16, 0.53), (0.12, 0.76), (0.24, 0.90)),
                ((0.38, 1.04), (0.65, 1.04), (0.77, 0.89)),
                ((0.75, 0.83), (0.64, 0.80), (0.55, 0.77)),
                ((0.50, 0.71), (0.48, 0.62), (0.44, 0.57)),
                ((0.39, 0.52), (0.42, 0.46), (0.33, 0.43)),
            ],
            hair,
        )


def speech_bubble_path(x, y, w, h, tail=None):
    """Build a single continuous rounded-rectangle Path with an optional seamless tail."""
    ry = 0.014
    rx = ry * ASPECT
    k = 0.55228
    tx_len = 0.011

    pts = []
    codes = []

    def move(px, py):
        pts.append((px, py))
        codes.append(MPath.MOVETO)

    def line(px, py):
        pts.append((px, py))
        codes.append(MPath.LINETO)

    def curve(c1, c2, end):
        pts.extend([c1, c2, end])
        codes.extend([MPath.CURVE4] * 3)

    move(x + rx, y)
    line(x + w - rx, y)
    curve((x + w - rx * (1 - k), y), (x + w, y + ry * (1 - k)), (x + w, y + ry))

    if tail == "right":
        line(x + w, y + h * 0.34)
        line(x + w + tx_len, y + h * 0.25)
        line(x + w, y + h * 0.52)
    line(x + w, y + h - ry)

    curve(
        (x + w, y + h - ry * (1 - k)),
        (x + w - rx * (1 - k), y + h),
        (x + w - rx, y + h),
    )
    line(x + rx, y + h)
    curve(
        (x + rx * (1 - k), y + h),
        (x, y + h - ry * (1 - k)),
        (x, y + h - ry),
    )

    if tail == "left":
        line(x, y + h * 0.52)
        line(x - tx_len, y + h * 0.25)
        line(x, y + h * 0.34)
    line(x, y + ry)

    curve((x, y + ry * (1 - k)), (x + rx * (1 - k), y), (x + rx, y))
    pts.append((x + rx, y))
    codes.append(MPath.CLOSEPOLY)

    return MPath(pts, codes)


def rich_line(line, fs=7.4):
    parts = line.split("**")
    areas = [TextArea(t, textprops=dict(fontsize=fs, color=INK, weight="bold" if i % 2 else "normal")) for i, t in enumerate(parts) if t]
    return HPacker(children=areas, align="baseline", pad=0, sep=0)
def draw_speech(ax, x, y, w, h, lines, partner=False, tail=None, rate=None):
    # All speaker bubbles share identical neutral styling so no time stretch is pre-emphasized.
    if partner:
        fc, ec, lw, ls = ORANGE_BG, ORANGE, 0.9, (0, (3, 2))
    else:
        fc, ec, lw, ls = "#FFFFFF", NEUTRAL_EDGE, 0.8, "-"

    path = speech_bubble_path(x, y, w, h, tail=tail)
    ax.add_patch(
        PathPatch(
            path,
            fc=fc,
            ec=ec,
            lw=lw,
            ls=ls,
            joinstyle="round",
            zorder=4,
        )
    )

    rows = [rich_line(line) for line in lines]
    pack = VPacker(children=rows, align="center", pad=0, sep=1.5)
    ab = AnnotationBbox(pack, (x + w / 2, y + h / 2 + (0.026 if rate else 0)), frameon=False, box_alignment=(0.5, 0.5))
    ab.set_zorder(5)
    ax.add_artist(ab)
    if rate:
        if partner:
            bb = dict(boxstyle="round,pad=0.3", fc="white", ec=ORANGE, lw=0.9, ls=(0, (3, 2)))
            col = ORANGE_TEXT
        else:
            bb = dict(boxstyle="round,pad=0.3", fc=BLUE_BG, ec="#D9957F", lw=0.8)
            col = BLUE
        ax.text(x + w / 2, y + 0.034, rate, fontsize=7.2, weight="bold", color=col, ha="center", va="center", bbox=bb, zorder=6)


def draw_arrow(ax, a, b, color, ls="-", lw=1.4, rad=0.0, style="-|>", scale=11, zorder=5):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            mutation_scale=scale,
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=zorder,
        )
    )


def draw_inline_rich_text(ax, x, y, segments, ha="left", va="center", zorder=5):
    areas = [
        TextArea(txt, textprops=dict(fontsize=fs, color=col, weight=wt))
        for txt, fs, col, wt in segments
    ]
    box = HPacker(children=areas, align="baseline", pad=0, sep=0)
    align_map = {"left": 0.0, "center": 0.5, "right": 1.0}
    valign_map = {"bottom": 0.0, "center": 0.5, "top": 1.0}
    ab = AnnotationBbox(
        box,
        (x, y),
        frameon=False,
        box_alignment=(align_map[ha], valign_map[va]),
    )
    ab.set_zorder(zorder)
    ax.add_artist(ab)


def draw_callout_pill(ax, x, y, title, body_lines, title_color, body_color, fc, ec, lw=1.0, ls="-", zorder=6):
    rows = [TextArea(title, textprops=dict(fontsize=7.6, color=title_color, weight="bold"))]
    for line in body_lines:
        rows.append(TextArea(line, textprops=dict(fontsize=7.2, color=body_color, weight="normal")))
    pack = VPacker(children=rows, align="center", pad=0, sep=1.2)
    ab = AnnotationBbox(
        pack,
        (x, y),
        frameon=True,
        box_alignment=(0.5, 0.5),
        pad=0.45,
        bboxprops=dict(boxstyle="round,pad=0.42", fc=fc, ec=ec, lw=lw, ls=ls),
    )
    ab.set_zorder(zorder)
    ax.add_artist(ab)


def build_figure():
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    x_maya, head_h = 0.012, 0.18
    head_w = head_h * ASPECT
    cols, col_w = [0.14, 0.385], 0.21
    x_gap0 = cols[1] + col_w                      # start of the partner-comparison gap
    x_pb, w_pb = 0.705, 0.172
    x_ph = 0.885
    centers = [c + col_w / 2 for c in cols]
    band_h, bub_h, off = 0.305, 0.200, 0.052

    # column headers
    for x0, w0, title, sub, rule_col, rule_ls in [
        (cols[0], col_w, "First stretch", "opening minutes", NEUTRAL_EDGE, "-"),
        (cols[1], col_w, "Later stretch", "a few minutes in", NEUTRAL_EDGE, "-"),
        (x_pb, 0.985 - x_pb, "Partner", "a different stranger each call", ORANGE, (0, (3, 2))),
    ]:
        ax.text(x0, 0.985, title, fontsize=7.8, weight="bold", color=INK, va="top")
        ax.text(x0, 0.942, sub, fontsize=7.2, color=SLATE if rule_col == NEUTRAL_EDGE else ORANGE_TEXT, va="top")
        ax.plot([x0, x0 + w0], [0.903, 0.903], color=rule_col, lw=1.0, ls=rule_ls)

    calls = [
        dict(yb=0.585, label="Call 1 \u00b7 Stranger A", pid="a", pname="Stranger A",
             maya=[["**Um**, so where are you", "calling from today?"], ["**Yeah**, **I**, **um**, **I** think", "**I** just like having", "a plan."]], rates=["176 words/min", "178 words/min"], prate="205 words/min",
             partner=["Right. Totally.", "Winging it works", "for me."]),
        dict(yb=0.165, label="Call 2 \u00b7 Stranger B", pid="b", pname="Stranger B",
             maya=[["**Um**, hi! How's your", "day going so far?"], ["**Yeah**, **I**, **um**, **I** cook", "every night,", "**I** love it."]], rates=["175 words/min", "177 words/min"], prate="160 words/min",
             partner=["Nice. It's all", "about balance,", "right?"]),
    ]
    for call in calls:
        yb = call["yb"]
        if call["pid"] == "b":
            for k in (2, 1):
                ax.add_patch(FancyBboxPatch((0.012 + 0.005 * k, yb - 0.012 * k), 0.976, band_h,
                                            boxstyle="round,pad=0.002,rounding_size=0.012", fc=CARD_BG, ec=CARD_EDGE, lw=0.6, zorder=0.5))
        ax.add_patch(FancyBboxPatch((0.012, yb), 0.976, band_h, boxstyle="round,pad=0.002,rounding_size=0.012",
                                    fc=CARD_BG, ec=CARD_EDGE, lw=0.6, zorder=1))
        ax.text(0.024, yb + band_h - 0.018, call["label"], fontsize=7.4, weight="bold", color=SLATE, va="top", zorder=6)
        yh = yb + off
        draw_head(ax, x_maya + 0.012, yh, head_h, face="right", person="maya", zorder=4)
        ax.text(x_maya + 0.012 + head_w * 0.5, yb + 0.012, "Speaker", fontsize=7.2, weight="bold", color=SLATE, ha="center", va="bottom", zorder=4)
        for j in range(2):
            draw_speech(ax, cols[j], yh, col_w, bub_h, call["maya"][j], partner=False, tail="left" if j == 0 else None, rate=call["rates"][j])
        ym = yh + bub_h / 2
        draw_speech(ax, x_pb, yh, w_pb, bub_h, call["partner"], partner=True, tail="right", rate=call["prate"])
        draw_head(ax, x_ph, yh, head_h, face="left", person=call["pid"], zorder=4)
        ax.text(x_ph + head_w * 0.5, yb + 0.012, call["pname"], fontsize=7.2, color=SLATE, ha="center", va="bottom", zorder=4)
        draw_arrow(ax, (x_pb - 0.004, ym), (x_gap0 + 0.004, ym), ORANGE, ls=(0, (3, 2)), lw=1.1, style="-|>", scale=7.5, zorder=5)
        if call["pid"] == "a":
            ax.text((x_pb + x_gap0) / 2, ym + 0.028, "vs. their\naverage in\nother calls", fontsize=7.0, color=ORANGE_TEXT, weight="bold",
                ha="center", va="bottom", linespacing=1.05, zorder=6)

    # own-pattern arrows between the two calls
    y_top = calls[0]["yb"] + off - 0.006
    y_bot = calls[1]["yb"] + off + bub_h + 0.006
    y_mid = (y_top + y_bot) / 2
    xm = (centers[0] + centers[1]) / 2
    for cx, dx in zip(centers, (-0.06, 0.06)):
        draw_arrow(ax, (cx, y_top), (xm + dx, y_mid + 0.062), BLUE, lw=1.2, rad=0.0, style="-|>", scale=7.5, zorder=5)
        draw_arrow(ax, (cx, y_bot), (xm + dx, y_mid - 0.062), BLUE, lw=1.2, rad=0.0, style="-|>", scale=7.5, zorder=5)
    draw_callout_pill(ax, (centers[0] + centers[1]) / 2, y_mid, "Own pattern",
                      ["compared with her average", "over all her other calls"],
                      title_color=BLUE, body_color="#6B2310", fc=BLUE_BG, ec="#D9957F", lw=0.8)
    ax.text(0.024, 0.07, "A stretch is 250 words (about 3 minutes of call time). Each stretch is compared\nwith the speaker\u2019s own average over her other calls, and the stranger\u2019s\nstretch (dashed) with the stranger\u2019s. Speech and rates are examples, not data.", fontsize=7.2, color=SLATE,
            ha="left", va="center", linespacing=1.15, zorder=6)
    ax.text(0.985, 0.075, "What we count: the words in bold\n(\u201cI\u201d, \u201cum\u201d, \u201cyeah\u201d) and\nhow fast she talks (words per minute)", fontsize=7.2, color=SLATE,
            ha="right", va="center", linespacing=1.15, zorder=6)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig2_setup.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build_figure()
