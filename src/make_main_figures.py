"""Main-study figures (FEAT-004), made only from the numbers-only experiment CSVs by this generator (never edit an image).
Usage   .venv/bin/python src/make_main_figures.py [--src DIR] [--out DIR]   (default src = pilot_v2/main_pipeline, out = src/figures)
Rules   docs/figure_and_style_guide.md: warm colours by measure only (own pattern brick red #8C2C14 solid; partner amber #E3A72F long-dashed; shuffled order
        grey #8C7E70 dotted; secondary lines #DDD3C8, gridlines #F1EBE3); settings and families by small multiples with the same axes, never by colour;
        direct labels, no legends; Arial or Helvetica; finding titles keep XXX where a number is a result (the generator never fills a number into a title);
        one vocabulary (own pattern, partner, stretch, strangers, host with a guest, host alone); no corpus names, no feature code names, no category names.
Figures (paper outline of 29 Nov 2026)
  figure1_minutes_curve      teaser: match to own pattern, to partner, shuffled order, strangers, pooled over the 16 features
  figure2_how_we_measure     schematic, no numbers
  figure3_by_family          one panel per feature family, same axes
  figure4_settings           strangers, host with a guest, host alone: the 12 shared features, same axes, all three from minute 3 (podcasts without each
                             episode's first two stretches; author decisions 29 Nov 2026)
  figureA1_practice          appendix: match to own pattern in the first 6 minutes by conversation number
  figureA2_decision_study    appendix: reliability of a person's pattern by minutes of speech and number of conversations
  figureA3_per_feature       appendix: match to own pattern for each of the 16 features
A figure whose input file is missing is skipped (listed in figures_index.csv). Every file is a PNG at 300 dpi.
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import study_exps as se  # noqa: E402
BLUE, ORANGE, GREY, LIGHT, GRID = "#8C2C14", "#E3A72F", "#8C7E70", "#DDD3C8", "#F1EBE3"
STYLE = {"own": dict(color=BLUE, linestyle="-", linewidth=2.0), "partner": dict(color=ORANGE, linestyle=(0, (6, 3)), linewidth=2.0),
         "shuffled": dict(color=GREY, linestyle=":", linewidth=2.0), "light": dict(color=LIGHT, linestyle="-", linewidth=1.0)}
TITLES = {
    "figure1_minutes_curve": "People need about XXX minutes with a stranger to sound like themselves",
    "figure2_how_we_measure": "A stretch is compared with the person's own pattern and with the partner's pattern",
    "figure3_by_family": "Some features show from the first minute, others take XXX minutes",
    "figure4_settings": "Who is listening matters: strangers need XXX minutes, a host with a guest XXX, a host alone XXX",
    "figureA1_practice": "With each new stranger, people find their own voice XXX minutes sooner",
    "figureA2_decision_study": "XXX minutes of speech from XXX conversations give a reliable picture of a person",
    "figureA3_per_feature": "Match to own pattern by minute for each feature: XXX",
}
FAMILY_LABEL = {"disfluency": "fillers like um and uh", "speech_rate": "speaking rate", "interaction": "assent words like yeah and okay",
                "function_words": "words like I, we, you", "part_of_speech": "nouns, verbs and adverbs", "lexical_sophistication": "how common the words are"}
FEATURE_LABEL = {"i_rate": "I", "we_rate": "we", "you_rate": "you", "pronoun_rate": "pronouns", "preposition_rate": "prepositions", "auxiliary_rate": "auxiliary verbs",
                 "negation_rate": "negations", "conjunction_rate": "conjunctions", "noun_rate": "nouns", "verb_rate": "verbs", "adverb_rate": "adverbs",
                 "log_word_freq": "common words", "speech_rate": "speaking rate", "filler_rate": "fillers", "um_ratio": "um versus uh", "assent_rate": "assent words"}
YLAB = "How much this stretch sounds like the person's usual self"
XLAB = "Minutes into the conversation"
def setup():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GREY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 300})
def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
def f(v):
    return float(v) if v not in ("", None) else float("nan")
def curve_table(rows, kind, corpus=None, subset=None, features=None, variant="main"):
    """{feature: (minutes, coefficient, people)} for one curve kind; bin 0 first."""
    out = {}
    for r in rows:
        if r["curve"] != kind or r["variant"] != variant or (corpus and r["corpus"] != corpus) or (subset and r["subset"] != subset):
            continue
        if features is not None and r["feature"] not in features:
            continue
        out.setdefault(r["feature"], []).append((int(r["bin"]), f(r["minute_start"]), f(r["coefficient"]), f(r["people"])))
    return {k: (np.array([x[1] for x in sorted(v)]), np.array([x[2] for x in sorted(v)]), np.array([x[3] for x in sorted(v)])) for k, v in out.items()}
def pooled(tab):
    """Mean over features of the coefficient by bin (features may differ in length; bins present in every contributing feature)."""
    if not tab:
        return None
    n = min(len(v[0]) for v in tab.values())
    x = next(iter(tab.values()))[0][:n]
    return x, np.nanmean(np.vstack([v[1][:n] for v in tab.values()]), axis=0), np.nanmedian(np.vstack([v[2][:n] for v in tab.values()]), axis=0)
def style_axes(ax, ylim=None, xlim=(0, 33)):
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(0, 34, 6) if xlim[1] >= 33 else ax.get_xticks())
def no_data(ax, text="not in this run"):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color=GREY)
    ax.set_xticks([])
    ax.set_yticks([])
def plateau_minute(summary, corpus="candor", subset="all"):
    """Median over features of the plateau minute (3 minutes per bin) of the self-match curves; nan if none."""
    v = [3.0 * f(r["plateau_bin"]) for r in summary if r["curve"] == "self_match" and r["variant"] == "main" and r["corpus"] == corpus and r["subset"] == subset]
    return float(np.median(v)) if v else float("nan")
# ----------------------------------------------------------------------------------------------- figures
def figure1(src):
    if not (src / "exp2_curves.csv").exists():
        return None
    rows = read(src / "exp2_curves.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    own = curve_table(rows, "self_match", "candor")
    part = curve_table(rows, "convergence", "candor")
    shuf = curve_table(rows, "shuffled_order", "candor")
    po, pp, ps = pooled(own), pooled({k: v for k, v in part.items() if np.isfinite(v[1]).any()}), pooled(shuf)
    if po is None:
        no_data(ax)
    else:
        for x, y, _ in own.values():
            ax.plot(x, y, **STYLE["light"])
        ax.plot(po[0], po[1], **STYLE["own"])
        ax.annotate("own pattern", (po[0][-1], po[1][-1]), xytext=(4, 0), textcoords="offset points", color=BLUE, fontsize=9, va="center")
        if pp is not None:
            ax.plot(pp[0], pp[1], **STYLE["partner"])
            ax.annotate("partner", (pp[0][-1], pp[1][-1]), xytext=(4, 0), textcoords="offset points", color=ORANGE, fontsize=9, va="center")
        if ps is not None:
            ax.plot(ps[0], ps[1], **STYLE["shuffled"])
            ax.annotate("shuffled order", (ps[0][-1], ps[1][-1]), xytext=(4, 0), textcoords="offset points", color=GREY, fontsize=9, va="center")
        ax.annotate(f"first stretch ({int(po[2][0])} people)", (po[0][0], po[1][0]), xytext=(6, -14), textcoords="offset points", color="#4A3F35", fontsize=8)
        pm = plateau_minute(read(src / "exp2_summary.csv")) if (src / "exp2_summary.csv").exists() else float("nan")
        if np.isfinite(pm):
            i = int(np.argmin(np.abs(po[0] - pm)))
            ax.plot([po[0][i]], [po[1][i]], marker="o", color=BLUE, markersize=7)
    style_axes(ax, xlim=(0, 33))
    ax.set_xlabel(XLAB)
    ax.set_ylabel(YLAB, fontsize=8)
    ax.set_title(TITLES["figure1_minutes_curve"], loc="left", fontweight="bold")
    fig.subplots_adjust(left=0.12, right=0.80, bottom=0.17, top=0.88)
    return fig
def figure2():
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.text(0.0, 3.6, "One call, one person's speech cut into stretches of 250 words", fontsize=9, color="#4A3F35")
    for i in range(6):
        hl = i == 3
        ax.add_patch(plt.Rectangle((0.2 + 1.2 * i, 2.5), 1.1, 0.7, facecolor="#F1EBE3" if not hl else "white", edgecolor=GREY if not hl else "#4A3F35", linewidth=1.0 if not hl else 2.0))
        ax.text(0.75 + 1.2 * i, 2.85, "stretch" if hl else "", ha="center", va="center", fontsize=8)
    ax.add_patch(plt.Rectangle((0.5, 0.2), 3.3, 0.8, facecolor="white", edgecolor=BLUE, linewidth=2.0))
    ax.text(2.15, 0.6, "own pattern\n(from the person's other conversations)", ha="center", va="center", fontsize=8, color=BLUE)
    ax.add_patch(plt.Rectangle((6.0, 0.2), 3.5, 0.8, facecolor="white", edgecolor=ORANGE, linewidth=2.0, linestyle=(0, (6, 3))))
    ax.text(7.75, 0.6, "partner's pattern\n(from the partner's other conversations)", ha="center", va="center", fontsize=8, color=ORANGE)
    ax.annotate("", xy=(2.15, 1.05), xytext=(5.0, 2.45), arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.0))
    ax.annotate("", xy=(7.75, 1.05), xytext=(5.2, 2.45), arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=2.0, linestyle=(0, (6, 3))))
    ax.text(0.2, 1.7, "How closely does the stretch follow each pattern?", fontsize=8, color="#4A3F35")
    ax.set_title(TITLES["figure2_how_we_measure"], loc="left", fontweight="bold", fontsize=10)
    return fig
def figure3(src):
    if not (src / "exp2_curves.csv").exists():
        return None
    rows = read(src / "exp2_curves.csv")
    own = curve_table(rows, "self_match", "candor")
    fams = [fm for fm in ["disfluency", "speech_rate", "interaction", "function_words", "part_of_speech", "lexical_sophistication"]
            if any(se.FAMILY[k] == fm for k in own)]
    if not fams:
        fig, ax = plt.subplots(figsize=(6.3, 3.0))
        no_data(ax)
        ax.set_title(TITLES["figure3_by_family"], loc="left", fontweight="bold")
        return fig
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.2), sharex=True, sharey=True, squeeze=False)
    allv = np.concatenate([v[1] for v in own.values()])
    lim = (min(0.0, np.nanmin(allv)), np.nanmax(allv) * 1.05) if np.isfinite(allv).any() else None
    for ax, fm in zip(axes.ravel(), fams + [None] * (6 - len(fams))):
        if fm is None:
            ax.axis("off")
            continue
        tab = {k: v for k, v in own.items() if se.FAMILY[k] == fm}
        for x, y, _ in tab.values():
            ax.plot(x, y, **STYLE["light"])
        p = pooled(tab)
        ax.plot(p[0], p[1], **STYLE["own"])
        ax.set_title(FAMILY_LABEL[fm], fontsize=8, loc="left")
        style_axes(ax, lim)
    fig.supxlabel(XLAB, fontsize=9)
    fig.supylabel(YLAB, fontsize=8)
    fig.suptitle(TITLES["figure3_by_family"], x=0.02, ha="left", fontweight="bold", fontsize=10)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.86, hspace=0.35, wspace=0.12)
    return fig
def figure4(src):
    shared = set(se.TEXT_FEATURES)
    # the three-setting comparison: podcast tables without each episode's first two stretches, from minute 3; strangers aligned from minute 3 too
    panels = [("strangers", "exp3_candor_aligned_curves.csv", "candor", "all", "aligned"), ("host with a guest", "exp3_curves.csv", "sporc", "guest", "main"),
              ("host alone", "exp3_curves.csv", "sporc", "solo", "main")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.8), sharey=True, squeeze=False)
    tabs = []
    for name, fn, corpus, sub, variant in panels:
        tabs.append(curve_table(read(src / fn), "self_match", corpus, sub, shared, variant) if (src / fn).exists() else {})
    vals = [v[1] for t in tabs for v in t.values() if len(v[1])]
    lim = (min(0.0, float(np.nanmin(np.concatenate(vals)))), float(np.nanmax(np.concatenate(vals))) * 1.05) if vals else None
    for ax, (name, *_), tab in zip(axes.ravel(), panels, tabs):
        ax.set_title(name, fontsize=8, loc="left")
        p = pooled(tab)
        if p is None:
            no_data(ax)
            continue
        for x, y, _ in tab.values():
            ax.plot(x, y, **STYLE["light"])
        ax.plot(p[0], p[1], **STYLE["own"])
        style_axes(ax, lim)
    fig.supxlabel(XLAB, fontsize=9)
    axes[0, 0].set_ylabel("How much this stretch sounds\nlike the person's usual self", fontsize=7)
    fig.suptitle(TITLES["figure4_settings"], x=0.02, ha="left", fontweight="bold", fontsize=9)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.2, top=0.8, wspace=0.1)
    return fig
def figureA1(src):
    if not (src / "exp4_practice.csv").exists():
        return None
    rows = read(src / "exp4_practice.csv")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ns = np.arange(1, 6)
    ys = []
    for r in rows:
        b0, b1 = f(r.get("early_selfmatch_coef")), f(r.get("early_selfmatch_x_convnum"))
        y = b0 + b1 * ns
        ys.append(y)
        ax.plot(ns, y, **STYLE["light"])
    if ys:
        ax.plot(ns, np.nanmedian(np.vstack(ys), axis=0), **STYLE["own"])
        ax.annotate("own pattern", (5, np.nanmedian(np.vstack(ys), axis=0)[-1]), xytext=(-8, 8), textcoords="offset points", color=BLUE, fontsize=8, ha="right")
    else:
        no_data(ax)
    ax.set_xticks(ns)
    ax.set_xticklabels(["1", "2", "3", "4", "5+"])
    ax.set_xlabel("Conversation number")
    ax.set_ylabel("Match to own pattern, first 6 minutes", fontsize=8)
    ax.set_title(TITLES["figureA1_practice"], loc="left", fontweight="bold", fontsize=8, wrap=True)
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.17, top=0.85)
    return fig
def figureA2(src):
    if not (src / "exp5_how_much.csv").exists():
        return None
    rows = [r for r in read(src / "exp5_how_much.csv") if r["row_type"] == "median_over_features"]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    if not rows:
        no_data(ax)
    shades = {1: "#CFC5BA", 2: "#8C7E70", 3: "#80746A", 4: "#5C5046", 5: "#2B2118"}
    for k in range(1, 6):
        sel = sorted((r for r in rows if int(float(r["conversations"])) == k), key=lambda r: f(r["minutes"]))
        if not sel:
            continue
        x, y = np.array([f(r["minutes"]) for r in sel]), np.array([f(r["reliability"]) for r in sel])
        ax.plot(x, y, color=shades[k], linewidth=1.6)
        ax.annotate(f"{k}", (x[-1], y[-1]), xytext=(3, 0), textcoords="offset points", fontsize=8, va="center", color="#4A3F35")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Minutes of speech per conversation")
    ax.set_ylabel("Reliability of the person's pattern", fontsize=8)
    ax.annotate("conversations", (33, 0.05), fontsize=7, color="#4A3F35", ha="right")
    ax.set_title(TITLES["figureA2_decision_study"], loc="left", fontweight="bold", fontsize=8, wrap=True)
    fig.subplots_adjust(left=0.17, right=0.93, bottom=0.17, top=0.84)
    return fig
def figureA3(src):
    if not (src / "exp2_curves.csv").exists():
        return None
    own = curve_table(read(src / "exp2_curves.csv"), "self_match", "candor")
    shuf = curve_table(read(src / "exp2_curves.csv"), "shuffled_order", "candor")
    fig, axes = plt.subplots(4, 4, figsize=(6.3, 6.0), sharex=True, sharey=True, squeeze=False)
    for ax, ft in zip(axes.ravel(), se.CANDOR_FEATURES):
        ax.set_title(FEATURE_LABEL[ft], fontsize=7, loc="left")
        if ft in shuf:
            ax.plot(shuf[ft][0], shuf[ft][1], **{**STYLE["shuffled"], "linewidth": 1.2})
        if ft in own:
            ax.plot(own[ft][0], own[ft][1], **{**STYLE["own"], "linewidth": 1.5})
        ax.set_xlim(0, 33)
        ax.set_xticks([0, 15, 30])
        ax.tick_params(labelsize=6)
    fig.supxlabel(XLAB, fontsize=8)
    fig.supylabel(YLAB, fontsize=7)
    fig.suptitle(TITLES["figureA3_per_feature"], x=0.02, ha="left", fontweight="bold", fontsize=9)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.09, top=0.9, hspace=0.45, wspace=0.12)
    return fig
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "pilot_v2/main_pipeline"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    src = Path(a.src)
    out = Path(a.out or src / "figures")
    out.mkdir(parents=True, exist_ok=True)
    setup()
    made = [("figure1_minutes_curve", figure1(src)), ("figure2_how_we_measure", figure2()), ("figure3_by_family", figure3(src)), ("figure4_settings", figure4(src)),
            ("figureA1_practice", figureA1(src)), ("figureA2_decision_study", figureA2(src)), ("figureA3_per_feature", figureA3(src))]
    idx = []
    for name, fig in made:
        if fig is None:
            idx.append(dict(figure=name, status="source_missing"))
            continue
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        idx.append(dict(figure=name, status="written"))
    se.write_rows(out / "figures_index.csv", idx)
    print(f"figures_written={sum(r['status'] == 'written' for r in idx)} missing={sum(r['status'] != 'written' for r in idx)}")
if __name__ == "__main__":
    main()
