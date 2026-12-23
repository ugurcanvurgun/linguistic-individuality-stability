"""Follow-up W11a (research plan 16m part a, run as 17an): one by-feature and by-family table from the stored W4 results (after the 17al fix),
with M2p intervals for first slope, later level, C and ratio, and M2b beside them for C and the ratio. No fit.

Usage: python src/followup_w11a.py"""
import csv, glob, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followup_g as g  # noqa: E402

T = ROOT / "outputs/tables/followups"
FIG = ROOT / "outputs/figures/followups"
W4 = ROOT / "data/derived/followup_w4"
SERIES = {"G0": 0, "G4": 1, "P0": 2, "P1": 3}
LABEL = {"G0": "clock bins", "G4": "clock bins, topic-adjusted", "P0": "stretch order", "P1": "stretch order, balanced panel"}
TOL = 1e-6


def read(p):
    return list(csv.DictReader(open(p)))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def draws(s):
    files = sorted(glob.glob(str(W4 / f"w4_s{s}_r*.npz")))
    B = np.concatenate([np.load(f)["beta"] for f in files])
    if B.shape[0] != 1000:
        sys.exit(f"series {s}: {B.shape[0]} draws, expected 1000")
    return B                                         # [R, 16, bins]


def basic(est, d):
    lo, hi = g.pct(d)
    return (2 * est - hi, 2 * est - lo) if np.isfinite(lo) else (np.nan, np.nan)


def contains0(lo, hi):
    return bool(np.isfinite(lo) and lo <= 0 <= hi)


def main():
    rc = read(T / "followup_W4_ratio_contrast.csv")
    se = read(T / "followup_W4_series.csv")
    topic = [m for m in json.load(open(T / "followups_manifest.json")) if m.get("step") == "12d topic control"][0]["explained_variance_total"]
    rows, bad = [], []
    for sname, s in SERIES.items():
        B = draws(s)
        stored = {(r["row_type"], r["name"]): r for r in rc if r["series"] == sname}
        first_iv = {(r["row_type"], r["name"]): r for r in se if r["series"] == sname and r["curve"] == "self_match" and r["bin"] == "0"}
        point = {}
        for r in se:
            if r["series"] == sname and r["curve"] == "self_match":
                point.setdefault((r["row_type"], r["name"]), {})[int(r["bin"])] = float(r["coefficient"])
        feats = g.FEATURES
        for rt, name, idx in g.row_defs(feats):
            st = stored[(rt, name)]
            b = B[:, idx, :].mean(axis=1)
            first_d, later_d = b[:, 0], b[:, 1:].mean(axis=1)
            C_d, ratio_d = later_d - first_d, first_d / later_d
            pt = point[(rt, name)]
            first_p = pt[0]
            later_p = float(np.mean([pt[k] for k in sorted(pt) if k >= 1]))
            C_p = fnum(st["contrast_C"])
            defined = st["ratio_defined"] == "True"
            ratio_p = fnum(st["ratio"])
            # validation against the stored W4 tables (17an point 4)
            checks = [("beta_first", first_p, fnum(st["beta_first"])), ("later_level", later_p, fnum(st["later_level"])),
                      ("C", later_p - first_p, C_p),
                      ("C_lo", g.pct(C_d)[0], fnum(st["C_lo"])), ("C_hi", g.pct(C_d)[1], fnum(st["C_hi"])),
                      ("first_lo", g.pct(first_d)[0], fnum(first_iv[(rt, name)]["lo"])), ("first_hi", g.pct(first_d)[1], fnum(first_iv[(rt, name)]["hi"]))]
            if defined:
                checks += [("ratio_lo", g.pct(ratio_d)[0], fnum(st["ratio_lo"])), ("ratio_hi", g.pct(ratio_d)[1], fnum(st["ratio_hi"]))]
            for k, a, b_ in checks:
                if not (abs(a - b_) <= TOL):
                    bad.append((sname, rt, name, k, a, b_))
            clo, chi = fnum(st["C_lo"]), fnum(st["C_hi"])
            cblo, cbhi = basic(C_p, C_d)
            rblo, rbhi = basic(ratio_p, ratio_d) if defined else (np.nan, np.nan)
            llo, lhi = g.pct(later_d)
            rows.append(dict(series=sname, series_label=LABEL[sname], row_type=rt, name=name, n_features=len(idx),
                             first=first_p, first_lo=fnum(first_iv[(rt, name)]["lo"]), first_hi=fnum(first_iv[(rt, name)]["hi"]),
                             later=later_p, later_lo=llo, later_hi=lhi,
                             C=C_p, C_lo_M2p=clo, C_hi_M2p=chi, C_lo_M2b=cblo, C_hi_M2b=cbhi,
                             ratio=ratio_p, ratio_lo_M2p=fnum(st["ratio_lo"]), ratio_hi_M2p=fnum(st["ratio_hi"]), ratio_lo_M2b=rblo, ratio_hi_M2b=rbhi,
                             C_p_shuffle=fnum(st["C_p_shuffle"]), C_p_corrected=fnum(st["C_p_corrected"]),
                             buildup_claimed=st["buildup_claimed"] == "True", ratio_lo_at_least_0_90=st["ratio_lo_at_least_0_90"] == "True",
                             depends_on_interval=contains0(clo, chi) != contains0(cblo, cbhi)))
    n_checks = len(rows) * 7 + sum(1 for r in rows if np.isfinite(r["ratio_lo_M2p"])) * 2
    print(f"validation: {n_checks - len(bad)}/{n_checks} recomputed values equal the stored W4 tables to {TOL}")
    if bad:
        for x in bad[:20]:
            print("  differs", x)
        sys.exit("W11a validation failed (17an point 4): nothing is written")
    with open(T / "followup_W11a_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_md(rows, topic)
    figure(rows)
    dep = [(r["series"], r["name"]) for r in rows if r["depends_on_interval"]]
    print(f"rows {len(rows)}; C depends on the interval method in {len(dep)}: {dep}")


def iv(lo, hi):
    return "" if not np.isfinite(lo) else f"[{lo:.3f}, {hi:.3f}]"


def write_md(rows, topic):
    out = ["# Per-feature and per-family results (W11a)", "",
           "All 16 features and 6 families, no row selection. Intervals: M2p (model-based re-draws, percentile), with the basic interval M2b beside it for C and the ratio. "
           f"Topic-adjusted: adjusted for ten embedding components ({topic * 100:.1f}% of embedding variance; `followups_manifest.json`). "
           "Families with one member (lexical sophistication, speech rate, interaction) repeat that feature's row; their corrected p differs because it is corrected over 6 families, not 16 features. "
           "p: one-sided shuffle p of C, corrected for the number of rows of its kind. * = C's lower end is above 0 under one interval method and not the other.", ""]
    for s in SERIES:
        out += [f"## {LABEL[s]}", "",
                "| row | first slope | later level | C | C (M2b) | ratio | ratio (M2b) | p corr. | build-up |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["series"] == s):
            nm = {"mean_over_features": "**16-feature mean**", "family": f"*{r['name']}*"}.get(r["row_type"], r["name"])
            rat = "" if not np.isfinite(r["ratio"]) else f"{r['ratio']:.3f} {iv(r['ratio_lo_M2p'], r['ratio_hi_M2p'])}"
            out.append(f"| {nm} | {r['first']:.3f} {iv(r['first_lo'], r['first_hi'])} | {r['later']:.3f} {iv(r['later_lo'], r['later_hi'])} | "
                       f"{r['C']:.3f} {iv(r['C_lo_M2p'], r['C_hi_M2p'])}{' *' if r['depends_on_interval'] else ''} | {iv(r['C_lo_M2b'], r['C_hi_M2b'])} | "
                       f"{rat} | {iv(r['ratio_lo_M2b'], r['ratio_hi_M2b'])} | {r['C_p_corrected']:.3f} | {'yes' if r['buildup_claimed'] else 'no'} |")
        out.append("")
    (T / "followup_W11a_table.md").write_text("\n".join(out))


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [(r["row_type"], r["name"]) for r in rows if r["series"] == "G0"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 8.5), sharey=True, sharex=True)
    y = np.arange(len(order))[::-1]
    for ax, s in zip(axes, SERIES):
        R = {(r["row_type"], r["name"]): r for r in rows if r["series"] == s}
        for yi, k in zip(y, order):
            r = R[k]
            col = "#1f4e79" if r["row_type"] != "feature" else "#555555"
            ax.plot([r["C_lo_M2p"], r["C_hi_M2p"]], [yi + 0.12] * 2, color=col, lw=2)
            ax.plot([r["C_lo_M2b"], r["C_hi_M2b"]], [yi - 0.12] * 2, color="#c0504d", lw=1.2)
            ax.plot(r["C"], yi, "o", color=col, ms=4 if r["row_type"] == "feature" else 6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(LABEL[s], fontsize=10, loc="left")
        ax.set_xlabel("later level minus first slope (C)")
        ax.grid(axis="x", alpha=0.3)
    labels = [{"mean_over_features": "16-feature mean", "family": n.replace("_", " ").upper()}.get(t, n) for t, n in order]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    npos = {s: sum(1 for r in rows if r["series"] == s and r["row_type"] == "feature" and r["C"] > 0) for s in SERIES}
    fig.suptitle(f"C is above 0 for {npos['P0']} of 16 features in stretch order and {npos['G0']} of 16 in clock bins;\n"
                 "filler and assent rates go the other way (their first stretch matches the person's pattern more closely)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#1f4e79", lw=2), Line2D([], [], color="#c0504d", lw=1.2)],
               ["M2p interval (headline)", "M2b interval (check)"], loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "followup_W11a_by_feature.png", dpi=200)


if __name__ == "__main__":
    main()
