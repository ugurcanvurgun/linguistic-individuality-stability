import csv
import re
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import study_exps as se
import make_main_tables as mt
import make_main_figures as mf
import main_manifest as mm
REHEARSAL = ROOT / "pilot_v2/main_pipeline"
needs_rehearsal = pytest.mark.skipif(not (REHEARSAL / "exp2_curves.csv").exists(), reason="pilot rehearsal outputs not written yet")
def write(path, rows):
    se.write_rows(path, rows)
def invented_outputs(d):
    """Invented values on the real layout of the output files (never results): curves rise to a plateau, shuffled order is flat."""
    d.mkdir(parents=True, exist_ok=True)
    curves, summary = [], []
    for corpus, subset, feats, bins in (("candor", "all", se.CANDOR_FEATURES, 11), ("sporc", "solo", se.SPORC_FEATURES, 11), ("sporc", "guest", se.SPORC_FEATURES, 11)):
        for j, ft in enumerate(feats):
            for kind in ("self_match", "convergence", "shuffled_order") if corpus == "candor" else ("self_match", "shuffled_order"):
                for b in range(bins):
                    v = {"self_match": 0.1 + 0.4 * (1 - np.exp(-b / 3.0)) + 0.01 * j, "convergence": 0.05 + 0.01 * b, "shuffled_order": 0.1}[kind]
                    curves.append(dict(corpus=corpus, subset=subset, feature=ft, variant="main", curve=kind, bin=b, minute_start=3.0 * b, stretch_position=float("nan"),
                                       label="first_stretch" if b == 0 else "", people=100 - b, windows=500, coefficient=v, se=0.02))
            summary.append(dict(corpus=corpus, subset=subset, feature=ft, variant="main", curve="self_match", people=100, bins=bins, windows=900, plateau_bin=4,
                                rise=0.3, rise_lo=0.2, rise_hi=0.4, p_shuffle=0.01, detected=True))
    write(d / "exp2_curves.csv", [c for c in curves if c["corpus"] == "candor"])
    write(d / "exp3_candor_aligned_curves.csv", [dict(c, variant="aligned", bin=c["bin"] + 1, minute_start=c["minute_start"] + 3.0, label="") for c in curves
                                                if c["corpus"] == "candor" and c["curve"] == "self_match" and c["bin"] < 10])
    write(d / "exp3_curves.csv", [c for c in curves if c["corpus"] == "sporc"])
    write(d / "exp2_summary.csv", [s for s in summary if s["corpus"] == "candor"])
    write(d / "exp4_practice.csv", [dict(feature=ft, calls=900, early_selfmatch_coef=0.2 + 0.01 * j, early_selfmatch_x_convnum=0.02, early_selfmatch_x_convnum_se=0.01)
                                     for j, ft in enumerate(se.CANDOR_FEATURES)])
    write(d / "exp5_how_much.csv", [dict(row_type="median_over_features", feature="", conversations=k, minutes=m, words=m * 150.0, reliability=1 - 1 / (1 + 0.2 * k * m),
                                         people=float("nan")) for k in range(1, 6) for m in range(3, 34, 3)])
    exp1 = []
    for corpus, subset, feats in (("candor", "all", se.CANDOR_FEATURES), ("sporc", "all", se.SPORC_FEATURES), ("sporc", "solo", se.SPORC_FEATURES), ("sporc", "guest", se.SPORC_FEATURES)):
        for j, ft in enumerate(feats):
            row = dict(corpus=corpus, subset=subset, feature=ft, window_words=500, people=400, sessions=900, windows=4000, person_share=0.3 + 0.01 * j,
                       person_share_lo=0.25, person_share_hi=0.4, conversation_share=0.2, window_share=0.5 - 0.01 * j - (0.1 if corpus == "candor" else 0.0))
            if corpus == "candor":
                row["partner_share"] = 0.1
            exp1.append(row)
    write(d / "exp1_trait_state.csv", exp1)
    return d
def all_text(fig):
    out = [fig._suptitle.get_text()] if fig._suptitle is not None else []
    for ax in fig.axes:
        out += [ax.get_title(), ax.get_title(loc="left"), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts] + [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    out += [t.get_text() for t in fig.texts]
    return [t for t in out if t]
def line_kinds(fig):
    kinds = set()
    for ax in fig.axes:
        for ln in ax.lines:
            kinds.add((ln.get_color().lower(), str(ln.get_linestyle())))
    return kinds
@pytest.fixture(scope="module")
def figs(tmp_path_factory):
    d = invented_outputs(tmp_path_factory.mktemp("out"))
    mf.setup()
    return d, {"figure1_minutes_curve": mf.figure1(d), "figure2_how_we_measure": mf.figure2(), "figure3_by_family": mf.figure3(d), "figure4_settings": mf.figure4(d),
               "figureA1_practice": mf.figureA1(d), "figureA2_decision_study": mf.figureA2(d), "figureA3_per_feature": mf.figureA3(d)}
def test_figure1_uses_the_three_encodings_by_measure(figs):
    # warm palette (author decision 30 Nov 2026; docs/figures/palette.py, style guide rule 6)
    kinds = line_kinds(figs[1]["figure1_minutes_curve"])
    assert ("#8c2c14", "-") in kinds                                   # own pattern: brick red solid
    assert any(c == "#e3a72f" and s != "-" for c, s in kinds)          # partner: amber, dashed
    assert ("#8c7e70", ":") in kinds                                   # shuffled order: warm grey dotted
    assert {c for c, _ in kinds} <= {"#8c2c14", "#e3a72f", "#8c7e70", "#ddd3c8"}      # no other colour
def test_small_multiples_use_own_colour_and_light_lines_only(figs):
    for name in ("figure3_by_family", "figure4_settings", "figureA1_practice"):
        assert {c for c, _ in line_kinds(figs[1][name])} <= {"#8c2c14", "#ddd3c8"}, name
    assert {c for c, _ in line_kinds(figs[1]["figureA3_per_feature"])} <= {"#8c2c14", "#8c7e70"}
    assert not any(c in ("#e3a72f",) for c, _ in line_kinds(figs[1]["figure3_by_family"]))        # settings and families are panels, not hues
def test_finding_titles_keep_xxx_until_results(figs):
    for name, t in mf.TITLES.items():
        if name != "figure2_how_we_measure":
            assert "XXX" in t, name
    for name, fig in figs[1].items():
        title = (fig._suptitle.get_text() if fig._suptitle is not None else fig.axes[0].get_title(loc="left"))
        assert title == mf.TITLES[name]
        assert not re.search(r"\d", title.replace("XXX", "")), name         # no number is ever written into a title by the generator
def test_labels_hold_no_corpus_names_feature_codes_or_category_names(figs):
    banned = {"candor", "sporc", "podcast", "spotify", "k01"} | {f.lower() for f in se.CANDOR_FEATURES}
    for name, fig in figs[1].items():
        text = " ".join(all_text(fig)).lower()
        for b in banned:
            assert b not in text, (name, b)
        assert "_" not in text, name
        assert not re.search(r"\bk\d\d\b", text), name
def test_no_legend_boxes_and_arial_or_helvetica_first(figs):
    for name, fig in figs[1].items():
        assert all(ax.get_legend() is None for ax in fig.axes), name
    assert mf.plt.rcParams["font.sans-serif"][:2] == ["Arial", "Helvetica"]
def test_figure1_labels_first_stretch_with_people_and_x_axis_stops_at_33(figs):
    ax = figs[1]["figure1_minutes_curve"].axes[0]
    assert any("first stretch (100 people)" in t.get_text() for t in ax.texts)
    assert ax.get_xlim() == (0, 33)
    assert {"own pattern", "partner", "shuffled order"} <= {t.get_text() for t in ax.texts}
def test_tables_are_numbers_only_and_list_all_features_with_the_two_marked(tmp_path):
    d = invented_outputs(tmp_path / "o")
    cohort = tmp_path / "c"
    cohort.mkdir()
    write(cohort / "cohort_flow.csv", [dict(level="sporc_cohort", step="hosts", count=1860), dict(level="candor_cohort", step="person_calls", count=2247),
                                       dict(level="sporc", step="step_episodes_in_corpus", count=5)])
    write(cohort / "ladder_qualifying.csv", [dict(category_key="K01", solo_hosts=259, guest_hosts=218, both_hosts=7, hosts=470, qualifies=1)])
    assert mt.main(["--src", str(d), "--out", str(d), "--cohort-tables", str(cohort)]) == 0
    feat = list(csv.DictReader(open(d / "table2_features.csv")))
    strangers = [r for r in feat if r["setting"] == "strangers"]
    assert len(strangers) == 16 and sum(int(r["h1_low_contrast_flag"]) for r in strangers) == 2
    assert {r["feature"] for r in strangers if r["h1_low_contrast_flag"] == "1"} == {"you_rate", "adverb_rate"}
    assert len([r for r in feat if r["setting"] == "host_alone"]) == 12
    fam = list(csv.DictReader(open(d / "table2_variance_shares.csv")))
    assert {r["family"] for r in fam if r["setting"] == "strangers"} == set(se.FAMILY.values())
    t1 = list(csv.DictReader(open(d / "table1_corpus_summary.csv")))
    assert len(t1) == 2 and all(r["count"].isdigit() for r in t1)
    cells, bad = se.check_numbers_only([p for p in d.glob("*.csv") if not p.name.endswith("_index.csv")])
    assert cells > 0 and bad == 0
def test_numbers_only_check_rejects_a_text_cell(tmp_path):
    write(tmp_path / "x.csv", [dict(feature="i_rate", note="some words that are not a label")])
    assert mm.check(tmp_path) == 1
@needs_rehearsal
def test_generators_run_on_the_pilot_rehearsal_outputs(tmp_path):
    mf.main(["--src", str(REHEARSAL), "--out", str(tmp_path)])
    assert (tmp_path / "figure1_minutes_curve.png").exists() and (tmp_path / "figure2_how_we_measure.png").exists()
    assert mt.main(["--src", str(REHEARSAL), "--out", str(tmp_path)]) == 0
