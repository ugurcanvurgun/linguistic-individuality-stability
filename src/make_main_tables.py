"""Main-study tables (FEAT-004): Tables 1 and 2 and the appendix tables, from the numbers-only experiment CSVs. No feature value is read here.
Usage   .venv/bin/python src/make_main_tables.py [--src DIR] [--out DIR] [--cohort-tables DIR]
        --src  = directory with the experiment CSVs (default pilot_v2/main_pipeline; the main run passes outputs/tables)
        --out  = directory for the tables (default = --src)
        Table 1 reads cohort_flow.csv and ladder_qualifying.csv (metadata counts) from --cohort-tables (default outputs/tables).
Table 1  corpus summary (counts per setting).                      table1_corpus_summary.csv
Table 2  the measuring stick (method section): share of the variation that is the person, the partner, the conversation and noise, by feature family
         and setting (strangers: four parts; host with a guest, host alone: person, conversation, noise). Every feature of the family is listed in
         table2_features.csv; the author decision of 29 Nov 2026 keeps the you rate and the adverb rate as specified: they stay in their family and
         carry h1_low_contrast_flag = 1 (configs main.h1_low_contrast).   table2_variance_shares.csv, table2_features.csv
Appendix tables (one file each, numbers and fixed labels only): a1_ladder_qualification, a2_bins_after_minute_33, a3_exp1_per_feature_1000_words,
         a4_exp2_per_feature, a5_sensitivities, a6_host_description, a7_exp3_difference, a8_within_host, a9_decision_study, a10_practice,
         a11_spread_by_bin, a12_h1_groups.
A table whose source file is missing is skipped and listed in tables_index.csv (rows: table, source, rows, status).
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import study_exps as se  # noqa: E402
se.LABELS |= {"strangers", "host_with_a_guest", "host_alone", "pilot_shows_excluded", "categories", "categories_qualifying", "hosts_qualifying", "hosts_qualifying_solo",
              "hosts_qualifying_guest", "person_calls", "calls", "people_2plus", "people_3plus", "hosts", "episodes", "shows", "both"}      # fixed vocabulary of these tables
se.LABELS |= {"sporc_cohort", "candor_cohort"} | {"step_" + s for s in ("episodes_in_corpus", "with_diarized_turns", "known_pub_date_in_window", "english_declared", "not_duplicate",
              "not_trailer_or_ad", "not_scripted_category", "with_host_name", "exactly_one_host_name", "host_words_at_least_min")}   # fixed level and step labels of cohort_flow.csv (src/main_cohort.py)
FAMILY_ORDER = ["disfluency", "speech_rate", "interaction", "function_words", "part_of_speech", "lexical_sophistication"]
SETTINGS = [("candor", "all", "strangers"), ("sporc", "guest", "host_with_a_guest"), ("sporc", "solo", "host_alone")]
COPY = [  # table, source file, sort keys
    ("a1_ladder_qualification", "ladder_qualifying.csv", "cohort"),
    ("a2_bins_after_minute_33", "exp2_appendix_bins_after_33.csv", None),
    ("a3_exp1_per_feature_1000_words", "exp1_trait_state_words1000.csv", None),
    ("a4_exp2_per_feature", "exp2_summary.csv", None),
    ("a5_sensitivities", "exp2_sensitivity_summary.csv", None),
    ("a6_host_description", "exp3_host_description.csv", None),
    ("a7_exp3_difference", "exp3_difference.csv", None),
    ("a8_within_host", "exp3_within_host_summary.csv", None),
    ("a9_decision_study", "exp5_how_much.csv", None),
    ("a10_practice", "exp4_practice.csv", None),
    ("a11_spread_by_bin", "exp2_spread_by_bin.csv", None),
    ("a12_h1_groups", "exp1_h1_features.csv", None),
]
def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
def num(v):
    return float(v) if v not in ("", None) else float("nan")
def table1(flow_rows):
    """Corpus summary: the cohort counts of the metadata-only step, as setting / quantity / count."""
    out = []
    for r in flow_rows:
        if r["level"] in ("sporc_cohort", "candor_cohort"):
            out.append(dict(corpus="candor" if r["level"] == "candor_cohort" else "sporc", quantity=r["step"], count=int(float(r["count"]))))
    return out
def table2(exp1, low_flag):
    """(family rows, feature rows). Family rows: mean, min and max share of each part over the features of the family, per setting."""
    fam_rows, feat_rows = [], []
    for corpus, subset, setting in SETTINGS:
        sel = [r for r in exp1 if r["corpus"] == corpus and r["subset"] == subset]
        for r in sorted(sel, key=lambda r: (FAMILY_ORDER.index(se.FAMILY[r["feature"]]), r["feature"])):
            feat_rows.append(dict(setting=setting, family=se.FAMILY[r["feature"]], feature=r["feature"], h1_low_contrast_flag=int(r["feature"] in low_flag),
                                  person_share=num(r["person_share"]), person_share_lo=num(r["person_share_lo"]), person_share_hi=num(r["person_share_hi"]),
                                  partner_share=num(r.get("partner_share")), conversation_share=num(r["conversation_share"]), noise_share=num(r["window_share"]),
                                  people=int(float(r["people"])), windows=int(float(r["windows"]))))
        for fam in FAMILY_ORDER:
            rows = [r for r in feat_rows if r["setting"] == setting and r["family"] == fam]
            if not rows:
                continue
            row = dict(setting=setting, family=fam, features=len(rows), h1_low_contrast_features=sum(r["h1_low_contrast_flag"] for r in rows))
            for part in ("person", "partner", "conversation", "noise"):
                v = np.array([r[f"{part}_share"] for r in rows])
                row[f"{part}_share_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            v = np.array([r["person_share"] for r in rows])
            row["person_share_min"], row["person_share_max"] = float(np.min(v)), float(np.max(v))
            fam_rows.append(row)
    return fam_rows, feat_rows
def write(path, rows):
    se.write_rows(Path(path), rows)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "pilot_v2/main_pipeline"))
    ap.add_argument("--out")
    ap.add_argument("--cohort-tables", default=str(ROOT / "outputs/tables"))
    a = ap.parse_args(argv)
    src, out, coh = Path(a.src), Path(a.out or a.src), Path(a.cohort_tables)
    out.mkdir(parents=True, exist_ok=True)
    low = tuple(yaml.safe_load((ROOT / "configs/study.yaml").read_text())["main"].get("h1_low_contrast", ()))
    index = []
    def done(name, source, rows, status="written"):
        index.append(dict(table=name, source=source, rows=len(rows), status=status))
    if (coh / "cohort_flow.csv").exists():
        t1 = table1(read(coh / "cohort_flow.csv"))
        write(out / "table1_corpus_summary.csv", t1)
        done("table1_corpus_summary", "cohort_flow.csv", t1)
    else:
        done("table1_corpus_summary", "cohort_flow.csv", [], "source_missing")
    if (src / "exp1_trait_state.csv").exists():
        fam, feat = table2(read(src / "exp1_trait_state.csv"), low)
        write(out / "table2_variance_shares.csv", fam)
        write(out / "table2_features.csv", feat)
        done("table2_variance_shares", "exp1_trait_state.csv", fam)
        done("table2_features", "exp1_trait_state.csv", feat)
    else:
        done("table2_variance_shares", "exp1_trait_state.csv", [], "source_missing")
    for name, fn, _ in COPY:
        p = (coh if fn == "ladder_qualifying.csv" else src) / fn
        if not p.exists():
            done(name, fn, [], "source_missing")
            continue
        rows = read(p)
        write(out / f"{name}.csv", rows)
        done(name, fn, rows)
    write(out / "tables_index.csv", index)
    bad = se.check_numbers_only([out / f"{r['table']}.csv" for r in index if r["status"] == "written"])
    print(f"tables_written={sum(r['status'] == 'written' for r in index)} missing={sum(r['status'] != 'written' for r in index)} cells={bad[0]} non_numeric_cells={bad[1]}")
    return 0 if bad[1] == 0 else 1
if __name__ == "__main__":
    sys.exit(main())
