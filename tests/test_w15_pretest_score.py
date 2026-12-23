"""The filler reference of the W15 pre-test is chosen among the systems that run on CANDOR, even when another system has a lower error."""
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import followup_w15_pretest as m  # noqa: E402

REFS = [f"um i think uh we don't go {w} home now because it is late and we are tired" for w in ("back", "right", "soon", "there", "early", "again")]


def _write(work, system, texts):
    (work / "hyp").mkdir(exist_ok=True)
    with open(work / "hyp" / f"{system}.jsonl", "w") as fh:
        for i, t in enumerate(texts):
            fh.write(json.dumps(dict(unit=f"u{i}", text=t)) + "\n")


def test_filler_reference_is_the_best_filler_system_among_the_candor_systems(tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir(); out.mkdir()
    with open(work / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["unit", "reference"]); w.writeheader()
        w.writerows([dict(unit=f"u{i}", reference=r) for i, r in enumerate(REFS)])
    no_filler = [r.replace("um ", "").replace("uh ", "") for r in REFS]
    one_error = list(REFS); one_error[0] = one_error[0].replace("tired", "tried")
    _write(work, "W-default", no_filler)
    _write(work, "W-prompt", no_filler)
    _write(work, "C-verbatim", one_error)
    _write(work, "C-clean", no_filler)                 # lowest error and no fillers: must not become the reference
    monkeypatch.setattr(m, "WORK", work)
    monkeypatch.setattr(m, "OUT", out)
    m.score()
    rows = {r["system"]: r for r in csv.DictReader(open(out / "followup_W15_pretest.csv"))}
    assert set(rows) == {"W-default", "W-prompt", "C-verbatim", "C-clean"}      # no recognizer-output files for the fifth system here
    assert [s for s, r in rows.items() if r["filler_reference"] == "True"] == ["C-verbatim"]
    assert rows["C-clean"]["within_2_points_of_best_wer"] == "False"
    assert m.SYSTEMS == ["W-default", "W-prompt", "C-verbatim", "C-clean", "Cloud"]
    assert "cloud" not in " ".join(dir(m)).lower()

def _units(work):
    with open(work / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["unit", "reference"]); w.writeheader()
        w.writerows([dict(unit=f"u{i}", reference=r) for i, r in enumerate(REFS)])
def test_fifth_row_from_recognizer_output_files_leaves_the_other_rows_unchanged(tmp_path, monkeypatch):
    """Row 5 ("Cloud") is scored from word files in the documented format; rows 1 to 4 and the filler reference do not change."""
    out = tmp_path / "out"; out.mkdir()
    one_error = list(REFS); one_error[0] = one_error[0].replace("tired", "tried")
    no_filler = [r.replace("um ", "").replace("uh ", "") for r in REFS]
    results = {}
    for with_cloud in (False, True):
        work = tmp_path / f"work{with_cloud}"; work.mkdir(); _units(work)
        for name, texts in (("W-default", no_filler), ("W-prompt", no_filler), ("C-verbatim", one_error), ("C-clean", no_filler)):
            _write(work, name, texts)
        monkeypatch.setattr(m, "WORK", work); monkeypatch.setattr(m, "OUT", out)
        if with_cloud:
            rec = tmp_path / "recognizer"; rec.mkdir()
            for i, r in enumerate(REFS):          # a perfect recognizer; words given out of order to test the sorting by start time
                ws = [dict(word=w, start=0.3 * j, end=0.3 * j + 0.25) for j, w in enumerate(r.split())]
                (rec / f"u{i}.json").write_text(json.dumps(dict(unit=f"u{i}", words=ws[::-1])))
            m.import_words(rec)
        m.score()
        results[with_cloud] = {r["system"]: r for r in csv.DictReader(open(out / "followup_W15_pretest.csv"))}
    assert set(results[True]) == {"W-default", "W-prompt", "C-verbatim", "C-clean", "Cloud"}
    assert float(results[True]["Cloud"]["filler_f1"]) == 1.0 and float(results[True]["Cloud"]["nonfiller_wer"]) == 0.0
    for s in ("W-default", "W-prompt", "C-verbatim", "C-clean"):
        assert results[True][s] == {**results[False][s], "within_2_points_of_best_wer": results[True][s]["within_2_points_of_best_wer"]}
    assert [s for s, r in results[True].items() if r["filler_reference"] == "True"] == ["C-verbatim"]
    assert results[True]["Cloud"]["filler_reference"] == "False"
def test_recognizer_file_format_is_checked():
    import pytest
    with pytest.raises(ValueError):
        m.words_to_text(dict(words=[dict(word="um", start=2.0, end=1.0)]))
    with pytest.raises(ValueError):
        m.words_to_text(dict(words=[dict(word="", start=0, end=1)]))
