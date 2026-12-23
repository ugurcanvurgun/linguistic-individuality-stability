"""The demo runs on the committed synthetic sample data, from window features to model fits, a table and a figure (a small slice: 3 features, 5 draws)."""
import csv
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def test_demo_runs_end_to_end_on_the_sample_data(tmp_path):
    out = tmp_path / "demo"
    r = subprocess.run([sys.executable, str(ROOT / "src/run_demo.py"), "--out", str(out), "--draws", "5", "--features", "i_rate,you_rate,filler_rate"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "NOT the paper's" in r.stdout
    assert (out / "NOT_THE_PAPERS_NUMBERS.txt").exists() and (out / "tables/NOT_THE_PAPERS_NUMBERS.txt").exists()
    rows = list(csv.DictReader(open(out / "tables/table2_variance_shares.csv")))
    assert {r_["setting"] for r_ in rows} >= {"strangers", "host_alone", "host_with_a_guest"}
    assert (out / "figures/figure1_minutes_curve.png").stat().st_size > 10_000
    curves = list(csv.DictReader(open(out / "tables/exp2_summary.csv")))
    assert {c["feature"] for c in curves} == {"i_rate", "you_rate", "filler_rate"}
def test_sample_data_has_the_documented_files_and_no_real_ids():
    s = ROOT / "sample_data"
    for f in ("candor/surveys/survey.parquet", "candor/annotations/qualitative_review/review.csv", "candor/transcripts/transcript_natural_turn.parquet",
              "candor/transcripts/synthetic_raw/synthetic_raw_recognizer.zip", "sporc/metadata/episode_catalog.parquet", "sporc/metadata/episode_metrics.parquet",
              "sporc/metadata/host_episode_index.parquet", "sporc/metadata/podcast_catalog.parquet"):
        assert (s / f).exists(), f
    import polars as pl
    surv = pl.read_parquet(s / "candor/surveys/survey.parquet")
    assert surv["user_id"].str.starts_with("user_").all() and surv["conversation_id"].str.starts_with("conv_").all()
    per = surv.group_by("user_id").agg(pl.col("conversation_id").n_unique().alias("n"))
    assert per.height >= 30 and per["n"].min() >= 3
