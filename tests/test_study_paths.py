import sys
import zipfile
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import study_paths as sp  # noqa: E402


def _zip(path, names=("c1--recognizer--x.json",)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, "{}")
    return path


def test_one_archive_is_found_by_the_default_glob(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDY1_CANDOR_RAW_ZIP", raising=False)
    z = _zip(tmp_path / "data/candor/transcripts/provider_raw/out.zip")
    assert sp.candor_raw_zip(tmp_path) == z


def test_two_archives_are_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDY1_CANDOR_RAW_ZIP", raising=False)
    _zip(tmp_path / "data/candor/transcripts/a_raw/1.zip")
    _zip(tmp_path / "data/candor/transcripts/b_raw/2.zip")
    with pytest.raises(FileNotFoundError):
        sp.candor_raw_zip(tmp_path)


def test_environment_variable_wins(tmp_path, monkeypatch):
    _zip(tmp_path / "data/candor/transcripts/a_raw/1.zip")
    other = _zip(tmp_path / "elsewhere.zip")
    monkeypatch.setenv("STUDY1_CANDOR_RAW_ZIP", str(other))
    assert sp.candor_raw_zip(tmp_path) == other


def test_member_is_found_by_conversation_prefix(tmp_path):
    z = zipfile.ZipFile(_zip(tmp_path / "a.zip", ("dir/c1--rec--Jan.json", "dir/c10--rec--Jan.json")))
    assert sp.candor_raw_member(z, "c1") == "dir/c1--rec--Jan.json"
    with pytest.raises(KeyError):
        sp.candor_raw_member(z, "c2")


def test_w15_dir_default_and_override(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDY1_W15_DIR", raising=False)
    assert sp.w15_dir(tmp_path) == tmp_path / "data/w15"
    monkeypatch.setenv("STUDY1_W15_DIR", str(tmp_path / "x"))
    assert sp.w15_dir(tmp_path) == tmp_path / "x"


def test_worker_override_is_capped_by_cpu_count(monkeypatch):
    import par
    if not par.LINUX:
        pytest.skip("the override applies on Linux only")
    monkeypatch.setenv("STUDY1_MAX_WORKERS", "10000")
    assert 1 <= par.workers()[0] <= (par.os.cpu_count() or 8)
