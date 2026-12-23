"""Paths that depend on the machine or on the provider's file layout, kept in one place.

STUDY1_CANDOR_RAW_ZIP  explicit path of the provider's raw recognizer archive (overrides the glob)
STUDY1_W15_DIR         folder for the audio-audit working files (default data/w15 under the repository root)
STUDY1_TASKS_DIR       folder for task files of the optional audit step (default ~/study1_tasks)
configs/study.yaml key candor.raw_recognizer_glob: glob, relative to the repository root, that must match exactly one zip file.
"""
import os
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOB = "data/candor/transcripts/*_raw/*.zip"


def _config_glob(root: Path) -> str:
    cfg = root / "configs/study.yaml"
    if cfg.exists():
        m = re.search(r"^\s+raw_recognizer_glob:\s*\"?([^\"\n#]+?)\"?\s*(?:#.*)?$", cfg.read_text(), re.M)
        if m:
            return m.group(1).strip()
    return DEFAULT_GLOB


def candor_raw_zip(root: Path = ROOT) -> Path:
    env = os.environ.get("STUDY1_CANDOR_RAW_ZIP")
    if env:
        return Path(env)
    root = Path(root)
    pat = _config_glob(root)
    hits = sorted(root.glob(pat))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one raw recognizer archive matching {pat} under {root}, found {len(hits)}; "
                                "set STUDY1_CANDOR_RAW_ZIP to its path")
    return hits[0]


def open_candor_raw(root: Path = ROOT) -> zipfile.ZipFile:
    return zipfile.ZipFile(candor_raw_zip(root))


def candor_raw_member(z: zipfile.ZipFile, cid: str) -> str:
    """Name of the archive member for conversation cid: the first .json whose base name starts with '<cid>--'."""
    for name in z.namelist():
        base = name.split("/")[-1]
        if base.startswith(f"{cid}--") and base.endswith(".json"):
            return name
    raise KeyError(cid)


def w15_dir(root: Path = ROOT) -> Path:
    env = os.environ.get("STUDY1_W15_DIR")
    return Path(env) if env else Path(root) / "data/w15"


def tasks_dir() -> Path:
    env = os.environ.get("STUDY1_TASKS_DIR")
    return Path(env) if env else Path.home() / "study1_tasks"
