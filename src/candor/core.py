"""Pure helpers for the CANDOR usability pilot (fixed rules: the functions below and their docstrings)."""
from __future__ import annotations

import os
import re
import secrets
from statistics import median

import numpy as np

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
FILLER_RE = re.compile(r"^(um+|uh+|uhm+)$")
MARK_RE = re.compile(r"<<|>>")

MIN_OWN_WORDS = 900
MIN_CONVS = 5
LONG_TURN_FLOOR_S = 60.0
LONG_TURN_MULT = 5.0
MIN_MAIN_TURNS = 3
END_SLACK_S = 60.0
COHORT_SEED = 20261201
COHORT_SIZE = 50

PLACEHOLDERS = {
    "PERSON": "[PERSON]", "GPE": "[GPE]", "LOC": "[LOC]", "ORG": "[ORG]", "FAC": "[FAC]",
    "EMAIL": "[EMAIL]", "PHONE": "[PHONE]", "URL": "[URL]",
}
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|org|net|edu|gov|io)\b(?:/\S*)?", re.I)
PHONE_RE = re.compile(r"(?<![\w.])(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\w])")


def clean(text: str) -> str:
    return MARK_RE.sub("", text or "")


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(clean(text))


def count_own_and_fillers(text: str) -> tuple[int, int]:
    toks = tokens(text)
    return len(toks), sum(1 for t in toks if FILLER_RE.match(t.lower()))


def filler_rate(fillers: int, words: int) -> float:
    return 1000.0 * fillers / words if words else float("nan")


def usable_bounds(ts, te, last_stop):
    """Return (start_bound or None, end_bound or None) after the fixed usability checks."""
    ts = None if ts is None or (isinstance(ts, float) and np.isnan(ts)) else float(ts)
    te = None if te is None or (isinstance(te, float) and np.isnan(te)) else float(te)
    if ts is not None and ts < 0:
        ts = None
    if te is not None and te > last_stop + END_SLACK_S:
        te = None
    if ts is not None and te is not None and te <= ts:
        ts = te = None
    return ts, te


def trim_decision(turns, ts, te):
    """turns: list of (turn_id, start, stop) for main turns. Returns dict with dropped turn_ids,
    applies (both sides determinate), ann_start/ann_end usage flags."""
    if not turns:
        return dict(dropped=set(), applies=False, ann_start=False, ann_end=False)
    turns = sorted(turns, key=lambda t: t[0])
    last_stop = max(t[2] for t in turns)
    ts, te = usable_bounds(ts, te, last_stop)
    dropped: set = set()
    if ts is not None:
        dropped |= {t[0] for t in turns if t[1] < ts}
    if te is not None:
        dropped |= {t[0] for t in turns if t[1] >= te}
    evaluable = len(turns) >= MIN_MAIN_TURNS
    thr = max(LONG_TURN_FLOOR_S, LONG_TURN_MULT * median(t[2] - t[1] for t in turns))
    if ts is None and evaluable and (turns[0][2] - turns[0][1]) > thr:
        dropped.add(turns[0][0])
    if te is None and evaluable and (turns[-1][2] - turns[-1][1]) > thr:
        dropped.add(turns[-1][0])
    applies = (ts is not None or evaluable) and (te is not None or evaluable)
    return dict(dropped=dropped, applies=applies, ann_start=ts is not None, ann_end=te is not None)


def new_keys(ids, prefix: str, existing: dict | None = None) -> dict:
    """Random, unique keys for ids; existing mappings are kept."""
    out = dict(existing or {})
    used = set(out.values())
    for i in sorted(set(ids)):
        if i in out:
            continue
        while True:
            k = f"{prefix}{secrets.token_hex(5)}"
            if k not in used:
                used.add(k)
                out[i] = k
                break
    return out


def write_private(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)


def draw_cohort(eligible_keys, seed: int = COHORT_SEED, size: int = COHORT_SIZE) -> list[str]:
    keys = sorted(eligible_keys)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(keys), size=min(size, len(keys)), replace=False)
    return sorted(keys[i] for i in idx)


def _regex_spans(text: str):
    spans = []
    for label, rx in (("EMAIL", EMAIL_RE), ("URL", URL_RE), ("PHONE", PHONE_RE)):
        spans += [(m.start(), m.end(), label) for m in rx.finditer(text)]
    return spans


def redact(text: str, nlp=None, doc=None) -> tuple[str, dict]:
    """Replace emails, URLs, phones and NER spans with fixed placeholders. Returns (text, counts)."""
    text = clean(text)
    spans = _regex_spans(text)
    if doc is None and nlp is not None:
        doc = nlp(text)
    if doc is not None:
        spans += [(e.start_char, e.end_char, e.label_) for e in doc.ents if e.label_ in PLACEHOLDERS]
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    kept, end = [], -1
    for s in spans:
        if s[0] >= end:
            kept.append(s)
            end = s[1]
    counts: dict = {}
    for a, b, lab in reversed(kept):
        text = text[:a] + PLACEHOLDERS[lab] + text[b:]
        counts[lab] = counts.get(lab, 0) + 1
    return text, counts
