"""Follow-up E, one more number (added after the main results): is a person's profile over the six feature families the same in two calls?
Call level = mean of the call's 500-word stretch values (as followup_e.py). Each feature is standardised over all call levels of the
cohort (0 = the average call); a family score is the mean of its features' scores (CANDOR: 16 features, 6 families), so a call has a
profile of 6 numbers. For people with 2+ calls and a value for every feature: the correlation across the 6 families between the profiles of
the person's earliest two calls, and between the person's first call and the second call of one randomly drawn other person
(seed SeedSequence([20261251, 78])). Only the two means and their counts are written (no per-person values). Writes
outputs/tables/followups/followup_E_profile_similarity.csv. Usage: python src/followup_e_profiles.py"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study_exps as S  # noqa: E402
import followup_c as fc  # noqa: E402
import followup_e as fe  # noqa: E402
OUT = HERE.parent / "outputs" / "tables" / "followups" / "followup_E_profile_similarity.csv"
FAMILIES = ["speech_rate", "disfluency", "interaction", "lexical_sophistication", "part_of_speech", "function_words"]

def main():
    feats = S.CANDOR_FEATURES
    D = fe.call_levels(fe.ROOT / "data/derived/main_candor_windows.parquet", "person", "conv", feats)
    L, pid = D["L"], D["pid"]
    ok = ~np.isnan(L).any(axis=1)
    z = (L - np.nanmean(L[ok], axis=0)) / np.nanstd(L[ok], axis=0, ddof=1)
    fam = {f: [i for i, g in enumerate(feats) if S.FAMILY[g] == f] for f in FAMILIES}
    F = np.column_stack([z[:, fam[f]].mean(axis=1) for f in FAMILIES])
    calls = {}
    for i in np.where(ok)[0]:
        calls.setdefault(int(pid[i]), []).append(i)          # rows are ordered by person, day, call
    ps = [p for p, v in calls.items() if len(v) >= 2]
    same = [np.corrcoef(F[calls[p][0]], F[calls[p][1]])[0, 1] for p in ps]
    rng = np.random.default_rng(np.random.SeedSequence([fe.SEED_CONS, 78]))
    other = []
    for p in ps:
        q = ps[int(rng.integers(len(ps)))]
        while q == p:
            q = ps[int(rng.integers(len(ps)))]
        other.append(np.corrcoef(F[calls[p][0]], F[calls[q][1]])[0, 1])
    rows = [dict(comparison="same person, their first two calls", people=len(same), mean_profile_correlation=round(float(np.mean(same)), 4), label=fe.LABEL),
            dict(comparison="first call of one person, second call of another person", people=len(other), mean_profile_correlation=round(float(np.mean(other)), 4), label=fe.LABEL)]
    fc.write_csv(OUT, rows)
    print(rows)

if __name__ == "__main__":
    main()
