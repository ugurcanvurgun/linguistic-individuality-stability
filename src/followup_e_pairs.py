"""Follow-up E, picture data (added after the main results): for the Figure 1 scatter, one point per person.
x = the person's mean over their OTHER calls, y = one randomly chosen call (the same pairing as the consistency number in followup_e.py);
people with 2+ calls and a value for the feature. Anonymous numbers only (no person or call keys), everyday units, one random draw
(seed SeedSequence([20261251, 99, feature index])). Writes outputs/tables/followups/followup_E_call_pairs.csv.
Usage: python src/followup_e_pairs.py"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study_exps as S  # noqa: E402
import followup_c as fc  # noqa: E402
import followup_e as fe  # noqa: E402
FEATURES = ["speech_rate", "filler_rate", "assent_rate", "i_rate"]
OUT = HERE.parent / "outputs" / "tables" / "followups" / "followup_E_call_pairs.csv"

def main():
    feats = S.CANDOR_FEATURES
    D = fe.call_levels(fe.ROOT / "data/derived/main_candor_windows.parquet", "person", "conv", feats)
    rows = []
    for k, f in enumerate(FEATURES):
        y = D["L"][:, feats.index(f)]
        inv, yy, cnt = fe._groups(D["pid"], y)
        order = np.argsort(inv, kind="stable")
        yy = yy[order]
        starts = np.r_[0, np.cumsum(cnt)[:-1]]
        tot = np.add.reduceat(yy, starts)
        rng = np.random.default_rng(np.random.SeedSequence([fe.SEED_CONS, 99, k]))
        one = yy[starts + (rng.random(cnt.size) * cnt).astype(int)]
        other = (tot - one) / (cnt - 1)
        mult, unit = fe.unit_of(f)
        r = float(np.corrcoef(one, other)[0, 1])
        for a, b in zip(other * mult, one * mult):
            rows.append(dict(feature=f, unit=unit, other_calls_mean=round(float(a), 4), one_call=round(float(b), 4), label=fe.LABEL))
        print(f, "people", cnt.size, "r (this draw)", round(r, 3))
    fc.write_csv(OUT, rows)

if __name__ == "__main__":
    main()
