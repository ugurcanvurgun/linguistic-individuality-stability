"""W15 comparison (research plan 17c "Features and comparison", decision rules 1 to 5; 17at point 5; 17aw). Inputs: the audio step's numeric
table `<STUDY1_W15_DIR>/w15_features.csv` (ids and numbers only, copied by sha256) and the CANDOR side rebuilt here from the transcript.
Validation 1: the CANDOR windows rebuilt from the transcript reproduce the main table's text features to 1e-9. Validation 4 (applied to every window):
system word count within 0.5 to 2 times the CANDOR count. Validation 5: representativeness (standardized mean differences).
Seeds: SeedSequence([20270101, 115, 3, r]) for the 1,000 speaker re-draws (one draw per replicate shared by all features and systems).
Usage: STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_w15_compare.py"""
import csv, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "candor"))
import followup_g as g  # noqa: E402
import followup_w15_step2 as s2  # noqa: E402

import study_paths  # noqa: E402
W15 = study_paths.w15_dir(ROOT)
SYSTEMS = ["W-default", "W-prompt", "C-verbatim"]
KEY = ["words_per_span_second", "pronoun_rate", "filler_rate", "contraction_rate"]
TEXT = ["i_rate", "we_rate", "you_rate", "pronoun_rate", "preposition_rate", "auxiliary_rate", "negation_rate", "conjunction_rate", "noun_rate",
        "verb_rate", "adverb_rate", "log_word_freq", "filler_rate", "um_ratio"]
R_REPS = 1000


def icc1(v, spk):
    """One-way variance share with the speaker as random factor (ANOVA estimator, truncated at 0)."""
    ok = np.isfinite(v)
    v, spk = v[ok], spk[ok]
    u, inv = np.unique(spk, return_inverse=True)
    if u.size < 2:
        return np.nan
    n_i = np.bincount(inv); m_i = np.bincount(inv, v) / n_i
    N, a = v.size, u.size
    msb = (n_i * (m_i - v.mean()) ** 2).sum() / (a - 1)
    msw = ((v - m_i[inv]) ** 2).sum() / (N - a)
    n0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    vb = max(0.0, (msb - msw) / n0)
    return vb / (vb + msw) if vb + msw > 0 else np.nan


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    import e2e_features as ef
    import polars as pl
    km = list(csv.DictReader(open(ROOT / "data/private/candor_key_map.csv")))
    code_c = {r["corpus_id"]: r["key"] for r in km if r["kind"] == "conversation"}
    code_p = {r["corpus_id"]: r["key"] for r in km if r["kind"] == "person"}
    sel = list(csv.DictReader(open(W15 / "selection.csv")))
    M = g.load_master()
    feats = list(g.FEATURES)
    main_v = {}
    for r in M.select(["person", "conv", "pos"] + feats).iter_rows(named=True):
        main_v[(r["person"], r["conv"], int(r["pos"]))] = r
    # CANDOR side rebuilt from the transcript (Step 2 machinery)
    R = s2.rebuild({(r["conversation_id"], r["participant_id"]) for r in sel})
    cand, bad1 = {}, 0
    for r in sel:
        X = R[(r["conversation_id"], r["participant_id"])]
        ps = int(r["position"]); w = X["wins"][ps - 1]
        words = [x for x, _ in X["stream"][w["first"]:w["last"] + 1]]
        f = ef.window_features(words, 250)
        mv = main_v[(code_p[r["participant_id"]], code_c[r["conversation_id"]], ps)]
        for k in TEXT:
            a, b = f[k]["value"], mv[k]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                bad1 += 1
        span = float(r["end_s"]) - float(r["start_s"])
        key = f"{r['conversation_id']}_{r['participant_id']}_{r['position']}"
        cand[key] = dict({k: mv[k] for k in feats}, words=250, words_per_span_second=250 / span,
                         contraction_rate=100.0 * sum(1 for x in words if x[2]) / 250, speaker=code_p[r["participant_id"]],
                         side=(code_p[r["participant_id"]], code_c[r["conversation_id"]]), first=(ps == 1))
    print(f"validation 1: {bad1} text-feature mismatches over {len(sel)} windows x {len(TEXT)} features")
    if bad1:
        sys.exit("validation 1 failed (17c): stop")
    sysv = {}
    for r in csv.DictReader(open(W15 / "w15_features.csv")):
        sysv[(r["system"], r["window"])] = {k: (float(v) if v not in ("", "None") else np.nan) for k, v in r.items() if k not in ("system", "window")}
    keys = sorted(cand)
    spk = np.array([cand[k]["speaker"] for k in keys])
    first = np.array([cand[k]["first"] for k in keys])
    side = [cand[k]["side"] for k in keys]
    rows, val4, flags = [], [], {}
    uspk = np.unique(spk)
    draws = [np.random.default_rng(np.random.SeedSequence([20270101, 115, 3, r])).integers(0, uspk.size, uspk.size) for r in range(R_REPS)]
    for s in SYSTEMS:
        wc = np.array([sysv[(s, k)]["words"] for k in keys])
        rep = np.array([sysv[(s, k)]["max_6gram_repeats"] for k in keys])
        flag = (rep > 3) | (wc > 1.5 * 250) if s == "C-verbatim" else np.zeros(len(keys), bool)
        flags[s] = int(flag.sum())
        val4.append(dict(system=s, windows=len(keys), outside_0_5_to_2=int(((wc < 125) | (wc > 500)).sum()), median_word_ratio=float(np.median(wc / 250)),
                         loop_flagged=int(flag.sum())))
        for f in KEY + [x for x in TEXT if x not in KEY]:
            c = np.array([cand[k][f] if cand[k][f] is not None else np.nan for k in keys], float)
            v = np.array([sysv[(s, k)].get(f, np.nan) for k in keys], float)
            ok = np.isfinite(c) & np.isfinite(v) & ~flag
            d = np.where(ok, v - c, np.nan)
            corr = float(np.corrcoef(c[ok], v[ok])[0, 1]) if ok.sum() > 2 and c[ok].std() > 0 and v[ok].std() > 0 else np.nan
            # position contrast, paired within side: d(position 1) - d(later window)
            pc = {}
            for i, k in enumerate(keys):
                if ok[i]:
                    pc.setdefault(side[i], {})["first" if first[i] else "later"] = d[i]
            pairs = [(sd[0], x["first"] - x["later"]) for sd, x in pc.items() if len(x) == 2]
            pspk = np.array([p for p, _ in pairs]); pval = np.array([x for _, x in pairs])
            def contrast(idx_spk):
                sel_ = np.concatenate([np.where(pspk == uspk[j])[0] for j in idx_spk]) if pval.size else np.array([], int)
                return float(pval[sel_].mean()) if sel_.size else np.nan
            def shares(idx_spk):
                rows_ = np.concatenate([np.where(spk == uspk[j])[0] for j in idx_spk])
                newspk = np.concatenate([np.full((spk == uspk[j]).sum(), t) for t, j in enumerate(idx_spk)])
                return icc1(d[rows_], newspk), icc1(np.where(ok, c, np.nan)[rows_], newspk), icc1(np.where(ok, v, np.nan)[rows_], newspk)
            pt_c = float(pval.mean()) if pval.size else np.nan
            pt_sh = shares(np.arange(uspk.size))
            bc = np.array([contrast(dr) for dr in draws])
            bs = np.array([shares(dr) for dr in draws])
            pct = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))) if np.isfinite(a).any() else (np.nan, np.nan)
            sd_d = float(np.nanstd(d, ddof=1)) if ok.sum() > 2 else np.nan
            rec = dict(system=s, feature=f, key=f in KEY, windows=int(ok.sum()), mean_candor=float(np.nanmean(np.where(ok, c, np.nan))),
                       mean_system=float(np.nanmean(np.where(ok, v, np.nan))), corr=corr,
                       agreement=("strong" if corr >= 0.90 else "moderate" if corr >= 0.75 else "weak") if np.isfinite(corr) else "",
                       mean_d=float(np.nanmean(d)), loa_lo=float(np.nanmean(d)) - 1.96 * sd_d, loa_hi=float(np.nanmean(d)) + 1.96 * sd_d,
                       position_contrast=pt_c, position_contrast_lo=pct(bc)[0], position_contrast_hi=pct(bc)[1], sides_paired=int(pval.size),
                       share_d=pt_sh[0], share_d_lo=pct(bs[:, 0])[0], share_d_hi=pct(bs[:, 0])[1],
                       share_candor=pt_sh[1], share_system=pt_sh[2], share_system_minus_candor=pt_sh[2] - pt_sh[1],
                       share_diff_lo=pct(bs[:, 2] - bs[:, 1])[0], share_diff_hi=pct(bs[:, 2] - bs[:, 1])[1])
            rec["start_differs"] = bool(np.isfinite(rec["position_contrast_lo"]) and (rec["position_contrast_lo"] > 0 or rec["position_contrast_hi"] < 0))
            rec["disagreement_shared_within_speaker"] = bool(np.isfinite(rec["share_d_lo"]) and rec["share_d_lo"] > 0)
            rows.append(rec)
    g.write_csv(g.OUT / "followup_W15_agreement.csv", rows)
    g.write_csv(g.OUT / "followup_W15_validation.csv", val4)
    # validation 5: representativeness of the audited sides against the cohort (CANDOR values, all stretches of the side)
    S = M.group_by(["person", "conv"]).agg([pl.col(x).mean() for x in ("pronoun_rate", "filler_rate", "speech_rate")])
    calls = M.select(["person", "conv"]).unique().group_by("person").len().rename({"len": "calls"})
    S = S.join(calls, on="person")
    aud = {cand[k]["side"] for k in keys}
    S = S.with_columns(pl.Series("audited", [(p, c) in aud for p, c in S.select(["person", "conv"]).iter_rows()]))
    rep = []
    for col in ("pronoun_rate", "filler_rate", "speech_rate", "calls"):
        a, b = S.filter(pl.col("audited"))[col].to_numpy().astype(float), S[col].to_numpy().astype(float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        rep.append(dict(quantity=col, audited_mean=float(a.mean()), cohort_mean=float(b.mean()), smd=float((a.mean() - b.mean()) / b.std(ddof=1)),
                        audited_sides=int(a.size), cohort_sides=int(b.size)))
    g.write_csv(g.OUT / "followup_W15_representativeness.csv", rep)
    for x in val4:
        print(x)
    for r in rows:
        if r["key"]:
            print(f"{r['system']:10s} {r['feature']:22s} n {r['windows']:3d} corr {r['corr']:.3f} ({r['agreement']}) mean d {r['mean_d']:+.4f} "
                  f"pos {r['position_contrast']:+.4f} [{r['position_contrast_lo']:+.4f}, {r['position_contrast_hi']:+.4f}] "
                  f"share d {r['share_d']:.2f} [{r['share_d_lo']:.2f}, {r['share_d_hi']:.2f}]")
    for x in rep:
        print(x)


if __name__ == "__main__":
    main()
