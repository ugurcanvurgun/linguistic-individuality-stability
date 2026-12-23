"""Main-study Experiments 1 and 2 (FEAT-002): trait-state decomposition and the minutes curves, parameterised by a Settings object.
Ported from src/e2e_pilot.py (exp1_task, exp2_task; that file is not edited: its code hash is in pilot_v2/run_manifest.json); with the
pilot settings (Settings.pilot_regression: seed 20261210, 200 shuffles, 200 bootstraps, 1000 Exp 1 bootstraps) the ported tasks give the
numbers of pilot_v2/e2e_exp1.csv and e2e_exp2_summary.csv (tests/test_study_exps.py).
Usage   .venv/bin/python src/study_exps.py {exp1|exp2|exp3|exp4|exp5|all} --cohort pilot [--out DIR] [--shuffles N --bootstrap N --exp1-bootstrap N] [--features a,b]
        --cohort main is refused unless STUDY1_MAIN_RUN=1 (set only by scripts/run_main.sh at main-run time).
Inputs  data/derived/{cohort}_candor_windows.parquet, {cohort}_candor_windows_audiophile.parquet, {cohort}_sporc_windows.parquet (src/build_windows.py).
FIXED RULES (research plan sections 8 and 9; nothing here is tuned on data)
  Features  CANDOR 16 (12 text, speech rate, filler rate, um ratio, assent rate), SPoRC 12 text features, Audiophile 15 (no speech rate).
  Exp 1     REML trait-state model on 500-word windows (1,000-word sensitivity) with conversation number and date as fixed effects; person-clustered
            bootstrap (exp1_bootstrap replicates); counting-noise ratio for rate features; CANDOR all calls; SPoRC all, solo, guest episodes.
            H1 table: every feature with its registered group (high / low) and the config flag main.h1_low_contrast (author decision 29 Nov 2026:
            you rate and adverb rate kept as specified), family means and the high-minus-low contrast as point estimates.
  Exp 2     250-word windows, 3-minute bins 0..max_bin (minutes 0-33, last bin 30-33), bins kept while >= min people; self-match (own pattern) and
            convergence (own + partner pattern, calls whose partner has another eligible call) curves from the FULL crossed mixed model, also inside
            every shuffle (within-call order) and bootstrap (people with whole histories); plateau = first bin after which the curve stays inside the
            last bin's 95% interval; rise = mean plateau-to-last coefficient minus bin 0. Bin 0 is labelled first_stretch with its number of people.
            Bins after minute 33 are a point-fit appendix table and never enter a summary. Between-person spread by bin on all eligible person-calls
            (standardised units; binomial counting variance of a person-bin mean removed for the rate features). Sensitivities: 500-word windows,
            Audiophile turn model, stretch position (1st, 2nd, 3rd window of the call replaces the minute bin; own pattern from all windows).
  Exp 3     (FEAT-003; plan section 10) SPoRC, the 12 shared features, 250-word windows, minutes from episode start. Hosts in qualifying categories
            (configs setting_ladder) with 3+ weeks of the type. Host-only curves by type (solo, guest) with the Exp 2 machinery (no partner term; the
            same shuffle and bootstrap counts); category-weighted guest-minus-solo difference of the rise and of the plateau minute (weights = hosts
            in the category; bins 0..B-1, B = the smaller pooled curve; a category is used only if both types have >= min_people_bin_sporc hosts in
            every bin; bootstrap resamples hosts within category and type, whole histories); host description table (description only); within-host
            check (hosts with 2+ weeks of each type, point curves, no intervals); stretch-position sensitivity. Readings are worded "consistent with".
            Openings (author decisions 29 Nov 2026, before results): the MAIN podcast tables leave out every stretch with midpoint
            minute < skip_first_minutes (3) in every episode and start at bin 1 (minutes 3-6; rise = plateau minus bin 1; minutes count from episode
            start); the all-minutes version (from bin 0) is the sensitivity (exp3_sensitivity_all_minutes_*.csv); the CANDOR curve used in the three-setting
            comparison is ALSO computed from bin candor_aligned_start_bin (variant aligned, exp3_candor_aligned_*.csv; Exp 2's CANDOR result is unchanged).
  Openings  opening_stretch_icc.csv: between-person share (ICC(1)) of single 250-word stretches by position 1, 2, 3+, both corpora, descriptive.
  Exp 4     (plan section 11) CANDOR, 250-word windows, people with 3+ calls: person-call mean ~ conversation number (1..5, 5 = 5+) + days since the
            previous call + calendar date + the person's total calls + (1|person) + (1|partner); repeated on people with 5+ calls; early-minute
            (first 6 minutes) self-match by conversation number from the crossed mixed model (1|person)+(1|partner)+(1|conversation); all 16 features.
  Exp 5     src/exp5_how_much.py (decision study) from the Exp 1 table written to the same output directory.
  Seeds     per task np.random.SeedSequence([seed, exp, crc32(subset + feature [+ variant])]); convergence uses its own stream.
Outputs hold only study keys, minutes, bin numbers, counts and numbers, plus fixed labels (check_numbers_only).
"""
from __future__ import annotations
import csv
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zlib
from dataclasses import dataclass, fields
from pathlib import Path
import numpy as np
import polars as pl
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import par  # noqa: E402
TEXT_FEATURES = ["i_rate", "we_rate", "you_rate", "pronoun_rate", "preposition_rate", "auxiliary_rate", "negation_rate",
                 "conjunction_rate", "noun_rate", "verb_rate", "adverb_rate", "log_word_freq"]
CANDOR_FEATURES = TEXT_FEATURES + ["speech_rate", "filler_rate", "um_ratio", "assent_rate"]       # backchannel_rate is replaced (author decision)
AUDIOPHILE_FEATURES = TEXT_FEATURES + ["filler_rate", "um_ratio", "assent_rate"]
SPORC_FEATURES = list(TEXT_FEATURES)
FAMILY = {"i_rate": "function_words", "we_rate": "function_words", "you_rate": "function_words", "pronoun_rate": "function_words",
          "preposition_rate": "function_words", "auxiliary_rate": "function_words", "negation_rate": "function_words",
          "conjunction_rate": "function_words", "noun_rate": "part_of_speech", "verb_rate": "part_of_speech", "adverb_rate": "part_of_speech",
          "log_word_freq": "lexical_sophistication", "speech_rate": "speech_rate", "filler_rate": "disfluency", "um_ratio": "disfluency",
          "assent_rate": "interaction"}
H1_HIGH = ["filler_rate", "um_ratio", "speech_rate", "assent_rate", "i_rate", "preposition_rate", "auxiliary_rate", "negation_rate"]   # plan H1
H1_LOW = ["pronoun_rate", "you_rate", "adverb_rate", "log_word_freq"]
TOPIC_COLS = [f"pc{i}" for i in range(1, 11)]       # follow-up 12d: topic components (src/followup_topic_embed.py), columns of the window tables when topic_covariates is set
# variance of the counting noise of a window value: BINOM[f] * p(1-p) / den, in the units of the stored value (filler rate per 1000, assent per 100)
BINOM = {"i_rate": 1, "we_rate": 1, "you_rate": 1, "pronoun_rate": 1, "preposition_rate": 1, "auxiliary_rate": 1, "negation_rate": 1,
         "conjunction_rate": 1, "noun_rate": 1, "verb_rate": 1, "adverb_rate": 1, "filler_rate": 1e6, "um_ratio": 1, "assent_rate": 1e4}
VARIANTS = ("main", "words500", "audiophile", "position", "aligned")   # aligned = CANDOR from bin 1 for the Exp 3 three-setting comparison
LABELS = ({"candor", "sporc", "all", "solo", "guest", "self_match", "convergence", "shuffled_order", "first_stretch", "high", "low", "other", "feature", "family",
           "contrast", "ok", "main", "too_few_partner_windows_in_a_bin", "ladder", "pilot_rehearsal_invented_groups",
           "consistent_with_a_difference", "consistent_with_no_difference", "median_over_features", "mean_over_features", "3_and_later", "host_words_per_episode",
           "minutes_to_last_window", "weeks_per_host", "no_category_with_enough_hosts_in_every_bin"} | set(CANDOR_FEATURES) | set(FAMILY.values()) | set(VARIANTS))
@dataclass
class Settings:
    seed: int = 20261210
    shuffles: int = 1000
    bootstraps: int = 1000
    exp1_bootstrap: int = 1000
    max_bin: int = 10
    min_people_candor: int = 20
    min_people_sporc: int = 5
    exp2_words: int = 250
    exp1_words: int = 500
    min_conv_windows: int = 25            # windows per bin needed for the convergence fit (as in the pilot point curve)
    h1_low_contrast: tuple = ("you_rate", "adverb_rate")
    candor_aligned_start_bin: int = 1     # Exp 3 three-setting comparison: CANDOR also from bin 1 (Exp 2 main result unchanged, bin 0)
    skip_first_minutes: float = 3.0       # Exp 3 main: stretches with midpoint minute < this left out in every episode (configs setting_ladder)
    boot_partner_copies: bool = True      # one bootstrap rule (author decision 29 Nov 2026): extra copies of a person get own partner codes
    exp1_partner: bool = True             # CANDOR Exp 1 with the partner part (author decision 29 Nov 2026); the pilot regression uses False
    topic_covariates: bool = False        # follow-up 12d (added after the main results): the 10 topic components of each stretch as fixed-effect covariates; False = main run
    @classmethod
    def from_config(cls, **over):
        cfg = yaml.safe_load((ROOT / "configs/study.yaml").read_text())
        m = cfg["main"]
        s = cls(seed=m["seed"], shuffles=m["shuffles"], bootstraps=m["bootstrap"], exp1_bootstrap=m["exp1_bootstrap"], max_bin=m["max_bin"],
                min_people_candor=m["min_people_bin_candor"], min_people_sporc=m["min_people_bin_sporc"],
                h1_low_contrast=tuple(m.get("h1_low_contrast", ())), skip_first_minutes=float(cfg["setting_ladder"].get("skip_first_minutes", 0)),
                candor_aligned_start_bin=int(cfg["setting_ladder"].get("candor_aligned_start_bin", 0)))
        return cls(**{**{f.name: getattr(s, f.name) for f in fields(cls)}, **over})
    @classmethod
    def pilot_regression(cls):
        """Settings of the pilot end-to-end run (src/e2e_pilot.py), used to reproduce pilot_v2/e2e_exp1.csv and e2e_exp2_summary.csv."""
        # boot_partner_copies=True as in the pilot run (e2e_pilot.exp2_task calls analyze_full with its default). The earlier False gave the same numbers
        # only while the old fitter left the re-draw partner variance at 0 (study plan 17v).
        return cls(shuffles=200, bootstraps=200, exp1_bootstrap=1000, exp1_partner=False, boot_partner_copies=True)
# ----------------------------------------------------------------------------------------------- helpers
_G: dict = {}
def _init(data, S):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _G["data"], _G["S"] = data, S
def codes(a):
    return np.unique(np.asarray(a), return_inverse=True)[1]
def zs(v):
    return (v - np.mean(v)) / np.std(v)
def crc(s):
    return zlib.crc32(s.encode())
def feat_table(dataset, size, f):
    d = _G["data"][dataset]
    return d.filter((pl.col("size") == size) & pl.col(f).is_not_null() & pl.col(f).is_not_nan())
def rank_in_person(owner, day, tie):
    order = np.lexsort((tie, day, owner))
    rank = np.empty(owner.size)
    cnt = np.bincount(owner)
    start = np.cumsum(cnt) - cnt
    rank[order] = np.arange(owner.size) - np.repeat(start, cnt) + 1
    return rank
def load_windows(cohort, ddir=None):
    """Window tables of one cohort, rows sorted within calls (person, call, size, k). Audiophile is optional."""
    ddir = Path(ddir or ROOT / "data/derived")
    out = {}
    for name, fn, keys in (("candor", f"{cohort}_candor_windows.parquet", ["person", "conv", "size", "k"]),
                           ("candor_audiophile", f"{cohort}_candor_windows_audiophile.parquet", ["person", "conv", "size", "k"]),
                           ("sporc", f"{cohort}_sporc_windows.parquet", ["host", "episode", "size", "k"])):
        if (ddir / fn).exists():
            out[name] = pl.read_parquet(ddir / fn).sort(keys)
    return out
# ----------------------------------------------------------------------------------------------- Experiment 1
def exp1_task(t):
    """Experiment 1 for one (dataset, subset, feature, window size). Returns (row or None, error_type or None, note)."""
    try:
        import exp1_trait_state as e1
        import exp1_variance as ev
        S = _G["S"]
        corpus, subset, f, size = t
        d = feat_table(corpus, size, f)
        if corpus == "sporc":
            d = d.filter(pl.col("etype").is_in(["solo", "guest"] if subset == "all" else [subset]))
            pid_c, sess_c, day_c = "host", "episode", "day"
        else:
            pid_c, sess_c, day_c = "person", "conv", "day"
        if d.height == 0:
            return None, None, "no_windows"
        sess = d.select(pid_c, sess_c, day_c).unique().sort(pid_c, day_c, sess_c)
        sess = sess.with_columns(pl.int_range(pl.len()).alias("sid"))
        d = d.join(sess.select(pid_c, sess_c, "sid"), on=[pid_c, sess_c])
        owner_s = codes(sess[pid_c].to_numpy())
        if owner_s.max() + 1 < 5 or sess.height < 15:
            return None, None, "too_few_people_or_sessions"
        y = d[f].to_numpy().astype(float)
        sid = d["sid"].to_numpy()
        pid = codes(d[pid_c].to_numpy())
        day = sess[day_c].to_numpy().astype(float)
        if S.topic_covariates and corpus == "sporc":
            import followup_topic as ft
            return ft.exp1_sporc_row(d, sess, f, size, subset, y, pid, sid, owner_s, day, S), None, ""
        n, Ssum, Q, ow = ev.session_stats(y, pid, sid)
        if corpus == "candor" and S.exp1_partner:
            return _exp1_partner_row(d, sess, f, size, y, pid, sid, owner_s, day, S), None, ""
        convn = rank_in_person(owner_s, day, np.arange(owner_s.size))
        if np.std(convn) == 0 or np.std(day) == 0:
            return None, None, "no_variation_in_conversation_number_or_date"
        Z = np.column_stack([np.ones(owner_s.size), zs(convn), zs(day)])
        fit = e1.fit_reml_x(n, Ssum, Q, ow, Z)
        tag = f"{corpus}{subset}{f}" + ("" if size == S.exp1_words else f"w{size}")
        rng = np.random.default_rng(np.random.SeedSequence([S.seed, 1, crc(tag)]))
        bs = e1.cluster_bootstrap_x(n, Ssum, Q, ow, Z, S.exp1_bootstrap, rng, warm=(fit["sp"], fit["ss"], fit["se"]))
        ci = {k: ev.pct_interval([b[k] for b in bs]) for k in ("share_p", "share_s", "share_e")}
        beta = e1.beta_hat(n, Ssum, ow, Z, fit["sp"], fit["ss"], fit["se"])
        nbar = float(np.mean(n))
        row = dict(corpus=corpus, subset=subset, feature=f, window_words=size, people=int(ow.max() + 1), sessions=int(n.size),
                   windows=int(y.size), var_person=fit["sp"], var_conversation=fit["ss"], var_window=fit["se"],
                   person_share=fit["share_p"], person_share_lo=ci["share_p"][0], person_share_hi=ci["share_p"][1],
                   conversation_share=fit["share_s"], conversation_share_lo=ci["share_s"][0], conversation_share_hi=ci["share_s"][1],
                   window_share=fit["share_e"], reliability=1 - fit["share_e"],
                   reliability_conversation_mean=(fit["sp"] + fit["ss"]) / (fit["sp"] + fit["ss"] + fit["se"] / nbar),
                   within_person_sd=float(np.sqrt(fit["ss"] + fit["se"])), b_conv_per_sd=float(beta[1]), b_date_per_sd=float(beta[2]),
                   converged=fit["converged"], boundary=fit["boundary"], boot_reps=len(bs),
                   boot_nonfinite=int(sum(not np.isfinite(b["share_p"]) for b in bs)))
        if f in BINOM and d[f + "__den"].null_count() == 0:
            p = d[f + "__num"].to_numpy() / d[f + "__den"].to_numpy()
            bv = float(np.mean(p * (1 - p) / d[f + "__den"].to_numpy())) * BINOM[f]
            row["counting_noise_variance"] = bv
            row["window_variance_over_counting_noise"] = fit["se"] / bv if bv > 0 else float("nan")
        return row, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def _exp1_partner_row(d, sess, f, size, y, pid, sid, owner_s, day, S):
    """CANDOR Exp 1 with a partner part: (1|person) + (1|partner) + (1|person-call) + stretch residual, exact crossed REML (src/exp1_partner.py).
    Same columns as the nested row plus var_partner and partner_share; the person-call variance keeps the names var_conversation / conversation_share."""
    import exp1_partner as xp
    import exp1_variance as ev
    convn = rank_in_person(owner_s, day, np.arange(owner_s.size))
    if np.std(convn) == 0 or np.std(day) == 0:
        raise ValueError("no_variation_in_conversation_number_or_date")
    partner = codes(d["partner"].to_numpy().astype(str))
    yy, person, partner, call, X = xp.design(pid, partner, sid, convn[sid], day[sid], y)
    if S.topic_covariates:                                   # follow-up 12d: the 10 topic components appended after intercept, conversation number, date
        X = np.column_stack([X, d.select(TOPIC_COLS).to_numpy().astype(float)])
    fit = xp.fit_rows(yy, person, partner, call, X)
    tag = f"candorall{f}" + ("" if size == S.exp1_words else f"w{size}")
    rng = np.random.default_rng(np.random.SeedSequence([S.seed, 1, crc(tag)]))
    bs = xp.bootstrap(yy, person, partner, call, X, S.exp1_bootstrap, rng, start=fit["theta"], copies=S.boot_partner_copies)
    ci = {k: ev.pct_interval([b[k] for b in bs]) for k in ("share_p", "share_q", "share_s", "share_e")}
    nbar = float(np.mean(np.bincount(sid)))
    vp, vq, vs, ve = fit["vp"], fit["vq"], fit["vs"], fit["ve"]
    row = dict(corpus="candor", subset="all", feature=f, window_words=size, people=int(owner_s.max() + 1), sessions=int(sess.height), windows=int(y.size),
               var_person=vp, var_partner=vq, var_conversation=vs, var_window=ve,
               person_share=fit["share_p"], person_share_lo=ci["share_p"][0], person_share_hi=ci["share_p"][1],
               partner_share=fit["share_q"], partner_share_lo=ci["share_q"][0], partner_share_hi=ci["share_q"][1],
               conversation_share=fit["share_s"], conversation_share_lo=ci["share_s"][0], conversation_share_hi=ci["share_s"][1],
               window_share=fit["share_e"], reliability=1 - fit["share_e"],
               reliability_conversation_mean=(vp + vq + vs) / (vp + vq + vs + ve / nbar),
               within_person_sd=float(np.sqrt(vq + vs + ve)), b_conv_per_sd=float(fit["beta"][1]), b_date_per_sd=float(fit["beta"][2]),
               converged=fit["converged"], boundary=fit["boundary"], boot_reps=len(bs),
               boot_nonfinite=int(sum(not np.isfinite(b["share_p"]) for b in bs)))
    if f in BINOM and d[f + "__den"].null_count() == 0:
        p = d[f + "__num"].to_numpy() / d[f + "__den"].to_numpy()
        bv = float(np.mean(p * (1 - p) / d[f + "__den"].to_numpy())) * BINOM[f]
        row["counting_noise_variance"] = bv
        row["window_variance_over_counting_noise"] = ve / bv if bv > 0 else float("nan")
    return row
def h1_tables(rows, low_flag=("you_rate", "adverb_rate")):
    """H1 (plan section 1): every feature with its registered group and the config low-contrast flag, then family means and the high-minus-low
    person-share contrast (point estimates; feature intervals are in the Exp 1 table). Returns (feature rows, family and contrast rows)."""
    feats, fams = [], []
    keys = sorted({(r["corpus"], r["subset"], r["window_words"]) for r in rows})
    for corpus, subset, size in keys:
        sub = sorted((r for r in rows if (r["corpus"], r["subset"], r["window_words"]) == (corpus, subset, size)), key=lambda r: -r["person_share"])
        for i, r in enumerate(sub):
            f = r["feature"]
            feats.append(dict(row_type="feature", corpus=corpus, subset=subset, window_words=size, feature=f, family=FAMILY[f],
                              h1_group="high" if f in H1_HIGH else ("low" if f in H1_LOW else "other"), h1_low_contrast_flag=int(f in low_flag),
                              person_share=r["person_share"], person_share_lo=r["person_share_lo"], person_share_hi=r["person_share_hi"], rank=i + 1,
                              features_in_corpus=len(sub)))
        for fam in sorted({FAMILY[r["feature"]] for r in sub}):
            v = [r["person_share"] for r in sub if FAMILY[r["feature"]] == fam]
            fams.append(dict(row_type="family", corpus=corpus, subset=subset, window_words=size, family=fam, n_features=len(v),
                             mean_person_share=float(np.mean(v)), min_person_share=float(np.min(v)), max_person_share=float(np.max(v))))
        hi = [r["person_share"] for r in sub if r["feature"] in H1_HIGH]
        lo = [r["person_share"] for r in sub if r["feature"] in H1_LOW]
        if hi and lo:
            above = sum(1 for a in hi for b in lo if a > b)
            fams.append(dict(row_type="contrast", corpus=corpus, subset=subset, window_words=size, n_high=len(hi), n_low=len(lo),
                             mean_person_share_high=float(np.mean(hi)), mean_person_share_low=float(np.mean(lo)),
                             difference_high_minus_low=float(np.mean(hi) - np.mean(lo)), pairs_high_above_low=above, pairs=len(hi) * len(lo)))
    return feats, fams
# ----------------------------------------------------------------------------------------------- Experiment 2
def build_w(d, corpus, min_people, max_bin, start_bin=0):
    """Window dict (src/exp2_minutes.make_windows) of one feature table, the mask of windows it kept, and the table rows kept.
    CANDOR: partners outside the table get their own unique codes and partner_in False. start_bin > 0: the curve starts at that 3-minute bin (minutes
    still count from the start; earlier windows are not used); bins in W count from start_bin (absolute bin = W bin + start_bin), max_bin is absolute."""
    import exp2_minutes as e2
    if start_bin:
        d = d.with_columns((pl.col("minute") - e2.BIN_MIN * start_bin).alias("minute"))
        max_bin = max_bin - start_bin
    import exp2_minutes as e2
    if corpus == "sporc":
        person = codes(d["host"].to_numpy())
        call = d["episode"].to_numpy()
        W = e2.make_windows(person, codes(call), codes(call), np.zeros(d.height, int), np.zeros(d.height, bool), d["minute"].to_numpy(),
                            min_people, max_bin)
    else:
        people = sorted(set(d["person"].to_list()))
        pidx = {p: i for i, p in enumerate(people)}
        extra = {}
        partner = np.array([pidx[q] if q in pidx else extra.setdefault(q, len(people) + len(extra)) for q in d["partner"].to_list()])
        partner_in = np.array([q in pidx for q in d["partner"].to_list()])
        person = np.array([pidx[p] for p in d["person"].to_list()])
        W = e2.make_windows(person, codes(d["person"].to_numpy().astype(str) + d["conv"].to_numpy().astype(str)), codes(d["conv"].to_numpy()),
                            partner, partner_in, d["minute"].to_numpy(), min_people, max_bin)
    bn = np.floor(d["minute"].to_numpy() / e2.BIN_MIN).astype(int)
    keep = (bn >= 0) & (bn <= W["n_bins"] - 1)
    return W, keep
def _curve_rows(base, W, res, y, kind="self_match", pos_label=False, coef="beta", sec="se", usable=None):
    out = []
    sb = int(base.get("start_bin", 0))
    for b in range(W["n_bins"]):
        s = (W["bin"] == b) if usable is None else ((W["bin"] == b) & usable)
        row = dict(base, curve=kind, bin=b + sb, minute_start=float("nan") if pos_label else 3.0 * (b + sb), stretch_position=b + 1 if pos_label else float("nan"),
                   label="first_stretch" if b + sb == 0 else "", people=int(np.unique(W["person"][s]).size), windows=int(s.sum()),
                   coefficient=float(res[coef][b]) if res is not None else float("nan"), se=float(res[sec][b]) if res is not None else float("nan"))
        out.append(row)
    return out
def start_bin_of(ds, variant, S):
    """First 3-minute bin of a curve (author decisions 29 Nov 2026): the main podcast tables (first skip_first_minutes left out) start at
    the first bin after the skipped minutes (bin 1 for 3 minutes), the CANDOR curve aligned for the Experiment 3 three-setting comparison at
    candor_aligned_start_bin; everything else (Exp 2 main, all-minutes sensitivity, position) starts at bin 0."""
    import exp2_minutes as e2
    if variant == "position":
        return 0
    if ds in ("sporc3", "sporc_both"):
        return int(np.ceil(S.skip_first_minutes / e2.BIN_MIN))
    if variant == "aligned":
        return S.candor_aligned_start_bin
    return 0
def exp2_task(t):
    """Experiment 2 (CANDOR; also host-only Experiment 3 on SPoRC) for one feature and variant. t = dict(dataset, corpus, subset, feature, size,
    variant). Returns (dict(summary rows, curve rows, notes) or None, error_type or None, note)."""
    try:
        import exp2_minutes as e2
        S = _G["S"]
        ds, corpus, subset, f, size, variant = (t[k] for k in ("dataset", "corpus", "subset", "feature", "size", "variant"))
        d = feat_table(ds, size, f)
        if corpus == "sporc":
            d = d.filter(pl.col("etype") == subset)
            if d.height < 40:
                return None, None, "too_few_windows"
        minp = S.min_people_sporc if corpus == "sporc" else S.min_people_candor
        sb = start_bin_of(ds, variant, S)
        W, keep = build_w(d, corpus, minp, S.max_bin, sb)
        y = zs(d[f].to_numpy().astype(float))[keep]
        cov = d.select(TOPIC_COLS).to_numpy().astype(float)[keep] if S.topic_covariates else None
        if variant == "position":
            pos = d["pos"].to_numpy()[keep]
            nb = 0
            while nb < 3 and np.unique(W["person"][pos == nb + 1]).size >= minp:
                nb += 1
            W = dict(W, bin=np.where(pos <= nb, pos - 1, -1), n_bins=nb)
        if W["n_bins"] < 2 or W["person"].size < 40:
            return None, None, "too_few_bins_or_windows"
        tag = f"{subset}{f}" + ("" if variant == "main" else variant)
        exp = 3 if corpus == "sporc" else 2
        base = dict(corpus=corpus, subset=subset, feature=f, variant=variant, start_bin=sb)
        factor = corpus == "candor"
        pos_label = variant == "position"
        res = e2.analyze_full(W, y, np.random.default_rng(np.random.SeedSequence([S.seed, exp, crc(tag)])), S.shuffles, S.bootstraps,
                              partner_factor=factor, partner_copies=S.boot_partner_copies, cov=cov)
        def summ(r, kind, W_, usable=None):
            s = np.ones(W_["person"].size, bool) if usable is None else usable
            k = "_partner" if kind == "convergence" else ""
            return dict(base, curve=kind, people=int(np.unique(W_["person"][s]).size), bins=W_["n_bins"], windows=int(s.sum()),
                        plateau_bin=int(r["plateau" + k]) + sb, rise=r["rise" + k], rise_lo=r["rise" + k + "_lo"], rise_hi=r["rise" + k + "_hi"],
                        p_shuffle=r["p_shuffle" + k], detected=r["detected" + k], boot_failed_fits=r["boot_failed_fits"], seconds_point_curve=r["t_point_curve"],
                        seconds_per_shuffle=r["t_shuffle_curve"], seconds_per_bootstrap=r["t_boot_curve"])
        out = dict(summary=[summ(res, "self_match", W, (W["bin"] >= 0) if pos_label else None)], curve=_curve_rows(base, W, res, y, pos_label=pos_label), notes=[])
        out["curve"] += _curve_rows(base, W, dict(beta_shuffle=res["beta_shuffle"], se=np.full(W["n_bins"], np.nan)), y, kind="shuffled_order", pos_label=pos_label,
                                    coef="beta_shuffle")      # mean coefficient over the within-call shuffles (the no-time-structure reference line)
        if corpus == "candor" and variant not in ("position", "aligned"):
            own = e2.patterns(W, y)[0]
            z = e2.partner_pattern(W, y)
            ok = np.isfinite(own) & np.isfinite(z)
            per_bin = [int(((W["bin"] == b) & ok).sum()) for b in range(W["n_bins"])]
            if min(per_bin) < S.min_conv_windows:
                out["curve"] += _curve_rows(dict(base), W, None, y, kind="convergence", usable=ok)
                out["notes"].append(dict(base, curve="convergence", note="too_few_partner_windows_in_a_bin", min_windows_in_a_bin=min(per_bin)))
            else:
                rc = e2.analyze_full(W, y, np.random.default_rng(np.random.SeedSequence([S.seed, exp, crc(tag + "conv")])), S.shuffles,
                                     S.bootstraps, partner_factor=True, partner_term=True, partner_copies=S.boot_partner_copies, cov=cov)
                out["summary"].append(summ(rc, "convergence", W, ok))
                out["curve"] += _curve_rows(base, W, rc, y, kind="convergence", coef="beta_partner", sec="se_partner", usable=ok)
        return out, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def spread_task(t):
    """Between-person spread by minute bin on ALL eligible person-calls (no own-pattern restriction), in standardised units. sd_observed = SD across
    people of person-bin means; sd_adjusted removes the expected binomial variance of a person-bin mean (rate features; blank for speech rate
    and word frequency, adjusted = 0)."""
    try:
        S = _G["S"]
        ds, corpus, f, size = t
        d = feat_table(ds, size, f)
        minp = S.min_people_sporc if corpus == "sporc" else S.min_people_candor
        W, keep = build_w(d, corpus, minp, S.max_bin)
        d = d.filter(pl.Series(keep))
        raw = d[f].to_numpy().astype(float)
        sd, mu = float(np.std(raw)), float(np.mean(raw))
        y = (raw - mu) / sd
        noise = None
        if f in BINOM and d[f + "__den"].null_count() == 0:
            p = d[f + "__num"].to_numpy() / d[f + "__den"].to_numpy()
            noise = BINOM[f] * p * (1 - p) / d[f + "__den"].to_numpy() / sd ** 2
        P, B = W["n_people"], W["n_bins"]
        idx = W["person"] * B + W["bin"]
        n = np.bincount(idx, minlength=P * B).astype(float)
        mean = np.bincount(idx, y, P * B) / np.maximum(n, 1)
        nv = np.bincount(idx, noise, P * B) / np.maximum(n, 1) ** 2 if noise is not None else None
        rows = []
        for b in range(B):
            sel = n.reshape(P, B)[:, b] > 0
            m = mean.reshape(P, B)[sel, b]
            var = float(np.var(m, ddof=1)) if m.size > 2 else float("nan")
            row = dict(corpus=corpus, feature=f, window_words=size, bin=b, minute_start=3.0 * b, people=int(sel.sum()), windows=int(n.reshape(P, B)[:, b].sum()),
                       sd_observed=float(np.sqrt(var)) if var == var else float("nan"), counting_noise_adjusted=int(nv is not None))
            if nv is not None and var == var:
                row["sd_adjusted"] = float(np.sqrt(max(var - float(np.mean(nv.reshape(P, B)[sel, b])), 0.0)))
                row["counting_noise_sd"] = float(np.sqrt(float(np.mean(nv.reshape(P, B)[sel, b]))))
            else:
                row["sd_adjusted"], row["counting_noise_sd"] = float("nan"), float("nan")
            rows.append(row)
        return rows, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def late_bins_task(t):
    """Appendix: point-fit self-match coefficients for the bins AFTER the main range (never in a summary statistic)."""
    try:
        import exp2_minutes as e2
        S = _G["S"]
        ds, corpus, f, size = t
        d = feat_table(ds, size, f)
        W, keep = build_w(d, corpus, S.min_people_candor, None)
        if W["n_bins"] <= S.max_bin + 1:
            return [], None, "no_bins_after_main_range"
        y = zs(d[f].to_numpy().astype(float))[keep]
        beta, se = e2.full_curve(W, y)
        rows = []
        for b in range(S.max_bin + 1, W["n_bins"]):
            s = W["bin"] == b
            rows.append(dict(corpus=corpus, feature=f, bin=b, minute_start=3.0 * b, people=int(np.unique(W["person"][s]).size), windows=int(s.sum()),
                             coefficient=float(beta[b]), se=float(se[b])))
        return rows, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
# ----------------------------------------------------------------------------------------------- Experiment 3 (setting ladder, SPoRC hosts)
EXP3_READING = ("consistent_with_a_difference", "consistent_with_no_difference")
def sporc_categories(cohort):
    """(host -> category key, qualifying category keys, note). Main: categories and ladder from the metadata-only cohort files (src/main_cohort.py).
    Pilot rehearsal: the 50 pilot hosts have no category; they are split into two invented groups by crc32 of the host key (R0, R1), both qualifying,
    so that the code path of the main run is exercised (values in the rehearsal are not a ladder result)."""
    if cohort == "main":
        coh = pl.read_csv(ROOT / "data/derived/main_cohort_sporc.csv").select("host_key", "category_key").unique()
        lad = pl.read_csv(ROOT / "outputs/tables/ladder_qualifying.csv")
        return dict(zip(coh["host_key"], coh["category_key"])), set(lad.filter(pl.col("qualifies") == 1)["category_key"]), "ladder"
    hosts = sorted(set(pl.read_csv(ROOT / "data/derived/pilot_cohort.csv")["host_key"].to_list()))
    return {h: f"R{crc(h) % 2}" for h in hosts}, {"R0", "R1"}, "pilot_rehearsal_invented_groups"
def prepare_exp3(sporc, cat, qualifying, min_weeks=3):
    """Window table of the Experiment 3 hosts: solo and guest episodes of hosts in qualifying categories with at least min_weeks distinct weeks of that
    type (a host with 3+ weeks of both types is in both host-type groups). Adds the category column. Returns (table, info)."""
    d = sporc.filter(pl.col("etype").is_in(["solo", "guest"]))
    d = d.join(pl.DataFrame(dict(host=list(cat), category=list(cat.values()))), on="host", how="inner").filter(pl.col("category").is_in(sorted(qualifying)))
    wk = d.select("host", "etype", "week").unique().group_by("host", "etype").agg(pl.len().alias("weeks_of_type"))
    d = d.join(wk, on=["host", "etype"]).filter(pl.col("weeks_of_type") >= min_weeks).drop("weeks_of_type")
    d = d.sort("host", "episode", "size", "k")
    ht = d.filter(pl.col("size") == d["size"].min()).select("host", "etype", "category").unique()
    info = dict(hosts_solo=int(ht.filter(pl.col("etype") == "solo").height), hosts_guest=int(ht.filter(pl.col("etype") == "guest").height),
                hosts=int(ht["host"].n_unique()), categories=int(ht["category"].n_unique()))
    return d, info
def skip_openings(d, minutes):
    """Experiment 3 main rule (configs setting_ladder.skip_first_minutes; author decision 29 Nov 2026, replacing the drop-two-stretches rule):
    leave out every stretch whose midpoint minute is below `minutes`, in every episode and both types alike (time-based: dropping two host stretches
    would remove about 3 minutes of solo but 6-9 minutes of guest episodes); minutes still count from episode start."""
    return d.filter(pl.col("minute") >= minutes) if minutes > 0 else d
def prepare_within_host(sporc, min_weeks=2):
    """Hosts with at least min_weeks distinct weeks of EACH type (plan: the 72 hosts), all categories."""
    d = sporc.filter(pl.col("etype").is_in(["solo", "guest"]))
    wk = d.select("host", "etype", "week").unique().group_by("host", "etype").agg(pl.len().alias("w"))
    both = wk.filter(pl.col("w") >= min_weeks).group_by("host").agg(pl.col("etype").n_unique().alias("n")).filter(pl.col("n") == 2)["host"]
    return d.filter(pl.col("host").is_in(both.to_list())).sort("host", "episode", "size", "k")
def host_description(d, size):
    """Description only (never used for matching): per type, host words per episode (complete windows of `size` words), minutes from episode start to
    the last window tag, and weeks per host; counts, mean and quartiles."""
    w = d.filter(pl.col("size") == size)
    ep = w.group_by("etype", "host", "episode").agg((pl.len() * size).alias("host_words"), pl.col("minute").max().alias("last_window_minute"))
    wk = w.select("etype", "host", "week").unique().group_by("etype", "host").agg(pl.len().alias("weeks"))
    rows = []
    for t in ("solo", "guest"):
        e, h = ep.filter(pl.col("etype") == t), wk.filter(pl.col("etype") == t)
        if e.height == 0:
            continue
        for name, v in (("host_words_per_episode", e["host_words"].to_numpy().astype(float)),
                        ("minutes_to_last_window", e["last_window_minute"].to_numpy().astype(float)), ("weeks_per_host", h["weeks"].to_numpy().astype(float))):
            q = np.percentile(v, [25, 50, 75])
            rows.append(dict(subset=t, quantity=name, hosts=int(h.height), episodes=int(e.height), mean=float(np.mean(v)), p25=float(q[0]), median=float(q[1]),
                             p75=float(q[2])))
    return rows
class _Grp:
    """Windows of one host group (own pattern finite, bins below B): per-bin rows, per-host row ranges for resampling hosts with whole histories."""
    def __init__(self, W, y, own, sel, B, cov=None):
        self.W, self.y, self.own, self.B, self.cov = W, y, own, B, cov
        self.rows = [np.where(sel & (W["bin"] == b))[0] for b in range(B)]
        allr = np.concatenate(self.rows)
        pers = np.unique(W["person"][allr])
        self.P = pers.size
        pc = np.searchsorted(pers, W["person"])
        self.prow = [np.argsort(pc[r], kind="stable") for r in self.rows]
        self.pst = [np.searchsorted(pc[r][o], np.arange(self.P)) for r, o in zip(self.rows, self.prow)]
        self.pln = [np.bincount(pc[r], minlength=self.P) for r in self.rows]
        self.hosts = self.P
        self.min_hosts_in_bin = min(int(np.unique(W["person"][r]).size) for r in self.rows)
        self.th = None
    def _fit(self, idx, newp, newconv, start):
        import crossed_reml as cr
        X = np.column_stack([np.ones(idx.size), self.own[idx]] + ([] if self.cov is None else [self.cov[idx]]))
        return cr.Crossed(X, [newp, newconv]).fit(self.y[idx], start=start)
    def point(self):
        beta, se, th = [], [], []
        for r in self.rows:
            f = self._fit(r, self.W["person"][r], self.W["conv"][r], None)
            beta.append(f["beta"][1]); se.append(f["se"][1]); th.append(f["theta"])
        self.th = th
        return np.array(beta), np.array(se)
    def boot(self, rng):
        """One replicate: hosts resampled with replacement (each copy a new host, its episodes new episodes). (plateau bin, rise) or None."""
        from sksparse import cholmod
        pick = rng.integers(0, self.P, self.P)
        beta, se = [], []
        for r, o, st, ln, t in zip(self.rows, self.prow, self.pst, self.pln, self.th):
            lens = ln[pick]
            tot = int(lens.sum())
            if tot < 10:
                return None
            idx = r[o][np.repeat(st[pick], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens))]
            newp = np.repeat(np.arange(self.P), lens)
            try:
                f = self._fit(idx, newp, newp.astype(np.int64) * (int(self.W["conv"].max()) + 1) + self.W["conv"][idx], t)
            except (TypeError, ZeroDivisionError, np.linalg.LinAlgError, cholmod.CholmodError):      # singular or too-small resampled design (follow-up 12d: ten more columns in small host groups): the replicate counts as dropped
                if self.cov is None:
                    raise
                return None
            beta.append(f["beta"][1]); se.append(f["se"][1])
        if not (np.isfinite(beta).all() and np.isfinite(se).all()):
            return None
        import exp2_minutes as e2
        return e2.plateau_rise(np.array(beta), np.array(se))
def _type_table(dataset, f, size, subset, S):
    """Window dict, standardised y, own pattern and category per window for one host type."""
    import exp2_minutes as e2
    d = feat_table(dataset, size, f).filter(pl.col("etype") == subset)
    W, keep = build_w(d, "sporc", S.min_people_sporc, S.max_bin, start_bin_of(dataset, "main", S))
    y = zs(d[f].to_numpy().astype(float))[keep]
    own = e2.patterns(W, y)[0]
    cat = d["category"].to_numpy()[keep] if "category" in d.columns else None
    cov = d.select(TOPIC_COLS).to_numpy().astype(float)[keep] if S.topic_covariates else None
    return W, y, own, cat, d.height, cov
def exp3_diff_task(t):
    """Category-weighted guest-minus-solo difference of the rise and of the plateau minute for one feature (plan section 10, step 2). Within each
    category the solo-host and guest-host own-pattern curves are fitted with the Exp 2 mixed model (host-only, no partner term, bins 0..B-1 with B
    the smaller of the two pooled curves); category differences are averaged with weights = hosts in the category; the interval resamples hosts
    within category and type (whole histories). Returns (dict(summary, categories) or None, error_type or None, note)."""
    try:
        import exp2_minutes as e2
        S = _G["S"]
        f, ds = (t, "sporc3") if isinstance(t, str) else t
        T = {s: _type_table(ds, f, S.exp2_words, s, S) for s in ("solo", "guest")}
        sb = start_bin_of(ds, "main", S)
        B = min(T["solo"][0]["n_bins"], T["guest"][0]["n_bins"])
        if B < 2:
            return None, None, "too_few_bins"
        cats = sorted(set(T["solo"][3]) & set(T["guest"][3]))
        g, used = {}, []
        for c in cats:
            ok = True
            for s in ("solo", "guest"):
                W, y, own, cat, _, cov = T[s]
                sel = (cat == c) & np.isfinite(own) & (W["bin"] >= 0) & (W["bin"] < B)
                if not all(np.unique(W["person"][sel & (W["bin"] == b)]).size >= S.min_people_sporc for b in range(B)):
                    ok = False
                    break
                g[(c, s)] = _Grp(W, y, own, sel, B, cov)
            if ok:
                used.append(c)
        if not used:
            return dict(summary=[dict(feature=f, start_bin=sb, categories_used=0, categories_available=len(cats), bins_compared=B)], categories=[]), None, "no_category_with_enough_hosts_in_every_bin"
        # weights: distinct hosts in the category over both types
        dd = feat_table(ds, S.exp2_words, f)
        wts = {c: float(dd.filter(pl.col("category") == c)["host"].n_unique()) for c in used}
        wsum = sum(wts.values())
        pt = {}
        cat_rows = []
        for c in used:
            r = {}
            for s in ("solo", "guest"):
                beta, se = g[(c, s)].point()
                r[s] = e2.plateau_rise(beta, se)
            pt[c] = r
            cat_rows.append(dict(feature=f, start_bin=sb, category=c, weight_hosts=wts[c], hosts_solo=g[(c, "solo")].hosts, hosts_guest=g[(c, "guest")].hosts,
                                 min_hosts_in_bin_solo=g[(c, "solo")].min_hosts_in_bin, min_hosts_in_bin_guest=g[(c, "guest")].min_hosts_in_bin,
                                 rise_solo=r["solo"][1], rise_guest=r["guest"][1], plateau_minute_solo=3.0 * (r["solo"][0] + sb), plateau_minute_guest=3.0 * (r["guest"][0] + sb),
                                 rise_difference=r["guest"][1] - r["solo"][1], plateau_minute_difference=3.0 * (r["guest"][0] - r["solo"][0])))
        def wmean(vals):
            return sum(wts[c] * vals[c] for c in used) / wsum
        pr = wmean({c: pt[c]["guest"][1] - pt[c]["solo"][1] for c in used})
        pm = wmean({c: 3.0 * (pt[c]["guest"][0] - pt[c]["solo"][0]) for c in used})
        rs = wmean({c: pt[c]["solo"][1] for c in used})
        rg = wmean({c: pt[c]["guest"][1] for c in used})
        rng = np.random.default_rng(np.random.SeedSequence([S.seed, 3, crc(f + "diff")]))
        br, bm, bad = [], [], 0
        for _ in range(S.bootstraps):
            vals = {}
            for c in used:
                a, b = g[(c, "solo")].boot(rng), g[(c, "guest")].boot(rng)
                if a is None or b is None:
                    vals = None
                    break
                vals[c] = (b[1] - a[1], 3.0 * (b[0] - a[0]))
            if vals is None:
                bad += 1
                continue
            br.append(wmean({c: v[0] for c, v in vals.items()}))
            bm.append(wmean({c: v[1] for c, v in vals.items()}))
        def ci(v):
            return tuple(float(x) for x in np.percentile(v, [2.5, 97.5])) if len(v) >= 10 else (float("nan"), float("nan"))
        (rlo, rhi), (mlo, mhi) = ci(br), ci(bm)
        read = lambda lo, hi: (EXP3_READING[0] if (np.isfinite(lo) and (lo > 0 or hi < 0)) else EXP3_READING[1])
        row = dict(feature=f, start_bin=sb, categories_used=len(used), categories_available=len(cats), bins_compared=B, hosts_weighted=wsum,
                   rise_solo_weighted=rs, rise_guest_weighted=rg, rise_difference_guest_minus_solo=pr, rise_difference_lo=rlo, rise_difference_hi=rhi,
                   rise_reading=read(rlo, rhi), plateau_minute_difference_guest_minus_solo=pm, plateau_minute_difference_lo=mlo, plateau_minute_difference_hi=mhi,
                   plateau_minute_reading=read(mlo, mhi), boot_reps=len(br), boot_dropped=bad)
        return dict(summary=[row], categories=cat_rows), None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def within_host_task(t):
    """72-host within-host check (descriptive, point curve only, no interval): own-pattern curve of the hosts with 2+ weeks of each type, per type."""
    try:
        import exp2_minutes as e2
        import crossed_reml as cr
        S = _G["S"]
        f, subset = t
        d = feat_table("sporc_both", S.exp2_words, f).filter(pl.col("etype") == subset)
        if d.height < 40:
            return None, None, "too_few_windows"
        sb = start_bin_of("sporc_both", "main", S)
        W, keep = build_w(d, "sporc", S.min_people_sporc, S.max_bin, sb)
        y = zs(d[f].to_numpy().astype(float))[keep]
        if W["n_bins"] < 2 or W["person"].size < 40:
            return None, None, "too_few_bins_or_windows"
        own = e2.patterns(W, y)[0]
        ok = np.isfinite(own)
        beta, se, curve = [], [], []
        for b in range(W["n_bins"]):
            s = ok & (W["bin"] == b)
            fit = cr.Crossed(np.column_stack([np.ones(s.sum()), own[s]]), [W["person"][s], W["conv"][s]]).fit(y[s])
            beta.append(fit["beta"][1]); se.append(fit["se"][1])
            curve.append(dict(subset=subset, feature=f, start_bin=sb, bin=b + sb, minute_start=3.0 * (b + sb), label="first_stretch" if b + sb == 0 else "",
                              people=int(np.unique(W["person"][s]).size), windows=int(s.sum()), coefficient=float(fit["beta"][1]), se=float(fit["se"][1])))
        plat, rise = e2.plateau_rise(np.array(beta), np.array(se))
        summ = dict(subset=subset, feature=f, start_bin=sb, people=int(np.unique(W["person"][ok]).size), bins=W["n_bins"], windows=int(ok.sum()), plateau_bin=int(plat) + sb, rise=rise)
        return dict(summary=[summ], curve=curve), None, ""
    except Exception as e:
        return None, type(e).__name__, ""
# ----------------------------------------------------------------------------------------------- Experiment 4 (practice, CANDOR)
def exp4_fit(D, y):
    """Conversation-number coefficient and SE of the Experiment 4 level model: y ~ conversation number + days since previous call + calendar date +
    total calls + (1|person) + (1|partner), exact REML (src/crossed_reml.py; agrees with the statsmodels fit of exp4_practice.fit_full, tests) so that a
    variance component on the boundary never gives an undefined SE."""
    import crossed_reml as cr
    import exp4_practice as e4
    fit = cr.Crossed(e4.design(D), [D["person"], D["partner"]]).fit(y)
    return float(fit["beta"][1]), float(fit["se"][1])
def exp4_task(t):
    """Experiment 4 for one feature (plan section 11): person-call means of people with 3+ calls; conversation number 1..5 (5 = 5+), days since the
    previous call, calendar date and the person's total number of calls as fixed effects, (1|person) + (1|partner) (exact REML; same model as the R6 simulation); the same on people with 5+ calls; early-minute (first 6 minutes) self-match by conversation number from the crossed mixed model
    (1|person) + (1|partner) + (1|conversation) with own pattern, conversation number and their product. Also the mean level by conversation number."""
    try:
        import crossed_reml as cr
        import exp2_minutes as e2
        import exp4_practice as e4
        S = _G["S"]
        f = t
        d = feat_table("candor", S.exp2_words, f).with_columns((pl.col("person") + pl.col("conv")).alias("call"))
        g = d.group_by("call").agg(pl.col("person").first(), pl.col("partner").first(), pl.col("day").first(), pl.col(f).mean().alias("y"), pl.len().alias("n"))
        g = g.sort("call")
        sd, mu = float(np.std(d[f].to_numpy())), float(np.mean(d[f].to_numpy()))
        ycall = (g["y"].to_numpy() - mu) / sd
        callid = codes(g["call"].to_numpy())
        pcode = codes(g["person"].to_numpy())
        out = dict(feature=f, calls=int(g.height))
        D3 = None
        for label, mc in (("3plus", 3), ("5plus", 5)):
            D = e4.build_calls(pcode, codes(g["partner"].to_numpy()), callid, g["day"].to_numpy(), g["n"].to_numpy(), min_calls=mc)
            if label == "3plus":
                D3 = D
            bf, sf = exp4_fit(D, ycall[D["conv"].astype(int)])
            out.update({f"people_{label}": D["n_people"], f"calls_{label}": int(D["person"].size), f"convnum_coef_{label}": bf, f"convnum_se_{label}": sf,
                        f"convnum_z_{label}": bf / sf})
        # level by conversation number (descriptive): mean standardised call value
        yy3 = ycall[D3["conv"].astype(int)]
        levels = [dict(feature=f, conversation_number=int(c), calls=int((D3["convn"] == c).sum()), mean_value_sd_units=float(yy3[D3["convn"] == c].mean()))
                  for c in range(1, e4.CAP + 1) if (D3["convn"] == c).any()]
        # early-minute self-match by conversation number, people with 3+ calls only
        calls_per_person = g.group_by("person").agg(pl.len().alias("n")).filter(pl.col("n") >= 3)
        d3 = d.filter(pl.col("person").is_in(calls_per_person["person"].to_list()))
        people, callw = codes(d3["person"].to_numpy()), codes(d3["call"].to_numpy())
        W = dict(person=people, call=callw, n_people=int(people.max() + 1), n_calls=int(callw.max() + 1))
        y = zs(d3[f].to_numpy().astype(float))
        own = e2.patterns(W, y)[0]
        g3 = g.filter(pl.col("person").is_in(calls_per_person["person"].to_list()))
        cn = np.minimum(rank_in_person(codes(g3["person"].to_numpy()), g3["day"].to_numpy().astype(float), codes(g3["call"].to_numpy())), e4.CAP)
        convn = d3.select("call").join(pl.DataFrame(dict(call=g3["call"], cn=cn)), on="call", how="left")["cn"].to_numpy()
        s = (d3["minute"].to_numpy() < 6.0) & np.isfinite(own)
        X = np.column_stack([np.ones(s.sum()), own[s], convn[s], own[s] * convn[s]])
        fit = cr.Crossed(X, [people[s], codes(d3["partner"].to_numpy())[s], codes(d3["conv"].to_numpy())[s]]).fit(y[s])
        out.update(early_people=int(np.unique(people[s]).size), early_windows=int(s.sum()), early_selfmatch_coef=float(fit["beta"][1]),
                   early_selfmatch_x_convnum=float(fit["beta"][3]), early_selfmatch_x_convnum_se=float(fit["se"][3]),
                   early_selfmatch_x_convnum_z=float(fit["beta"][3] / fit["se"][3]))
        return dict(row=out, levels=levels), None, ""
    except Exception as e:
        return None, type(e).__name__, ""
# ----------------------------------------------------------------------------------------------- opening-stretch check (descriptive)
def icc1(groups):
    """One-way random ICC(1) from a list of arrays (one per person; values of single stretches), unbalanced (k0 of Shrout & Fleiss / Searle)."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 1]
    n = np.array([g.size for g in groups])
    N, a = n.sum(), len(groups)
    if a < 3 or N - a < 1:
        return float("nan"), a, int(N)
    grand = np.concatenate(groups).mean()
    ssb = float(sum(g.size * (g.mean() - grand) ** 2 for g in groups))
    ssw = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    msb, msw = ssb / (a - 1), ssw / (N - a)
    k0 = (N - (n ** 2).sum() / N) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw)), a, int(N)
def opening_icc(d, corpus, features, size, seed):
    """Author decision 29 Nov 2026 (descriptive only, no rule depends on it): between-person share of single 250-word stretches
    by stretch position (1st, 2nd, 3rd and later), ICC(1), one stretch per episode or call per position (for 3rd and later one stretch drawn at random,
    seeded), people with 2 or more episodes or calls holding that position. SPoRC: solo and guest episodes; CANDOR (the comparison, no
    introductions): all eligible calls. Rows per feature and the mean over features."""
    pid, cid = ("host", "episode") if corpus == "sporc" else ("person", "conv")
    w = d.filter(pl.col("size") == size)
    if corpus == "sporc":
        w = w.filter(pl.col("etype").is_in(["solo", "guest"]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 12, crc(corpus)]))
    w = w.with_columns(pl.Series("_u", rng.random(w.height)))
    rows = []
    for label, sel in (("1", pl.col("pos") == 1), ("2", pl.col("pos") == 2), ("3_and_later", pl.col("pos") >= 3)):
        one = w.filter(sel).sort(pid, cid, "_u").unique([pid, cid], keep="first", maintain_order=True)
        keep = one.group_by(pid).agg(pl.len().alias("n")).filter(pl.col("n") >= 2)[pid]
        one = one.filter(pl.col(pid).is_in(keep.to_list())).sort(pid, cid)
        vals = []
        for f in features:
            g = one.filter(pl.col(f).is_not_null() & pl.col(f).is_not_nan())
            parts = [x[f].to_numpy() for x in g.partition_by(pid, maintain_order=True)]
            v, a, N = icc1(parts)
            vals.append(v)
            rows.append(dict(row_type="feature", corpus=corpus, feature=f, stretch_position=label, people=a, stretches=N, between_person_share=v))
        rows.append(dict(row_type="mean_over_features", corpus=corpus, feature="", stretch_position=label, people=int(one[pid].n_unique()), stretches=int(one.height),
                         between_person_share=float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")))
    return rows
def run_icc(data, S, out):
    """opening_stretch_icc.csv for the corpora present in `data`. Returns (rows, errors, seconds)."""
    t0 = time.time()
    rows = []
    if "sporc" in data:
        rows += opening_icc(data["sporc"], "sporc", SPORC_FEATURES, S.exp2_words, S.seed)
    if "candor" in data:
        rows += opening_icc(data["candor"], "candor", CANDOR_FEATURES, S.exp2_words, S.seed)
    write_rows(Path(out) / "opening_stretch_icc.csv", rows)
    return rows, 0, time.time() - t0
# ----------------------------------------------------------------------------------------------- runners
def run_pool(fn, tasks, data, S, nw, mn):
    if nw <= 1:
        _init(data, S)
        return [fn(t) for t in tasks]
    res = []
    with mp.Pool(nw, initializer=_init, initargs=(data, S)) as pool:
        for r in pool.imap_unordered(fn, par.guarded(iter(tasks), mn), chunksize=1):
            res.append(r)
    return res
def _row_key(r):
    """Order by the label-like cells (numbers numerically, text as text); float result cells are left out."""
    return tuple((0, float(v), "") if isinstance(v, (int, bool)) and not isinstance(v, float) else (1, 0.0, str(v))
                 for v in r.values() if not isinstance(v, float))


def write_rows(path, rows):
    rows = sorted(rows, key=_row_key)     # parallel workers finish in any order; fixed row order keeps reruns identical
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows([{k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
def check_numbers_only(paths):
    """Cells counted and cells that are neither numbers, empty, True/False/nan nor a fixed label."""
    cells = bad = 0
    for p in paths:
        with open(p) as fh:
            for r in csv.DictReader(fh):
                for v in r.values():
                    cells += 1
                    if v in ("", "True", "False", "nan") or v in LABELS or re.fullmatch(r"[KR]\d+", v):        # category keys (K01..) and rehearsal groups (R0, R1)
                        continue
                    try:
                        float(v)
                    except ValueError:
                        bad += 1
    return cells, bad
def run_exp1(data, S, out, nw=1, mn=0, features=None):
    """Exp 1 at the main window size and the 1,000-word sensitivity, plus the H1 tables. Returns (rows, errors, seconds)."""
    t0 = time.time()
    cf = [f for f in CANDOR_FEATURES if features is None or f in features]
    sf = [f for f in SPORC_FEATURES if features is None or f in features]
    tasks = []
    for size in (S.exp1_words, 1000):
        if "candor" in data:
            tasks += [("candor", "all", f, size) for f in cf]
        if "sporc" in data:
            tasks += [("sporc", sub, f, size) for sub in ("all", "solo", "guest") for f in sf]
    res = run_pool(exp1_task, tasks, data, S, nw, mn)
    rows = sorted((r[0] for r in res if r[0]), key=lambda r: (r["window_words"], r["corpus"], r["subset"], r["feature"]))
    errs = sum(1 for r in res if r[1])
    main = [r for r in rows if r["window_words"] == S.exp1_words]
    write_rows(Path(out) / "exp1_trait_state.csv", main)
    write_rows(Path(out) / "exp1_trait_state_words1000.csv", [r for r in rows if r["window_words"] == 1000])
    feats, fams = h1_tables(main, S.h1_low_contrast)
    write_rows(Path(out) / "exp1_h1_features.csv", feats)
    write_rows(Path(out) / "exp1_h1_families.csv", fams)
    return rows, errs, time.time() - t0
def run_exp2(data, S, out, nw=1, mn=0, features=None):
    """Exp 2 for CANDOR at the main settings, the appendix bins, the spread by bin and the sensitivities. Returns (log rows, errors, seconds)."""
    t0 = time.time()
    cf = [f for f in CANDOR_FEATURES if features is None or f in features]
    def task(ds, f, size, variant):
        return dict(dataset=ds, corpus="candor", subset="all", feature=f, size=size, variant=variant)
    main_t = [task("candor", f, S.exp2_words, "main") for f in cf]
    sens_t = [task("candor", f, 500, "words500") for f in cf] + [task("candor", f, S.exp2_words, "position") for f in cf]
    if "candor_audiophile" in data:
        sens_t += [task("candor_audiophile", f, S.exp2_words, "audiophile") for f in AUDIOPHILE_FEATURES if features is None or f in features]
    log = []
    def collect(name, tasks, summary_file, curve_file, notes_file):
        t1 = time.time()
        res = run_pool(exp2_task, tasks, data, S, nw, mn)
        ok = [r[0] for r in res if r[0]]
        write_rows(Path(out) / summary_file, sorted((s for r in ok for s in r["summary"]), key=lambda r: (r["variant"], r["feature"], r["curve"])))
        write_rows(Path(out) / curve_file, [c for r in ok for c in r["curve"]])
        write_rows(Path(out) / notes_file, [n for r in ok for n in r["notes"]])
        log.append(dict(stage=name, tasks=len(tasks), ok=len(ok), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                        seconds=round(time.time() - t1, 1)))
    collect("exp2_main", main_t, "exp2_summary.csv", "exp2_curves.csv", "exp2_notes.csv")
    collect("exp2_sensitivities", sens_t, "exp2_sensitivity_summary.csv", "exp2_sensitivity_curves.csv", "exp2_sensitivity_notes.csv")
    t1 = time.time()
    sp = run_pool(spread_task, [("candor", "candor", f, S.exp2_words) for f in cf], data, S, nw, mn)
    write_rows(Path(out) / "exp2_spread_by_bin.csv", [x for r in sp if r[0] for x in r[0]])
    log.append(dict(stage="exp2_spread", tasks=len(sp), ok=sum(1 for r in sp if r[0] is not None), errors=sum(1 for r in sp if r[1]), skipped=0,
                    seconds=round(time.time() - t1, 1)))
    t1 = time.time()
    lb = run_pool(late_bins_task, [("candor", "candor", f, S.exp2_words) for f in cf], data, S, nw, mn)
    write_rows(Path(out) / "exp2_appendix_bins_after_33.csv", [x for r in lb if r[0] for x in r[0]])
    log.append(dict(stage="exp2_appendix_bins", tasks=len(lb), ok=sum(1 for r in lb if r[0] is not None), errors=sum(1 for r in lb if r[1]), skipped=0,
                    seconds=round(time.time() - t1, 1)))
    return log, sum(r["errors"] for r in log), time.time() - t0
def run_exp3(data, S, out, cat, qualifying, cat_source, nw=1, mn=0, features=None):
    """Experiment 3 on the host windows (12 shared features): host-only curves by type within qualifying categories, the category-weighted guest-minus-
    solo difference, the host description table, the within-host check and the stretch-position sensitivity. Returns (log rows, errors, seconds)."""
    t0 = time.time()
    sf = [f for f in SPORC_FEATURES if features is None or f in features]
    s3_all, info = prepare_exp3(data["sporc"], cat, qualifying, 3)
    both_all = prepare_within_host(data["sporc"], 2)
    s3, both = skip_openings(s3_all, S.skip_first_minutes), skip_openings(both_all, S.skip_first_minutes)
    info.update(skip_first_minutes=S.skip_first_minutes, start_bin_main=start_bin_of("sporc3", "main", S), candor_aligned_start_bin=S.candor_aligned_start_bin)
    d3 = dict(data, sporc3=s3, sporc_both=both, sporc3_all=s3_all)
    write_rows(Path(out) / "exp3_host_description.csv", host_description(s3_all, S.exp2_words))
    write_rows(Path(out) / "exp3_cohort_counts.csv", [dict(category_source=cat_source, **info, within_host_hosts=int(both["host"].n_unique()))])
    log = []
    def task(f, sub, variant, ds="sporc3"):
        return dict(dataset=ds, corpus="sporc", subset=sub, feature=f, size=S.exp2_words, variant=variant)
    def collect(name, tasks, fn, files):
        t1 = time.time()
        res = run_pool(fn, tasks, d3, S, nw, mn)
        ok = [r[0] for r in res if r[0]]
        for fname, key in files:
            write_rows(Path(out) / fname, [x for r in ok for x in r[key]])
        log.append(dict(stage=name, tasks=len(tasks), ok=len(ok), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                        seconds=round(time.time() - t1, 1)))
    collect("exp3_main", [task(f, s, "main") for s in ("solo", "guest") for f in sf], exp2_task,
            [("exp3_summary.csv", "summary"), ("exp3_curves.csv", "curve"), ("exp3_notes.csv", "notes")])
    if "candor" in data:
        collect("exp3_candor_aligned", [dict(dataset="candor", corpus="candor", subset="all", feature=f, size=S.exp2_words, variant="aligned") for f in sf], exp2_task,
                [("exp3_candor_aligned_summary.csv", "summary"), ("exp3_candor_aligned_curves.csv", "curve")])
    collect("exp3_all_minutes", [task(f, s, "main", "sporc3_all") for s in ("solo", "guest") for f in sf], exp2_task,
            [("exp3_sensitivity_all_minutes_summary.csv", "summary"), ("exp3_sensitivity_all_minutes_curves.csv", "curve")])
    collect("exp3_position", [task(f, s, "position", "sporc3_all") for s in ("solo", "guest") for f in sf], exp2_task,
            [("exp3_sensitivity_position_summary.csv", "summary"), ("exp3_sensitivity_position_curves.csv", "curve")])
    for stage, ds, prefix in (("exp3_difference", "sporc3", "exp3_difference"), ("exp3_difference_all_minutes", "sporc3_all", "exp3_sensitivity_all_minutes_difference")):
        t1 = time.time()
        res = run_pool(exp3_diff_task, [(f, ds) for f in sf], d3, S, nw, mn)
        ok = [r[0] for r in res if r[0]]
        write_rows(Path(out) / f"{prefix}.csv", sorted((x for r in ok for x in (r["summary"] if isinstance(r, dict) else r)), key=lambda r: r["feature"]))
        write_rows(Path(out) / f"{prefix}_by_category.csv", [x for r in ok for x in r["categories"]])
        log.append(dict(stage=stage, tasks=len(sf), ok=len(ok), errors=sum(1 for r in res if r[1]), skipped=sum(1 for r in res if r[0] is None and not r[1]),
                        seconds=round(time.time() - t1, 1)))
    collect("exp3_within_host", [(f, s) for s in ("solo", "guest") for f in sf], within_host_task,
            [("exp3_within_host_summary.csv", "summary"), ("exp3_within_host_curves.csv", "curve")])
    return log, sum(r["errors"] for r in log), time.time() - t0
def run_exp4(data, S, out, nw=1, mn=0, features=None):
    """Experiment 4 for the CANDOR features. Returns (rows, errors, seconds)."""
    t0 = time.time()
    cf = [f for f in CANDOR_FEATURES if features is None or f in features]
    res = run_pool(exp4_task, cf, data, S, nw, mn)
    ok = [r[0] for r in res if r[0]]
    write_rows(Path(out) / "exp4_practice.csv", sorted((r["row"] for r in ok), key=lambda r: r["feature"]))
    write_rows(Path(out) / "exp4_levels_by_conversation_number.csv", [x for r in sorted(ok, key=lambda r: r["row"]["feature"]) for x in r["levels"]])
    return [r["row"] for r in ok], sum(1 for r in res if r[1]), time.time() - t0
def run_exp5(data, S, out, features=None):
    """Experiment 5 from the Exp 1 table in `out` and the CANDOR windows (src/exp5_how_much.py). Returns (rows, errors, seconds)."""
    import exp5_how_much as e5
    t0 = time.time()
    rows = e5.run(data["candor"], list(csv.DictReader(open(Path(out) / "exp1_trait_state.csv"))), S.seed, out, features)
    return rows, 0, time.time() - t0
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["exp1", "exp2", "exp3", "exp4", "exp5", "icc", "all"])
    ap.add_argument("--cohort", choices=["pilot", "main"], default="pilot")
    ap.add_argument("--out")
    ap.add_argument("--shuffles", type=int)
    ap.add_argument("--bootstrap", type=int)
    ap.add_argument("--exp1-bootstrap", type=int)
    ap.add_argument("--features")
    a = ap.parse_args(argv)
    if a.cohort == "main" and os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("refused: --cohort main is run only by scripts/run_main.sh (STUDY1_MAIN_RUN=1)")
    over = {k: v for k, v in dict(shuffles=a.shuffles, bootstraps=a.bootstrap, exp1_bootstrap=a.exp1_bootstrap).items() if v is not None}
    S = Settings.from_config(**over)
    out = Path(a.out or (ROOT / ("pilot_v2/main_pipeline" if a.cohort == "pilot" else "outputs/tables")))
    out.mkdir(parents=True, exist_ok=True)
    nw, mn = par.workers()
    data = load_windows(a.cohort)
    feats = a.features.split(",") if a.features else None
    info = dict(cohort=a.cohort, settings={f.name: getattr(S, f.name) for f in fields(S)}, workers=nw)
    if a.what in ("exp1", "all"):
        rows, errs, secs = run_exp1(data, S, out, nw, mn, feats)
        info["exp1"] = dict(fits=len(rows), errors=errs, seconds=round(secs, 1))
    if a.what in ("exp2", "all"):
        log, errs, secs = run_exp2(data, S, out, nw, mn, feats)
        info["exp2"] = dict(stages=log, errors=errs, seconds=round(secs, 1))
    if a.what in ("exp3", "all"):
        cat, qual, src = sporc_categories(a.cohort)
        log, errs, secs = run_exp3(data, S, out, cat, qual, src, nw, mn, feats)
        info["exp3"] = dict(stages=log, errors=errs, seconds=round(secs, 1))
    if a.what in ("exp4", "all"):
        rows, errs, secs = run_exp4(data, S, out, nw, mn, feats)
        info["exp4"] = dict(features=len(rows), errors=errs, seconds=round(secs, 1))
    if a.what in ("icc", "all"):
        rows, errs, secs = run_icc(data, S, out)
        info["icc"] = dict(rows=len(rows), errors=errs, seconds=round(secs, 1))
    if a.what in ("exp5", "all"):
        rows, errs, secs = run_exp5(data, S, out, feats)
        info["exp5"] = dict(rows=len(rows), errors=errs, seconds=round(secs, 1))
    print(json.dumps(info, default=str))
if __name__ == "__main__":
    main()
