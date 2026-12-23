"""R7: end-to-end run of Experiments 1-4 on the set-aside pilot people (CANDOR) and pilot hosts (SPoRC). Results are NOT interpreted.
Pipeline: no redaction; PROPN tokens excluded (src/e2e_features.py). Only pilot people and hosts are read; the main cohorts are not.
Partner words of the pilot people's own conversations are counted only as the denominator of the backchannel rate (counts, no text kept).
Usage   python src/e2e_pilot.py build      (feature windows -> data/derived/e2e_*.parquet, local only)
        python src/e2e_pilot.py run        (Experiments 1-4 -> pilot_v2/e2e_*.csv, e2e_run_log.csv, run_manifest.json)
FIXED RULES (R7; written before the run; pass rule of the analysis plan: runs without errors, tests pass, outputs hold only keys, minutes, numbers)
  Windows: 250 words (minute tags; Exp 2, 3, 4) and 500 words (Exp 1). Standardisation (z-score) within corpus and window size, per feature.
  Exp 1: REML trait-state model with conversation number and date (src/exp1_trait_state.py), 1000 person-clustered bootstrap replicates (plan section 8),
         CANDOR 16 features, SPoRC 12; SPoRC fitted for solo + guest episodes together and separately; counting-noise ratio for the rate features.
  Exp 2: CANDOR own-pattern self-match curve, FULL crossed model in every shuffle and bootstrap replicate (200 + 200, as in R4), bins 0..10
         (0-33 min), bins kept while >= 20 people (pilot set has 50 people; main run uses 50). Partner (convergence) curve only for calls whose
         partner is also a pilot person with another eligible call (point curve, full model).
  Exp 3: SPoRC host-only version of Exp 2 for solo and for guest episodes separately (own pattern from the host's other episodes of the same
         type; no partner term), bins kept while >= 5 hosts; minutes counted from the first turn of the episode (the show-introduction end is
         not detected in this run); the CANDOR rung is the Exp 2 result. Matching within show category is not run (rules not in config).
  Exp 4: CANDOR people with >= 3 calls: FULL mixed model on person-call means (conversation number, days since previous call, date, total calls),
         the same on people with >= 5 calls, early-minute (first 6 min) self-match by conversation number.
  Workers: parallel.workers from configs/study.yaml, memory guard parallel.min_free_gb.
"""
from __future__ import annotations
import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import polars as pl
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import par  # noqa: E402
import study_paths  # noqa: E402
import e2e_features as ef  # noqa: E402
DER = ROOT / "data/derived"
OUT = ROOT / "pilot_v2"
CWIN, LWIN = 250, 500
GAP_S = 1.0
_nlp = None
def init_worker():
    global _nlp
    _nlp = ef.load_nlp()
def merged_time(intervals, gap=GAP_S):
    tot, cur = 0.0, None
    for a, b in sorted(intervals):
        if cur is None:
            cur = [a, b]
        elif a - cur[1] <= gap:
            cur[1] = max(cur[1], b)
        else:
            tot += cur[1] - cur[0]
            cur = [a, b]
    return tot + (cur[1] - cur[0] if cur else 0.0)
def channel_flags(nlp, words):
    """PROPN flag per pre-tokenised channel word (True = keep)."""
    from spacy.tokens import Doc
    doc = Doc(nlp.vocab, words=[w.replace(" ", "_") for w in words])
    for _, proc in nlp.pipeline:
        doc = proc(doc)
    return [t.pos_ != "PROPN" for t in doc]
def flat(row, prefix, feats):
    for f, r in feats.items():
        row[f] = r["value"]
        row[f + "__num"] = r["num"]
        row[f + "__den"] = r["den"]
    return row
# ----------------------------------------------------------------------------------------------- CANDOR windows
def candor_task(t):
    """One pilot person-call -> window rows (250 and 500 words). Returns (rows, error_type or None)."""
    try:
        key = t["key"]
        own = ef.tag_parts(_nlp, t["own_parts"])
        partner = ef.tag_parts(_nlp, t["partner_parts"])
        ptimes = np.array([x[1] for x in partner])
        bc = t["bc"]                       # list of (time, n_backchannel_words)
        cw = None
        if t["channel"]:
            ws = t["channel"]
            flags = channel_flags(_nlp, [w[2] for w in ws])
            cw = [(a, b) for (a, b, _), ok in zip(ws, flags) if ok]
        rows = []
        for n in (CWIN, LWIN):
            for k, w in enumerate(ef.cut_windows(own, n)):
                a, b = w["t_first"], w["t_next"]
                feats = ef.window_features(w["words"], n)
                if cw is None:
                    feats["speech_rate"] = ef._row(reason="no_valid_channel_mapping")
                else:
                    iv = [(s, e) for s, e in cw if a <= s < b]
                    m = merged_time(iv)
                    feats["speech_rate"] = (ef._row(60.0 * len(iv) / m, len(iv), m / 60.0) if m > 0 and len(iv) >= 50
                                            else ef._row(reason="too_little_speech_in_span"))
                pw = int(((ptimes >= a) & (ptimes < b)).sum())
                nb = sum(c for tm, c in bc if a <= tm < b)
                feats["backchannel_rate"] = ef._row(100.0 * nb / pw, nb, pw) if pw > 0 else ef._row(reason="zero_partner_words")
                row = dict(person=key[0], conv=key[1], partner=key[2], day=key[3], size=n, k=k, minute=w["tag_min"])
                rows.append(flat(row, "", feats))
        return rows, None
    except Exception as e:  # counted, never printed with content
        return [], type(e).__name__
def build_candor():
    import core
    import run_step2 as s2
    t0 = time.time()
    nw, mn = par.workers()
    surv, rev, tt = s2.load()
    pk, ck = {}, {}
    for r in csv.DictReader(open(ROOT / "data/private/candor_key_map.csv")):
        (pk if r["kind"] == "person" else ck)[r["corpus_id"]] = r["key"]
    pc, cv, dropped = s2.process(surv, rev, tt, pk, ck)
    aside = pl.read_csv(ROOT / "data/private/candor_pilot_set_aside.csv")
    uids = set(aside["corpus_user_id"].to_list())
    pc = pc.filter(pl.col("uid").is_in(list(uids)) & (pl.col("own") >= core.MIN_OWN_WORDS))
    calls = {(r["cid"], r["uid"]): r["date"] for r in pc.iter_rows(named=True)}
    cids = {c for c, _ in calls}
    prim = tt.filter(pl.col("is_primary") & pl.col("conversation_id").is_in(list(cids))).sort(["conversation_id", "turn_id"])
    nonprim = tt.filter(~pl.col("is_primary") & pl.col("conversation_id").is_in(list(cids)))
    first_turn = {k[0]: int(g["turn_id"].min()) for k, g in prim.group_by("conversation_id")}
    spans = {k[0]: g.sort("t0") for k, g in prim.group_by("conversation_id")}
    speakers = {}
    parts = {}
    for r in prim.iter_rows(named=True):
        c, u = r["conversation_id"], r["speaker"]
        speakers.setdefault(c, set()).add(u)
        if r["turn_id"] in dropped[c] or r["turn_id"] == first_turn[c] or not r["start"] or not r["stop"]:
            continue
        parts.setdefault((c, u), []).append((ef_clean(r["utterance"]), r["start"][0], r["stop"][-1]))
    bcs = {}
    for r in nonprim.iter_rows(named=True):
        c, u = r["conversation_id"], r["speaker"]
        if r["turn_id"] in dropped[c] or r["t0"] is None:
            continue
        nb = sum(w for w, t in zip(r["n_words"], r["utterance_type"]) if t == "backchannel")
        if nb:
            bcs.setdefault((c, u), []).append((float(r["t0"]), int(nb)))
    # channel -> speaker mapping (valid calls only; rule of pilot 1, as in run_v2_gates)
    chan = {}
    z = study_paths.open_candor_raw(ROOT)
    valid_calls = 0
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        cid = name.split("--")[0].split("/")[-1]
        if cid not in cids or cid not in spans:
            continue
        items = json.loads(z.read(name))["results"]["items"]
        words = [i for i in items if i["type"] == "pronunciation" and i.get("start_time") and i.get("end_time")]
        sp = spans[cid]
        st, en, spk = sp["t0"].to_numpy(), sp["t1"].to_numpy(), sp["speaker"].to_list()
        votes: dict = {}
        for i in words:
            mid = (float(i["start_time"]) + float(i["end_time"])) / 2
            j = int(np.searchsorted(st, mid, side="right")) - 1
            if j >= 0 and mid <= en[j]:
                votes.setdefault(i["channel_label"], {}).setdefault(spk[j], 0)
                votes[i["channel_label"]][spk[j]] += 1
        good, chosen = len(votes) == 2 and len(words) > 0, {}
        if good:
            for ch, v in votes.items():
                tot = sum(v.values())
                top = max(v, key=v.get)
                chosen[ch] = top
                if tot < 50 or v[top] / tot < 0.8:
                    good = False
            good = good and len(set(chosen.values())) == 2
        if not good:
            continue
        valid_calls += 1
        kept = sp.filter(~pl.col("turn_id").is_in(list(dropped[cid])))
        if kept.height == 0:
            continue
        lo, hi = float(kept["t0"].min()), float(kept["t1"].max())
        for ch, u in chosen.items():
            if (cid, u) in calls:
                chan[(cid, u)] = [(float(i["start_time"]), float(i["end_time"]), i["alternatives"][0]["content"])
                                  for i in words if i["channel_label"] == ch and lo <= float(i["start_time"]) <= hi
                                  and i["alternatives"][0]["content"].strip()]
    dates = {k: v for k, v in calls.items()}
    alld = pl.Series(list(dates.values())).str.to_date(strict=False)
    day0 = alld.min()
    dnum = dict(zip(dates.keys(), (alld - day0).dt.total_days().to_list()))
    tasks = []
    for (c, u) in sorted(calls):
        other = [s for s in speakers.get(c, set()) if s != u]
        q = other[0] if other else None
        tasks.append(dict(key=(pk[u], ck[c], pk.get(q, "none"), int(dnum[(c, u)])), own_parts=parts.get((c, u), []),
                          partner_parts=parts.get((c, q), []) if q else [], bc=bcs.get((c, u), []), channel=chan.get((c, u))))
    rows, errs = [], 0
    par.wait_memory(mn)
    with mp.Pool(nw, initializer=init_worker) as pool:
        for r, e in pool.imap_unordered(candor_task, par.guarded(iter(tasks), mn), chunksize=2):
            rows += r
            errs += e is not None
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(DER / "e2e_candor_windows.parquet")
    info = dict(person_calls=len(tasks), people=len({t["key"][0] for t in tasks}), calls_valid_channel_mapping=sum(1 for t in tasks if t["channel"]),
                windows_250=int((df["size"] == CWIN).sum()), windows_500=int((df["size"] == LWIN).sum()), errors=errs,
                seconds=round(time.time() - t0, 1), workers=nw)
    print(info, flush=True)
    return info
def ef_clean(text):
    import core
    from extract_features import normalize
    return normalize(core.clean(text))
# ----------------------------------------------------------------------------------------------- SPoRC windows
def sporc_task(t):
    try:
        stream = ef.tag_parts(_nlp, t["parts"])
        rows = []
        for n in (CWIN, LWIN):
            for k, w in enumerate(ef.cut_windows(stream, n)):
                feats = ef.window_features(w["words"], n, with_fillers=False)
                row = dict(host=t["host"], episode=t["episode"], etype=t["etype"], day=t["day"], week=t["week"], size=n, k=k,
                           minute=w["tag_min"])
                rows.append(flat(row, "", feats))
        return rows, None
    except Exception as e:
        return [], type(e).__name__
def build_sporc():
    import pyarrow.parquet as pq
    from audit_sporc import load_cfg
    from extract_features import normalize
    t0 = time.time()
    nw, mn = par.workers()
    cfg = load_cfg(ROOT)
    coh = list(csv.DictReader(open(DER / "pilot_cohort.csv")))
    km = pl.read_csv(ROOT / "data/private/key_map.csv")
    ep = dict(zip(km.filter(pl.col("kind") == "episode")["study_key"], km.filter(pl.col("kind") == "episode")["corpus_id"]))
    hn = dict(zip(km.filter(pl.col("kind") == "host")["study_key"], km.filter(pl.col("kind") == "host")["host_name_normalized"]))
    meta = ROOT / cfg["sporc"]["local_dir"] / "metadata"
    ec = pl.read_parquet(meta / "episode_catalog.parquet", columns=["episode_id", "podcast_id", "num_main_speakers"])
    em = pl.read_parquet(meta / "episode_metrics.parquet", columns=["episode_id", "guest_word_count"])
    info = ec.join(em, on="episode_id", how="left")
    e2p = dict(zip(info["episode_id"], info["podcast_id"]))
    e2n = dict(zip(info["episode_id"], info["num_main_speakers"]))
    e2g = dict(zip(info["episode_id"], info["guest_word_count"]))
    tasks, cache = [], {}
    for r in coh:
        e = ep[r["episode_key"]]
        pid = e2p[e]
        if pid not in cache:
            cache.clear()
            cache[pid] = pq.read_table(ROOT / f"data/audit_cache/{pid}.parquet").to_pandas()
        t = cache[pid]
        t = t[(t.episode_id == e) & (t.turn_text.str.strip() != "")].sort_values("turn_count")
        t_zero = float(t.start_time.min())
        host = hn[r["host_key"]].lower()
        h = t[t.inferred_speaker_name.str.lower().str.strip() == host]
        n_main, gw = e2n.get(e), e2g.get(e)
        etype = "solo" if n_main == 1 else ("guest" if n_main == 2 and (gw or 0) >= 300 else "other")
        tasks.append(dict(host=r["host_key"], episode=r["episode_key"], etype=etype, day=int(r["day_offset"]), week=int(r["week"]),
                          parts=[(normalize(x.turn_text), float(x.start_time) - t_zero, float(x.end_time) - t_zero) for x in h.itertuples()]))
    rows, errs = [], 0
    with mp.Pool(nw, initializer=init_worker) as pool:
        for r, e in pool.imap_unordered(sporc_task, par.guarded(iter(tasks), mn), chunksize=2):
            rows += r
            errs += e is not None
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(DER / "e2e_sporc_windows.parquet")
    info = dict(episodes=len(tasks), hosts=len({t["host"] for t in tasks}), solo=sum(t["etype"] == "solo" for t in tasks),
                guest=sum(t["etype"] == "guest" for t in tasks), other=sum(t["etype"] == "other" for t in tasks),
                windows_250=int((df["size"] == CWIN).sum()), windows_500=int((df["size"] == LWIN).sum()), errors=errs,
                seconds=round(time.time() - t0, 1), workers=nw)
    print(info, flush=True)
    return info
# ----------------------------------------------------------------------------------------------- experiments
SEED = 20261210
N_SHUFFLE, N_BOOT, EXP1_BOOT = 200, 200, 1000
MIN_PEOPLE_CANDOR, MIN_PEOPLE_SPORC, MAX_BIN = 20, 5, 10
BINOM = {"i_rate": 1, "we_rate": 1, "you_rate": 1, "pronoun_rate": 1, "preposition_rate": 1, "auxiliary_rate": 1, "negation_rate": 1,
         "conjunction_rate": 1, "noun_rate": 1, "verb_rate": 1, "adverb_rate": 1, "filler_rate": 1e6, "um_ratio": 1}
_G = {}
def _init(data):
    _G.update(data)
def codes(a):
    return np.unique(np.asarray(a), return_inverse=True)[1]
def zs(v):
    return (v - np.mean(v)) / np.std(v)
def feat_table(corpus, size, f):
    """Valid windows of one feature: dict of numpy arrays."""
    d = _G[corpus]
    d = d.filter((pl.col("size") == size) & pl.col(f).is_not_null() & pl.col(f).is_not_nan())
    return d
def rank_in_person(owner, day, tie):
    order = np.lexsort((tie, day, owner))
    rank = np.empty(owner.size)
    cnt = np.bincount(owner)
    start = np.cumsum(cnt) - cnt
    rank[order] = np.arange(owner.size) - np.repeat(start, cnt) + 1
    return rank
def exp1_task(t):
    """Experiment 1 for one (corpus, subset, feature). Returns (row or None, error_type or None, note)."""
    try:
        import exp1_trait_state as e1
        import exp1_variance as ev
        corpus, subset, f = t
        d = feat_table(corpus, LWIN, f)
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
        n, S, Q, ow = ev.session_stats(y, pid, sid)
        # session order = sid order = sorted by person, day
        day = sess[day_c].to_numpy().astype(float)
        convn = rank_in_person(owner_s, day, np.arange(owner_s.size))
        if np.std(convn) == 0 or np.std(day) == 0:
            return None, None, "no_variation_in_conversation_number_or_date"
        Z = np.column_stack([np.ones(owner_s.size), zs(convn), zs(day)])
        fit = e1.fit_reml_x(n, S, Q, ow, Z)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, hash_str(f"{corpus}{subset}{f}")]))
        bs = e1.cluster_bootstrap_x(n, S, Q, ow, Z, EXP1_BOOT, rng, warm=(fit["sp"], fit["ss"], fit["se"]))
        ci = {k: ev.pct_interval([b[k] for b in bs]) for k in ("share_p", "share_s", "share_e")}
        beta = e1.beta_hat(n, S, ow, Z, fit["sp"], fit["ss"], fit["se"])
        nbar = float(np.mean(n))
        tot = fit["sp"] + fit["ss"] + fit["se"]
        row = dict(corpus=corpus, subset=subset, feature=f, window_words=LWIN, people=int(ow.max() + 1), sessions=int(n.size),
                   windows=int(y.size), var_person=fit["sp"], var_conversation=fit["ss"], var_window=fit["se"],
                   person_share=fit["share_p"], person_share_lo=ci["share_p"][0], person_share_hi=ci["share_p"][1],
                   conversation_share=fit["share_s"], conversation_share_lo=ci["share_s"][0], conversation_share_hi=ci["share_s"][1],
                   window_share=fit["share_e"], reliability=1 - fit["share_e"],
                   reliability_conversation_mean=(fit["sp"] + fit["ss"]) / (fit["sp"] + fit["ss"] + fit["se"] / nbar),
                   within_person_sd=float(np.sqrt(fit["ss"] + fit["se"])), b_conv_per_sd=float(beta[1]), b_date_per_sd=float(beta[2]),
                   converged=fit["converged"], boundary=fit["boundary"], boot_reps=len(bs), boot_nonfinite=int(sum(not np.isfinite(b["share_p"]) for b in bs)))
        if f in BINOM and d[f + "__den"].null_count() == 0:
            p = d[f + "__num"].to_numpy() / d[f + "__den"].to_numpy()
            bv = float(np.mean(p * (1 - p) / d[f + "__den"].to_numpy())) * BINOM[f]
            row["counting_noise_variance"] = bv
            row["window_variance_over_counting_noise"] = fit["se"] / bv if bv > 0 else float("nan")
        return row, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def hash_str(s):
    import zlib
    return zlib.crc32(s.encode())
def make_w(d, pid_c, call_c, conv_c, partner, partner_in, min_people):
    import exp2_minutes as e2
    return e2.make_windows(codes(d[pid_c].to_numpy()), codes(d[call_c].to_numpy()), codes(d[conv_c].to_numpy()), partner, partner_in,
                           d["minute"].to_numpy(), min_people, MAX_BIN)
def exp2_task(t):
    """Experiment 2 (CANDOR) or 3 (SPoRC host-only, subset = solo|guest) for one feature. Returns (rows dict or None, error, note)."""
    try:
        import crossed_reml as cr
        import exp2_minutes as e2
        corpus, subset, f = t
        d = feat_table(corpus, CWIN, f)
        if corpus == "sporc":
            d = d.filter(pl.col("etype") == subset)
            if d.height < 40:
                return None, None, "too_few_windows"
            person = codes(d["host"].to_numpy())
            call = d["episode"].to_numpy()
            W = e2.make_windows(person, codes(call), codes(call), np.zeros(d.height, int), np.zeros(d.height, bool), d["minute"].to_numpy(),
                                MIN_PEOPLE_SPORC, MAX_BIN)
            factor = False
        else:
            people = sorted(set(d["person"].to_list()))
            pidx = {p: i for i, p in enumerate(people)}
            extra = {}
            partner = np.array([pidx[q] if q in pidx else extra.setdefault(q, len(people) + len(extra)) for q in d["partner"].to_list()])
            partner_in = np.array([q in pidx for q in d["partner"].to_list()])
            person = np.array([pidx[p] for p in d["person"].to_list()])
            W = e2.make_windows(person, codes(d["person"].to_numpy().astype(str) + d["conv"].to_numpy().astype(str)), codes(d["conv"].to_numpy()),
                                partner, partner_in, d["minute"].to_numpy(), MIN_PEOPLE_CANDOR, MAX_BIN)
            factor = True
        # make_windows drops windows outside the kept bins: rebuild the matching y with the same mask
        bn = np.floor(d["minute"].to_numpy() / e2.BIN_MIN).astype(int)
        keep = (bn >= 0) & (bn <= W["n_bins"] - 1)
        y = zs(d[f].to_numpy().astype(float))[keep]
        if W["n_bins"] < 2 or W["person"].size < 40:
            return None, None, "too_few_bins_or_windows"
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2 if corpus == "candor" else 3, hash_str(f"{subset}{f}")]))
        res = e2.analyze_full(W, y, rng, N_SHUFFLE, N_BOOT, partner_factor=factor)
        bins = [int((W["bin"] == b).sum()) for b in range(W["n_bins"])]
        pb = [int(np.unique(W["person"][W["bin"] == b]).size) for b in range(W["n_bins"])]
        summ = dict(corpus=corpus, subset=subset, feature=f, people=int(np.unique(W["person"]).size), bins=W["n_bins"],
                    windows=int(W["person"].size), plateau_bin=int(res["plateau"]), rise=res["rise"], rise_lo=res["rise_lo"], rise_hi=res["rise_hi"],
                    p_shuffle=res["p_shuffle"], detected=res["detected"], seconds_point_curve=res["t_point_curve"],
                    seconds_per_shuffle=res["t_shuffle_curve"], seconds_per_bootstrap=res["t_boot_curve"])
        curve = [dict(corpus=corpus, subset=subset, feature=f, curve="self_match", bin=b, minute_start=3.0 * b, people=pb[b], windows=bins[b],
                      coefficient=float(res["beta"][b]), se=float(res["se"][b])) for b in range(W["n_bins"])]
        # convergence (partner pattern) curve, CANDOR only, bins with >= 25 usable windows
        if corpus == "candor":
            own = e2.patterns(W, y)[0]
            z = e2.partner_pattern(W, y)
            ok = np.isfinite(own) & np.isfinite(z)
            for b in range(W["n_bins"]):
                s = ok & (W["bin"] == b)
                row = dict(corpus=corpus, subset=subset, feature=f, curve="convergence", bin=b, minute_start=3.0 * b,
                           people=int(np.unique(W["person"][s]).size), windows=int(s.sum()), coefficient=float("nan"), se=float("nan"))
                if s.sum() >= 25:
                    X = np.column_stack([np.ones(s.sum()), own[s], z[s]])
                    fit = cr.Crossed(X, [W["person"][s], W["partner"][s], W["conv"][s]]).fit(y[s])
                    row["coefficient"], row["se"] = float(fit["beta"][2]), float(fit["se"][2])
                curve.append(row)
        return dict(summary=summ, curve=curve), None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def exp4_task(t):
    """Experiment 4 for one feature: FULL mixed model on person-call means (people with >=3 calls, and >=5 calls), early-minute self-match."""
    try:
        import exp2_minutes as e2
        import exp4_practice as e4
        _, _, f = t
        d = feat_table("candor", CWIN, f)
        d = d.with_columns((pl.col("person") + pl.col("conv")).alias("call"))
        g = d.group_by("call").agg(pl.col("person").first(), pl.col("partner").first(), pl.col("day").first(), pl.col(f).mean().alias("y"), pl.len().alias("n"))
        ymean = g["y"].to_numpy()
        sd = float(np.std(d[f].to_numpy()))
        mu = float(np.mean(d[f].to_numpy()))
        ycall = (ymean - mu) / sd
        callid = codes(g["call"].to_numpy())
        out = dict(feature=f, calls=int(g.height))
        for label, mc in (("3plus", 3), ("5plus", 5)):
            D = e4.build_calls(codes(g["person"].to_numpy()), codes(g["partner"].to_numpy()), callid, g["day"].to_numpy(), g["n"].to_numpy(), min_calls=mc)
            yy = ycall[D["conv"].astype(int)]
            bf, sf = e4.fit_full(D, yy)
            ba, sa = e4.fit_fast(D, yy)
            out.update({f"people_{label}": D["n_people"], f"calls_{label}": int(D["person"].size), f"convnum_coef_full_{label}": bf,
                        f"convnum_se_full_{label}": sf, f"convnum_coef_fast_{label}": ba, f"convnum_se_fast_{label}": sa})
        # early-minute self-match by conversation number
        people = codes(d["person"].to_numpy())
        callw = codes(d["call"].to_numpy())
        W = dict(person=people, call=callw, n_people=int(people.max() + 1), n_calls=int(callw.max() + 1))
        y = zs(d[f].to_numpy().astype(float))
        own = e2.patterns(W, y)[0]
        cn = rank_in_person(codes(g["person"].to_numpy()), g["day"].to_numpy().astype(float), callid)
        cn = np.minimum(cn, e4.CAP)
        convn_call = dict(zip(g["call"].to_list(), cn))
        convn = np.array([convn_call[c] for c in d["call"].to_list()])
        b, se = e4.early_selfmatch_by_conv(own, y, convn, d["minute"].to_numpy(), people)
        out.update(early_selfmatch_x_convnum=b, early_selfmatch_x_convnum_se=se)
        return out, None, ""
    except Exception as e:
        return None, type(e).__name__, ""
def pool_run(fn, tasks, data, nw, mn):
    res = []
    with mp.Pool(nw, initializer=_init, initargs=(data,)) as pool:
        for r in pool.imap_unordered(fn, par.guarded(iter(tasks), mn), chunksize=1):
            res.append(r)
    return res
def write_rows(path, rows):
    rows = list(rows)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows([{k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
def run_all(repeat=0):
    t00 = time.time()
    nw, mn = par.workers()
    cw = pl.read_parquet(DER / "e2e_candor_windows.parquet")
    sw = pl.read_parquet(DER / "e2e_sporc_windows.parquet")
    data = {"candor": cw, "sporc": sw}
    log = []
    def logrow(exp, corpus, stage, rows_in, rows_out, errors, skipped, secs, note=""):
        log.append(dict(experiment=exp, corpus=corpus, stage=stage, status="ok" if errors == 0 else "errors", input_rows=rows_in,
                        output_rows=rows_out, errors=errors, skipped=skipped, seconds=round(secs, 1), notes=note))
    info = json.loads((DER / "e2e_build_info.json").read_text()) if (DER / "e2e_build_info.json").exists() else {}
    for corpus, df in (("candor", cw), ("sporc", sw)):
        b = info.get(corpus, {})
        logrow("windows", corpus, "feature_windows", int(df.height), int(df.height), int(b.get("errors", 0)), 0, float(b.get("seconds", 0)),
               f"windows_250={int((df['size'] == CWIN).sum())}; windows_500={int((df['size'] == LWIN).sum())}")
    # ---- Experiment 1
    t0 = time.time()
    c_feats, s_feats = ef.CANDOR_FEATURES, ef.SPORC_FEATURES
    tasks = [("candor", "all", f) for f in c_feats] + [("sporc", sub, f) for sub in ("all", "solo", "guest") for f in s_feats]
    res = pool_run(exp1_task, tasks, data, nw, mn)
    rows = [r[0] for r in res if r[0]]
    errs = sum(1 for r in res if r[1])
    skipped = sum(1 for r in res if r[0] is None and not r[1])
    write_rows(OUT / "e2e_exp1.csv", sorted(rows, key=lambda r: (r["corpus"], r["subset"], r["feature"])))
    logrow("exp1_trait_state", "both", "fits_with_1000_bootstrap", len(tasks), len(rows), errs, skipped, time.time() - t0,
           f"nonconverged={sum(not r['converged'] for r in rows)}; boundary={sum(r['boundary'] for r in rows)}")
    # ---- Experiments 2 and 3
    t0 = time.time()
    tasks2 = [("candor", "all", f) for f in c_feats]
    res2 = pool_run(exp2_task, tasks2, data, nw, mn)
    ok2 = [r[0] for r in res2 if r[0]]
    write_rows(OUT / "e2e_exp2_summary.csv", sorted((r["summary"] for r in ok2), key=lambda r: r["feature"]))
    write_rows(OUT / "e2e_exp2_curves.csv", [c for r in ok2 for c in r["curve"]])
    logrow("exp2_minutes", "candor", "self_match_and_convergence_curves", len(tasks2), len(ok2), sum(1 for r in res2 if r[1]),
           sum(1 for r in res2 if r[0] is None and not r[1]), time.time() - t0, f"shuffles={N_SHUFFLE}; bootstrap={N_BOOT}; full crossed model")
    t0 = time.time()
    tasks3 = [("sporc", sub, f) for sub in ("solo", "guest") for f in s_feats]
    res3 = pool_run(exp2_task, tasks3, data, nw, mn)
    ok3 = [r[0] for r in res3 if r[0]]
    write_rows(OUT / "e2e_exp3_summary.csv", sorted((r["summary"] for r in ok3), key=lambda r: (r["subset"], r["feature"])))
    write_rows(OUT / "e2e_exp3_curves.csv", [c for r in ok3 for c in r["curve"]])
    sp = sw.filter((pl.col("size") == CWIN) & pl.col("etype").is_in(["solo", "guest"]))
    eps = sp.select("host", "episode", "etype").unique()
    per = eps.group_by("host", "etype").len().pivot(on="etype", index="host", values="len").fill_null(0)
    both2 = int(((per["solo"] >= 2) & (per["guest"] >= 2)).sum()) if {"solo", "guest"} <= set(per.columns) else 0
    logrow("exp3_setting_ladder", "sporc", "host_only_curves_solo_guest", len(tasks3), len(ok3), sum(1 for r in res3 if r[1]),
           sum(1 for r in res3 if r[0] is None and not r[1]), time.time() - t0,
           f"hosts_with_2plus_solo_and_2plus_guest={both2}; hosts_solo={int((per['solo'] > 0).sum())}; hosts_guest={int((per['guest'] > 0).sum())}; candor rung = exp2")
    # ---- Experiment 4
    t0 = time.time()
    tasks4 = [("candor", "all", f) for f in c_feats]
    res4 = pool_run(exp4_task, tasks4, data, nw, mn)
    ok4 = [r[0] for r in res4 if r[0]]
    write_rows(OUT / "e2e_exp4.csv", sorted(ok4, key=lambda r: r["feature"]))
    logrow("exp4_practice", "candor", "full_model_and_early_selfmatch", len(tasks4), len(ok4), sum(1 for r in res4 if r[1]),
           sum(1 for r in res4 if r[0] is None and not r[1]), time.time() - t0, "full mixed model; people with 3+ and 5+ calls")
    # ---- outputs hold only keys, minutes and numbers: every cell is numeric, boolean, empty or a fixed label
    t0 = time.time()
    labels = set(c_feats) | {"candor", "sporc", "all", "solo", "guest", "self_match", "convergence"}
    cells = bad = 0
    for p in sorted(OUT.glob("e2e_*.csv")):
        if p.name == "e2e_run_log.csv":
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                for v in r.values():
                    cells += 1
                    if v in ("", "True", "False", "nan") or v in labels:
                        continue
                    try:
                        float(v)
                    except ValueError:
                        bad += 1
    logrow("output_check", "both", "cells_numeric_or_label", cells, cells - bad, bad, 0, time.time() - t0)
    # ---- tests and manifest
    t0 = time.time()
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, cwd=ROOT)
    summary = [ln for ln in pt.stdout.strip().splitlines() if " passed" in ln or " failed" in ln or " error" in ln][-1:] or ["no summary"]
    logrow("tests", "both", "pytest", 0, 0, 0 if pt.returncode == 0 else 1, 0, time.time() - t0, summary[0].strip("= "))
    errors_total = sum(r["errors"] for r in log)
    logrow("all", "both", "total_runtime", 0, 0, 0, 0, time.time() - t00, f"workers={nw}; repeat_number={repeat}; errors_total={errors_total}")
    write_rows(OUT / "e2e_run_log.csv", log)
    write_manifest(log, errors_total, nw, repeat, summary[0].strip("= "), time.time() - t00)
    print(json.dumps(log, indent=1))
    return log, errors_total, nw
def write_manifest(log, errors_total, nw, repeat, pytest_summary, secs):
    import hashlib
    from importlib.metadata import version
    cfg = (ROOT / "configs/study.yaml").read_text()
    import re
    rev = re.search(r"revision:\s*([0-9a-f]{40})", cfg).group(1)
    cand_rev = re.search(r'REV = "([0-9a-f]{40})"', (HERE / "candor/run_step2.py").read_text()).group(1)
    files = ["src/e2e_pilot.py", "src/e2e_features.py", "src/exp1_trait_state.py", "src/exp1_variance.py", "src/exp2_minutes.py",
             "src/exp4_practice.py", "src/crossed_reml.py", "src/par.py", "src/candor/features.py", "src/candor/run_step2.py", "configs/study.yaml"]
    info = json.loads((DER / "e2e_build_info.json").read_text())
    man = dict(
        step="re-pilot v2 step 6: end-to-end run, question R7 (Experiments 1-4 on the 50 pilot people and 50 pilot hosts)",
        repeat_number=repeat, r7_errors_total=errors_total, r7_pytest=pytest_summary,
        r7_rule="runs without errors; all tests pass; outputs contain only keys, minutes and numbers (not interpreted)",
        pipeline="no redaction; tokens tagged PROPN by spaCy en_core_web_sm tagger excluded from all features and denominators",
        features=dict(candor=ef.CANDOR_FEATURES, sporc=ef.SPORC_FEATURES),
        seeds=dict(e2e_run=SEED, exp1_bootstrap=f"SeedSequence([{SEED}, 1, crc32(corpus+subset+feature)])",
                   exp2_candor=f"SeedSequence([{SEED}, 2, crc32(subset+feature)])", exp3_sporc=f"SeedSequence([{SEED}, 3, crc32(subset+feature)])",
                   candor_pilot_cohort=20261201, sporc_pilot_cohort=20240611),
        settings=dict(window_words_exp2_3_4=CWIN, window_words_exp1=LWIN, exp1_bootstrap=EXP1_BOOT, shuffles=N_SHUFFLE, bootstrap=N_BOOT,
                      bin_minutes=3, last_bin=MAX_BIN, min_people_bin_candor=MIN_PEOPLE_CANDOR, min_people_bin_sporc=MIN_PEOPLE_SPORC,
                      min_eligible_share=ef.MIN_ELIGIBLE_SHARE, workers=nw, estimator="full crossed mixed model (REML)"),
        data_revisions=dict(sporc=rev, candor_tabular=cand_rev),
        counts=info, git=dict(base_commit=git("rev-parse", "HEAD"), worktree_dirty_at_run=bool(git("status", "--porcelain", "--", "src", "tests", "configs"))),
        code_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        versions={p: version(p) for p in ["numpy", "scipy", "polars", "statsmodels", "scikit-sparse", "spacy", "en-core-web-sm", "wordfreq", "pyarrow", "pytest"]},
        python=sys.version.split()[0], runtime_seconds=round(secs, 1),
        log=[dict(experiment=r["experiment"], stage=r["stage"], status=r["status"], errors=r["errors"]) for r in log],
        not_done=["matching within show category (rules not in config)", "show-introduction end not detected: SPoRC minutes counted from episode start",
                  "SPoRC speech rate (turn-time check not run)"])
    (OUT / "run_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "build":
        which = sys.argv[2] if len(sys.argv) > 2 else "both"
        out = {}
        if which in ("both", "candor"):
            out["candor"] = build_candor()
        if which in ("both", "sporc"):
            out["sporc"] = build_sporc()
        old = json.loads((DER / "e2e_build_info.json").read_text()) if (DER / "e2e_build_info.json").exists() else {}
        old.update(out)
        (DER / "e2e_build_info.json").write_text(json.dumps(old))
    elif what == "run":
        rep = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 0
        run_all(rep)
    else:
        sys.exit("usage: e2e_pilot.py build [candor|sporc] | run [--repeat N]")
