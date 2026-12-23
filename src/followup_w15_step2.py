"""W15 Step 2 (research plan 17c Step 2, 17at point 1, 17au point 3): the audit sample and the audio span of each audited window. Reads the
CANDOR transcripts, the provider's raw recognizer output and the private key map; no audio. Output: the selection list `<STUDY1_W15_DIR>/selection.csv` (default data/w15) (archive,
conversation id, participant id, position, start and end second; ids and timestamps only, clause 3(b)(i)), which goes to the audio environment, and the count
table `outputs/tables/followups/followup_W15_step2_counts.csv`.
Draw (17c): from the eligible sides of the chosen archives (positions 1 to 3 present), first all sides of speakers with 2 or more eligible sides in seeded
order, then the others at random, up to 200 sides; per side the position-1 window and one later window drawn from positions 2 to 6 that exist; seed
SeedSequence([20270101, 115, 0, 0, 0]). Audited subset (17at: 100 windows): 50 sides, as many speakers as possible with 2 sides each, speakers in the
order of SeedSequence([20270101, 115, 1, 0, 0]), each speaker's first two sides of the draw.
Span (17au point 3): the window's first and last kept words are mapped by their position fraction inside their turn to the participant's recognizer word items
inside the turn; start of the first, end of the last, padded by 0.5 s. The participant's channel is the recognizer channel whose word items fall most often
inside the participant's turns (the archive's channel map checks it in the audio step, 17c validation 2).
Usage: STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_w15_step2.py"""
import csv, json, os, sys, zipfile
from pathlib import Path
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "candor"))
import followup_g as g  # noqa: E402

SEED0, CODE = 20270101, 115
import study_paths  # noqa: E402
W15 = study_paths.w15_dir(ROOT)
PAD, N_SIDES_MAX, N_AUDIT_SIDES = 0.5, 200, 50


def rng(*k):
    return np.random.default_rng(np.random.SeedSequence([SEED0, CODE, *k]))


def draw(elig, pos_of):
    """elig: list of sides (person code, conv code) in sorted order. Returns (ordered sides, later position per side)."""
    r = rng(0, 0, 0)
    cnt = {}
    for p, _ in elig:
        cnt[p] = cnt.get(p, 0) + 1
    multi = [s for s in elig if cnt[s[0]] >= 2]
    other = [s for s in elig if cnt[s[0]] < 2]
    order = [multi[i] for i in r.permutation(len(multi))] + [other[i] for i in r.permutation(len(other))]
    order = order[:N_SIDES_MAX]
    later = {}
    for s in order:
        opts = sorted(p for p in pos_of[s] if 2 <= p <= 6)
        later[s] = int(opts[r.integers(0, len(opts))])
    return order, later


def audit_subset(order):
    cnt = {}
    for p, _ in order:
        cnt[p] = cnt.get(p, 0) + 1
    spk = sorted({p for p, _ in order if cnt[p] >= 2})
    spk = [spk[i] for i in rng(1, 0, 0).permutation(len(spk))]
    chosen = []
    for p in spk:
        if len(chosen) >= N_AUDIT_SIDES:
            break
        chosen += [s for s in order if s[0] == p][:2]
    for s in order:                                   # fill with other sides of the draw if fewer than 25 speakers have 2 sides
        if len(chosen) >= N_AUDIT_SIDES:
            break
        if s not in chosen:
            chosen.append(s)
    return chosen[:N_AUDIT_SIDES]


def rebuild(sides_uuid):
    """For the given (conversation id, user id) sides: per 250-word window k the (turn index, word fraction) of its first and last kept word, the turn
    spans, and the tag minute (to check against the main table). Follows followup_w9.build / build_windows.candor_tasks_naturalturn."""
    import build_windows as bw
    import e2e_features as ef
    import e2e_pilot as ep
    tt, dropped, el, pk, ck = bw.load_candor_cohort("main")
    cids = {c for c, _ in sides_uuid}
    prim = tt.filter(pl.col("is_primary") & pl.col("conversation_id").is_in(sorted(cids))).sort(["conversation_id", "turn_id"])
    first_turn = {k[0]: int(gg["turn_id"].min()) for k, gg in prim.group_by("conversation_id")}
    parts = {}
    for r in prim.iter_rows(named=True):
        c, u = r["conversation_id"], r["speaker"]
        if (c, u) not in sides_uuid:
            continue
        if r["turn_id"] in dropped[c] or r["turn_id"] == first_turn[c] or not r["start"] or not r["stop"]:
            continue
        parts.setdefault((c, u), []).append((ep.ef_clean(r["utterance"]), r["start"][0], r["stop"][-1]))
    nlp = ef.load_nlp()
    out = {}
    for key, pp in parts.items():
        stream, where = [], []
        docs = list(nlp.pipe([x[0] for x in pp], batch_size=64))
        for ti, (doc, (text, s, e)) in enumerate(zip(docs, pp)):
            words, pos, m = ef.tag_turn(doc)
            for w, j in zip(words, pos):
                stream.append((w, s + (j + 0.5) / m * (e - s)))
                where.append((ti, j, m))
        wins = ef.cut_windows(stream, 250)
        out[key] = dict(turns=[(s, e) for _, s, e in pp], where=where, stream=stream,
                        wins=[dict(k=k, tag_min=w["tag_min"], first=k * 250, last=(k + 1) * 250 - 1) for k, w in enumerate(wins)],
                        pk=pk[key[1]], ck=ck[key[0]])
    return out


def provider_items(z, cid):
    d = json.loads(z.read(study_paths.candor_raw_member(z, cid)))
    it = [i for i in d["results"]["items"] if i["type"] == "pronunciation"]
    return np.array([float(i["start_time"]) for i in it]), np.array([float(i["end_time"]) for i in it]), np.array([i["channel_label"] for i in it])


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    km = list(csv.DictReader(open(ROOT / "data/private/candor_key_map.csv")))
    conv_uuid = {r["key"]: r["corpus_id"] for r in km if r["kind"] == "conversation"}
    pers_uuid = {r["key"]: r["corpus_id"] for r in km if r["kind"] == "person"}
    sel = list(csv.DictReader(open(W15 / "step1_conversations.csv")))
    arch_of = {r["conversation_id"]: r["archive"] for r in sel}
    M = g.load_master().select(["person", "conv", "pos", "minute"]).unique()
    pos_of, minute_of = {}, {}
    for p, c, ps, mn in M.iter_rows():
        if conv_uuid[c] in arch_of:
            pos_of.setdefault((p, c), set()).add(int(ps)); minute_of[(p, c, int(ps))] = float(mn)
    elig = sorted(s for s, ps in pos_of.items() if {1, 2, 3} <= ps)
    order, later = draw(elig, pos_of)
    aud = audit_subset(order)
    spk2 = sum(1 for p in {s[0] for s in aud} if sum(1 for s in aud if s[0] == p) >= 2)
    sides_uuid = {(conv_uuid[c], pers_uuid[p]) for p, c in aud}
    R = rebuild(sides_uuid)
    z = study_paths.open_candor_raw(ROOT)
    rows, bad_minute, fallback, chan_rows = [], 0, 0, []
    for p, c in aud:
        cu, uu = conv_uuid[c], pers_uuid[p]
        X = R[(cu, uu)]
        st, en, ch = provider_items(z, cu)
        # the participant's channel: most recognizer items inside the participant's turns
        votes = {}
        for s, e in X["turns"]:
            inside = (st >= s) & (st <= e)
            for lab in np.unique(ch[inside]):
                votes[lab] = votes.get(lab, 0) + int((ch[inside] == lab).sum())
        lab = max(votes, key=votes.get)
        share = votes[lab] / max(1, sum(votes.values()))
        chan_rows.append(share)
        mine = ch == lab
        for ps in (1, later[(p, c)]):
            w = X["wins"][ps - 1]
            if abs(w["tag_min"] - minute_of[(p, c, ps)]) > 1e-9:
                bad_minute += 1
            times = []
            for idx, edge in ((w["first"], "start"), (w["last"], "end")):
                ti, j, m = X["where"][idx]
                s, e = X["turns"][ti]
                inside = np.where(mine & (st >= s) & (st <= e))[0]
                if inside.size == 0:
                    fallback += 1
                    times.append(s + (j + 0.5) / m * (e - s))      # the interpolated word time of followup_w9 (17au point 3)
                    continue
                n = inside.size
                if edge == "start":
                    times.append(float(st[inside[min(n - 1, int(round(j / m * n)))]]))
                else:
                    times.append(float(en[inside[max(0, min(n - 1, int(np.floor((j + 1) / m * n)) - 1))]]))
            rows.append(dict(archive=arch_of[cu], conversation_id=cu, participant_id=uu, channel=lab, channel_vote_share=round(share, 4), position=ps,
                             start_s=round(max(0.0, times[0] - PAD), 3), end_s=round(times[1] + PAD, 3)))
    W15.mkdir(parents=True, exist_ok=True)
    with open(W15 / "selection.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0])); wtr.writeheader(); wtr.writerows(rows)
    dur = np.array([r["end_s"] - r["start_s"] for r in rows])
    counts = [dict(eligible_sides=len(elig), drawn_sides=len(order), audited_sides=len(aud), audited_windows=len(rows),
                   audited_speakers=len({s[0] for s in aud}), speakers_with_2_audited_sides=spk2, audited_conversations=len({s[1] for s in aud}),
                   archives_used=len({r["archive"] for r in rows}), window_minute_mismatches=bad_minute, span_edges_with_fallback=fallback,
                   min_channel_vote_share=round(float(min(chan_rows)), 4), span_seconds_median=round(float(np.median(dur)), 1),
                   span_seconds_min=round(float(dur.min()), 1), span_seconds_max=round(float(dur.max()), 1), span_seconds_total=round(float(dur.sum()), 1))]
    g.write_csv(g.OUT / "followup_W15_step2_counts.csv", counts)
    print(counts[0])
    if bad_minute:
        sys.exit("the rebuilt windows do not reproduce the main table's minutes (17c validation 1): stop")


if __name__ == "__main__":
    main()
