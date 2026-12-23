"""W15 filler pre-test (research plan 17au point 2, 17av): which recognizer keeps fillers on long-form conversational audio? Public data only (AMI Meeting
Corpus, individual headsets, test split, CC BY 4.0); no CANDOR file is used.
Modes
  build     (Cohere environment) draw 40 units of one speaker's consecutive segments (at most 180 s, gaps capped at 2 s) and write 16 kHz wav + units.csv
  whisper   (Whisper environment)  W-default and W-prompt (faster-whisper large-v3, the 17c Step 3 decoding)
  cohere    (Cohere environment) C-verbatim and C-clean (Cohere speech model)
  import-words (any environment) fifth system, "Cloud" (a commercial cloud speech recognizer): read its output from files in the documented
            recognizer-output format (README, "Recognizer-output files": one JSON per unit with words and their start and end times) and store it as
            hyp/Cloud.jsonl. This package does not contain code that calls any cloud service; anyone can produce the files with any recognizer.
  score     (any environment)            normalise, align, metrics with unit re-draw intervals, the 17au rule
Seeds  SeedSequence([20270101, 115, 9, 0, 0]) draw; SeedSequence([20270101, 115, 9, 1, r]) re-draws."""
import argparse, csv, json, os, re, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/w15_pretest"
OUT = ROOT / "outputs/tables/followups"
AMI_REPO, AMI_REV = "edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab"
SR, MAX_S, GAP_CAP, MIN_SPEECH, N_UNITS = 16000, 180.0, 2.0, 60.0, 40
PROMPT = "Um, so, uh, I was, like, thinking that, um, maybe we could, uh, you know, go."
FILLERS = {"um", "uh", "umm", "uhh"}
SYSTEMS = ["W-default", "W-prompt", "C-verbatim", "C-clean", "Cloud"]
CANDOR_SYSTEMS = ["W-default", "W-prompt", "C-verbatim"]     # the systems followup_w15_run.py runs on CANDOR; only these can be the filler reference (the Cloud row is reported, not a candidate)


def rng(*k):
    return np.random.default_rng(np.random.SeedSequence([20270101, 115, 9, *k]))


# ------------------------------------------------------------------------------------------------ build
def build():
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    rows = []
    for i in range(4):
        p = hf_hub_download(AMI_REPO, f"ihm/test-0000{i}-of-00004.parquet", repo_type="dataset", revision=AMI_REV)
        t = pq.read_table(p, columns=["meeting_id", "speaker_id", "begin_time", "end_time", "text", "audio_id", "audio"])
        for r in t.to_pylist():
            rows.append(r)
    by = {}
    for r in rows:
        by.setdefault((r["meeting_id"], r["speaker_id"]), []).append(r)
    keys = sorted(by)
    order = rng(0, 0).permutation(len(keys))
    R = rng(0, 0)
    R.permutation(len(keys))                                       # keep the stream aligned with `order`
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "units").mkdir(exist_ok=True)
    units = []
    for ki in order:
        if len(units) >= N_UNITS:
            break
        segs = sorted(by[keys[ki]], key=lambda r: r["begin_time"])
        start = int(R.integers(0, len(segs)))
        chosen, length, speech = [], 0.0, 0.0
        for j in range(start, len(segs)):
            d = segs[j]["end_time"] - segs[j]["begin_time"]
            gap = 0.0 if not chosen else min(GAP_CAP, max(0.0, segs[j]["begin_time"] - chosen[-1]["end_time"]))
            if length + gap + d > MAX_S:
                break
            chosen.append(segs[j]); length += gap + d; speech += d
        if speech < MIN_SPEECH:
            continue
        pieces = []
        for j, s in enumerate(chosen):
            a, sr = sf.read(io.BytesIO(s["audio"]["bytes"]), dtype="float32")
            if a.ndim > 1:
                a = a.mean(1)
            if sr != SR:
                sys.exit(f"unexpected sample rate {sr}")
            if j:
                gap = min(GAP_CAP, max(0.0, s["begin_time"] - chosen[j - 1]["end_time"]))
                pieces.append(np.zeros(int(round(gap * SR)), np.float32))
            pieces.append(a)
        audio = np.concatenate(pieces)
        uid = f"u{len(units):02d}"
        sf.write(WORK / "units" / f"{uid}.wav", audio, SR, subtype="PCM_16")
        units.append(dict(unit=uid, meeting=keys[ki][0], speaker=keys[ki][1], segments=len(chosen), seconds=round(len(audio) / SR, 2),
                          speech_seconds=round(speech, 2), reference=" ".join(s["text"] for s in chosen)))
    with open(WORK / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(units[0])); w.writeheader(); w.writerows(units)
    print(f"{len(units)} units, {sum(u['seconds'] for u in units):.0f} s of audio, {sum(u['speech_seconds'] for u in units):.0f} s of segment speech")


def units():
    return list(csv.DictReader(open(WORK / "units.csv")))


def save(system, hyps):
    (WORK / "hyp").mkdir(exist_ok=True)
    with open(WORK / "hyp" / f"{system}.jsonl", "w") as fh:
        for k, v in hyps.items():
            fh.write(json.dumps(dict(unit=k, text=v)) + "\n")


# ------------------------------------------------------------------------------------------------ recognizers
def whisper():
    import soundfile as sf
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    path = snapshot_download("Systran/faster-whisper-large-v3", revision="edaa852ec7e145841d8ffdb056a99866b5f0a478")
    m = WhisperModel(path, device="cuda", device_index=0, compute_type="float16")
    for name, prompt in (("W-default", None), ("W-prompt", PROMPT)):
        hyps, t0 = {}, time.time()
        for u in units():
            audio, sr = sf.read(str(WORK / "units" / f"{u['unit']}.wav"), dtype="float32")   # PyAV 19 breaks faster-whisper 1.1.1's own decoder
            assert sr == SR
            seg, _ = m.transcribe(audio, language="en", vad_filter=True, word_timestamps=True,
                                  temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], condition_on_previous_text=False, initial_prompt=prompt)
            hyps[u["unit"]] = " ".join(s.text.strip() for s in seg)
        save(name, hyps)
        print(name, f"{time.time() - t0:.0f} s")


def cohere():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    path = snapshot_download("CohereLabs/cohere-transcribe-2.0", revision="e7a14c47621a0b2f905fe22e42f601ac0e218201")
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, device_map="cuda:1", dtype=torch.bfloat16)
    for name, mode in (("C-verbatim", "verbatim"), ("C-clean", "clean")):
        hyps, t0 = {}, time.time()
        for u in units():
            inp = proc.apply_transcription_request(str(WORK / "units" / f"{u['unit']}.wav"), language="en", transcript_mode=mode)
            out = model.generate(**inp.to(model.device, dtype=model.dtype))
            hyps[u["unit"]] = proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0]   # audio over 35 s is chunked; rejoin
        save(name, hyps)
        print(name, f"{time.time() - t0:.0f} s")


def words_to_text(doc, name="file"):
    """Text of one recognizer-output file: {"unit": "u00", "words": [{"word": "um", "start": 0.12, "end": 0.40}, ...]}. Words are put in order of start time.
    Checks the format: a non-empty string per word, numeric start and end with 0 <= start <= end."""
    ws = doc["words"]
    for i, w in enumerate(ws):
        if not isinstance(w.get("word"), str) or not w["word"].strip():
            raise ValueError(f"{name}: word {i} has no text")
        a, b = w.get("start"), w.get("end")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)) or not 0 <= a <= b:
            raise ValueError(f"{name}: word {i} needs numeric start and end with 0 <= start <= end")
    return " ".join(w["word"].strip() for w in sorted(ws, key=lambda w: (w["start"], w["end"])))
def import_words(directory, system="Cloud"):
    """Read <directory>/<unit>.json for every unit of units.csv and store hyp/<system>.jsonl (a missing file is an error)."""
    hyps = {}
    for u in units():
        f = Path(directory) / f"{u['unit']}.json"
        if not f.exists():
            raise FileNotFoundError(f"no recognizer-output file for unit {u['unit']}: {f}")
        hyps[u["unit"]] = words_to_text(json.loads(f.read_text()), f.name)
    save(system, hyps)
    print(f"{system}: {len(hyps)} units imported from {directory}")
# ------------------------------------------------------------------------------------------------ scoring
def norm(t):
    t = t.lower()
    t = re.sub(r"[^\w'\- ]+", " ", t)                     # keep apostrophes and hyphens; removed if not inside a word below
    toks = []
    for w in t.split():
        w = w.strip("'-")
        if w:
            toks.append(w)
    return toks


def align(ref, hyp):
    """Minimum edit distance alignment; returns list of (r, h) with None for insertions/deletions."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ri != hyp[j - 1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            out.append((ref[i - 1], None)); i -= 1
        else:
            out.append((None, hyp[j - 1])); j -= 1
    return out[::-1]


def wer(ref, hyp):
    a = align(ref, hyp)
    return sum(1 for r, h in a if r != h), len(ref)


def unit_stats(ref, hyp):
    a = align(ref, hyp)
    fr = sum(1 for r in ref if r in FILLERS); fh = sum(1 for h in hyp if h in FILLERS)
    any_hit = sum(1 for r, h in a if r in FILLERS and h in FILLERS)
    same_hit = sum(1 for r, h in a if r in FILLERS and h == r)
    e, n = wer([w for w in ref if w not in FILLERS], [w for w in hyp if w not in FILLERS])
    con = lambda x: sum(1 for w in x if "'" in w)
    um = lambda x: sum(1 for w in x if w in ("um", "umm"))
    return dict(fr=fr, fh=fh, any_hit=any_hit, same_hit=same_hit, err=e, nref=n, cr=con(ref), ch=con(hyp), lr=len(ref), lh=len(hyp),
                umr=um(ref), umh=um(hyp))


def summary(S):
    t = {k: sum(s[k] for s in S) for k in S[0]}
    rec = t["any_hit"] / t["fr"] if t["fr"] else np.nan
    pre = t["any_hit"] / t["fh"] if t["fh"] else np.nan
    f1 = 2 * rec * pre / (rec + pre) if rec + pre > 0 else 0.0
    rr = np.array([1000 * s["fr"] / max(1, s["lr"]) for s in S]); rh = np.array([1000 * s["fh"] / max(1, s["lh"]) for s in S])
    corr = float(np.corrcoef(rr, rh)[0, 1]) if rh.std() > 0 and rr.std() > 0 else np.nan
    return dict(filler_recall=rec, filler_precision=pre, filler_f1=f1, filler_recall_same_type=t["same_hit"] / t["fr"] if t["fr"] else np.nan,
                nonfiller_wer=t["err"] / t["nref"], contraction_ratio=(t["ch"] / max(1, t["lh"])) / (t["cr"] / max(1, t["lr"])),
                filler_rate_ratio=(t["fh"] / max(1, t["lh"])) / (t["fr"] / max(1, t["lr"])), filler_rate_corr=corr,
                um_share_ref=t["umr"] / max(1, t["fr"]), um_share_hyp=t["umh"] / max(1, t["fh"]))


def score():
    U = units()
    refs = {u["unit"]: norm(u["reference"]) for u in U}
    have = [s for s in SYSTEMS if (WORK / "hyp" / f"{s}.jsonl").exists()]
    per = {}
    for s in have:
        H = {json.loads(l)["unit"]: norm(json.loads(l)["text"]) for l in open(WORK / "hyp" / f"{s}.jsonl")}
        per[s] = [unit_stats(refs[u["unit"]], H.get(u["unit"], [])) for u in U]
    rows = []
    for s in have:
        pt = summary(per[s])
        bs = []
        for r in range(1000):
            idx = rng(1, r).integers(0, len(U), len(U))
            bs.append(summary([per[s][i] for i in idx]))
        rec = dict(system=s, units=len(U))
        for k, v in pt.items():
            vals = np.array([b[k] for b in bs], float); vals = vals[np.isfinite(vals)]
            rec[k] = v; rec[k + "_lo"], rec[k + "_hi"] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals.size else (np.nan, np.nan)
        rows.append(rec)
    cand = [r for r in rows if r["system"] in CANDOR_SYSTEMS]
    best_wer = min(r["nonfiller_wer"] for r in cand)
    ok = [r for r in cand if r["nonfiller_wer"] <= best_wer + 0.02]
    ref_sys = max(ok, key=lambda r: (r["filler_f1"], np.nan_to_num(r["filler_rate_corr"], nan=-1)))["system"]
    for r in rows:
        r["within_2_points_of_best_wer"] = r in ok
        r["filler_reference"] = r["system"] == ref_sys
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "followup_W15_pretest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    tot_f = sum(sum(1 for w in refs[u["unit"]] if w in FILLERS) for u in U)
    print(f"reference fillers {tot_f} in {sum(len(refs[u['unit']]) for u in U)} words")
    for r in rows:
        print(f"{r['system']:11s} F1 {r['filler_f1']:.3f} rec {r['filler_recall']:.3f} prec {r['filler_precision']:.3f} WER(non-filler) {r['nonfiller_wer']:.3f} "
              f"filler-rate ratio {r['filler_rate_ratio']:.2f} corr {r['filler_rate_corr']:.2f} contraction ratio {r['contraction_ratio']:.2f}")
    print("filler reference:", ref_sys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "whisper", "cohere", "import-words", "score"])
    ap.add_argument("--dir", help="import-words: folder with one <unit>.json per unit")
    ap.add_argument("--system", default="Cloud", help="import-words: system name (default Cloud)")
    a = ap.parse_args()
    if a.mode == "import-words":
        if not a.dir:
            ap.error("import-words needs --dir")
        import_words(a.dir, a.system)
    else:
        {"build": build, "whisper": whisper, "cohere": cohere, "score": score}[a.mode]()
