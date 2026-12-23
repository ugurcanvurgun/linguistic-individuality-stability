"""W15 on the CANDOR audit windows (research plan 17c, 17at, 17au, 17aw). GPU environment; audio, clips and recognizer text stay in data/audio_candor/.
Modes
  clips     (Cohere environment) cut each window's own channel (channel map of the archive) to a 16 kHz mono wav; validation 2 (channel map against the Step 2
            channel inferred from the recognizer words; the recognizer channel label ch_0/ch_1 must map to L/R the same way in every conversation)
  whisper   (Whisper environment)  W-default and W-prompt (17c Step 3 decoding)
  cohere    (Cohere environment) C-verbatim (17au) with chunks rejoined
  features  (main environment)    the registry features of each system's words over the span (window_features), the repetition-loop guard of 17aw, and the
            words per second of span; writes data/audio_candor/w15_features.csv (ids and numbers only), the only file the comparison step reads
Usage: <env python> src/followup_w15_run.py <mode>"""
import csv, json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "data/audio_candor"
CLIPS = AUD / "clips"
HYP = AUD / "hyp"
SR = 16000
PROMPT = "Um, so, uh, I was, like, thinking that, um, maybe we could, uh, you know, go."


def sel():
    return list(csv.DictReader(open(AUD / "selection.csv")))


def wid(r):
    return f"{r['conversation_id']}_{r['participant_id']}_{r['position']}"


def clips():
    import librosa
    import soundfile as sf
    CLIPS.mkdir(exist_ok=True); os.chmod(CLIPS, 0o700)
    rows, checks = sel(), []
    cache = {}
    for r in rows:
        cid, uid = r["conversation_id"], r["participant_id"]
        cmap = json.load(open(AUD / cid / "channel_map.json"))
        side = [k for k, v in cmap.items() if v == uid]
        checks.append(dict(conversation_id=cid, participant_id=uid, map_side=side[0] if len(side) == 1 else "", step2_channel=r["channel"]))
        if len(side) != 1:
            continue
        if cid not in cache:
            cache = {cid: librosa.load(str(AUD / cid / f"{cid}.mp3"), sr=SR, mono=False)[0]}    # (2, n) at 16 kHz; one conversation at a time
        a = cache[cid]
        ch = 0 if side[0] == "L" else 1
        s, e = int(float(r["start_s"]) * SR), int(float(r["end_s"]) * SR)
        clip = a[ch, s:min(e, a.shape[1])].astype(np.float32)
        out = CLIPS / f"{wid(r)}.wav"
        sf.write(out, clip, SR, subtype="PCM_16"); os.chmod(out, 0o600)
    pairs = Counter((c["step2_channel"], c["map_side"]) for c in checks)
    agree_LR = sum(n for (a, b), n in pairs.items() if (a, b) in (("ch_0", "L"), ("ch_1", "R")))
    agree_RL = sum(n for (a, b), n in pairs.items() if (a, b) in (("ch_0", "R"), ("ch_1", "L")))
    unmapped = sum(1 for c in checks if not c["map_side"])
    res = dict(windows=len(rows), clips=len(list(CLIPS.glob("*.wav"))), unmapped=unmapped, agree_ch0_is_L=agree_LR, agree_ch0_is_R=agree_RL)
    json.dump(res, open(AUD / "clips_check.json", "w"), indent=1)
    print(res)
    if unmapped or min(agree_LR, agree_RL) > 0:
        sys.exit("validation 2 failed: the channel map and the Step 2 channel do not agree in one consistent way (17c)")


def save(name, hyps):
    HYP.mkdir(exist_ok=True); os.chmod(HYP, 0o700)
    p = HYP / f"{name}.jsonl"
    with open(p, "w") as fh:
        for k, v in hyps.items():
            fh.write(json.dumps(dict(window=k, **v)) + "\n")
    os.chmod(p, 0o600)


def whisper():
    import soundfile as sf
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    path = snapshot_download("Systran/faster-whisper-large-v3", revision="edaa852ec7e145841d8ffdb056a99866b5f0a478")
    m = WhisperModel(path, device="cuda", device_index=0, compute_type="float16")
    for name, prompt in (("W-default", None), ("W-prompt", PROMPT)):
        hyps, t0 = {}, time.time()
        for r in sel():
            a, sr = sf.read(str(CLIPS / f"{wid(r)}.wav"), dtype="float32"); assert sr == SR
            seg, _ = m.transcribe(a, language="en", vad_filter=True, word_timestamps=True, temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                                  condition_on_previous_text=False, initial_prompt=prompt)
            hyps[wid(r)] = dict(text=" ".join(s.text.strip() for s in seg), seconds=len(a) / SR)
        save(name, hyps)
        print(name, f"{time.time() - t0:.0f} s for {len(hyps)} windows")


def cohere():
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    path = snapshot_download("CohereLabs/cohere-transcribe-2.0", revision="e7a14c47621a0b2f905fe22e42f601ac0e218201")
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, device_map="cuda:1", dtype=torch.bfloat16)
    hyps, t0 = {}, time.time()
    for r in sel():
        a, sr = sf.read(str(CLIPS / f"{wid(r)}.wav"), dtype="float32"); assert sr == SR
        inp = proc.apply_transcription_request(a, language="en", transcript_mode="verbatim")
        out = model.generate(**inp.to(model.device, dtype=model.dtype))
        hyps[wid(r)] = dict(text=proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0], seconds=len(a) / SR)
    save("C-verbatim", hyps)
    print("C-verbatim", f"{time.time() - t0:.0f} s for {len(hyps)} windows")


def features():
    sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/candor"))
    import e2e_features as ef
    import e2e_pilot as ep
    nlp = ef.load_nlp()
    rows = []
    for name in ("W-default", "W-prompt", "C-verbatim"):
        for line in open(HYP / f"{name}.jsonl"):
            h = json.loads(line)
            words, _, _ = ef.tag_turn(nlp(ep.ef_clean(h["text"])))
            low = [w[0] for w in words]
            rep = max(Counter(tuple(low[i:i + 6]) for i in range(len(low) - 5)).values(), default=0)
            f = ef.window_features(words, len(words)) if words else {}
            rec = dict(window=h["window"], system=name, words=len(words), span_seconds=round(h["seconds"], 3),
                       words_per_span_second=len(words) / h["seconds"] if h["seconds"] else None, max_6gram_repeats=rep,
                       contraction_rate=100.0 * sum(1 for w in words if w[2]) / len(words) if words else None)
            for k, v in f.items():
                rec[k] = v["value"]
            rows.append(rec)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = AUD / "w15_features.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows ({len({r['window'] for r in rows})} windows x systems); numeric only: {out}")


if __name__ == "__main__":
    {"clips": clips, "whisper": whisper, "cohere": cohere, "features": features}[sys.argv[1]]()
