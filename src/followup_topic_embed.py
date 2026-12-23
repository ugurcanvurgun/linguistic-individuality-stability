"""Follow-up 12d topic control, step 1 and 2 (research plan section 12d; added after the main results): sentence embeddings of every 250-word
stretch and the 10 principal components fitted on the pilot people and hosts only.
Rules (plan 12d items 1 and 2; nothing here is tuned on data):
  Model     sentence-transformers/all-MiniLM-L6-v2 at the pinned revision MODEL_REV, run locally on CPU (no hosted model, no web service; the weights come
            from the local Hugging Face cache, downloaded once). Mean-pooled, normalised sentence vector (384 numbers) as the model defines it.
  Stretch   exactly the 250-word windows of src/build_windows.py (same cleaning, proper nouns removed, same cut); the text of a stretch is its words joined by
            a space. A stretch is longer than the model's input length (256 tokens), so its tokens are split into pieces of at most 254 tokens, each piece
            embedded with the model's special tokens, and the piece vectors averaged (equal weights).
  500 words A 500-word stretch of the Experiment 1 table is the union of two consecutive 250-word stretches (the cut is aligned); its topic vector is the mean
            of the two 250-word vectors (the plan fixes the unit at 250 words; this is the same "pieces averaged" rule one level up).
  Reduce    one principal-component analysis (centred, singular value decomposition) on the 250-word stretches of the 50 pilot people (CANDOR) and the 50 pilot hosts
            (SPoRC) pooled; the first 10 components, each scaled to unit SD on the pilot stretches, are applied unchanged to every main-cohort stretch in both
            corpora. No main-cohort text enters the fit.
  Privacy   outputs are numbers only; embeddings stay in data/derived/followup_topic/ (gitignored); nothing leaves the machine.
Usage (run with .venv_embed/bin/python, see scripts/setup_env.sh; the model-fitting steps use .venv): python src/followup_topic_embed.py {embed --cohort pilot|main | pca | scores --cohort main|pilot}
"""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "candor"))
import par  # noqa: E402
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PIECE_TOKENS = 254          # 256 model input length minus the two special tokens
N_PC = 10
SIZE = 250
D = ROOT / "data/derived/followup_topic"
LABEL = "added after the main results"
_nlp = None
_model = None
def init_worker():
    global _nlp, _model
    import torch
    torch.set_num_threads(1)
    import e2e_features as ef
    _nlp = ef.load_nlp()
    _model = load_model()
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL, revision=MODEL_REV, device="cpu")
def embed_texts(model, texts, batch=32):
    """One vector per text: tokens split into pieces of at most PIECE_TOKENS, each piece embedded, piece vectors averaged. Returns float32 (n, 384)."""
    import torch
    tok = model.tokenizer
    pieces, owner = [], []
    for i, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        for a in range(0, max(len(ids), 1), PIECE_TOKENS):
            pieces.append([tok.cls_token_id] + ids[a:a + PIECE_TOKENS] + [tok.sep_token_id])
            owner.append(i)
    order = np.argsort([len(p) for p in pieces], kind="stable")
    vec = np.zeros((len(pieces), model.get_embedding_dimension()), np.float32)
    for s in range(0, len(order), batch):
        sel = order[s:s + batch]
        L = max(len(pieces[j]) for j in sel)
        ids = torch.tensor([pieces[j] + [tok.pad_token_id] * (L - len(pieces[j])) for j in sel])
        mask = torch.tensor([[1] * len(pieces[j]) + [0] * (L - len(pieces[j])) for j in sel])
        with torch.no_grad():
            out = model({"input_ids": ids, "attention_mask": mask})["sentence_embedding"]
        vec[sel] = out.numpy()
    owner = np.asarray(owner)
    res = np.zeros((len(texts), vec.shape[1]), np.float32)
    cnt = np.bincount(owner, minlength=len(texts))
    np.add.at(res, owner, vec)
    return res / np.maximum(cnt, 1)[:, None]
def embed_task(t):
    """One person-call or episode -> (key tuple, [(k, minute)], embeddings (n, 384)) or an error type."""
    try:
        import e2e_features as ef
        stream = ef.tag_parts(_nlp, t["parts"])
        ws = ef.cut_windows(stream, SIZE)
        if not ws:
            return t["key"], [], np.zeros((0, 384), np.float32), None
        texts = [" ".join(w[0] for w in x["words"]) for x in ws]
        return t["key"], [(k, x["tag_min"]) for k, x in enumerate(ws)], embed_texts(_model, texts), None
    except Exception as e:  # counted, never printed with content
        return t["key"], [], np.zeros((0, 384), np.float32), type(e).__name__
def tasks_for(cohort, corpus):
    import build_windows as bw
    if corpus == "candor":
        assent = sorted(bw.main_cfg()["assent_words"])
        return [dict(key=t["key"], parts=t["own_parts"]) for t in bw.candor_tasks(cohort, "naturalturn", assent)]
    return [dict(key=(t["host"], t["episode"]), parts=t["parts"]) for t in bw.sporc_tasks(cohort)]
def embed(cohort):
    import polars as pl
    D.mkdir(parents=True, exist_ok=True)
    nw, mn = par.workers()
    info = {}
    for corpus in ("candor", "sporc"):
        t0 = time.time()
        tasks = tasks_for(cohort, corpus)
        keys, mats, errs = [], [], 0
        par.wait_memory(mn)
        with mp.Pool(nw, initializer=init_worker) as pool:
            for key, km, E, e in pool.imap(embed_task, par.guarded(iter(tasks), mn), chunksize=1):
                errs += e is not None
                for (k, minute) in km:
                    keys.append((*key, k, minute))
                mats.append(E)
        cols = ["person", "conv", "partner", "day", "k", "minute"] if corpus == "candor" else ["host", "episode", "k", "minute"]
        df = pl.DataFrame(keys, schema=cols, orient="row")
        df.write_parquet(D / f"emb_{cohort}_{corpus}.parquet")
        np.save(D / f"emb_{cohort}_{corpus}.npy", np.concatenate(mats) if mats else np.zeros((0, 384), np.float32))
        info[corpus] = dict(tasks=len(tasks), stretches=int(df.height), errors=errs, seconds=round(time.time() - t0, 1), workers=nw)
        print(corpus, json.dumps(info[corpus]), flush=True)
    (D / f"embed_info_{cohort}.json").write_text(json.dumps(info, indent=1))
    return info
def fit_pca():
    """PCA on the pilot stretches (CANDOR and SPoRC pooled). Saves mean, the first N_PC components and the pilot score SD; returns numbers."""
    E = np.concatenate([np.load(D / f"emb_pilot_{c}.npy") for c in ("candor", "sporc")]).astype(np.float64)
    n_c = np.load(D / "emb_pilot_candor.npy").shape[0]
    mu = E.mean(0)
    U, s, Vt = np.linalg.svd(E - mu, full_matrices=False)
    comp = Vt[:N_PC].copy()
    sign = np.sign(comp[np.arange(N_PC), np.abs(comp).argmax(1)])        # fixed sign: the largest absolute loading is positive
    comp *= sign[:, None]
    scores = (E - mu) @ comp.T
    sd = scores.std(0, ddof=1)
    var = s ** 2 / (E.shape[0] - 1)
    np.savez(D / "pca_pilot.npz", mean=mu, comp=comp, sd=sd)
    return dict(pilot_stretches=int(E.shape[0]), pilot_stretches_candor=int(n_c), pilot_stretches_sporc=int(E.shape[0] - n_c),
                explained_variance_share=[float(v / var.sum()) for v in var[:N_PC]], explained_total=float(var[:N_PC].sum() / var.sum()))
def project(E):
    p = np.load(D / "pca_pilot.npz")
    return ((E.astype(np.float64) - p["mean"]) @ p["comp"].T) / p["sd"]
def scores(cohort):
    """Scores of the 10 components for every 250-word stretch and every 500-word stretch of the cohort; written next to the embeddings (numbers only)."""
    import polars as pl
    for corpus in ("candor", "sporc"):
        key = pl.read_parquet(D / f"emb_{cohort}_{corpus}.parquet")
        E = np.load(D / f"emb_{cohort}_{corpus}.npy")
        idc = ["person", "conv"] if corpus == "candor" else ["host", "episode"]
        out = []
        P = project(E)
        out.append(key.select(idc + ["k", "minute"]).with_columns(pl.Series("size", np.full(key.height, 250)), *[pl.Series(f"pc{i + 1}", P[:, i]) for i in range(N_PC)]))
        # 500-word stretch j = 250-word stretches 2j and 2j + 1 of the same call (the cut is aligned): mean of the two embeddings
        k = key["k"].to_numpy()
        call = key.select(idc).with_row_index("i").group_by(idc, maintain_order=True).agg(pl.col("i"))
        rows = []
        for idx in call["i"].to_list():
            idx = np.asarray(idx)
            for j in range(len(idx) // 2):
                a, b = idx[2 * j], idx[2 * j + 1]
                assert k[a] == 2 * j and k[b] == 2 * j + 1
                rows.append((a, b, j))
        a, b, j = (np.array([r[i] for r in rows], dtype=int) for i in range(3))
        P5 = project((E[a].astype(np.float64) + E[b]) / 2)
        o5 = key.select(idc)[a.tolist()].with_columns(pl.Series("k", j), pl.Series("minute", key["minute"].to_numpy()[b]), pl.Series("size", np.full(len(rows), 500)),
                                                           *[pl.Series(f"pc{i + 1}", P5[:, i]) for i in range(N_PC)])
        out.append(o5.select(out[0].columns))
        pl.concat(out).write_parquet(D / f"pcs_{cohort}_{corpus}.parquet")
        print(cohort, corpus, "250:", int(key.height), "500:", int(len(rows)), flush=True)
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mode = sys.argv[1]
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if mode == "embed":
        embed(arg("--cohort", "pilot"))
    elif mode == "pca":
        r = fit_pca()
        (D / "pca_numbers.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r))
    elif mode == "scores":
        scores(arg("--cohort", "main"))
