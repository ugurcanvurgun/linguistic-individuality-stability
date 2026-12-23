"""Follow-up W11b (research plan 16m part b, run as 17ae): topic components from content words only. The 250-word stretches of 12d with every word of
the feature registry's function-word lists removed are embedded with the 12d model, 10 components are fitted on the pilot stretches (CANDOR and SPoRC
pooled) and applied to the main CANDOR stretches. Mac only; numbers only are written (data/derived/followup_topic/*_content.*, git-ignored).
Usage (.venv_embed): python src/followup_w11b.py {validate|embed|pca}"""
from __future__ import annotations
import json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "candor"))
import followup_topic_embed as te  # noqa: E402
import par  # noqa: E402
D = te.D
_FW = None


def function_words():
    import e2e_features as ef
    cf = ef.cf
    s = set()
    for n in ("ARTICLES", "AUXILIARIES", "CONJUNCTIONS", "I_WORDS", "WE_WORDS", "YOU_WORDS", "OTHER_PERSONAL", "NEGATIONS", "PREPOSITIONS"):
        s |= {w.lower() for w in getattr(cf, n)}
    return frozenset(s)


def _init(filter_on):
    global _FW
    te.init_worker()
    _FW = function_words() if filter_on else frozenset()


def task(t):
    try:
        import e2e_features as ef
        stream = ef.tag_parts(te._nlp, t["parts"])
        ws = ef.cut_windows(stream, te.SIZE)
        if not ws:
            return t["key"], [], np.zeros((0, 384), np.float32), None
        texts = [" ".join(w[0] for w in x["words"] if w[0] not in _FW) for x in ws]
        return t["key"], [(k, x["tag_min"]) for k, x in enumerate(ws)], te.embed_texts(te._model, texts), None
    except Exception as e:  # counted, never printed with content
        return t["key"], [], np.zeros((0, 384), np.float32), type(e).__name__


def run(cohort, corpus, filter_on, limit=None):
    tasks = te.tasks_for(cohort, corpus)[:limit]
    nw, mn = par.workers()
    keys, mats, errs = [], [], 0
    with mp.Pool(nw, initializer=_init, initargs=(filter_on,)) as pool:
        for key, km, E, e in pool.imap(task, par.guarded(iter(tasks), mn), chunksize=1):
            errs += e is not None
            keys += [(*key, k, m) for k, m in km]
            mats.append(E)
    return keys, (np.concatenate(mats) if mats else np.zeros((0, 384), np.float32)), errs, len(tasks)


def main():
    import polars as pl
    mode = sys.argv[1]
    if mode == "validate":
        _, E, errs, n = run("pilot", "candor", False, limit=200)
        ref = np.load(D / "emb_pilot_candor.npy")[: E.shape[0]]
        d = float(np.abs(E - ref).max())
        out = dict(check="filter_off_reproduces_pilot_candor_embeddings", calls=n, stretches=int(E.shape[0]), max_abs_diff=d, errors=errs, ok=bool(d <= 1e-5 and errs == 0))
        (D / "w11b_validation.json").write_text(json.dumps(out, indent=1)); print(out); sys.exit(0 if out["ok"] else 2)
    if mode == "embed":
        v = json.loads((D / "w11b_validation.json").read_text())
        if not v["ok"]:
            sys.exit("W11b validation failed (17ae point 4)")
        info = {}
        for cohort, corpus in (("pilot", "candor"), ("pilot", "sporc"), ("main", "candor")):
            t0 = time.time()
            keys, E, errs, n = run(cohort, corpus, True)
            cols = ["person", "conv", "partner", "day", "k", "minute"] if corpus == "candor" else ["host", "episode", "k", "minute"]
            pl.DataFrame(keys, schema=cols, orient="row").write_parquet(D / f"emb_{cohort}_{corpus}_content.parquet")
            np.save(D / f"emb_{cohort}_{corpus}_content.npy", E)
            info[f"{cohort}_{corpus}"] = dict(tasks=n, stretches=len(keys), errors=errs, seconds=round(time.time() - t0, 1))
            print(info, flush=True)
        (D / "embed_info_content.json").write_text(json.dumps(info, indent=1))
    if mode == "pca":
        E = np.concatenate([np.load(D / f"emb_pilot_{c}_content.npy") for c in ("candor", "sporc")]).astype(np.float64)
        mu = E.mean(0)
        U, s, Vt = np.linalg.svd(E - mu, full_matrices=False)
        comp = Vt[:te.N_PC].copy()
        comp *= np.sign(comp[np.arange(te.N_PC), np.abs(comp).argmax(1)])[:, None]
        sd = ((E - mu) @ comp.T).std(0, ddof=1)
        var = s ** 2 / (E.shape[0] - 1)
        key = pl.read_parquet(D / "emb_main_candor_content.parquet")
        Em = np.load(D / "emb_main_candor_content.npy").astype(np.float64)
        P = ((Em - mu) @ comp.T) / sd
        key.select(["person", "conv", "k", "minute"]).with_columns(pl.Series("size", np.full(key.height, 250)),
                                                               *[pl.Series(f"pc{i + 1}", P[:, i]) for i in range(te.N_PC)]
                                                               ).write_parquet(D / "pcs_main_candor_content.parquet")
        r = dict(pilot_stretches=int(E.shape[0]), explained_total=float(var[:te.N_PC].sum() / var.sum()), main_stretches=int(key.height))
        (D / "pca_numbers_content.json").write_text(json.dumps(r, indent=1)); print(r)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
