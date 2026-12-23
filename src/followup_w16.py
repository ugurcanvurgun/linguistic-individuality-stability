"""Follow-up W16 (research plan 17d, run as 17aq): between-speaker and within-speaker variance shares from the stored follow-up J1 components
(CANDOR, all people, 250 and 500 words; point fit and 1,000 person re-draws). No fit. A population-level variance decomposition keyed to no person.

Usage: STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_w16.py"""
import csv, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import followup_j as fj  # noqa: E402
import followup_jn_common as C  # noqa: E402

OUT = g.OUT
CK = ROOT / "data/derived/followups_jn/J"
SIZES = (250, 500)
SHARES = ["between", "within_speaker_across_conversations", "of_which_partner", "of_which_conversation", "within_conversation"]


def shares(comp):
    """comp [..., 4] = person, partner, conversation, window -> dict of shares [...]."""
    tot = comp.sum(-1)
    return dict(between=comp[..., 0] / tot, within_speaker_across_conversations=(comp[..., 1] + comp[..., 2]) / tot,
                of_which_partner=comp[..., 1] / tot, of_which_conversation=comp[..., 2] / tot, within_conversation=comp[..., 3] / tot)


def pct(a):
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size else (np.nan, np.nan)


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    ck = C.Ckpt(CK)
    stored = {(int(r["window_words"]), int(r["feature"])): r for r in csv.DictReader(open(OUT / "followup_J_components.csv"))
              if r["corpus"] == "0" and r["subset"] == "0"}
    comps, val = {}, []
    for size in SIZES:
        A = []
        for fi in range(16):
            comp, info = fj.load_comps(ck, "candor", "all", size, fi, 1000)
            if comp is None:
                sys.exit(f"no J1 fit for size {size} feature {fi}")
            A.append(comp)
            st = stored[(size, fi)]
            for j, k in enumerate(("var_person", "var_partner", "var_conversation", "var_window")):
                d = abs(round(float(comp[0, j]), 8) - float(st[k]))
                val.append(dict(check="point_rounded_8_decimals_equals_J_components", size=size, feature=g.FEATURES[fi], component=k, rel_diff=d, ok=bool(d == 0)))
        comps[size] = np.stack(A)                                     # (16, 1001, 4)
    jv = [r for r in csv.DictReader(open(OUT / "followup_J_validation.csv")) if r["corpus"] == "0"]
    dmax = max(abs(float(r["deviance_difference"])) for r in jv)
    val.append(dict(check="J1_agrees_with_experiment1_12i_deviance_within_0_1", size=500, feature="all", component="all", rel_diff=dmax, ok=bool(jv and dmax <= 0.1)))
    t2 = {r["family"]: r for r in csv.DictReader(open(ROOT / "outputs/tables/table2_variance_shares.csv")) if r["setting"] == "strangers"}
    S500 = {k: v[:, 0] for k, v in shares(comps[500]).items()}
    win = comps[500][:, 0, 3] / comps[500][:, 0].sum(-1)
    for fam in g.FAMILIES:
        idx = [i for i, f in enumerate(g.FEATURES) if g.FAM_OF[f] == fam]
        for col, v in (("person_share_mean", S500["between"][idx].mean()), ("partner_share_mean", S500["of_which_partner"][idx].mean()),
                       ("conversation_share_mean", S500["of_which_conversation"][idx].mean()), ("noise_share_mean", win[idx].mean())):
            d = abs(v - float(t2[fam][col]))
            val.append(dict(check="family_share_within_0_0013_of_table2", size=500, feature=fam, component=col, rel_diff=d, ok=bool(d <= 0.0013)))
    rows = []
    for size in SIZES:
        S = shares(comps[size])                                       # each (16, 1001)
        tot = S["between"] + S["within_speaker_across_conversations"] + S["within_conversation"]
        dev = float(np.nanmax(np.abs(tot - 1)))
        val.append(dict(check="shares_sum_to_1", size=size, feature="all", component="all", rel_diff=dev, ok=bool(dev <= 1e-12)))
        for rt, name, idx in g.row_defs(g.FEATURES):
            rec = dict(window_words=size, row_type=rt, name=name, n_features=len(idx), redraws_valid=int(np.isfinite(comps[size][idx][:, 1:, 0]).all(0).sum()))
            for k in SHARES:
                v = S[k][idx].mean(0)
                rec[k] = float(v[0]); rec[k + "_lo"], rec[k + "_hi"] = pct(v[1:])
            rows.append(rec)
    bad = [v for v in val if not v["ok"]]
    print(f"validation: {len(val) - len(bad)}/{len(val)} checks ok")
    g.write_csv(OUT / "followup_W16_validation.csv", val)
    if bad:
        for b in bad[:10]:
            print("  failing", b)
        sys.exit("W16 validation failed (17aq point 3): nothing else is written")
    g.write_csv(OUT / "followup_W16_shares.csv", rows)
    lab = {"mean_over_features": "**16-feature mean**", "family": None}
    iv = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
    md = ["# Between-speaker and within-speaker variance shares (W16)", "",
          "A population-level decomposition of the variation of one feature in a 250-word (or 500-word) window, keyed to no person. It is not a share of "
          "\"a person's language\". The within-conversation share includes sampling noise from the finite number of words in a window (reliability by amount "
          "of speech: W8). The partner share is the stable partner part only, not the total influence of partners. 95% intervals from 1,000 person re-draws "
          "(percentile). Families are plain means of their features.", ""]
    for size in SIZES:
        md += [f"## {size}-word windows", "", "| row | between speakers | within speaker, across conversations | of which partner | of which conversation | within a conversation |",
               "|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["window_words"] == size):
            nm = lab.get(r["row_type"]) or (f"*{r['name']}*" if r["row_type"] == "family" else r["name"])
            md.append(f"| {nm} | " + " | ".join(iv(r, k) for k in SHARES) + " |")
        md.append("")
    (OUT / "followup_W16_shares.md").write_text("\n".join(md))
    for r in rows:
        if r["row_type"] == "mean_over_features":
            print(r["window_words"], {k: round(r[k], 3) for k in SHARES})


if __name__ == "__main__":
    main()
