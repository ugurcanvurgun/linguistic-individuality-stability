"""W15 Step 1 (research plan 17c Step 1, 17at point 1): choose the Processed archives by the greedy rule; counts and sizes only, no audio, no
feature value. Writes the counts table to outputs/tables/followups/followup_W15_step1.csv (numbers and archive names only) and the conversation
list of the chosen archives to <STUDY1_W15_DIR>/step1_conversations.csv (local; CANDOR conversation ids). Reads the private key map.
Usage: STUDY1_MAIN_RUN=1 .venv/bin/python src/followup_w15_step1.py"""
import csv, os, sys
from pathlib import Path
import numpy as np
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import followup_g as g  # noqa: E402
import study_paths  # noqa: E402

CAP_BYTES, MAX_ARCH, MIN_SIDES, MIN_SPK = 40e9, 4, 250, 40


def main():
    if os.environ.get("STUDY1_MAIN_RUN") != "1":
        sys.exit("set STUDY1_MAIN_RUN=1")
    M = g.load_master().select(["person", "conv", "pos"]).unique()
    km = {r["key"]: r["corpus_id"] for r in csv.DictReader(open(ROOT / "data/private/candor_key_map.csv")) if r["kind"] == "conversation"}
    have = {}
    for p, c, pos in M.iter_rows():
        have.setdefault((p, c), set()).add(int(pos))
    elig = {(p, c) for (p, c), s in have.items() if {1, 2, 3} <= s}           # sides with positions 1 to 3
    cohort_convs = {c for _, c in have}
    missing = [c for c in cohort_convs if c not in km]
    if missing:
        sys.exit(f"{len(missing)} cohort conversations have no corpus id in the key map")
    uuid_of = {c: km[c] for c in cohort_convs}
    man = yaml.safe_load(open(ROOT / "data/candor/manifest.yaml"))
    arch = [a for v in man["media_versions"] if v["name"] == "processed_media" for a in v["archives"]]
    conv_arch = {u: a["filename"] for a in arch for u in a["conversations"]}
    not_found = [c for c in cohort_convs if uuid_of[c] not in conv_arch]
    per = {}
    for a in arch:
        us = set(a["conversations"])
        sides = [(p, c) for (p, c) in elig if uuid_of[c] in us]
        per[a["filename"]] = dict(size=float(a["archive_size"]), convs=sum(1 for c in cohort_convs if uuid_of[c] in us), sides=sides)

    def speakers2(names):
        cnt = {}
        for n in names:
            for p, _ in per[n]["sides"]:
                cnt[p] = cnt.get(p, 0) + 1
        return sum(1 for v in cnt.values() if v >= 2), sum(len(per[n]["sides"]) for n in names)

    chosen, total = [], 0.0
    while len(chosen) < MAX_ARCH:
        s2, ns = speakers2(chosen)
        if ns >= MIN_SIDES and s2 >= MIN_SPK:
            break
        cands = []
        for n in sorted(per):
            if n in chosen or total + per[n]["size"] > CAP_BYTES:
                continue
            a2, b2 = speakers2(chosen + [n])
            cands.append((-(a2 - s2), -(b2 - ns), n))
        if not cands:
            break
        _, _, best = min(cands)
        chosen.append(best); total += per[best]["size"]
    s2, ns = speakers2(chosen)
    rows = []
    for n in sorted(per):
        p2 = speakers2([n])[0]
        rows.append(dict(archive=n, size_gb=round(per[n]["size"] / 1e9, 3), cohort_conversations=per[n]["convs"], eligible_sides=len(per[n]["sides"]),
                         speakers_with_2_sides_inside=p2, chosen=n in chosen, order=chosen.index(n) + 1 if n in chosen else ""))
    g.write_csv(g.OUT / "followup_W15_step1.csv", rows)
    study_paths.w15_dir(ROOT).mkdir(parents=True, exist_ok=True)
    with open(study_paths.w15_dir(ROOT) / "step1_conversations.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["archive", "conversation_id"])
        for n in chosen:
            for c in sorted({c for _, c in per[n]["sides"]}):
                w.writerow([n, uuid_of[c]])
    print(f"cohort conversations {len(cohort_convs)}, not in any processed archive {len(not_found)}; eligible sides {len(elig)}")
    print(f"chosen {chosen}: {total / 1e9:.1f} GB of archives, {ns} eligible sides, {s2} speakers with 2+ eligible sides")


if __name__ == "__main__":
    main()
