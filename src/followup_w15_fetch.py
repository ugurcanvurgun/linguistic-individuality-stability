"""W15 selective download (research plan 17at points 2 and 3): for the conversations of the selection list, read only the .mp3 and the small .json members
of each Processed archive by HTTP range requests (the video is never written); zipfile checks each member's CRC-32 while reading. 
Writes data/audio_candor/<conversation id>/{<id>.mp3, metadata.json, channel_map.json if present} and data/audio_candor/fetch_log.csv (names, sizes,
CRC result; no content). Usage: python src/followup_w15_fetch.py (Whisper environment)"""
import csv, os, shutil, sys, zipfile
from pathlib import Path
from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "data/audio_candor"
REPO = "datasets/betterup/candor-processed/data/"


def main():
    sel = list(csv.DictReader(open(AUD / "selection.csv")))
    need = {}
    for r in sel:
        need.setdefault(r["archive"], set()).add(r["conversation_id"])
    fs = HfFileSystem()
    log = []
    for arch in sorted(need):
        with fs.open(REPO + arch, "rb", block_size=1 << 22) as f:
            z = zipfile.ZipFile(f)
            for cid in sorted(need[arch]):
                members = [n for n in z.namelist() if n.startswith(cid + "/")]
                want = [n for n in members if n.endswith(".mp3") or n.endswith("metadata.json") or n.endswith("channel_map.json")]
                if not any(n.endswith(".mp3") for n in want):
                    log.append(dict(archive=arch, conversation_id=cid, member="(no mp3)", bytes=0, crc_ok=False)); continue
                d = AUD / cid
                d.mkdir(parents=True, exist_ok=True); os.chmod(d, 0o700)
                for n in want:
                    out = d / Path(n).name
                    ok = True
                    try:
                        with z.open(n) as src, open(out, "wb") as dst:       # reading to the end verifies the CRC-32 (BadZipFile if it fails)
                            shutil.copyfileobj(src, dst, 1 << 20)
                    except zipfile.BadZipFile:
                        ok = False; out.unlink(missing_ok=True)
                    os.chmod(out, 0o600) if out.exists() else None
                    log.append(dict(archive=arch, conversation_id=cid, member=n.split("/", 1)[1], bytes=z.getinfo(n).file_size, crc_ok=ok))
                print(arch, cid, len(want), "members", flush=True)
    with open(AUD / "fetch_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    mp3 = [x for x in log if x["member"].endswith(".mp3")]
    print(f"conversations {len({x['conversation_id'] for x in log})}, mp3 {sum(x['crc_ok'] for x in mp3)} ok of {len(mp3)}, "
          f"{sum(x['bytes'] for x in log) / 1e9:.2f} GB written, channel maps {sum(1 for x in log if x['member'].endswith('channel_map.json'))}")
    if not all(x["crc_ok"] for x in log):
        sys.exit("a member failed its CRC check (17at point 3)")


if __name__ == "__main__":
    main()
