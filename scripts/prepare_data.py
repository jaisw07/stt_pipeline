"""Download LibriSpeech dev-clean once and select 15 short clips for the overfit test.

Run from the repo root:
    uv run python scripts/prepare_data.py

Selection rule (reproducible, fixed seed):
  - keep clips that are 2-6 seconds long
  - split 2-6 s into three equal-width length bins (short / medium / long)
  - pick 5 speakers at random among speakers that have a clip in every bin
  - take one random clip per bin per speaker -> 5 x 3 = 15 clips with spread lengths
"""

import csv
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf

URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
ROOT = Path(__file__).resolve().parent.parent  # repo root
RAW_DIR = ROOT / "data" / "raw"
ARCHIVE = RAW_DIR / "dev-clean.tar.gz"
DEV_CLEAN = RAW_DIR / "LibriSpeech" / "dev-clean"
OUT_DIR = ROOT / "data" / "samples"

SEED = 42
SAMPLE_RATE = 16_000
MIN_S, MAX_S = 2.0, 6.0
N_SPEAKERS = 5
N_BINS = 3  # length bins = clips per speaker
ALLOWED_CHARS = set("abcdefghijklmnopqrstuvwxyz '")


def download_and_extract() -> None:
    """Download the archive and unpack it, skipping each step if already done."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading {URL} (~337 MB) ...")
        tmp = ARCHIVE.with_name(ARCHIVE.name + ".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(ARCHIVE)
    if not DEV_CLEAN.exists():
        print("Extracting ...")
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            tar.extractall(RAW_DIR, filter="data")


def load_transcripts() -> dict[str, str]:
    """Map utterance id (e.g. '1272-128104-0000') -> lowercase transcript."""
    transcripts = {}
    for trans_file in DEV_CLEAN.glob("*/*/*.trans.txt"):
        for line in trans_file.read_text(encoding="utf-8").splitlines():
            utt_id, text = line.split(" ", 1)
            transcripts[utt_id] = text.lower()
    return transcripts


def scan_clips(transcripts: dict[str, str]) -> list[dict]:
    """Return info for every clip whose duration is within [MIN_S, MAX_S]."""
    clips = []
    for flac in sorted(DEV_CLEAN.glob("*/*/*.flac")):
        info = sf.info(flac)
        assert info.samplerate == SAMPLE_RATE, f"{flac.name}: {info.samplerate} Hz"
        duration = info.frames / info.samplerate
        if MIN_S <= duration <= MAX_S:
            clips.append({
                "path": flac,
                "speaker": flac.stem.split("-")[0],
                "duration_s": duration,
                "text": transcripts[flac.stem],
            })
    return clips


def length_bin(duration: float) -> int:
    """0 = short, 1 = medium, 2 = long (equal-width bins over [MIN_S, MAX_S])."""
    width = (MAX_S - MIN_S) / N_BINS
    return min(int((duration - MIN_S) / width), N_BINS - 1)


def select_clips(clips: list[dict]) -> list[dict]:
    """Seeded pick: N_SPEAKERS speakers x one clip per length bin."""
    rng = random.Random(SEED)

    # by_speaker[speaker][bin] -> list of that speaker's clips in that bin
    by_speaker: dict[str, list[list[dict]]] = {}
    for clip in clips:
        bins = by_speaker.setdefault(clip["speaker"], [[] for _ in range(N_BINS)])
        bins[length_bin(clip["duration_s"])].append(clip)

    eligible = sorted(s for s, bins in by_speaker.items() if all(bins))
    speakers = rng.sample(eligible, N_SPEAKERS)

    selected = [rng.choice(by_speaker[s][b]) for s in speakers for b in range(N_BINS)]
    return sorted(selected, key=lambda c: c["duration_s"])


def validate(selected: list[dict]) -> None:
    """Fail loudly if any transcript has a character outside the vocabulary."""
    for clip in selected:
        bad = set(clip["text"]) - ALLOWED_CHARS
        assert not bad, f"{clip['path'].name}: unexpected characters {bad}"


def write_samples(selected: list[dict]) -> None:
    """Copy the chosen FLACs into data/samples/ and write transcripts.csv."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "transcripts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker", "duration_s", "text"])
        for clip in selected:
            shutil.copy2(clip["path"], OUT_DIR / clip["path"].name)
            writer.writerow([
                clip["path"].name,
                clip["speaker"],
                f"{clip['duration_s']:.2f}",
                clip["text"],
            ])


def main() -> None:
    download_and_extract()
    transcripts = load_transcripts()
    clips = scan_clips(transcripts)
    print(f"{len(clips)} clips between {MIN_S} and {MAX_S} s")

    selected = select_clips(clips)
    validate(selected)
    write_samples(selected)

    for clip in selected:
        print(f"{clip['duration_s']:5.2f}s  spk {clip['speaker']:>5}  {clip['text']}")
    print(f"Wrote {len(selected)} clips to {OUT_DIR}")


if __name__ == "__main__":
    main()
    