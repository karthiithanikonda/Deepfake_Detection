"""Run every model on a list of clips and save the raw scores to CSV.

    python -m evaluation.score_clips --root <dataset folder> --list clips.txt --out scores.csv
"""
import argparse
import csv
import tempfile
from pathlib import Path

import torch

from backend.services import pipeline
from preprocessing import media


def score(path: Path) -> dict:
    info = media.probe(path)
    visual = pipeline.visual_scores(media.face_windows(path, info.duration))
    with tempfile.TemporaryDirectory() as tmp:
        samples = media.extract_audio(path, Path(tmp) / "a.wav")
    audio = pipeline.audio_scores(samples)
    row = {"leading_silence_ms": round(media.strip_lead(samples)[1], 2)}
    row.update(visual[0] if visual else dict.fromkeys(pipeline.VISUAL_FEATURES, ""))
    row.update(audio[0] if audio else dict.fromkeys(pipeline.AUDIO_FEATURES, ""))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--list", type=Path, required=True, help="one relative path per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", default="0/1", help="for example 0/4 to do the first quarter")
    args = parser.parse_args()
    index, parts = map(int, args.part.split("/"))
    if parts > 1:
        torch.set_num_threads(max(1, torch.get_num_threads() // parts))
    paths = [p for p in args.list.read_text(encoding="utf-8").splitlines() if p][index::parts]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for relative in paths:
            category = relative.split("/")[0]
            row = {"relative_path": relative, "video_fake": int(category.startswith("FakeVideo")),
                   "audio_fake": int(category.endswith("FakeAudio")), **score(args.root / relative)}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
