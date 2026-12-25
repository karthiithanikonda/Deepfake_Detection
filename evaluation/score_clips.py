"""Run every model on a list of clips and save the raw scores to CSV.

    python -m evaluation.score_clips --root <dataset folder> --list clips.txt --out scores.csv

Add for example --compress 30 224 to score copies that were compressed again like in messaging apps.
"""
import argparse
import csv
import subprocess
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
    row = {"leading_silence_ms": round(media.strip_lead(samples)[1], 2),
           "compressed": int(media.strongly_compressed(info))}
    row.update(visual[0] if visual else dict.fromkeys(pipeline.VISUAL_FEATURES + pipeline.COMPRESSED_FEATURES, ""))
    row.update(audio[0] if audio else dict.fromkeys(pipeline.AUDIO_FEATURES, ""))
    return row


def recompress(source: Path, target: Path, quality: int, size: int) -> None:
    """H.264 with the given CRF (higher is worse) and picture size, and AAC sound with 48 kbit/s."""
    subprocess.run([media.ffmpeg_path(), "-nostdin", "-loglevel", "error", "-y", "-i", str(source), "-vf",
                    f"scale={size}:{size}", "-c:v", "libx264", "-crf", str(quality), "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-b:a", "48k", str(target)], check=True, capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--list", type=Path, required=True, help="one relative path per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", default="0/1", help="for example 0/4 to do the first quarter")
    parser.add_argument("--compress", type=int, nargs=2, metavar=("CRF", "SIZE"), help="score compressed copies")
    args = parser.parse_args()
    index, parts = map(int, args.part.split("/"))
    if parts > 1:
        torch.set_num_threads(max(1, torch.get_num_threads() // parts))
    paths = [p for p in args.list.read_text(encoding="utf-8").splitlines() if p][index::parts]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for relative in paths:
            category = relative.split("/")[0]
            with tempfile.TemporaryDirectory() as tmp:
                clip = args.root / relative
                if args.compress:
                    clip = Path(tmp) / "copy.mp4"
                    recompress(args.root / relative, clip, *args.compress)
                row = {"relative_path": relative, "video_fake": int(category.startswith("FakeVideo")),
                       "audio_fake": int(category.endswith("FakeAudio")), **score(clip)}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
