import os
import cv2
import csv
import json
import wave
import hashlib
import subprocess
import traceback
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data/raw/FakeAVCeleb/FakeAVCeleb_v1.2/"
    "FakeAVCeleb_v1.2"
)

SPLIT_FILE = (
    ROOT / "backend/results/phase8_source_disjoint/"
    "phase8_source_disjoint_manifest.csv"
)

OUT = ROOT / "data/processed/phase9"
REPORT_DIR = ROOT / "backend/results/phase9"

FRAME_COUNT = 4
IMAGE_SIZE = 224
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
WORKERS = 4

OUT.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

def safe_id(relative_path):
    return hashlib.sha256(
        relative_path.encode("utf-8")
    ).hexdigest()[:20]

def extract_frames(video_path, frame_dir):
    frame_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open video")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError("Video has no readable frames")

    indexes = np.linspace(
        0, max(0, total - 1), FRAME_COUNT
    ).round().astype(int)

    saved = []

    for i, frame_index in enumerate(indexes):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()

        if not ok or frame is None:
            cap.release()
            raise RuntimeError(
                f"Could not decode sampled frame {frame_index}"
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame).resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        path = frame_dir / f"frame_{i:02d}.jpg"
        image.save(path, quality=92)

        if not path.is_file() or path.stat().st_size == 0:
            cap.release()
            raise RuntimeError("Frame image was not saved")

        saved.append(str(path))

    cap.release()

    if len(saved) != FRAME_COUNT:
        raise RuntimeError("Incorrect number of saved frames")

    return saved

def extract_audio(video_path, wav_path):
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(wav_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg audio extraction failed: "
            + result.stderr[-1000:]
        )

    if not wav_path.is_file() or wav_path.stat().st_size < 100:
        raise RuntimeError("Extracted WAV is missing or empty")

    with wave.open(str(wav_path), "rb") as audio:
        channels = audio.getnchannels()
        rate = audio.getframerate()
        width = audio.getsampwidth()
        frames = audio.getnframes()

    if channels != 1:
        raise RuntimeError(f"Expected mono WAV, got {channels} channels")

    if rate != SAMPLE_RATE:
        raise RuntimeError(f"Unexpected sample rate: {rate}")

    if width != 2:
        raise RuntimeError(f"Expected 16-bit PCM, got {width * 8}-bit")

    if frames < SAMPLE_RATE // 2:
        raise RuntimeError("Audio shorter than 0.5 seconds")

    return frames

def make_spectrogram(wav_path, output_path):
    with wave.open(str(wav_path), "rb") as audio:
        raw = audio.readframes(audio.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    samples /= 32768.0

    if len(samples) < N_FFT:
        raise RuntimeError("Audio is too short for spectrogram")

    # Centered, reproducible STFT.
    window = np.hanning(N_FFT).astype(np.float32)

    starts = np.arange(
        0, max(1, len(samples) - N_FFT + 1), HOP_LENGTH
    )

    frames = np.stack([
        samples[start:start + N_FFT]
        for start in starts
        if len(samples[start:start + N_FFT]) == N_FFT
    ])

    if len(frames) == 0:
        raise RuntimeError("No complete STFT frames")

    spectrum = np.fft.rfft(
        frames * window[None, :],
        axis=1
    )

    magnitude = np.abs(spectrum).T
    log_spec = np.log1p(magnitude)

    low = np.percentile(log_spec, 1)
    high = np.percentile(log_spec, 99.5)

    if not np.isfinite(low) or not np.isfinite(high):
        raise RuntimeError("Non-finite spectrogram values")

    if high <= low:
        raise RuntimeError("Spectrogram has no usable dynamic range")

    scaled = np.clip(
        (log_spec - low) / (high - low), 0, 1
    )

    pixels = (scaled * 255).astype(np.uint8)

    # Frequency on vertical axis, time on horizontal axis.
    image = Image.fromarray(pixels, mode="L")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    ).convert("RGB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Spectrogram was not saved")

def process_record(row):
    relative = str(row["relative_path"]).replace("\\", "/").strip()
    source = DATASET / Path(relative)

    if not source.is_file():
        raise RuntimeError(f"Source video missing: {source}")

    rid = safe_id(relative)

    frame_dir = OUT / "frames" / rid
    wav_path = OUT / "audio" / f"{rid}.wav"
    spec_path = OUT / "spectrograms" / f"{rid}.png"

    # Resume only when every expected artifact is valid.
    if (
        len(list(frame_dir.glob("frame_*.jpg"))) == FRAME_COUNT
        and wav_path.is_file()
        and spec_path.is_file()
        and spec_path.stat().st_size > 0
    ):
        try:
            with wave.open(str(wav_path), "rb") as audio:
                valid_wav = (
                    audio.getnchannels() == 1
                    and audio.getframerate() == SAMPLE_RATE
                    and audio.getsampwidth() == 2
                    and audio.getnframes() >= SAMPLE_RATE // 2
                )

            valid_frames = all(
                Image.open(frame_dir / f"frame_{i:02d}.jpg").verify() is None
                for i in range(FRAME_COUNT)
            )

            Image.open(spec_path).verify()

            if valid_wav and valid_frames:
                return {
                    **row,
                    "record_id": rid,
                    "frame_dir": str(frame_dir),
                    "wav_path": str(wav_path),
                    "spectrogram_path": str(spec_path),
                    "frame_count": FRAME_COUNT,
                    "audio_sample_rate": SAMPLE_RATE,
                    "status": "PASS_RESUMED"
                }
        except Exception:
            pass

    frames = extract_frames(source, frame_dir)
    audio_frames = extract_audio(source, wav_path)
    make_spectrogram(wav_path, spec_path)

    return {
        **row,
        "record_id": rid,
        "frame_dir": str(frame_dir),
        "wav_path": str(wav_path),
        "spectrogram_path": str(spec_path),
        "frame_count": len(frames),
        "audio_frames": audio_frames,
        "audio_sample_rate": SAMPLE_RATE,
        "status": "PASS"
    }

def main():
    check(SPLIT_FILE.is_file(), f"Missing split manifest: {SPLIT_FILE}")
    check(DATASET.is_dir(), f"Missing dataset directory: {DATASET}")

    for executable in ("ffmpeg", "ffprobe"):
        result = subprocess.run(
            [executable, "-version"],
            capture_output=True,
            text=True
        )
        check(result.returncode == 0, f"{executable} is unavailable")

    manifest = pd.read_csv(SPLIT_FILE, dtype=str).fillna("")

    required = [
        "relative_path", "split", "source_identity",
        "video_label", "audio_label", "category"
    ]

    for column in required:
        check(column in manifest.columns, f"Missing column: {column}")

    check(len(manifest) == 21544, "Unexpected manifest size")
    check(manifest.relative_path.is_unique, "Duplicate manifest paths")

    check(
        set(manifest.split) == {"train", "validation", "test"},
        "Unexpected split names"
    )

    check(
        set(manifest.video_label) == {"FAKE", "REAL"},
        "Unexpected video labels"
    )

    check(
        set(manifest.audio_label) == {"FAKE", "REAL"},
        "Unexpected audio labels"
    )

    # Verify source identities remain separated.
    source_sets = {
        name: set(part.source_identity)
        for name, part in manifest.groupby("split")
    }

    names = ["train", "validation", "test"]

    for i in range(3):
        for j in range(i + 1, 3):
            overlap = source_sets[names[i]] & source_sets[names[j]]
            check(
                not overlap,
                f"Source identity leakage: {names[i]} / {names[j]}"
            )

    records = manifest.to_dict("records")
    successes = []
    failures = []

    print("Records to process:", len(records))
    print("Workers:", WORKERS)
    print("Output:", OUT)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(process_record, row): row
            for row in records
        }

        for number, future in enumerate(as_completed(futures), 1):
            row = futures[future]

            try:
                successes.append(future.result())
            except Exception as exc:
                failures.append({
                    "relative_path": row["relative_path"],
                    "error": str(exc),
                    "traceback": traceback.format_exc()
                })

            if number % 100 == 0 or number == len(records):
                print(
                    f"Progress: {number}/{len(records)} | "
                    f"Passed: {len(successes)} | "
                    f"Failed: {len(failures)}"
                )

    success_df = pd.DataFrame(successes)
    failure_df = pd.DataFrame(failures)

    success_df.to_csv(
        OUT / "phase9_processed_manifest.csv",
        index=False
    )

    failure_df.to_csv(
        REPORT_DIR / "phase9_failures.csv",
        index=False
    )

    expected = len(manifest)
    passed = len(successes)
    failed = len(failures)

    report = {
        "phase": 9,
        "status": "PASS" if passed == expected and failed == 0 else "BLOCKED",
        "input_records": expected,
        "processed_records": passed,
        "failed_records": failed,
        "frames_per_video": FRAME_COUNT,
        "image_size": IMAGE_SIZE,
        "audio_sample_rate": SAMPLE_RATE,
        "spectrogram_method": "STFT_LOG_MAGNITUDE_LINEAR_FREQUENCY",
        "spectrogram_checkpoint_compatibility": "NOT_VERIFIED",
        "source_identity_split_preserved": True,
        "outputs": {
            "processed_manifest": str(
                OUT / "phase9_processed_manifest.csv"
            ),
            "failures": str(REPORT_DIR / "phase9_failures.csv")
        }
    }

    (REPORT_DIR / "phase9_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== PHASE 9 REPORT ==========")
    print(json.dumps(report, indent=2))

    if failed:
        raise SystemExit(
            "PHASE 9 BLOCKED: fix failures and rerun. "
            "Do not start training."
        )

    print("\nPHASE 9 PASS")

if __name__ == "__main__":
    main()
