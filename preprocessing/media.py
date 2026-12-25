"""Media validation, frame sampling, YuNet face cropping and audio preparation."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from backend.services.inference import CHECKPOINTS, FRAME_COUNT, PHASE9_CROP_SIZE, SAMPLE_RATE, MediaValidationError

YUNET_PATH = CHECKPOINTS / "face_detection_yunet_n_320.onnx"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}

MAX_FRAME_SIDE = 1280
MAX_WINDOWS = 4
WINDOW_SECONDS = 8.0
MAX_AUDIO_SECONDS = 300
SEGMENT_SECONDS = 5.0
MAX_SEGMENTS = 12
MIN_AUDIO_SECONDS = 0.5
# FakeAVCeleb fakes start with about 25 ms of near silence and real clips do not, so
# the start of every clip is removed before scoring. See docs in evaluation/.
SILENCE_LEVEL = 33 / 32768
LEAD_SKIP_SECONDS = 0.1

# Where the face sits inside a FakeAVCeleb clip, measured with YuNet on dataset videos.
FACE_HEIGHT_RATIO = 0.71
FACE_TOP_RATIO = 0.01

_detector_lock = threading.Lock()
_detector = None


@dataclass
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str | None = None
    video_kbps: float = 0.0
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    container: str | None = None


@dataclass
class FaceFrame:
    timestamp: float
    frame: np.ndarray
    crop: np.ndarray | None = None
    box: tuple[int, int, int, int] | None = None
    score: float = 0.0
    note: str = field(default="")


def ffmpeg_path() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg was not found. Install it and add it to PATH.") from exc


def probe(path: Path) -> MediaInfo:
    """Read the real contents of a file. The extension is never trusted."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe was not found. Install FFmpeg and add it to PATH.")
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-show_format", "-show_streams",
             "-of", "json", str(path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaValidationError("The file took too long to read.") from exc
    if proc.returncode != 0:
        raise MediaValidationError("The file is damaged or is not a video or audio file.")
    info = json.loads(proc.stdout or "{}")
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    # Cover art inside music files is reported as a video stream, so ignore it.
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    durations = [fmt.get("duration")] + [s.get("duration") for s in streams]
    duration = max((float(d) for d in durations if d not in (None, "N/A")), default=0.0)
    out = MediaInfo(duration=duration, has_video=video is not None, has_audio=audio is not None,
                    container=fmt.get("format_name"))
    if video:
        num, _, den = str(video.get("avg_frame_rate") or "0/1").partition("/")
        out.fps = round(float(num) / float(den), 3) if float(den or 0) else 0.0
        out.width, out.height = int(video.get("width") or 0), int(video.get("height") or 0)
        out.video_codec = video.get("codec_name")
        # MKV and WebM only store the rate of the whole file, so the sound is taken off.
        rate = float(video.get("bit_rate") or 0)
        if not rate:
            rate = float(fmt.get("bit_rate") or 0) - float((audio or {}).get("bit_rate") or 0)
        out.video_kbps = round(max(0.0, rate) / 1000, 1)
    if audio:
        out.audio_codec = audio.get("codec_name")
        out.audio_sample_rate = int(audio.get("sample_rate") or 0) or None
    return out


def strongly_compressed(info: MediaInfo) -> bool:
    """True when little detail can be left. Of the original dataset clips about 1 in 40 falls below 100 kbit/s, of
    copies compressed again like in messaging apps nearly all do. The second limit is the same idea for large pictures."""
    limit = max(100.0, 0.02 * info.width * info.height * (info.fps or 25) / 1000)
    return 0 < info.video_kbps < limit


def validate(path: Path, kind: str, max_seconds: float) -> MediaInfo:
    info = probe(path)
    if kind == "video" and not info.has_video:
        raise MediaValidationError("This file has no video in it.")
    if kind == "audio" and not info.has_audio:
        raise MediaValidationError("This file has no sound in it.")
    if info.duration <= 0:
        raise MediaValidationError("The length of this file could not be read. It may be damaged.")
    if info.duration > max_seconds:
        raise MediaValidationError(f"The file is longer than the {int(max_seconds // 60)} minute limit.")
    return info


# ---------------------------------------------------------------- frames and faces

def sample_timestamps(duration: float) -> list[list[float]]:
    """Groups of four timestamps. Short clips use the exact Phase 9 training positions."""
    if duration < 2.1:
        last = max(0.0, duration - 0.05)
        return [[min(duration * f, last) for f in (0.10, 0.30, 0.50, 0.70)]]
    count = int(min(MAX_WINDOWS, max(1, duration // WINDOW_SECONDS)))
    starts = [0.0] if count == 1 else np.linspace(0.0, duration - 2.6, count).tolist()
    return [[s + t for t in (0.5, 1.0, 1.5, 2.0)] for s in starts]


def read_frame(path: Path, second: float) -> np.ndarray | None:
    """Decode one frame through FFmpeg, so large videos never sit in memory."""
    side = MAX_FRAME_SIDE
    scale = f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease"
    try:
        proc = subprocess.run(
            [ffmpeg_path(), "-nostdin", "-loglevel", "error", "-ss", f"{second:.4f}", "-i", str(path),
             "-map", "0:v:0", "-frames:v", "1", "-vf", scale, "-c:v", "png", "-f", "image2pipe", "-"],
            capture_output=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    image = cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def detect_face(rgb: np.ndarray) -> tuple[tuple[int, int, int, int], float] | None:
    """Return the largest face as (x, y, width, height) with its score."""
    global _detector
    height, width = rgb.shape[:2]
    # Very large faces are missed at full size, so look at two smaller sizes.
    for side in (640, 320):
        ratio = min(1.0, side / max(height, width))
        small = cv2.resize(rgb, (max(16, round(width * ratio)), max(16, round(height * ratio))),
                           interpolation=cv2.INTER_AREA)
        with _detector_lock:
            if _detector is None:
                if not YUNET_PATH.is_file():
                    raise FileNotFoundError(f"YuNet face detector missing: {YUNET_PATH}")
                buffer = np.frombuffer(YUNET_PATH.read_bytes(), np.uint8)
                _detector = cv2.FaceDetectorYN.create("onnx", buffer, np.empty(0, np.uint8), (320, 320), 0.7)
            _detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = _detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if faces is not None and len(faces):
            best = max(faces, key=lambda f: f[2] * f[3])
            box = tuple(int(round(v / ratio)) for v in best[:4])
            return box, float(best[14])
        if max(height, width) <= 320:
            break
    return None


def crop_face(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Cut a square around the face, framed the way FakeAVCeleb frames its faces."""
    height, width = rgb.shape[:2]
    x, y, w, h = box
    already_cropped = h >= 0.5 * min(height, width) and max(height, width) <= 1.15 * min(height, width)
    if already_cropped:
        side = min(height, width)
        left, top = (width - side) // 2, (height - side) // 2
    else:
        side = max(16, int(round(h / FACE_HEIGHT_RATIO)))
        left = int(round(x + w / 2 - side / 2))
        top = int(round(y - FACE_TOP_RATIO * side))
    pad = max(0, -left, -top, left + side - width, top + side - height)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        left, top = left + pad, top + pad
    square = rgb[top:top + side, left:left + side]
    how = cv2.INTER_AREA if side > PHASE9_CROP_SIZE else cv2.INTER_LINEAR
    return cv2.resize(square, (PHASE9_CROP_SIZE, PHASE9_CROP_SIZE), interpolation=how)


def face_windows(path: Path, duration: float) -> list[list[FaceFrame]]:
    windows = []
    for stamps in sample_timestamps(duration):
        window = []
        for second in stamps:
            rgb = read_frame(path, second)
            if rgb is None:
                continue
            item = FaceFrame(timestamp=second, frame=rgb)
            found = detect_face(rgb)
            if found:
                item.box, item.score = found
                item.crop = crop_face(rgb, found[0])
            window.append(item)
        windows.append(window)
    if not any(windows):
        raise MediaValidationError("No frame of this video could be read. The file may be damaged.")
    assert FRAME_COUNT == 4
    return windows


# ---------------------------------------------------------------- audio

def extract_audio(source: Path, target: Path) -> np.ndarray:
    """Convert the first audio track to 16 kHz mono and return samples in [-1, 1]."""
    try:
        proc = subprocess.run(
            [ffmpeg_path(), "-nostdin", "-loglevel", "error", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
             "-t", str(MAX_AUDIO_SECONDS), "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(target)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaValidationError("The sound took too long to read.") from exc
    if proc.returncode != 0 or not target.is_file():
        raise MediaValidationError("The sound could not be read. The file may be damaged.")
    _, samples = wavfile.read(str(target))
    return samples.astype(np.float32) / 32768.0


def strip_lead(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove leading near silence plus 0.1 s. Returns the rest and the silence in ms."""
    loud = np.abs(samples) > SILENCE_LEVEL
    if not loud.any():
        return samples[:0], 1000.0 * samples.size / SAMPLE_RATE
    first = int(np.argmax(loud))
    return samples[first + int(LEAD_SKIP_SECONDS * SAMPLE_RATE):], 1000.0 * first / SAMPLE_RATE


def audio_segments(samples: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Whole clip when short, otherwise up to twelve 5 second pieces: (start second, samples)."""
    size = int(SEGMENT_SECONDS * SAMPLE_RATE)
    if samples.size < 1.6 * size:
        return [(0.0, samples)]
    count = min(MAX_SEGMENTS, samples.size // size)
    starts = np.linspace(0, samples.size - size, count).astype(int)
    pieces = [(s / SAMPLE_RATE, samples[s:s + size]) for s in starts]
    voiced = [(t, p) for t, p in pieces if np.abs(p).max() > 10 * SILENCE_LEVEL]
    return voiced or pieces[:1]
