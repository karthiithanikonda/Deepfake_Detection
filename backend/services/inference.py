from pathlib import Path
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.io import wavfile
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "models" / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.4489, 0.3352, 0.3106]
STD = [0.2380, 0.1965, 0.1962]
FRAME_COUNT, SIZE = 4, 224
PHASE9_CROP_SIZE = 160
SAMPLE_RATE = 16000
STFT_NPERSEG = 512
STFT_NOVERLAP = 384
CACHE = {}


class MediaValidationError(ValueError):
    """Raised when an uploaded video is unreadable, malformed, or lacks required streams."""


def _load_training_module(filename, module_name):
    source = ROOT / filename
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import training architecture: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load(name, model, checkpoint_name):
    path = CHECKPOINTS / checkpoint_name
    if not path.is_file():
        raise FileNotFoundError(path)
    data = torch.load(path, map_location=DEVICE, weights_only=True)
    if data.get("class_mapping") != {"FAKE": 0, "REAL": 1}:
        raise RuntimeError(f"Class mapping mismatch: {checkpoint_name}")
    model.load_state_dict(data["model_state_dict"], strict=True)
    model.to(DEVICE).eval()
    return model


def get_models():
    if CACHE:
        return CACHE
    video_module = _load_training_module("training/video/phase12_video_train.py", "_p12_arch")
    audio_module = _load_training_module("training/audio/phase13_audio_train.py", "_p13_arch")
    image_module = _load_training_module("training/image/phase14_image_train.py", "_p14_arch")
    CACHE["video"] = _load("video", video_module.VideoDeepfakeNet(), "phase12_video_best.pt")
    CACHE["audio"] = _load("audio", audio_module.AudioNet(), "phase13_audio_best.pt")
    CACHE["image"] = _load("image", image_module.build_model(), "phase14_image_best.pt")
    return CACHE


def model_status():
    files = {
        "video_checkpoint_found": CHECKPOINTS / "phase12_video_best.pt",
        "audio_checkpoint_found": CHECKPOINTS / "phase13_audio_best.pt",
        "image_checkpoint_found": CHECKPOINTS / "phase14_image_best.pt",
    }
    state = {k: p.is_file() for k, p in files.items()}
    ready = all(state.values())
    return {
        **state,
        "device": str(DEVICE),
        "fusion_checkpoint_found": False,
        "prediction_ready": ready,
        "message": (
            "All three modality checkpoints are present. Fusion is an "
            "untrained score-level average, not a trained fusion network."
        )
        if ready
        else "One or more Phase 12-14 best checkpoints are missing.",
    }


def _tensor_rgb(rgb):
    im = Image.fromarray(rgb).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x - mean) / std


def _center_crop_160_rgb(rgb):
    """Replicate Phase 9 ffmpeg scale=160:160:increase + center crop 160x160."""
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise MediaValidationError("Decoded video frame has invalid dimensions.")
    scale = max(PHASE9_CROP_SIZE / w, PHASE9_CROP_SIZE / h)
    new_w = max(PHASE9_CROP_SIZE, int(round(w * scale)))
    new_h = max(PHASE9_CROP_SIZE, int(round(h * scale)))
    resized = np.asarray(
        Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    top = (new_h - PHASE9_CROP_SIZE) // 2
    left = (new_w - PHASE9_CROP_SIZE) // 2
    return resized[top : top + PHASE9_CROP_SIZE, left : left + PHASE9_CROP_SIZE]


def probe_video_metadata(path):
    """Validate that a file contains a decodable video stream and inspect audio/duration."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise MediaValidationError("Uploaded file is not a valid readable video container.")
        try:
            info = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise MediaValidationError("Could not parse video container metadata.") from exc
        kinds = {s.get("codec_type") for s in info.get("streams", [])}
        if "video" not in kinds:
            raise MediaValidationError("Uploaded file does not contain a video stream.")
        duration = float(info.get("format", {}).get("duration", 0) or 0)
        return {"has_video": True, "has_audio": "audio" in kinds, "duration": duration}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaValidationError("Cannot decode uploaded video.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if total <= 0:
        raise MediaValidationError("Video contains no readable frames.")
    duration = total / fps if fps > 0 else 0.0
    return {"has_video": True, "has_audio": None, "duration": duration}


def _select_phase9_timestamps(duration: float) -> list[float]:
    if duration >= 2.1:
        return [0.5, 1.0, 1.5, 2.0]
    if duration > 0:
        return [
            max(0.0, min(duration * frac, max(0.0, duration - 0.05)))
            for frac in (0.10, 0.30, 0.50, 0.70)
        ]
    return [0.0, 0.0, 0.0, 0.0]


def _frames_with_timestamps(path):
    """Extract 4 RGB frames matching Phase 9 (160x160 center-cropped) with timestamps."""
    meta = probe_video_metadata(path)
    duration = meta["duration"]
    timestamps = _select_phase9_timestamps(duration)
    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg and duration > 0:
        try:
            with tempfile.TemporaryDirectory(prefix="p9_frames_") as tmp:
                frames = []
                for i, sec in enumerate(timestamps):
                    png_path = Path(tmp) / f"frame_{i}.png"
                    cmd = [
                        ffmpeg,
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss",
                        f"{sec:.4f}",
                        "-i",
                        str(path),
                        "-map",
                        "0:v:0",
                        "-frames:v",
                        "1",
                        "-vf",
                        f"scale={PHASE9_CROP_SIZE}:{PHASE9_CROP_SIZE}:force_original_aspect_ratio=increase,"
                        f"crop={PHASE9_CROP_SIZE}:{PHASE9_CROP_SIZE},format=rgb24",
                        "-c:v",
                        "png",
                        str(png_path),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                    if proc.returncode != 0 or not png_path.is_file() or png_path.stat().st_size == 0:
                        raise RuntimeError("FFmpeg frame seek returned no image.")
                    with Image.open(png_path) as im:
                        frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
                if len(frames) == FRAME_COUNT:
                    return frames, timestamps
        except Exception:
            pass

    # Fallback to OpenCV decoding if ffmpeg seek failed on an unusual container.
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaValidationError("Cannot decode uploaded video.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total <= 0:
        cap.release()
        raise MediaValidationError("Video contains no readable frames.")
    indexes = np.linspace(0, max(0, total - 1), FRAME_COUNT).round().astype(int)
    result = []
    out_timestamps = []
    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise MediaValidationError(f"Failed to decode sampled frame {idx}.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result.append(_center_crop_160_rgb(rgb))
        out_timestamps.append(float(idx / fps) if fps > 0 else 0.0)
    cap.release()
    return result, out_timestamps


def _frames(path):
    frames, _ = _frames_with_timestamps(path)
    return frames


def _audio_wav(video, wav):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is not available on PATH.")
    if ffprobe:
        probe = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(video),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not probe.stdout.strip():
            return False
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(wav),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if p.returncode:
        raise MediaValidationError("Audio extraction failed: " + p.stderr[-400:])
    return wav.is_file() and wav.stat().st_size > 100


def _spectrogram(wav):
    """
    Generate spectrogram tensor matching the Phase 9 training pipeline:
    mono 16 kHz PCM WAV -> scipy.signal.stft(nperseg=512, noverlap=384) ->
    log1p(|Z|) -> min-max scaling to [0, 255] uint8 -> 224x224 grayscale [0, 1].
    """
    rate, audio = wavfile.read(str(wav))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if audio.size < STFT_NPERSEG:
        raise MediaValidationError("Extracted audio is too short for STFT spectrogram analysis.")

    _, _, z = stft(audio, fs=rate, nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP)
    arr = np.log1p(np.abs(z))
    lo = float(arr.min())
    hi = float(arr.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise MediaValidationError("Audio track has silent or invalid spectrogram range.")
    pixels = (255.0 * (arr - lo) / max(hi - lo, 1e-8)).astype(np.uint8)
    im = Image.fromarray(pixels).resize((SIZE, SIZE))
    im_gray = im.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    tensor_arr = np.asarray(im_gray, dtype=np.float32) / 255.0
    return torch.from_numpy(tensor_arr).unsqueeze(0).unsqueeze(0).contiguous()


def _probs(model, x):
    with torch.inference_mode():
        p = torch.softmax(model(x.to(DEVICE)), dim=1)[0].cpu().numpy()
    if p.shape != (2,) or not np.isfinite(p).all():
        raise RuntimeError("Invalid model output.")
    return {"fake": float(p[0]), "real": float(p[1])}


def predict(file_path):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    models = get_models()
    rgb_frames = _frames(path)
    frame_tensors = [_tensor_rgb(x) for x in rgb_frames]
    video_p = _probs(models["video"], torch.stack(frame_tensors).unsqueeze(0))

    with torch.inference_mode():
        img_logits = models["image"](torch.stack(frame_tensors).to(DEVICE))
        img_p = torch.softmax(img_logits, dim=1).cpu().numpy().mean(axis=0)
    image_p = {"fake": float(img_p[0]), "real": float(img_p[1])}

    audio_p = None
    with tempfile.TemporaryDirectory(prefix="phase15_") as tmp:
        wav = Path(tmp) / "audio.wav"
        if _audio_wav(path, wav):
            audio_p = _probs(models["audio"], _spectrogram(wav))

    available = [video_p, image_p] + ([audio_p] if audio_p is not None else [])
    fake = float(np.mean([x["fake"] for x in available]))
    real = float(np.mean([x["real"] for x in available]))
    label = "REAL" if real >= fake else "FAKE"
    return {
        "prediction": label,
        "confidence": round(max(fake, real), 6),
        "probabilities": {"fake": round(fake, 6), "real": round(real, 6)},
        "modalities": {"video": video_p, "image_frames": image_p, "audio": audio_p},
        "frames_analyzed": FRAME_COUNT,
        "audio_available": audio_p is not None,
        "device": str(DEVICE),
        "class_mapping": {"FAKE": 0, "REAL": 1},
        "fusion": {
            "method": "untrained_arithmetic_mean_of_available_modality_probabilities",
            "trained_fusion_checkpoint": False,
            "warning": "Experimental heuristic only; no fusion model was trained and probabilities are not calibrated.",
        },
    }
