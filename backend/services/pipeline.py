"""Multimodal analysis: scores video and audio separately, then combines them.

Each modality gives a calibrated probability that it is fake. The final rule follows the
dataset definition, "fake if the video or the audio is fake":

    P(fake) = 1 - (1 - P(video fake)) * (1 - P(audio fake))

Strong compression removes the small traces the frame model looks for. Videos below the limit in
media.strongly_compressed are therefore scored by an Xception that was trained on compressed copies.

A missing modality is left out and reported. It is never replaced by a made-up score.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import cv2
import librosa
import numpy as np
import torch
from matplotlib import colormaps
from scipy.io import wavfile

from . import inference as base
from preprocessing import media

if str(base.ROOT) not in sys.path:
    sys.path.insert(0, str(base.ROOT))

from models.architectures.xception_origin import xception  # noqa: E402
from explainability.gradcam import (  # noqa: E402
    _encode_png_data_url,
    explain_audio_gradcam,
    explain_frames_gradcam,
)

CALIBRATION_PATH = base.CHECKPOINTS / "fusion_calibration_v4.json"
PIPELINE_VERSION = "4.0"
VISUAL_FEATURES = ["video_net", "image_net"]
COMPRESSED_FEATURES = ["xception_video"]
AUDIO_FEATURES = ["audio_net", "xception_audio"]
DISCLAIMER = ("This is an AI-generated assessment. It is not definitive proof that the media is "
              "real or manipulated.")
MODEL_FILES = {
    "video_net": "phase12_video_best.pt", "image_net": "image_v2_best.pt", "audio_net": "audio_v2_best.pt",
    "xception_video": "Xception_video_v2_best.pt", "xception_audio": "Xception_realA_fakeB.pt",
}
LIMITATIONS = [
    "All models were trained and tested on FakeAVCeleb only. Results on other videos, other fake "
    "methods and other languages are not proven.",
    "Fake videos that keep their real sound are the hardest case, and about one in eight is missed. See "
    "MODEL_EVALUATION_REPORT.md for all measured rates.",
    "Strong compression hides the traces of a fake face. For videos that were sent through messaging apps or "
    "social networks, a \"real\" result is weak evidence.",
    "Up to 16 frames and 60 seconds of sound are examined, not every moment of a long file.",
    "Lip movement and sound are not compared with each other. Audio-video sync is not checked.",
]
COMPRESSION_WARNING = ("This video is strongly compressed, which hides the traces of a fake face. The video score is much "
                       "less reliable here. Use the original file if you can get it.")


@lru_cache(maxsize=1)
def project_models() -> dict[str, torch.nn.Module]:
    """The models trained in this project, from the files named in MODEL_FILES."""
    def network(script: str, name: str) -> torch.nn.Module:
        return getattr(base._load_training_module(script, f"_app_{name}"), name)()

    return {
        "video": base._load("video", network("training/video/phase12_video_train.py", "VideoDeepfakeNet"), MODEL_FILES["video_net"]),
        "audio": base._load("audio", network("training/audio/phase13_audio_train.py", "AudioNet"), MODEL_FILES["audio_net"]),
        "image": base._load("image", network("training/image/phase14_image_train.py", "build_model"), MODEL_FILES["image_net"]),
    }


@lru_cache(maxsize=1)
def xception_models() -> dict[str, torch.nn.Module]:
    """Video: the FakeAVCeleb Xception, trained further on compressed copies. Audio: the original checkpoint.
    Output 0 is FAKE and output 1 is REAL."""
    out = {}
    for name in ("video", "audio"):
        filename = MODEL_FILES[f"xception_{name}"]
        path = base.CHECKPOINTS / filename
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint missing: {path}")
        state = torch.load(path, map_location=base.DEVICE, weights_only=False)["state_dict"]
        net = xception(num_classes=2, pretrained="")
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
        out[name] = net.to(base.DEVICE).eval()
    return out


@lru_cache(maxsize=1)
def calibration() -> dict:
    if not CALIBRATION_PATH.is_file():
        raise FileNotFoundError(f"Calibration missing: {CALIBRATION_PATH}. Run training/fusion/calibrate_fusion.py.")
    data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    expected = {"visual": VISUAL_FEATURES, "visual_compressed": COMPRESSED_FEATURES, "audio": AUDIO_FEATURES}
    if any(data[part]["features"] != features for part, features in expected.items()):
        raise RuntimeError("Calibration file does not match this version of the pipeline.")
    return data


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def _margin(logits: torch.Tensor) -> np.ndarray:
    """FAKE score minus REAL score for each row."""
    values = (logits[:, 0] - logits[:, 1]).cpu().numpy().astype(float)
    if not np.isfinite(values).all():
        raise RuntimeError("A model returned an invalid score.")
    return values


# ---------------------------------------------------------------- raw model scores

def visual_scores(windows: list[list[media.FaceFrame]]) -> tuple[dict[str, float], list[dict]] | None:
    """Average model margins over all frames that contain a face. None when there is no face."""
    models, xception_video = project_models(), xception_models()["video"]
    video_net = []
    image_net, original, details = [], [], []
    for window in windows:
        faces = [f for f in window if f.crop is not None]
        if not faces:
            continue
        batch = torch.stack([base._tensor_rgb(f.crop) for f in faces]).to(base.DEVICE)
        with torch.inference_mode():
            video_net.append(_margin(models["video"](batch.unsqueeze(0)))[0])
            image_scores = _margin(models["image"](batch))
            xception_scores = _margin(xception_video(batch))
        image_net.extend(image_scores)
        original.extend(xception_scores)
        details.extend({"frame": f, "image_net": float(a), "xception_video": float(b)}
                       for f, a, b in zip(faces, image_scores, xception_scores))
    if not details:
        return None
    return {"video_net": float(np.mean(video_net)), "image_net": float(np.mean(image_net)),
            "xception_video": float(np.mean(original))}, details


def _audio_net_input(samples: np.ndarray) -> torch.Tensor:
    with tempfile.TemporaryDirectory(prefix="segment_") as tmp:
        path = Path(tmp) / "segment.wav"
        wavfile.write(str(path), base.SAMPLE_RATE, np.clip(samples * 32768, -32768, 32767).astype(np.int16))
        return base._spectrogram(path)


def _xception_audio_input(samples: np.ndarray) -> torch.Tensor:
    """Decibel spectrogram in the colours of the original FakeAVCeleb figure."""
    level = librosa.amplitude_to_db(np.abs(librosa.stft(samples)))
    level = (level - level.min()) / max(float(level.max() - level.min()), 1e-6)
    image = (colormaps["coolwarm"](level[::-1])[..., :3] * 255).astype(np.uint8)
    return base._tensor_rgb(image)


def audio_scores(samples: np.ndarray) -> tuple[dict[str, float], list[dict]] | None:
    """Score sound after removing the start of the clip. None when the clip is silent."""
    trimmed, _ = media.strip_lead(samples)
    if trimmed.size < media.MIN_AUDIO_SECONDS * base.SAMPLE_RATE:
        return None
    if np.abs(trimmed).max() <= 3 * media.SILENCE_LEVEL:
        return None
    # Load before inference_mode: weights created inside it cannot be used for Grad-CAM.
    audio_net, xception_audio = project_models()["audio"], xception_models()["audio"]
    details = []
    for start, piece in media.audio_segments(trimmed):
        spectrogram = _audio_net_input(piece)
        with torch.inference_mode():
            net = _margin(audio_net(spectrogram.to(base.DEVICE)))[0]
            original = _margin(xception_audio(_xception_audio_input(piece).unsqueeze(0).to(base.DEVICE)))[0]
        details.append({"start_sec": round(start, 2), "duration_sec": round(piece.size / base.SAMPLE_RATE, 2),
                        "audio_net": float(net), "xception_audio": float(original), "input": spectrogram})
    return {k: float(np.mean([d[k] for d in details])) for k in AUDIO_FEATURES}, details


# ---------------------------------------------------------------- calibration and fusion

def calibrated(kind: str, scores: dict[str, float]) -> float:
    part = calibration()[kind]
    return sigmoid(part["intercept"] + sum(w * scores[f] for w, f in zip(part["weights"], part["features"])))


def fuse(video: float | None, audio: float | None, compressed: bool = False) -> float:
    """Combine calibrated probabilities. Both missing is an error, one missing is allowed."""
    present = [p for p in (video, audio) if p is not None]
    if not present:
        raise base.MediaValidationError("Neither a face nor usable sound was found, so nothing could be analysed.")
    if len(present) == 1:
        return present[0]
    either = 1 - (1 - present[0]) * (1 - present[1])
    # Shift so that the threshold chosen on validation data sits at exactly 50%.
    return sigmoid(logit(either) - logit(calibration()["fusion"]["threshold_compressed" if compressed else "threshold"]))


def verdict(fake: float) -> dict:
    confidence = max(fake, 1 - fake)
    strength = "high" if confidence >= 0.9 else "moderate" if confidence >= 0.7 else "low"
    return {"prediction": "FAKE" if fake >= 0.5 else "REAL", "fake_probability": round(fake, 4),
            "real_probability": round(1 - fake, 4), "confidence": round(confidence, 4), "strength": strength}


# ---------------------------------------------------------------- evidence

def _boxed(item: media.FaceFrame) -> str:
    image = item.frame.copy()
    x, y, w, h = item.box
    cv2.rectangle(image, (x, y), (x + w, y + h), (80, 220, 160), max(2, image.shape[1] // 200))
    ratio = min(1.0, 480 / max(image.shape[:2]))
    if ratio < 1:
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return _encode_png_data_url(image)


def _visual_evidence(details: list[dict], compressed: bool) -> list[dict]:
    """Heatmaps of the model that decides: the Xception for compressed videos, the frame model for all others."""
    frames = [d["frame"] for d in details]
    model = xception_models()["video"] if compressed else project_models()["image"]
    explained = explain_frames_gradcam(
        model, [base._tensor_rgb(f.crop) for f in frames], [f.crop for f in frames],
        base.DEVICE, timestamps=[f.timestamp for f in frames],
        target_layer=model.conv4 if compressed else None,
    )["frames_ranked"]
    # The full frame is only kept for the four most suspicious frames, to keep results small.
    for item in explained:
        frame = frames[item["frame_index"]]
        item["face_score"] = round(frame.score, 3)
        if item["suspicious_rank"] <= 4:
            item["face_box_data_url"] = _boxed(frame)
        else:
            for key in ("frame_data_url", "gradcam_data_url"):
                item.pop(key)
    return explained


def _describe(result: dict) -> str:
    video, audio = result["video"], result["audio"]
    parts = []
    for name, part in (("video", video), ("sound", audio)):
        if part["status"] == "analysed":
            parts.append(f"The {name} was scored {part['fake_probability']:.0%} likely to be fake.")
        elif part["status"] != "not_provided":
            parts.append(f"The {name} was not scored: {part['reason']}")
    if video["status"] == "analysed" and result["warning"]:
        parts.append("The video was scored by the model that was trained on compressed videos.")
    if video["status"] == audio["status"] == "analysed":
        parts.append("The file is called fake when either part looks fake strongly enough.")
    else:
        parts.append("The final result uses only the part that could be scored.")
    return " ".join(parts)


# ---------------------------------------------------------------- entry point

def analyse(video_path: Path | None, audio_path: Path | None,
            progress: Callable[[str, int], None] = lambda stage, percent: None,
            evidence: bool = True) -> dict:
    """Analyse a video, a sound file, or a video with a separate sound file."""
    if video_path is None and audio_path is None:
        raise ValueError("At least one file is needed.")
    visual_part = {"status": "not_provided", "reason": "No video was uploaded."}
    audio_part = {"status": "not_provided", "reason": "No sound was uploaded."}
    p_video = p_audio = warning = None
    compressed = False
    sound_source = audio_path

    if video_path is not None:
        progress("Reading the video", 10)
        info = media.probe(video_path)
        compressed = media.strongly_compressed(info)
        if compressed:
            warning = COMPRESSION_WARNING
        if sound_source is None:
            if info.has_audio:
                sound_source = video_path
            else:
                audio_part = {"status": "missing", "reason": "This video has no sound track."}
        progress("Finding faces", 20)
        windows = media.face_windows(video_path, info.duration)
        sampled = sum(len(w) for w in windows)
        progress("Scoring the video", 35)
        scored = visual_scores(windows)
        if scored is None:
            visual_part = {"status": "no_face", "frames_sampled": sampled, "frames_with_face": 0,
                           "reason": "No face was found in the frames that were checked."}
        else:
            scores, details = scored
            p_video = calibrated("visual_compressed" if compressed else "visual", scores)
            visual_part = {"status": "analysed", **verdict(p_video), "frames_sampled": sampled,
                           "frames_with_face": len(details),
                           "model_scores": {k: round(sigmoid(v), 4) for k, v in scores.items()}}
            if evidence:
                progress("Drawing video heatmaps", 55)
                visual_part["frames"] = _visual_evidence(details, compressed)

    if sound_source is not None:
        progress("Reading the sound", 65)
        with tempfile.TemporaryDirectory(prefix="audio_") as tmp:
            samples = media.extract_audio(sound_source, Path(tmp) / "audio.wav")
        progress("Scoring the sound", 75)
        scored = audio_scores(samples)
        if scored is None:
            audio_part = {"status": "silent", "reason": "The sound is silent or too short to score."}
        else:
            scores, details = scored
            p_audio = calibrated("audio", scores)
            audio_part = {
                "status": "analysed", **verdict(p_audio),
                "seconds_read": round(samples.size / base.SAMPLE_RATE, 2),
                "leading_silence_ms": round(media.strip_lead(samples)[1], 1),
                "model_scores": {k: round(sigmoid(v), 4) for k, v in scores.items()},
                "segments": [{"start_sec": d["start_sec"], "duration_sec": d["duration_sec"],
                              "fake_probability": round(calibrated("audio", d), 4)} for d in details],
            }
            if evidence:
                progress("Drawing the spectrogram", 85)
                worst = max(details, key=lambda d: calibrated("audio", d))
                drawn = explain_audio_gradcam(project_models()["audio"], worst["input"], base.DEVICE)
                audio_part["spectrogram_data_url"] = _flip_png(drawn["spectrogram_data_url"])
                audio_part["gradcam_data_url"] = _flip_png(drawn["gradcam_data_url"])
                audio_part["spectrogram_start_sec"] = worst["start_sec"]

    progress("Combining results", 92)
    final = fuse(p_video, p_audio, compressed)
    used = [n for n, p in (("video", p_video), ("audio", p_audio)) if p is not None]
    result = {**verdict(final), "mode": "multimodal" if len(used) == 2 else f"{used[0]}_only",
              "modalities_used": used, "video": visual_part, "audio": audio_part,
              "device": str(base.DEVICE), "pipeline_version": PIPELINE_VERSION,
              "fusion_method": "1 - (1 - P_video) x (1 - P_audio), with a threshold chosen on validation data"
              if len(used) == 2 else "Single modality, no fusion",
              "limitations": LIMITATIONS, "disclaimer": DISCLAIMER, "warning": warning}
    result["explanation"] = _describe(result)
    return result


def _flip_png(data_url: str) -> str:
    """Show low frequencies at the bottom, as people expect in a spectrogram."""
    import base64

    raw = base64.b64decode(data_url.split(",", 1)[1])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return _encode_png_data_url(cv2.cvtColor(cv2.flip(image, 0), cv2.COLOR_BGR2RGB))


def model_status() -> dict:
    files = {**MODEL_FILES, "face_detector": media.YUNET_PATH.name, "fusion_calibration": CALIBRATION_PATH.name}
    found = {k: (base.CHECKPOINTS / v).is_file() for k, v in files.items()}
    return {"ready": all(found.values()), "device": str(base.DEVICE), "pipeline_version": PIPELINE_VERSION,
            "models": [{"name": k, "file": files[k], "available": ok} for k, ok in found.items()]}
