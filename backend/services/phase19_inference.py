from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
import torch

from . import inference as base

ROOT = base.ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explainability.gradcam import explain_audio_gradcam, explain_frames_gradcam

CHECKPOINTS = base.CHECKPOINTS
FUSION_PATH = CHECKPOINTS / "phase18_fusion_meta_model_20261215_185018.joblib"
EXPECTED_FEATURES = [
    "video_fake_probability",
    "audio_fake_probability",
    "image_fake_probability",
]
_FUSION = None


def _get_fusion():
    global _FUSION
    if _FUSION is not None:
        return _FUSION
    if not FUSION_PATH.is_file():
        raise FileNotFoundError(f"Phase 18 fusion checkpoint missing: {FUSION_PATH}")
    artifact = joblib.load(FUSION_PATH)
    if not isinstance(artifact, dict):
        raise RuntimeError("Fusion artifact must be a dictionary.")
    if artifact.get("features") != EXPECTED_FEATURES:
        raise RuntimeError(
            f"Fusion feature contract mismatch. Found: {artifact.get('features')}"
        )
    model = artifact.get("model")
    threshold = float(artifact.get("threshold_fake_probability", float("nan")))
    if model is None or not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise RuntimeError("Invalid Phase 18 fusion model or threshold.")
    classes = list(getattr(model, "classes_", []))
    if classes != [0, 1]:
        raise RuntimeError(f"Unexpected fusion classes: {classes}")
    _FUSION = {
        "model": model,
        "threshold": threshold,
        "artifact": artifact,
    }
    return _FUSION


def model_status():
    base_status = base.model_status()
    fusion_found = FUSION_PATH.is_file()
    ready = all((
        base_status.get("video_checkpoint_found"),
        base_status.get("audio_checkpoint_found"),
        base_status.get("image_checkpoint_found"),
        fusion_found,
    ))
    return {
        **base_status,
        "fusion_checkpoint_found": fusion_found,
        "prediction_ready": bool(ready),
        "fusion_method": "Phase 18 trained logistic-regression late fusion",
        "fusion_features": EXPECTED_FEATURES,
        "preprocessing_version": "phase9_aligned_stft512_crop160",
        "explainability_available": True,
        "audio_required": True,
        "message": (
            "All three base checkpoints and the trained Phase 18 fusion artifact are present. "
            "Uploaded videos must contain a decodable audio stream; no modality is silently omitted."
            if ready else
            "One or more Phase 12-14 base checkpoints or the Phase 18 fusion checkpoint are missing."
        ),
    }


def predict(file_path, include_explainability: bool = True):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    models = base.get_models()
    rgb_frames, timestamps = base._frames_with_timestamps(path)
    if len(rgb_frames) != base.FRAME_COUNT:
        raise RuntimeError("Unexpected sampled frame count.")

    frame_tensors = [base._tensor_rgb(frame) for frame in rgb_frames]

    # Phase 12 video model: FAKE=0, REAL=1.
    video_result = base._probs(
        models["video"],
        torch.stack(frame_tensors).unsqueeze(0),
    )

    # Phase 14 image model: mean of sampled-frame probabilities.
    with torch.inference_mode():
        image_logits = models["image"](torch.stack(frame_tensors).to(base.DEVICE))
        image_probabilities = torch.softmax(image_logits, dim=1).cpu().numpy().mean(axis=0)
    image_result = {
        "fake": float(image_probabilities[0]),
        "real": float(image_probabilities[1]),
    }

    # Phase 18 was trained with all three modality probabilities.
    # Do not substitute a two-modality average if the uploaded clip has no audio.
    with tempfile.TemporaryDirectory(prefix="phase19_") as temp_dir:
        wav = Path(temp_dir) / "audio.wav"
        has_audio = base._audio_wav(path, wav)
        if not has_audio:
            raise base.MediaValidationError(
                "This video has no extractable audio stream. Phase 18 fusion requires "
                "video, audio, and image probabilities; no prediction was fabricated."
            )
        spec_tensor = base._spectrogram(wav)
        audio_result = base._probs(models["audio"], spec_tensor)

    fusion = _get_fusion()
    features = np.asarray([[
        video_result["fake"],
        audio_result["fake"],
        image_result["fake"],
    ]], dtype=np.float64)
    if not np.isfinite(features).all() or (features < 0).any() or (features > 1).any():
        raise RuntimeError("Invalid modality probabilities supplied to fusion model.")

    fake_probability = float(fusion["model"].predict_proba(features)[0, 1])
    real_probability = 1.0 - fake_probability
    threshold = fusion["threshold"]
    label = "FAKE" if fake_probability >= threshold else "REAL"

    explainability_payload = None
    if include_explainability:
        frame_explain = explain_frames_gradcam(
            models["image"],
            frame_tensors,
            rgb_frames,
            base.DEVICE,
            timestamps=timestamps,
        )
        audio_explain = explain_audio_gradcam(
            models["audio"],
            spec_tensor,
            base.DEVICE,
        )
        explainability_payload = {
            "frames": frame_explain,
            "audio": audio_explain,
        }

    result = {
        "prediction": label,
        "confidence": round(max(fake_probability, real_probability), 6),
        "probabilities": {
            "fake": round(fake_probability, 8),
            "real": round(real_probability, 8),
        },
        "modalities": {
            "video": video_result,
            "audio": audio_result,
            "image_frames": image_result,
        },
        "frames_analyzed": len(frame_tensors),
        "audio_available": True,
        "device": str(base.DEVICE),
        "preprocessing_version": "phase9_aligned_stft512_crop160",
        "class_mapping": {"FAKE": 0, "REAL": 1},
        "fusion": {
            "method": "Phase 18 trained logistic-regression late fusion",
            "trained_fusion_checkpoint": True,
            "threshold_fake_probability": threshold,
            "features_order": EXPECTED_FEATURES,
            "target_rule": "FAKE if video OR audio is fake; REAL only if both are real",
            "warning": (
                "Phase 17 audit found cross-split wav2lip target-audio overlap (1,285 duplicate spectrograms); "
                "audio and fusion scores may reflect in-dataset audio characteristics and are not proof of "
                "generalization to unseen speakers or external datasets."
            ),
        },
    }
    if explainability_payload is not None:
        result["explainability"] = explainability_payload
    return result


def validate_integration():
    status = model_status()
    if not status["prediction_ready"]:
        raise RuntimeError(status["message"])
    # Strictly load every base checkpoint and the fusion artifact.
    base.get_models()
    fusion = _get_fusion()
    # Exercise the trained fusion pipeline with finite in-range smoke-test inputs.
    smoke = np.asarray([[0.80, 0.70, 0.75]], dtype=np.float64)
    probability = float(fusion["model"].predict_proba(smoke)[0, 1])
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise RuntimeError("Fusion smoke test returned an invalid probability.")
    return {
        "status": "PASS",
        "base_models_loaded": ["video", "audio", "image"],
        "fusion_loaded": True,
        "fusion_smoke_test_probability": probability,
        "threshold": fusion["threshold"],
        "features": EXPECTED_FEATURES,
        "explainability_available": True,
        "note": "Phase 9 aligned preprocessing and Grad-CAM explainability enabled.",
    }
