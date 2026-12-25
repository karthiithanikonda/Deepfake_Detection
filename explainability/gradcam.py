"""Grad-CAM explainability and suspicious-frame ranking for multimodal deepfake inference."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image


def _encode_png_data_url(rgb_array: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB array as a base64 PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _overlay_heatmap(rgb_base: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Blend a normalized [0, 1] 2D CAM map onto an RGB uint8 image."""
    h, w = rgb_base.shape[:2]
    cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap(np.uint8(cam_resized * 255.0), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_base.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _compute_gradcam_for_layer(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward+backward through model to extract per-sample Grad-CAM maps and softmax probs."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output)

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = input_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            score = logits[:, target_class].sum()
            score.backward()

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1))

        cam_np = cam.cpu().numpy()
        normalized = []
        for idx in range(cam_np.shape[0]):
            m = cam_np[idx]
            lo, hi = float(m.min()), float(m.max())
            if hi > lo + 1e-8:
                normalized.append((m - lo) / (hi - lo))
            else:
                normalized.append(np.zeros_like(m, dtype=np.float32))
        return np.stack(normalized), probs.detach().cpu().numpy()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)


def explain_frames_gradcam(
    image_model: torch.nn.Module,
    frame_tensors: list[torch.Tensor],
    rgb_frames: list[np.ndarray],
    device: torch.device,
    timestamps: list[float] | None = None,
    target_layer: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """
    Generate Grad-CAM overlays and suspicious-frame ranking for sampled video frames.

    Targets class 0 (FAKE). The last MobileNetV3 layer is used unless another layer is given.
    """
    if not frame_tensors or len(frame_tensors) != len(rgb_frames):
        raise ValueError("frame_tensors and rgb_frames must have equal non-zero length.")

    target_layer = target_layer or image_model.features[-1]
    batch = torch.stack(frame_tensors).to(device)
    cams, probs = _compute_gradcam_for_layer(image_model, target_layer, batch, target_class=0)

    items = []
    for i, (rgb, cam, prob) in enumerate(zip(rgb_frames, cams, probs)):
        rgb_224 = np.asarray(
            Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        overlay = _overlay_heatmap(rgb_224, cam)
        peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
        items.append({
            "frame_index": i,
            "timestamp_sec": round(float(timestamps[i]), 3) if timestamps and i < len(timestamps) else None,
            "fake_probability": round(float(prob[0]), 6),
            "real_probability": round(float(prob[1]), 6),
            "cam_peak_region": [int(peak_x), int(peak_y)],
            "frame_data_url": _encode_png_data_url(rgb_224),
            "gradcam_data_url": _encode_png_data_url(overlay),
        })

    ranked = sorted(items, key=lambda item: item["fake_probability"], reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["suspicious_rank"] = rank

    most_suspicious = ranked[0]
    return {
        "method": "Grad-CAM (MobileNetV3-Small features[-1], target=FAKE)",
        "most_suspicious_frame_index": most_suspicious["frame_index"],
        "most_suspicious_fake_probability": most_suspicious["fake_probability"],
        "frames_ranked": ranked,
        "frames_chronological": items,
    }


def _last_conv_layer(module: torch.nn.Module) -> torch.nn.Module:
    """Locate the final Conv2d layer inside a module for Grad-CAM."""
    last_conv = None
    for layer in module.modules():
        if isinstance(layer, torch.nn.Conv2d):
            last_conv = layer
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM.")
    return last_conv


def explain_audio_gradcam(
    audio_model: torch.nn.Module,
    spec_tensor: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Generate Grad-CAM overlay for the Phase 13 AudioNet spectrogram input."""
    target_layer = _last_conv_layer(audio_model.features)
    batch = spec_tensor.to(device)
    cams, probs = _compute_gradcam_for_layer(audio_model, target_layer, batch, target_class=0)

    gray = np.clip(spec_tensor[0, 0].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    rgb_spec = np.stack([gray, gray, gray], axis=-1)
    overlay = _overlay_heatmap(rgb_spec, cams[0], alpha=0.45)

    return {
        "method": "Grad-CAM (AudioNet last Conv2d, target=FAKE)",
        "fake_probability": round(float(probs[0, 0]), 6),
        "real_probability": round(float(probs[0, 1]), 6),
        "spectrogram_data_url": _encode_png_data_url(rgb_spec),
        "gradcam_data_url": _encode_png_data_url(overlay),
    }
