"""Explainability helpers (Grad-CAM and suspicious-frame ranking)."""

from .gradcam import explain_audio_gradcam, explain_frames_gradcam

__all__ = ["explain_frames_gradcam", "explain_audio_gradcam"]
