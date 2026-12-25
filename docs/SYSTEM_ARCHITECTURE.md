> The app was rebuilt on 25 December 2026. README.md and PROJECT_COMPLETION_STATUS.md describe the current version. The text below describes the earlier one.

# System Architecture

```mermaid
flowchart TD
    A[User Browser] --> B[React + Vite Frontend]
    B --> C[FastAPI Backend]
    C --> D[Upload & ffprobe Container Validation]
    D --> E[Phase 9 Frame Extraction: 4 x 160x160 Crop]
    D --> F[Phase 9 Audio STFT: 16kHz, nperseg=512, noverlap=384]
    E --> G[Phase 12 VideoDeepfakeNet]
    E --> H[Phase 14 MobileNetV3-Small Image Model]
    F --> I[Phase 13 AudioNet]
    G --> J[Phase 18 LogisticRegression Late Fusion]
    H --> J
    I --> J
    H --> K[Grad-CAM Frame Ranking]
    I --> L[Grad-CAM Spectrogram Saliency]
    J --> M[Prediction + Downloadable Report]
    K --> M
    L --> M
    M --> C
    C --> N[SQLite Persistence]
    C --> O[JSON Result Storage]
    C --> B
```

## Implemented Pipeline Notes

1. **Serving-Training Preprocessing Parity**: `backend/inference.py` replicates the exact Phase 9 pipeline (`ffmpeg` `160x160` center crop for 4 frames + `scipy.signal.stft(nperseg=512, noverlap=384)` with min-max scaling for audio spectrograms) used to train Phases 12–14.
2. **Audio Integrity Policy**: Phase 18 fusion requires all three modality probabilities (`video_fake_probability`, `audio_fake_probability`, `image_fake_probability`). Videos without a decodable audio stream return HTTP `422` rather than fabricating a multimodal score.
3. **Explainability**: `explainability/gradcam.py` computes Grad-CAM overlays on `MobileNetV3-Small` (`features[-1]`) across the 4 sampled frames (ranked by `fake_probability`) and on `AudioNet` (`features` final `Conv2d`).
