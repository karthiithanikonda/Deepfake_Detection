> The app was rebuilt on 25 December 2026. README.md and PROJECT_COMPLETION_STATUS.md describe the current version. The text below describes the earlier one.

# Multimodal Deepfake Detection Using Deep Learning

## Project Objective

This project implements a complete multimodal deepfake detection and media forensics system combining spatio-temporal video analysis, frame-level facial/visual artifact detection, synthetic-speech spectrogram classification, calibrated late fusion, and Grad-CAM visual explainability.

## Technology Stack

- **Deep Learning**: PyTorch 2.9.1+cpu, Torchvision 0.24.1+cpu
- **Classical ML / Calibration**: scikit-learn 1.7.2 (`StandardScaler` + `LogisticRegression`), joblib
- **Signal & Vision Processing**: OpenCV 5.1.0, SciPy 1.15.3, Pillow 11.2.1, FFmpeg / FFprobe
- **Backend & Storage**: FastAPI 0.115.12, Uvicorn 0.34.2, SQLite (`backend/fullstack_data/application.sqlite3`)
- **Frontend**: React 19, Vite 6 (`frontend/`)
- **Testing & Deployment**: pytest 8.3.5, Playwright Chromium, Docker / Docker Compose

## Dataset & Splits

- **Dataset**: FakeAVCeleb (`21,544` validated records in `data/processed/phase9/processed_manifest.jsonl`)
- **Splits (Source-Identity Disjoint)**:
  - Train: `14,967` records (`349` source identities)
  - Validation: `3,361` records (`76` source identities)
  - Test: `3,216` records (`75` source identities)

## Models & Checkpoints (Preserved)

| Component | Architecture | Checkpoint | Class Mapping |
|---|---|---|---|
| Video | `VideoDeepfakeNet` | `models/checkpoints/phase12_video_best.pt` | `FAKE=0`, `REAL=1` |
| Audio | `AudioNet` | `models/checkpoints/phase13_audio_best.pt` | `FAKE=0`, `REAL=1` |
| Image Frames | `MobileNetV3-Small` | `models/checkpoints/phase14_image_best.pt` | `FAKE=0`, `REAL=1` |
| Late Fusion | `StandardScaler` + `LogisticRegression` | `models/checkpoints/phase18_fusion_meta_model_20261215_185018.joblib` | `0=REAL`, `1=FAKE` (`threshold=0.51`) |

## Verified Test Metrics

See [evaluation/EVALUATION_REPORT.md](../evaluation/EVALUATION_REPORT.md) and [evaluation/evaluation_summary.json](../evaluation/evaluation_summary.json).

## Important Limitations

- A model prediction is decision-support evidence, not definitive forensic proof.
- Phase 17 & `evaluation/evaluate.py` confirmed that `wav2lip` fake-audio clips reuse driving audio speaker identities across `source_identity` splits (`1,285` cross-split spectrogram duplicate groups). Cross-dataset generalization requires future out-of-distribution evaluation.
- Audio streams are required for Phase 18 fusion; silent videos are rejected cleanly with HTTP `422`.
