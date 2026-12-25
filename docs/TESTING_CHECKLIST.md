> The app was rebuilt on 25 December 2026. README.md and PROJECT_COMPLETION_STATUS.md describe the current version. The text below describes the earlier one.

# Project Testing Checklist

## A. Dataset
- [x] Dataset source selected (FakeAVCeleb).
- [x] Dataset manifest validated (`21,544` records).
- [x] Processed records validated (Phase 10).
- [x] Source identity separation checked (`0` overlap across train/val/test).
- [x] Driving audio speaker overlap audited (`evaluation/evaluate.py` — documented in `EVALUATION_REPORT.md`).
- [ ] External dataset generalization tested (out of scope for local FakeAVCeleb dataset).

## B. Video model
- [x] Training completed (`phase12_video_best.pt`).
- [x] Validation performance reviewed (Phase 16).
- [x] Class imbalance investigated (Phase 17).
- [x] Confusion matrix reviewed.
- [x] Checkpoint loading tested (`strict=True`).
- [x] Inference tested on unseen test videos.

## C. Audio model
- [x] Training completed (`phase13_audio_best.pt`).
- [x] Audio preprocessing compatibility verified (`scipy.signal.stft` `512/384` aligned in `backend/inference.py`).
- [x] Validation performance reviewed (Phase 16).
- [x] Checkpoint loading tested (`strict=True`).
- [x] Inference tested on unseen test audio.

## D. Multimodal fusion
- [x] Fusion architecture verified (`StandardScaler` + `LogisticRegression`).
- [x] Fusion training completed (`phase18_fusion_meta_model_20261215_185018.joblib`).
- [x] Validation-based threshold selected (`0.51`).
- [x] Independent test evaluation completed (`ROC-AUC 0.9411`, `balanced_accuracy 0.8475`).
- [x] Missing-modality behavior tested (clean HTTP `422` rejection when audio stream is missing).

## E. Backend
- [x] Health endpoint (`GET /api/health`).
- [x] Model status endpoint (`GET /api/model-status`).
- [x] Upload validation & container probing (`ffprobe`).
- [x] File-size validation (`MAX_UPLOAD_MB=500`).
- [x] Invalid / spoofed file rejection (`400` / `422`).
- [x] SQLite database persistence & migration (`backend/database.py`).
- [x] Result retrieval (`GET /api/result/{file_id}`).
- [x] Downloadable reports (`GET /api/report/{file_id}?format=json|md`).
- [x] Upload deletion (`DELETE /api/uploads/{file_id}`).
- [x] Verified inference endpoint (`POST /api/analyze/{file_id}`) with Grad-CAM explainability.

## F. Frontend
- [x] Dashboard loads (`frontend/dist` served on `/` and Vite dev on `5173`).
- [x] Backend connection works.
- [x] Upload interface & progress indicator work.
- [x] Upload history, view result, re-analyze, and delete work.
- [x] All 4 model statuses shown accurately.
- [x] Grad-CAM heatmaps & suspicious-frame ranking rendered.
- [x] Report download buttons work.

## G. Quality
- [x] Pytest integration suite (`tests/test_pipeline.py` — 6/6 passed).
- [x] Frontend production build (`npm.cmd run build` succeeded).
- [x] End-to-end live server + Playwright browser acceptance test passed.
- [x] Checkpoint SHA-256 integrity preserved.
