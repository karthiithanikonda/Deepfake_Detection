Multimodal AI-Based Deepfake Detection and Media Forensics

An academic project that analyzes an uploaded video and its audio track to estimate whether the media has been manipulated, using deep learning on both modalities.

Status: Work in progress (Phase 2 of 18). No models have been trained and no results exist yet. This README will be updated as each phase is completed.

Planned Features

Video deepfake detection (EfficientNet-B0 and Vision Transformer)

Synthetic speech detection (Audio CNN on mel spectrograms)

Audio-video fusion (score-level, feature-level, attention-based)

Explainability: Grad-CAM, suspicious-frame ranking

FastAPI backend, PostgreSQL, JWT authentication

React dashboard with analysis history and downloadable reports

Docker-based deployment

Scope and Limitations

Audio detection targets synthetic speech (TTS / voice conversion), not general audio tampering.

Fusion is trained only on datasets where audio and video are genuinely paired. Independent audio and video datasets are never artificially combined.

Deepfake detectors often generalize poorly across datasets. Cross-dataset results will be reported honestly.

Videos without audio are handled by a documented video-only fallback and are never assumed to be fake.

Project Structure

Deepfake_Detection/
├── frontend/         React + Vite user interface
├── backend/          FastAPI application (auth, upload, detection, history)
├── preprocessing/    Frame, face and audio preprocessing
├── models/           PyTorch model definitions
├── training/         Training scripts (run on Google Colab GPU)
├── evaluation/       Metrics, confusion matrices, ROC curves
├── explainability/   Grad-CAM, suspicious frames
├── tests/            Unit and integration tests
├── database/         PostgreSQL schema
├── deployment/       Docker configuration
├── notebooks/        Google Colab notebooks
├── configs/          Project configurations
├── scripts/          Utility scripts
└── data/             Dataset organization

Development Environment

Item

Value

Python

3.12.0 (original spec said 3.11; deviation recorded)

Editor

Visual Studio Code

Training

Google Colab (GPU)

Inference

Local CPU

Setup

Installation instructions will be added after dependencies are finalized (Phase 2, later steps).

Datasets

Datasets are not included in this repository. Sources, licenses, sample counts and splits will be documented in data/README.md in Phase 3.

Results

Not available yet. Only experimentally obtained results will be reported here.

License and Data Usage

Project license: to be decided. Datasets remain subject to their original licenses and are for academic use only.