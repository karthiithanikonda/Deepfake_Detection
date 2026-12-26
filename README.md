# Multimodal Deepfake Detection and Media Forensics

Upload a video, a voice recording, or both. The app scores the face and the sound separately, combines them, shows
the evidence behind the result and creates a PDF report. Results are AI-generated assessments, not definitive proof
of manipulation.

- **Models:** VideoDeepfakeNet, MobileNetV3-Small and AudioNet (trained in this project), plus the
  FakeAVCeleb Xception: a further trained copy for compressed videos, and the original for sound. YuNet finds the faces.
- **Back end:** FastAPI, SQLAlchemy, Alembic, PostgreSQL. **Web page:** React and Vite.
- **Measured quality:** [MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md). On all 3,216 held-out FakeAVCeleb
  clips the combined result catches 94% of fakes and wrongly flags 4% of fully real clips. Strongly compressed videos and
  material from other sources are much harder.
- **State of the project:** [PROJECT_COMPLETION_STATUS.md](docs/PROJECT_COMPLETION_STATUS.md)

## Screenshots

| Dashboard | Video and sound |
|---|---|
| ![Dashboard](docs/images/dashboard.png) | ![Result of a fake video](docs/images/video_result.png) |
| **Upload** | **Sound with spectrogram and heatmap** |
| ![Upload page](docs/images/upload.png) | ![Result of a fake voice](docs/images/audio_result.png) |

## Set up on Windows

Run every command in PowerShell from the project folder.

### 1. Programs

Python 3.12, Node.js 20 or newer, and FFmpeg:

```powershell
winget install Gyan.FFmpeg
ffprobe -version        # open a new terminal first; this must print a version
```

### 2. Python packages

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Model files

These are not on GitHub because of their size. Copy them into `models/checkpoints/`:

| File | Source |
|---|---|
| `phase12_video_best.pt`, `audio_v2_best.pt`, `image_v2_best.pt`, `Xception_video_v2_best.pt` | trained in this project, used by the app |
| `phase13_audio_best.pt`, `phase14_image_best.pt`, `phase18_fusion_meta_model_20261215_185018.joblib` | earlier models of this project, only used by the tests |
| `Xception_realA_fakeB.pt` | the FakeAVCeleb authors' repository, used by the app for sound |
| `Xception_realA_fakeC.pt` | the same repository, only the starting point of `Xception_video_v2_best.pt` |

`face_detection_yunet_n_320.onnx` and `fusion_calibration_v4.json` are part of the repository.

### 4. Database

1. Install PostgreSQL 16 from https://www.postgresql.org/download/windows/ and keep port 5432. Stack Builder is not needed.
2. Double-click `scripts\setup_database.bat` and type the password you chose during the installation.

It creates the user `deepfake`, the database `deepfake_db` and the tables, and writes the address with a new random
password to `.env`, which Git ignores. Without this step the app uses a local SQLite file and says so on the dashboard.

`.env.example` lists all other settings. Set your own `SECRET_KEY` before running the app for other people. With Docker Desktop, the
database can run in a container instead: fill in `.env` from `.env.example`, then
`docker compose --env-file .env -f deployment/docker-compose.yml up -d db`. The Docker version was tested on Linux with a real
and a fake video, not yet with Docker Desktop on Windows.

### 5. Web page

```powershell
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
```

### 6. Start

```powershell
.\scripts\start_app.bat
```

The page http://127.0.0.1:8001 opens by itself when the app is ready. Keep the PowerShell window open while you use
it: closing the window or pressing Ctrl+C stops the app. Starting it a second time restarts it. Create an account to begin. The API documentation is at http://127.0.0.1:8001/docs.

For work on the web page, also run `npm.cmd run dev` in `frontend` and open http://127.0.0.1:5173.

To run everything in Docker instead: `docker compose --env-file .env -f deployment/docker-compose.yml --profile app up -d --build`

## Tests

```powershell
.\scripts\run_tests.bat
```

This writes the result to `test_results.txt`. It is the same as `.\.venv\Scripts\python.exe -m pytest`.

The tests use a temporary SQLite database. Optional settings: `$env:DEEPFAKE_SAMPLES` is the folder that holds
`RealVideo-RealAudio` and the other categories, for the tests with real clips. `$env:TEST_DATABASE_URL` is an **empty**
PostgreSQL database. `frontend/e2e/run.mjs` clicks through the whole app in a browser; its first lines say how to run it.

## Repeat the training

`training/audio/train_audio_v2.py`, `training/image/train_image_v2.py` and `training/video/train_xception_v2.py` start with a description
and the command. On four processor cores they took about 45 minutes, 45 minutes and 2 hours. Each writes a new file and
leaves the earlier models alone.

## Repeat the evaluation

The dataset is FakeAVCeleb v1.2, requested from its authors. The clip lists are in `evaluation/results_v4/`.

```powershell
$py = ".\.venv\Scripts\python.exe"; $data = "data\raw\FakeAVCeleb\FakeAVCeleb_v1.2\FakeAVCeleb_v1.2"
& $py -m evaluation.score_clips --root $data --list evaluation\results_v4\validation_clips.txt --out val.csv
& $py -m evaluation.score_clips --root $data --list evaluation\results_v4\validation_clips.txt --out val30.csv --compress 30 224
& $py -m evaluation.score_clips --root $data --list evaluation\results_v4\validation_clips.txt --out val28.csv --compress 28 112
& $py -m training.fusion.calibrate_fusion --scores val.csv --compressed-scores val30.csv val28.csv
& $py -m evaluation.score_clips --root $data --list evaluation\results_v4\test_clips.txt --out test.csv
& $py -m evaluation.evaluate_pipeline --scores test.csv --out evaluation\results_v4
```

## Where things are

| Folder | Contents |
|---|---|
| `backend/` | `main.py` (API), `core/` (settings, accounts), `database/` (tables), `schemas/` (request and response formats), `services/` (models and fusion, background work, PDF report) |
| `frontend/` | `src/` holds the web pages, `e2e/` a click-through check in a browser |
| `preprocessing/` | `media.py` (frames, faces, sound) and `dataset/` (dataset preparation and split) |
| `models/` | `architectures/` (original Xception) and `checkpoints/` (model files) |
| `training/` | `video/`, `audio/`, `image/` and `fusion/` |
| `evaluation/` | scoring and evaluation scripts, `results_v4/` with numbers and plots, `earlier_phases/` kept as a record |
| `explainability/` | Grad-CAM heatmaps |
| `database/migrations/` | Alembic database migrations |
| `scripts/` | start the app, connect PostgreSQL |
| `tests/` | automated tests |
| `deployment/` | Docker files |
| `docs/` | reports and documentation |
| `configs/` | settings of the earlier phases |
| `data/` | place for the dataset, which is not included |

## Third-party parts

- YuNet face detector by Shiqi Yu, BSD 3-Clause, from https://github.com/ShiqiYu/libfacedetection.train
- `xception_origin.py` and the two Xception checkpoints from the FakeAVCeleb repository, MIT
- FakeAVCeleb dataset, under its own research licence. Do not publish its clips.
