# Project completion status

25 December 2026.

## Working application

| Item | State |
|---|---|
| Dataset checked | done |
| Preprocessing: frames, faces, sound, spectrograms | done |
| Both original Xception checkpoints tested on real clips | done |
| Audio model trained again without the silence shortcut | done |
| Frame model trained again to lower false alarms | done, from 27% to 4% of fully real test clips |
| Xception trained further for strongly compressed videos, with a warning in the result | done, small to moderate gain |
| Fusion with missing parts handled | done |
| Accuracy, precision, recall, F1, ROC, AUC, FPR, FNR, confusion matrices | done on all 3,216 test clips |
| FastAPI with accounts, three uploads, progress, history | done |
| React pages: start, sign in, register, dashboard, three uploads, progress, result, history, report, about | done |
| PostgreSQL tables, migrations, create, read, update, delete | done, installed and connected on the laptop |
| PDF forensic report | done |
| Heatmaps, suspicious frames, sound segments | done |
| Security checks | done, see `docs/SECURITY_CHECKLIST.md` |
| Unit, integration and end-to-end tests | done, 39 tests and one browser check |
| README and setup guide | done |
| Start on the Windows laptop, tests with real clips there | done, 39 of 39 pass |
| Upload a file through the web page on the Windows laptop | open, needs a person. The same step passes in the automated tests there |
| Docker | done, started on Linux with PostgreSQL and analysed a real and a fake video. Not tried on Windows, not needed on the laptop |

## Research work that remains

| Item | Why |
|---|---|
| Compressed videos | 46% to 62% of the fake faces with a real voice are still missed after strong compression |
| Test on another dataset and on phone videos | nothing shows yet that it works outside FakeAVCeleb |
| Split by voice as well as by face | the same speakers occur in training and test |

## Changes on 25 December 2026

- New models, as separate files: `audio_v2_best.pt`, `image_v2_best.pt`, `Xception_video_v2_best.pt`, with
  `training/audio/train_audio_v2.py`, `training/image/train_image_v2.py`, `training/video/train_xception_v2.py` and `fusion_calibration_v4.json`.
- New: a warning for strongly compressed videos, and `scripts/run_tests.bat`.
- New: `scripts/setup_database.bat` and `.py`, which connect the app to PostgreSQL.
- New: `media.py`, `pipeline.py`, `jobs.py`, `reports.py`, `auth.py`, `schemas.py`, `settings.py` in `backend/fullstack`;
  `database/migrations`; `alembic.ini`; `backend/models/xception_origin.py`; the YuNet model; scripts in `training/`;
  tests; `evaluation/results_v4`; the reports.
- Rewritten: `main.py`, `database.py`, `frontend/src`, `scripts/start_app.bat`, `deployment/`, `.env.example`,
  `README.md`, `tests/test_pipeline.py`.
- Not changed: all earlier checkpoints, the dataset, the earlier training scripts, `inference.py`, `phase19_inference.py`.
