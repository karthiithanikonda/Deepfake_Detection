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
| Fusion with missing parts handled | done |
| Accuracy, precision, recall, F1, ROC, AUC, FPR, FNR, confusion matrices | done on all 3,216 test clips |
| FastAPI with accounts, three uploads, progress, history | done |
| React pages: start, sign in, register, dashboard, three uploads, progress, result, history, report, about | done |
| PostgreSQL tables, migrations, create, read, update, delete | done, installed and connected on the laptop |
| PDF forensic report | done |
| Heatmaps, suspicious frames, sound segments | done |
| Security checks | done, see `docs/SECURITY_CHECKLIST.md` |
| Unit, integration and end-to-end tests | done, 36 tests and one browser check |
| README and setup guide | done |
| Start on the Windows laptop | done |
| **Analyse a real file on the Windows laptop** | **open**, needs a person to upload one |
| Docker | written, not tested, not needed on the laptop |

## Research work that remains

| Item | Why |
|---|---|
| Compressed videos | about half of the fake faces are missed after strong compression |
| Test on another dataset and on phone videos | nothing shows yet that it works outside FakeAVCeleb |
| Split by voice as well as by face | the same speakers occur in training and test |

## Changes on 25 December 2026

- New models, as separate files: `audio_v2_best.pt`, `image_v2_best.pt`, with `training/audio/train_audio_v2.py`,
  `training/image/train_image_v2.py` and the calibration `fusion_calibration_v3.json`.
- New: `scripts/setup_database.bat` and `.py`, which connect the app to PostgreSQL.
- New: `media.py`, `pipeline.py`, `jobs.py`, `reports.py`, `auth.py`, `schemas.py`, `settings.py` in `backend/fullstack`;
  `database/migrations`; `alembic.ini`; `backend/models/xception_origin.py`; the YuNet model; scripts in `training/`;
  tests; `evaluation/results_v3`; the reports.
- Rewritten: `main.py`, `database.py`, `frontend/src`, `scripts/start_app.bat`, `deployment/`, `.env.example`,
  `README.md`, `tests/test_pipeline.py`.
- Not changed: all earlier checkpoints, the dataset, the earlier training scripts, `inference.py`, `phase19_inference.py`, `gradcam.py`.
