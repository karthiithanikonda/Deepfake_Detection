# Project audit report

25 December 2026. PASS means it was run and gave the right result, in the place named in the last column. "Cloud" is
a Linux test computer with the same main package versions as the laptop's `.venv`.

## Which copy is the most complete

`Documents\Deepfake_Detection` (original) was the complete copy. `Deepfake_Detection_Master\Project` was a subset of it:
no file existed only in Master and no shared file differed. Master lacked the React source, `tests`, `scripts`,
`tools`, `training`, `preprocessing`, `models`, `logs`, `sample_test` and the Phase 16 to 18 result folders, so its web
page could not be built. The missing source folders and the results of the verified runs were copied into Master.
The original folder was not changed.

## Components

| Component | Found at the audit | Now | Checked |
|---|---|---|---|
| Dataset files, manifest, splits | PASS, with known voice overlap | PASS | laptop files, see `evaluation/DATASET_REPORT.md` |
| VideoDeepfakeNet, MobileNetV3, AudioNet | load and predict | PASS. The last two were trained again as separate v2 files | cloud, 3,618 clips |
| Original Xception, video and audio | present, not used by the app | PASS: strict load, FAKE is output 0, REAL is output 1, scored on real clips. The video one was trained further as a separate v2 file | cloud, 3,618 clips |
| Audio result | FAIL: decided by silence at the start of the clip | PASS: silence removed, model trained again without it | cloud, see `MODEL_EVALUATION_REPORT.md` |
| Face detection | NOT IMPLEMENTED in the app (centre crop) | PASS, YuNet | cloud |
| Fusion | needed video and audio together | PASS for both, video only, audio only, neither | cloud |
| Audio upload, combined upload | NOT IMPLEMENTED | PASS | cloud |
| Long files, segments | NOT IMPLEMENTED | PASS up to 16 frames and 60 seconds of sound. Files near the 500 MB limit: NOT TESTED | cloud |
| Damaged, empty, renamed, silent files, no face | PARTIALLY COMPLETED | PASS | cloud |
| Grad-CAM, suspicious frames, spectrogram | PASS | PASS | cloud |
| FastAPI | PARTIALLY COMPLETED, no accounts, no progress | PASS | cloud |
| Database | SQLite only | PASS on PostgreSQL 16 with migrations. SQLite is the fallback | cloud |
| Accounts and access control | NOT IMPLEMENTED | PASS | cloud |
| React pages | one dashboard page | PASS, all pages, desktop and phone width | cloud, Chromium |
| PDF report | NOT IMPLEMENTED (JSON and Markdown) | PASS | cloud |
| Evaluation with ROC and confusion matrix | PARTIALLY COMPLETED | PASS on all 3,216 test clips | cloud |
| Automated tests | 6 tests | PASS, 39 tests, on SQLite and PostgreSQL | cloud and laptop (SQLite) |
| Running on the laptop itself | earlier version ran there | PASS for start, page, account and database, and for analysing real clips in the automated tests. Upload through the page there: NOT TESTED | laptop |
| PostgreSQL on the laptop | not installed | PASS, version 16 installed, connected with `scripts/setup_database.bat` | laptop |
| Docker files | present, SQLite | PASS: app and PostgreSQL start, real and fake clip analysed, PDF made. For this test FFmpeg and PyTorch came from other download addresses than in the Dockerfile | cloud |

## Compatibility notes

- The laptop's `.venv` holds both `opencv-python` 5.1.0 and `opencv-python-headless` 4.11.0. Both were tested. The
  tests pass and the scores are identical, so nothing has to change.
- FFmpeg must be on PATH. The WinGet package `Gyan.FFmpeg.Shared` is present on the laptop.
- The processed manifest points into the original folder. Keep that folder.
- The API addresses changed. `/api/upload`, `/api/analyze`, `/api/result` and `/api/report` were replaced
  by the calls under `/api/analyses`. The old history in `application.sqlite3` is kept but not shown.

## Problems found while testing, now fixed

- If the first upload after a start was audio only, the heatmap failed with "Inference tensors cannot be saved for backward". The models are now loaded first.
- YuNet missed very large faces in 720p video. Frames are now checked at two smaller sizes.
- Signing out could end on either the start page or the sign-in page. It now always goes to sign-in.
