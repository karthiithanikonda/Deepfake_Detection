# Model evaluation report

Pipeline version 4.0, measured on 25 December 2026 on **all 3,216 clips of the test split**. Numbers come from
`evaluation/results_v4/metrics.json`, and the score of every clip is in `evaluation/results_v4/test_predictions.csv`.

## Result

FAKE is the positive class. FPR is the share of real files called fake. FNR is the share of fake files called real.

| | Video | Audio | Video and audio |
|---|---:|---:|---:|
| Test clips (real / fake) | 150 / 3,066 | 1,544 / 1,672 | 75 / 3,141 |
| Accuracy | 0.945 | 0.998 | 0.938 |
| Balanced accuracy | 0.942 | 0.998 | 0.948 |
| Precision | 0.997 | 1.000 | 0.999 |
| Recall | 0.945 | 0.995 | 0.937 |
| F1 | 0.970 | 0.998 | 0.967 |
| ROC-AUC | 0.989 | 0.9998 | 0.990 |
| ROC-AUC, 95% interval | 0.984 to 0.993 | 0.9997 to 1.0000 | 0.984 to 0.995 |
| FPR | 0.060 | 0.000 | 0.040 |
| FNR | 0.055 | 0.005 | 0.063 |
| TN / FP / FN / TP | 141 / 9 / 169 / 2,897 | 1,544 / 0 / 8 / 1,664 | 72 / 3 / 198 / 2,943 |

![Video](evaluation/results_v4/video.png)
![Audio](evaluation/results_v4/audio.png)
![Video and audio](evaluation/results_v4/video_and_audio.png)

Almost all test clips are fake, so accuracy, precision and F1 look better than they would on ordinary videos. Balanced
accuracy, FPR and FNR do not depend on that mix.

### Before and after the new models

Same 3,216 clips. "Before" is pipeline 2.0 with the earlier frame and audio models.

| | Before | Now |
|---|---:|---:|
| Fully real clips called fake | 27% (20 of 75) | 4% (3 of 75) |
| Fakes missed, final result | 10.1% | 6.3% |
| ROC-AUC, final result | 0.913 | 0.990 |
| ROC-AUC, video | 0.900 | 0.989 |
| ROC-AUC, audio | 0.941 | 0.9998 |

### By type of clip

| Clip | Final result is fake | Correct answer |
|---|---:|---|
| Fake video, fake audio (1,597) | 100% | fake |
| Real video, fake audio (75) | 99% | fake |
| Fake video, real audio (1,469) | 87% | fake |
| Real video, real audio (75) | 4% | real |

The weak point is a fake face with the original voice: about one in eight is missed.

### Single models (ROC-AUC on the same clips)

| Model | ROC-AUC | Weight in the result |
|---|---:|---|
| MobileNetV3-Small v2, frames | 0.990 | large |
| VideoDeepfakeNet | 0.788 | small |
| Xception video v2 | 0.927 | decides alone for strongly compressed videos, not used for others |
| Xception video, original checkpoint | 0.758 | not used any more |
| AudioNet v2 | 0.9998 | large |
| Xception audio, original checkpoint | 0.731 | small |

The weights were fitted on validation clips. The original video Xception added nothing there.

## The three new models

All are separate files. The earlier checkpoints were not changed.

- **AudioNet v2** (`audio_v2_best.pt`, `training/audio/train_audio_v2.py`). The same network, trained again on 4,719 different
  sounds. The silent start is removed, and pieces of random length with varied loudness, noise and bandwidth are used.
  Every sound that also occurs in validation or test was taken out of the training data. On the 402 validation clips the
  ROC-AUC rose from 0.923 to 0.9995.
- **MobileNetV3-Small v2** (`image_v2_best.pt`, `training/image/train_image_v2.py`). Continued from the earlier frame model on
  690 real and 2,744 fake training clips, with faces cut out exactly as in the app and as many real as fake faces in every
  batch. On validation the ROC-AUC rose from 0.873 to 0.967. A first try with stronger picture changes scored
  worse and was dropped.
- **Xception video v2** (`Xception_video_v2_best.pt`, `training/video/train_xception_v2.py`). Unchanged architecture, continued
  from the original FakeAVCeleb video checkpoint on the same 3,434 training clips plus three compressed copies of each. On compressed
  validation copies its ROC-AUC is 0.883, and 0.836 at half the picture size. The frame model reaches 0.816 and 0.753 there. On
  normal clips the frame model stays better (0.969 against 0.916), so each model is used where it is stronger.
  Two more tries, a smaller model and a second training round with blended faces, brought no gain and were dropped. More
  progress here needs more real videos to learn from.

## How it was measured

- The new models, the calibration weights and the thresholds were chosen on 402 validation clips and their copies only. The
  validation scores are therefore slightly optimistic. The test clips were not used to choose the models.
  After a first look at compressed test copies showed many false alarms, the 10% rule described below was added, again
  with validation data only.
- An earlier version of the pipeline had already been measured on the same test split, so the split was not completely unseen.
- People in the test videos do not appear as video identities in the training or validation split.

## Fusion

Each side gives a calibrated probability from a logistic regression on its model scores. No weight may be negative, so a
model that says "fake" never argues for "real". The combination is `1 - (1 - P_video) x (1 - P_audio)`, because the
dataset calls a file fake when either part is fake. The threshold (0.686, and 0.522 for strongly
compressed videos) was chosen on validation data and is shifted so that the user always sees a 50% limit. If one part is missing, the other is used alone. If both are missing, the
analysis stops with a message.

## Does the audio model still use a shortcut?

Fake audio in FakeAVCeleb starts with about 25 milliseconds of near silence and real audio does not. The very first
audio model decided by that silence, which explains its 99.97%. See https://arxiv.org/abs/2412.00175v2

- The app removes the silence and the next 0.1 seconds before scoring, and the new model never saw them.
- Adding 50 milliseconds of silence, or cutting the first 0.2 seconds, changed no decision on 24 random test clips.
- On 101 validation sounds, the ROC-AUC of the new model stayed at 0.997 or higher with noise, low volume or only two
  seconds of sound, 0.996 after 32 kbit/s MP3 and 0.948 with telephone bandwidth.

A result this close to perfect still means "very good on this dataset", not "very good on every fake voice". All its
fake voices come from one voice-cloning method.

## What happens with compressed videos

A video counts as strongly compressed below 100 kbit/s, or below 0.02 bits per pixel for large pictures. This caught 95 to 100% of
the compressed copies and 1% of the original clips in the test split. For these videos the app uses Xception video v2, shows
a warning, and uses limits that called at most 10% of the real validation copies fake. That is because calling a real
video fake is the worse mistake.

All 325 clips of a balanced test sample were compressed again, as messaging apps do. "Before" is the pipeline without
the new model. The numbers are in `evaluation/results_v4/compressed_*`.

| Copy, final result | ROC-AUC before | now | Real called fake before | now | Fake missed before | now |
|---|---:|---:|---:|---:|---:|---:|
| H.264, CRF 30 | 0.949 | 0.951 | 5% | 7% | 24% | 25% |
| H.264, CRF 36 | 0.925 | 0.944 | 8% | 7% | 27% | 23% |
| Half the size, CRF 28 | 0.914 | 0.929 | 23% | 12% | 12% | 19% |

| Copy, video part alone | ROC-AUC before | now | Real called fake before | now | Fake missed before | now |
|---|---:|---:|---:|---:|---:|---:|
| H.264, CRF 30 | 0.898 | 0.907 | 9% | 5% | 39% | 50% |
| H.264, CRF 36 | 0.842 | 0.881 | 11% | 7% | 46% | 47% |
| Half the size, CRF 28 | 0.816 | 0.854 | 40% | 11% | 18% | 39% |

The new model separates real and fake better, and real people are accused less often. The gain is small to moderate, and 46% to 62% of
the fake faces with a real voice are still missed after compression. The audio result did not suffer.

**A "real" result for a video that was sent through a messaging app or social network is therefore weak evidence.**

## Limits of these numbers

- **One dataset.** Nothing was tested on other datasets, on phone videos or on newer deepfake methods. Expect clearly lower quality there.
- **Same voices in several splits.** Identical sounds were removed from the training of AudioNet v2, but the same speakers can still occur.
- **Xception.** It is unknown which clips its authors trained on.
- **Few real clips.** Only 75 test clips are fully real, so the true false-alarm rate could be roughly between 1% and 11%.
- Audio-video sync is not measured, and the app makes no claim about it.

Results of pipeline 2.0 on a sample of 325 clips are in `evaluation/results_v2/`. The results of the first pipeline are in
`evaluation/EVALUATION_REPORT.md`.
