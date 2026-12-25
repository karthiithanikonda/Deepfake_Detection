# Model evaluation report

Pipeline version 3.0, measured on 25 December 2026 on **all 3,216 clips of the test split**. Numbers come from
`evaluation/results_v3/metrics.json`, and the score of every clip is in `evaluation/results_v3/test_predictions.csv`.

## Result

FAKE is the positive class. FPR is the share of real files called fake. FNR is the share of fake files called real.

| | Video | Audio | Video and audio |
|---|---:|---:|---:|
| Test clips (real / fake) | 150 / 3,066 | 1,544 / 1,672 | 75 / 3,141 |
| Accuracy | 0.946 | 0.998 | 0.937 |
| Balanced accuracy | 0.943 | 0.998 | 0.948 |
| Precision | 0.997 | 1.000 | 0.999 |
| Recall | 0.947 | 0.995 | 0.937 |
| F1 | 0.971 | 0.998 | 0.967 |
| ROC-AUC | 0.988 | 0.9998 | 0.990 |
| ROC-AUC, 95% interval | 0.983 to 0.993 | 0.9997 to 1.0000 | 0.984 to 0.994 |
| FPR | 0.060 | 0.000 | 0.040 |
| FNR | 0.053 | 0.005 | 0.063 |
| TN / FP / FN / TP | 141 / 9 / 164 / 2,902 | 1,544 / 0 / 8 / 1,664 | 72 / 3 / 199 / 2,942 |

![Video](evaluation/results_v3/video.png)
![Audio](evaluation/results_v3/audio.png)
![Video and audio](evaluation/results_v3/video_and_audio.png)

Almost all test clips are fake, so accuracy, precision and F1 look better than they would on ordinary videos. Balanced
accuracy, FPR and FNR do not depend on that mix.

### Before and after the two new models

Same 3,216 clips. "Before" is pipeline 2.0 with the earlier frame and audio models.

| | Before | Now |
|---|---:|---:|
| Fully real clips called fake | 27% (20 of 75) | 4% (3 of 75) |
| Fakes missed, final result | 10.1% | 6.3% |
| ROC-AUC, final result | 0.913 | 0.990 |
| ROC-AUC, video | 0.900 | 0.988 |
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
| Xception video, original checkpoint | 0.758 | none, shown for information |
| AudioNet v2 | 0.9998 | large |
| Xception audio, original checkpoint | 0.731 | small |

The weights were fitted on validation clips. The original video Xception added nothing there, so its weight is zero.

## The two new models

Both are separate files. The earlier checkpoints were not changed.

- **AudioNet v2** (`audio_v2_best.pt`, `training/audio/train_audio_v2.py`). The same network, trained again on 4,719 different
  sounds. The silent start is removed, and pieces of random length with varied loudness, noise and bandwidth are used.
  Every sound that also occurs in validation or test was taken out of the training data. On the 402 validation clips the
  ROC-AUC rose from 0.923 to 0.9995.
- **MobileNetV3-Small v2** (`image_v2_best.pt`, `training/image/train_image_v2.py`). Continued from the earlier frame model on
  690 real and 2,744 fake training clips, with faces cut out exactly as in the app and as many real as fake faces in every
  batch. On validation the ROC-AUC rose from 0.873 to 0.967. A first try with stronger picture changes scored
  worse and was dropped.

## How it was measured

- The new models, the calibration weights and the fusion threshold were chosen on 402 validation clips only. The
  validation scores are therefore slightly optimistic. The new models were run on the test split once, after that.
- An earlier version of the pipeline had already been measured on the same test split, so the split was not completely unseen.
- People in the test videos do not appear as video identities in the training or validation split.

## Fusion

Each side gives a calibrated probability from a logistic regression on its model scores. No weight may be negative, so a
model that says "fake" never argues for "real". The combination is `1 - (1 - P_video) x (1 - P_audio)`, because the
dataset calls a file fake when either part is fake. The threshold (0.686) was chosen on validation data and is shifted
so that the user always sees a 50% limit. If one part is missing, the other is used alone. If both are missing, the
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

120 test clips were compressed again, as messaging apps do. The audio result did not suffer, the video result did:

| Version of the clip | Video ROC-AUC | Real called fake | Fake missed |
|---|---:|---:|---:|
| Original | 0.983 | 7% | 7% |
| Compressed (H.264, CRF 30) | 0.883 | 8% | 47% |
| Strongly compressed (CRF 36) | 0.831 | 8% | 48% |
| Half the size, compressed | 0.786 | 40% | 25% |

**A "real" result for a video that was sent through a messaging app or social network is therefore weak evidence.**

## Limits of these numbers

- **One dataset.** Nothing was tested on other datasets, on phone videos or on newer deepfake methods. Expect clearly lower quality there.
- **Same voices in several splits.** Identical sounds were removed from the training of AudioNet v2, but the same speakers can still occur.
- **Xception.** It is unknown which clips its authors trained on.
- **Few real clips.** Only 75 test clips are fully real, so the true false-alarm rate could be roughly between 1% and 11%.
- Audio-video sync is not measured, and the app makes no claim about it.

Results of pipeline 2.0 on a sample of 325 clips are in `evaluation/results_v2/`. The results of the first pipeline are in
`evaluation/EVALUATION_REPORT.md`.
