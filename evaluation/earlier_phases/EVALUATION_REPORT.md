> The app was rebuilt on 25 December 2026. README.md and PROJECT_COMPLETION_STATUS.md describe the current version. The text below describes the earlier one.

# Consolidated Model Evaluation & Audio Disjoint Audit

- Generated: `2026-12-16T21:38:43.406986`
- Manifest records: `21544` | Test records: `3216`

## Test Set Performance (Source-Identity-Disjoint Split)

| Model | Threshold (FAKE) | Samples | Accuracy | Balanced Accuracy | FAKE F1 | REAL Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Video (Phase 12) | 0.50 | 3216 | 0.9583 | 0.7087 | 0.9783 | 0.4333 | 0.8201 |
| Image Frames (Phase 14) | 0.50 | 3216 | 0.7979 | 0.8147 | 0.8825 | 0.8333 | 0.8944 |
| Audio (Phase 13) | 0.50 | 3216 | 0.9997 | 0.9997 | 0.9997 | 0.9994 | 1.0000 |
| Multimodal Fusion (Phase 18) | 0.51 | 3216 | 0.8293 | 0.8475 | 0.9046 | 0.8667 | 0.9411 |

## Phase 17 Audio Driving-Speaker & Spectrogram-Hash Disjoint Audit

- Total test samples: `3216`
- Test samples whose driving audio speaker appeared in train/val: `3163`
- Test samples strictly unseen by driving audio speaker: `53`
- Test samples with exact spectrogram hash seen in train/val: `1692`
- Test samples with strictly unseen spectrogram hash: `1524`

### Strictly Unseen Driving-Audio-Speaker Subset

- Audio subset: `samples=53` (`REAL=50`, `FAKE=3`), `accuracy=1.0000`, `balanced_accuracy=1.0000`, `roc_auc=1.0000`
- Fusion subset: `samples=53` (`REAL=3`, `FAKE=50`), `accuracy=0.9057`, `balanced_accuracy=0.7933`, `roc_auc=0.7833`
