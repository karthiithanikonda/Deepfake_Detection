# Dataset report

Checked on 25 December 2026. Source: FakeAVCeleb v1.2, requested from its authors.

| Check | Result |
|---|---|
| Video files on disk | 21,560: 500 real/real, 500 real video with fake audio, 9,709 fake video with real audio, 10,851 fake/fake |
| Listed in the processed manifest | 21,544, all present |
| Not listed | 16 files with "(1)" in the name, copies under id00816 and id06334, not used |
| Empty files | 0 |
| Damaged files | 0 in the Phase 7 check of 21,544 files. Not repeated for all files. 727 clips were decoded again without an error |
| Video and audio pairing | both come from the same file, so they cannot be mixed up |
| Duplicate metadata groups | 22 (Phase 7) |
| Splits | 14,967 training, 3,361 validation, 3,216 test, fixed in `processed_manifest.jsonl` |
| Same person on video in two splits | none |
| Same voice in two splits | yes, 3,163 of 3,216 test clips |
| Identical spectrogram in training or validation | 1,692 of 3,216 test clips |
| Class balance | strongly unbalanced: 500 of 21,544 clips are fully real |

The frame and spectrogram paths in `data/processed/phase9/processed_manifest.jsonl` point to
`C:\Users\<you>\Documents\Deepfake_Detection`. Do not move, rename or delete that folder while they are needed for training.
The app and the scripts in `training/` do not use those paths.
