"""
Read-only evaluation summary and audio target-speaker-disjoint leakage audit.

Does not modify any checkpoints, training data, or existing phase reports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "phase9" / "processed_manifest.jsonl"
PHASE16_DIR = ROOT / "phase16_verified_run_20261215_182012"
PHASE18_DIR = ROOT / "phase18_fusion_results_20261215_185018"
OUT_JSON = ROOT / "evaluation" / "earlier_phases" / "evaluation_summary.json"
OUT_MD = ROOT / "evaluation" / "earlier_phases" / "EVALUATION_REPORT.md"

_WAVTOLIP_AUDIO_ID_RE = re.compile(r"_(id\d{5})_wavtolip", re.IGNORECASE)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_audio_speaker_id(row: dict) -> str:
    """
    Determine the underlying audio speaker identity for a FakeAVCeleb sample.

    For FakeAudio samples generated via wav2lip (e.g., *_id01452_wavtolip.mp4),
    the driving speech comes from the final idXXXXX token before _wavtolip.
    For RealAudio samples, the audio belongs to source_identity.
    """
    rel = str(row.get("relative_path", ""))
    audio_label = str(row.get("audio_label", "")).upper()
    if audio_label == "FAKE":
        match = _WAVTOLIP_AUDIO_ID_RE.search(rel)
        if match:
            return match.group(1)
    return str(row.get("source_identity", ""))


def _load_manifest() -> list[dict]:
    records = []
    with MANIFEST.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _load_csv_by_path(csv_path: Path) -> dict[str, dict]:
    by_path = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = str(row["relative_path"]).replace("\\", "/").lower()
            by_path[key] = row
    return by_path


def _binary_metrics(y_true: list[int], y_prob_fake: list[float], threshold: float = 0.5) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp_prob = np.asarray(y_prob_fake, dtype=float)
    yp = (yp_prob >= threshold).astype(int)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()
    auc = float(roc_auc_score(yt, yp_prob)) if len(set(yt.tolist())) == 2 else None
    return {
        "samples": int(len(yt)),
        "real_count": int((yt == 0).sum()),
        "fake_count": int((yt == 1).sum()),
        "threshold_fake": threshold,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "fake_precision": float(prec[1]),
        "fake_recall": float(rec[1]),
        "fake_f1": float(f1[1]),
        "real_precision": float(prec[0]),
        "real_recall": float(rec[0]),
        "real_f1": float(f1[0]),
        "roc_auc_fake": auc,
        "confusion_matrix_rows_REAL_FAKE": cm,
    }


def run_evaluation(compute_spec_hashes: bool = True) -> dict:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Processed manifest not found: {MANIFEST}")

    records = _load_manifest()
    train_audio_ids = set()
    val_audio_ids = set()
    train_spec_hashes = set()
    val_spec_hashes = set()

    spec_hash_by_rel = {}
    for row in records:
        rel = row["relative_path"]
        split = row["split"]
        aid = _extract_audio_speaker_id(row)
        if split == "train":
            train_audio_ids.add(aid)
        elif split == "validation":
            val_audio_ids.add(aid)

        if compute_spec_hashes:
            sp = Path(row["spectrogram"])
            h = _sha256(sp)
            spec_hash_by_rel[rel] = h
            if split == "train":
                train_spec_hashes.add(h)
            elif split == "validation":
                val_spec_hashes.add(h)

    audio_test_csv = _load_csv_by_path(PHASE16_DIR / "audio" / "test_predictions.csv")
    video_test_csv = _load_csv_by_path(PHASE16_DIR / "video" / "test_predictions.csv")
    image_test_csv = _load_csv_by_path(PHASE16_DIR / "image" / "test_predictions.csv")
    fusion_test_csv = _load_csv_by_path(PHASE18_DIR / "fusion_test_predictions.csv")

    test_rows = [r for r in records if r["split"] == "test"]
    seen_train_or_val_ids = train_audio_ids | val_audio_ids
    seen_train_or_val_hashes = train_spec_hashes | val_spec_hashes

    # Collect subsets for audio and fusion.
    audio_all_y, audio_all_p = [], []
    audio_id_disjoint_y, audio_id_disjoint_p = [], []
    audio_hash_disjoint_y, audio_hash_disjoint_p = [], []

    fusion_all_y, fusion_all_p = [], []
    fusion_id_disjoint_y, fusion_id_disjoint_p = [], []

    audio_overlap_counts = defaultdict(int)
    for row in test_rows:
        rel = row["relative_path"]
        rel_key = str(rel).replace("\\", "/").lower()
        aid = _extract_audio_speaker_id(row)
        in_train_id = aid in seen_train_or_val_ids
        in_train_hash = spec_hash_by_rel.get(rel) in seen_train_or_val_hashes if compute_spec_hashes else False

        audio_overlap_counts["total_test"] += 1
        if in_train_id:
            audio_overlap_counts["audio_speaker_seen_in_train_or_val"] += 1
        else:
            audio_overlap_counts["audio_speaker_strictly_unseen"] += 1
        if compute_spec_hashes:
            if in_train_hash:
                audio_overlap_counts["spectrogram_hash_seen_in_train_or_val"] += 1
            else:
                audio_overlap_counts["spectrogram_hash_strictly_unseen"] += 1

        if rel_key in audio_test_csv:
            ar = audio_test_csv[rel_key]
            y_audio_fake = 1 if str(row["audio_label"]).upper() == "FAKE" else 0
            p_audio_fake = 1.0 - float(ar["real_probability"])
            audio_all_y.append(y_audio_fake)
            audio_all_p.append(p_audio_fake)
            if not in_train_id:
                audio_id_disjoint_y.append(y_audio_fake)
                audio_id_disjoint_p.append(p_audio_fake)
            if compute_spec_hashes and not in_train_hash:
                audio_hash_disjoint_y.append(y_audio_fake)
                audio_hash_disjoint_p.append(p_audio_fake)

        if rel_key in fusion_test_csv:
            fr = fusion_test_csv[rel_key]
            y_fus_fake = int(fr["y_fake"])
            p_fus_fake = float(fr["fusion_fake_probability"])
            fusion_all_y.append(y_fus_fake)
            fusion_all_p.append(p_fus_fake)
            if not in_train_id:
                fusion_id_disjoint_y.append(y_fus_fake)
                fusion_id_disjoint_p.append(p_fus_fake)

    video_all_y, video_all_p = [], []
    image_all_y, image_all_p = [], []
    for row in test_rows:
        rel_key = str(row["relative_path"]).replace("\\", "/").lower()
        y_vid_fake = 1 if str(row["video_label"]).upper() == "FAKE" else 0
        if rel_key in video_test_csv:
            video_all_y.append(y_vid_fake)
            video_all_p.append(1.0 - float(video_test_csv[rel_key]["real_probability"]))
        if rel_key in image_test_csv:
            image_all_y.append(y_vid_fake)
            image_all_p.append(1.0 - float(image_test_csv[rel_key]["real_probability"]))

    fusion_threshold = 0.51
    p18_report_path = PHASE18_DIR / "PHASE18_FINAL_REPORT.json"
    if p18_report_path.is_file():
        p18_report = json.loads(p18_report_path.read_text(encoding="utf-8"))
        fusion_threshold = float(p18_report.get("selected_threshold_fake_probability", 0.51))

    summary = {
        "generated_at": datetime.now().isoformat(),
        "manifest_records": len(records),
        "test_records": len(test_rows),
        "unimodal_test_metrics": {
            "video": _binary_metrics(video_all_y, video_all_p, threshold=0.5),
            "image": _binary_metrics(image_all_y, image_all_p, threshold=0.5),
            "audio": _binary_metrics(audio_all_y, audio_all_p, threshold=0.5),
        },
        "fusion_test_metrics": _binary_metrics(fusion_all_y, fusion_all_p, threshold=fusion_threshold),
        "phase17_audio_leakage_audit": {
            "counts": dict(audio_overlap_counts),
            "audio_strictly_unseen_speaker_metrics": (
                _binary_metrics(audio_id_disjoint_y, audio_id_disjoint_p, threshold=0.5)
                if audio_id_disjoint_y
                else None
            ),
            "audio_strictly_unseen_spectrogram_hash_metrics": (
                _binary_metrics(audio_hash_disjoint_y, audio_hash_disjoint_p, threshold=0.5)
                if audio_hash_disjoint_y
                else None
            ),
            "fusion_strictly_unseen_audio_speaker_metrics": (
                _binary_metrics(fusion_id_disjoint_y, fusion_id_disjoint_p, threshold=fusion_threshold)
                if fusion_id_disjoint_y
                else None
            ),
            "finding": (
                "Phase 8 split by source_identity (video face owner). FakeAudio wav2lip clips reuse "
                "driving audio speakers across video identities, causing cross-split overlap in "
                "driving audio speaker IDs and exact spectrogram hashes."
            ),
        },
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Consolidated Model Evaluation & Audio Disjoint Audit",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Manifest records: `{summary['manifest_records']}` | Test records: `{summary['test_records']}`",
        "",
        "## Test Set Performance (Source-Identity-Disjoint Split)",
        "",
        "| Model | Threshold (FAKE) | Samples | Accuracy | Balanced Accuracy | FAKE F1 | REAL Recall | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in (
        ("Video (Phase 12)", summary["unimodal_test_metrics"]["video"]),
        ("Image Frames (Phase 14)", summary["unimodal_test_metrics"]["image"]),
        ("Audio (Phase 13)", summary["unimodal_test_metrics"]["audio"]),
        ("Multimodal Fusion (Phase 18)", summary["fusion_test_metrics"]),
    ):
        auc_str = f"{m['roc_auc_fake']:.4f}" if m["roc_auc_fake"] is not None else "N/A"
        md.append(
            f"| {name} | {m['threshold_fake']:.2f} | {m['samples']} | {m['accuracy']:.4f} "
            f"| {m['balanced_accuracy']:.4f} | {m['fake_f1']:.4f} | {m['real_recall']:.4f} | {auc_str} |"
        )

    counts = summary["phase17_audio_leakage_audit"]["counts"]
    md.extend([
        "",
        "## Phase 17 Audio Driving-Speaker & Spectrogram-Hash Disjoint Audit",
        "",
        f"- Total test samples: `{counts.get('total_test', 0)}`",
        f"- Test samples whose driving audio speaker appeared in train/val: `{counts.get('audio_speaker_seen_in_train_or_val', 0)}`",
        f"- Test samples strictly unseen by driving audio speaker: `{counts.get('audio_speaker_strictly_unseen', 0)}`",
    ])
    if compute_spec_hashes:
        md.extend([
            f"- Test samples with exact spectrogram hash seen in train/val: `{counts.get('spectrogram_hash_seen_in_train_or_val', 0)}`",
            f"- Test samples with strictly unseen spectrogram hash: `{counts.get('spectrogram_hash_strictly_unseen', 0)}`",
        ])

    unseen_audio = summary["phase17_audio_leakage_audit"]["audio_strictly_unseen_speaker_metrics"]
    if unseen_audio:
        auc_u = f"{unseen_audio['roc_auc_fake']:.4f}" if unseen_audio["roc_auc_fake"] is not None else "N/A"
        md.extend([
            "",
            "### Strictly Unseen Driving-Audio-Speaker Subset",
            "",
            f"- Audio subset: `samples={unseen_audio['samples']}` (`REAL={unseen_audio['real_count']}`, `FAKE={unseen_audio['fake_count']}`), "
            f"`accuracy={unseen_audio['accuracy']:.4f}`, `balanced_accuracy={unseen_audio['balanced_accuracy']:.4f}`, `roc_auc={auc_u}`",
        ])

    unseen_fus = summary["phase17_audio_leakage_audit"]["fusion_strictly_unseen_audio_speaker_metrics"]
    if unseen_fus:
        auc_fu = f"{unseen_fus['roc_auc_fake']:.4f}" if unseen_fus["roc_auc_fake"] is not None else "N/A"
        md.append(
            f"- Fusion subset: `samples={unseen_fus['samples']}` (`REAL={unseen_fus['real_count']}`, `FAKE={unseen_fus['fake_count']}`), "
            f"`accuracy={unseen_fus['accuracy']:.4f}`, `balanced_accuracy={unseen_fus['balanced_accuracy']:.4f}`, `roc_auc={auc_fu}`"
        )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_evaluation(compute_spec_hashes=True)
    print(json.dumps({
        "generated_at": result["generated_at"],
        "counts": result["phase17_audio_leakage_audit"]["counts"],
        "audio_unseen": result["phase17_audio_leakage_audit"]["audio_strictly_unseen_speaker_metrics"],
        "fusion_unseen": result["phase17_audio_leakage_audit"]["fusion_strictly_unseen_audio_speaker_metrics"],
    }, indent=2))
