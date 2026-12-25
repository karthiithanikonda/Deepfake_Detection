import os, sys, json, warnings, traceback
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, roc_auc_score, average_precision_score,
        confusion_matrix, classification_report, roc_curve,
        precision_recall_curve, brier_score_loss
    )
except ImportError as e:
    print("Missing Python package:", e)
    print("Install required packages with:")
    print(sys.executable, "-m pip install numpy pandas matplotlib scikit-learn")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[2]
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"phase17_complete_results_{STAMP}"
OUT.mkdir(parents=True, exist_ok=True)

LOG = []
WARNINGS = []
ERRORS = []
MODALITIES = ["video", "audio", "image"]

def log(s):
    print(s)
    LOG.append(str(s))

def warn(s):
    WARNINGS.append(str(s))
    log("[WARNING] " + str(s))

def fail(s):
    ERRORS.append(str(s))
    log("[ERROR] " + str(s))

def save_json(path, obj):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.bool_,)): return bool(x)
        if isinstance(x, Path): return str(x)
        if isinstance(x, float) and not np.isfinite(x): return None
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2), encoding="utf-8")

def find_phase16_root():
    preferred = ROOT / "phase16_complete_results_20261215_180528"
    if preferred.is_dir():
        return preferred
    candidates = [
        p for p in ROOT.glob("phase16_*")
        if p.is_dir() and any((p / m).is_dir() for m in MODALITIES)
    ]
    if not candidates:
        raise FileNotFoundError(
            "No Phase 16 result directory with video/audio/image folders was found."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)

def find_file(folder, names):
    files = list(folder.rglob("*"))
    for name in names:
        for p in files:
            if p.is_file() and p.name.lower() == name.lower():
                return p
    return None

def find_column(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    for c in df.columns:
        low = str(c).lower()
        for name in candidates:
            if name.lower() in low:
                return c
    return None

def parse_labels(series):
    result = []
    for x in series:
        if pd.isna(x):
            result.append(np.nan)
            continue
        if isinstance(x, (int, float, np.integer, np.floating)):
            if float(x) == 0: result.append(0)
            elif float(x) == 1: result.append(1)
            else: result.append(np.nan)
            continue
        s = str(x).strip().lower()
        if s in ("fake", "forged", "manipulated", "deepfake", "synthetic"):
            result.append(1)
        elif s in ("real", "genuine", "authentic", "original"):
            result.append(0)
        elif s in ("0", "0.0"):
            result.append(0)
        elif s in ("1", "1.0"):
            result.append(1)
        else:
            result.append(np.nan)
    return np.asarray(result, dtype=float)

def load_predictions(path, modality, split):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path.name} is empty")

    label_col = find_column(df, [
        "y_true", "true_label", "ground_truth", "actual_label",
        "label", "target", "class", "groundtruth"
    ])
    score_col = find_column(df, [
        "fake_probability", "fake_prob", "prob_fake", "fake_score",
        "fake_confidence", "y_score", "probability", "prob", "score",
        "confidence", "prediction_score"
    ])

    if label_col is None:
        raise ValueError(f"Could not identify true-label column in {path.name}")
    if score_col is None:
        raise ValueError(f"Could not identify probability/score column in {path.name}")

    y = parse_labels(df[label_col])
    score = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(y) & np.isfinite(score)
    removed = int((~valid).sum())
    df = df.loc[valid].copy()
    y = y[valid].astype(int)
    score = score[valid]

    if len(y) == 0:
        raise ValueError(f"No valid rows in {path}")
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError(f"{path.name} must contain both classes, encoded 0=REAL, 1=FAKE")
    if np.any((score < 0) | (score > 1)):
        raise ValueError(f"Scores in {path.name} are not probabilities in [0,1]")

    # Project convention: REAL=0, FAKE=1.
    # Explicit fake-probability columns are used directly.
    # Explicit real-probability columns are inverted.
    # Generic score/probability columns are treated as P(class 1 = REAL)
    # only when the column name explicitly says real; otherwise generic
    # scores are assumed to represent P(FAKE). This assumption is recorded.
    low = str(score_col).lower()
    if "real" in low and "fake" not in low:
        score = 1.0 - score
        direction = "Inverted real probability to obtain fake probability"
    elif "fake" in low:
        direction = "Used fake probability directly"
    else:
        direction = "Assumed generic score is fake probability; verify evaluator convention"
        warn(f"{modality}/{split}: {direction} ({score_col})")

    if not np.all(np.isfinite(score)):
        raise ValueError("Non-finite prediction scores found")
    if len(np.unique(score)) < 2:
        warn(f"{modality}/{split}: all prediction scores are identical")

    return df.reset_index(drop=True), y, score, {
        "file": str(path), "rows_original": int(len(valid) + removed),
        "rows_used": int(len(y)), "rows_removed": removed,
        "label_column": str(label_col), "score_column": str(score_col),
        "score_interpretation": direction,
        "class_mapping": {"0": "REAL", "1": "FAKE"}
    }

def calculate_metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "threshold": float(threshold),
        "samples": int(len(y)),
        "real_count": int((y == 0).sum()),
        "fake_count": int((y == 1).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_fake": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_fake": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_fake": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "precision_real": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "recall_real": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "f1_real": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "confusion_matrix": cm.tolist()
    }
    if len(np.unique(y)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y, score))
        metrics["average_precision"] = float(average_precision_score(y, score))
        metrics["brier_score"] = float(brier_score_loss(y, score))
    return metrics, pred

def choose_threshold(y, score):
    # Validation-only optimization. Candidate thresholds are derived only
    # from validation scores. Ties prefer the threshold closest to 0.5.
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], score)))
    best = None
    for t in candidates:
        pred = (score >= t).astype(int)
        ba = balanced_accuracy_score(y, pred)
        item = (float(ba), -abs(float(t) - 0.5), float(t))
        if best is None or item > best:
            best = item
    return best[2], best[0]

def leakage_check(val_df, test_df):
    # Exact identifier overlap checks only; these do not detect perceptual
    # near-duplicates or identity leakage hidden in unrecorded metadata.
    candidates = [
        "video_id", "source_id", "identity_id", "person_id",
        "subject_id", "original_id", "source", "path",
        "relative_path", "file_path", "filename", "sample_id",
        "artifact_path"
    ]
    shared = []
    for c in candidates:
        a = find_column(val_df, [c])
        b = find_column(test_df, [c])
        if a is None or b is None:
            continue
        av = set(val_df[a].dropna().astype(str).str.strip())
        bv = set(test_df[b].dropna().astype(str).str.strip())
        overlap = av & bv
        shared.append({
            "identifier_column": c,
            "validation_unique": len(av),
            "test_unique": len(bv),
            "overlap_count": len(overlap),
            "examples": list(sorted(overlap))[:10]
        })
    return shared

def plot_confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], ["REAL", "FAKE"])
    ax.set_yticks([0, 1], ["REAL", "FAKE"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def plot_roc(y, score, path, title):
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, score):.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def plot_scores(y, score, path, title):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(score[y == 0], bins=30, alpha=0.65, label="REAL")
    ax.hist(score[y == 1], bins=30, alpha=0.65, label="FAKE")
    ax.set_xlabel("Predicted fake probability")
    ax.set_ylabel("Number of samples")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def plot_thresholds(y, score, path, title):
    thresholds = np.linspace(0.01, 0.99, 99)
    values = [balanced_accuracy_score(y, (score >= t).astype(int)) for t in thresholds]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, values)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Validation balanced accuracy")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def main():
    log("=" * 65)
    log("PHASE 17 - COMPLETE MODEL ERROR ANALYSIS")
    log("=" * 65)
    log(f"Project: {ROOT}")
    log(f"Output: {OUT}")

    phase16 = find_phase16_root()
    log(f"Phase 16 input: {phase16}")

    overall = {
        "phase": 17,
        "created": datetime.now().isoformat(),
        "phase16_directory": str(phase16),
        "class_mapping": {"0": "REAL", "1": "FAKE"},
        "modalities": {},
        "limitations": [
            "Exact identifier overlap is not a perceptual near-duplicate test.",
            "A high ROC-AUC alone does not prove data leakage.",
            "Threshold selection uses validation predictions only.",
            "Test predictions are evaluated at the validation-selected threshold."
        ]
    }

    all_summary = []

    for modality in MODALITIES:
        log("")
        log("-" * 60)
        log(f"MODALITY: {modality.upper()}")
        folder = phase16 / modality

        if not folder.is_dir():
            fail(f"{modality}: missing modality folder: {folder}")
            continue

        val_path = find_file(folder, ["validation_predictions.csv"])
        test_path = find_file(folder, ["test_predictions.csv"])
        eval_path = find_file(folder, ["evaluation.json"])

        if not val_path or not test_path:
            fail(f"{modality}: validation or test prediction CSV missing")
            continue

        m_out = OUT / modality
        m_out.mkdir(parents=True, exist_ok=True)

        try:
            val_df, yv, sv, val_info = load_predictions(val_path, modality, "validation")
            test_df, yt, st, test_info = load_predictions(test_path, modality, "test")

            log(f"Validation rows: {len(yv)} | Test rows: {len(yt)}")
            log(f"Validation columns: {list(val_df.columns)}")

            # Original baseline threshold and validation-selected threshold.
            val_base, val_base_pred = calculate_metrics(yv, sv, 0.5)
            best_threshold, best_ba = choose_threshold(yv, sv)
            val_opt, val_opt_pred = calculate_metrics(yv, sv, best_threshold)

            # Test set is evaluated only after threshold is fixed on validation.
            test_base, test_base_pred = calculate_metrics(yt, st, 0.5)
            test_opt, test_opt_pred = calculate_metrics(yt, st, best_threshold)

            # FP/FN lists at optimized validation threshold.
            errors = test_df.copy()
            errors["true_label"] = yt
            errors["fake_probability"] = st
            errors["predicted_label_at_0_5"] = test_base_pred
            errors["predicted_label_at_optimized_threshold"] = test_opt_pred
            errors["error_at_0_5"] = np.where(
                test_base_pred != yt,
                np.where((yt == 0) & (test_base_pred == 1), "FALSE_POSITIVE", "FALSE_NEGATIVE"),
                "CORRECT"
            )
            errors["error_at_optimized_threshold"] = np.where(
                test_opt_pred != yt,
                np.where((yt == 0) & (test_opt_pred == 1), "FALSE_POSITIVE", "FALSE_NEGATIVE"),
                "CORRECT"
            )
            errors.to_csv(m_out / "test_error_analysis.csv", index=False)

            errors[errors["error_at_optimized_threshold"] != "CORRECT"].to_csv(
                m_out / "false_positives_false_negatives.csv", index=False
            )

            # Class distribution.
            class_dist = {
                "validation": {
                    "real": int((yv == 0).sum()),
                    "fake": int((yv == 1).sum())
                },
                "test": {
                    "real": int((yt == 0).sum()),
                    "fake": int((yt == 1).sum())
                }
            }
            for split, counts in class_dist.items():
                total = counts["real"] + counts["fake"]
                counts["total"] = total
                counts["real_percentage"] = 100 * counts["real"] / total
                counts["fake_percentage"] = 100 * counts["fake"] / total
                counts["imbalance_ratio_majority_to_minority"] = (
                    max(counts["real"], counts["fake"]) /
                    max(1, min(counts["real"], counts["fake"]))
                )

            pd.DataFrame([
                {"split": split, **values}
                for split, values in class_dist.items()
            ]).to_csv(m_out / "class_distribution.csv", index=False)

            # Exact identifier leakage checks.
            overlaps = leakage_check(val_df, test_df)
            save_json(m_out / "identifier_overlap_check.json", overlaps)
            if any(x["overlap_count"] > 0 for x in overlaps):
                warn(f"{modality}: exact validation/test identifier overlap detected")
            elif not overlaps:
                warn(f"{modality}: no recognized identifier columns available for overlap checking")

            # Plots.
            plot_confusion(val_base["confusion_matrix"], m_out / "confusion_matrix_test_0.5.png",
                           f"{modality.upper()} test confusion matrix (0.5)")
            plot_confusion(test_opt["confusion_matrix"], m_out / "confusion_matrix_test_optimized.png",
                           f"{modality.upper()} test confusion matrix (validation threshold)")
            plot_roc(yt, st, m_out / "test_roc_curve.png", f"{modality.upper()} test ROC")
            plot_scores(yt, st, m_out / "test_score_distribution.png",
                        f"{modality.upper()} test score distribution")
            plot_thresholds(yv, sv, m_out / "validation_threshold_curve.png",
                            f"{modality.upper()} validation threshold tuning")

            # Audio-specific warning investigation.
            audio_diag = None
            if modality == "audio":
                auc = test_opt.get("roc_auc")
                audio_diag = {
                    "validation_roc_auc": val_opt.get("roc_auc"),
                    "test_roc_auc": auc,
                    "validation_average_precision": val_opt.get("average_precision"),
                    "test_average_precision": test_opt.get("average_precision"),
                    "validation_score_min": float(np.min(sv)),
                    "validation_score_max": float(np.max(sv)),
                    "test_score_min": float(np.min(st)),
                    "test_score_max": float(np.max(st)),
                    "validation_real_mean_score": float(np.mean(sv[yv == 0])),
                    "validation_fake_mean_score": float(np.mean(sv[yv == 1])),
                    "test_real_mean_score": float(np.mean(st[yt == 0])),
                    "test_fake_mean_score": float(np.mean(st[yt == 1])),
                    "validation_score_unique_count": int(len(np.unique(sv))),
                    "test_score_unique_count": int(len(np.unique(st))),
                    "investigation_note": (
                        "Inspect audio preprocessing, sample-to-label mapping, metadata-derived "
                        "features, file naming, speaker/source overlap and train/validation/test "
                        "construction. This analysis cannot prove absence of leakage."
                    )
                }
                save_json(m_out / "audio_high_auc_investigation.json", audio_diag)
                if auc is not None and auc >= 0.995:
                    warn("Audio test ROC-AUC is >= 0.995: perform a manual shortcut/leakage audit before claiming generalization.")

            # Metrics and classification reports.
            save_json(m_out / "phase17_metrics.json", {
                "modality": modality,
                "input_files": {"validation": val_info, "test": test_info},
                "class_distribution": class_dist,
                "validation_threshold_0_5": val_base,
                "validation_optimized_threshold": val_opt,
                "test_threshold_0_5": test_base,
                "test_validation_optimized_threshold": test_opt,
                "selected_threshold": best_threshold,
                "validation_balanced_accuracy_at_selected_threshold": best_ba,
                "identifier_overlap_checks": overlaps,
                "audio_investigation": audio_diag
            })

            comparison = pd.DataFrame([
                {"split": "validation", "setting": "original_0.5", **val_base},
                {"split": "validation", "setting": "optimized_validation_threshold", **val_opt},
                {"split": "test", "setting": "original_0.5", **test_base},
                {"split": "test", "setting": "validation_selected_threshold", **test_opt}
            ])
            comparison.drop(columns=["confusion_matrix"], errors="ignore").to_csv(
                m_out / "threshold_comparison.csv", index=False
            )

            modality_result = {
                "status": "PASS",
                "selected_threshold": best_threshold,
                "validation_metrics_at_0_5": val_base,
                "validation_metrics_optimized": val_opt,
                "test_metrics_at_0_5": test_base,
                "test_metrics_at_validation_threshold": test_opt,
                "class_distribution": class_dist,
                "identifier_overlap_checks": overlaps,
                "audio_investigation": audio_diag,
                "input_evaluation_json": str(eval_path) if eval_path else None
            }
            overall["modalities"][modality] = modality_result

            all_summary.append({
                "modality": modality,
                "threshold_0_5_test_accuracy": test_base["accuracy"],
                "threshold_0_5_test_balanced_accuracy": test_base["balanced_accuracy"],
                "optimized_threshold": best_threshold,
                "optimized_test_accuracy": test_opt["accuracy"],
                "optimized_test_balanced_accuracy": test_opt["balanced_accuracy"],
                "optimized_test_precision_fake": test_opt["precision_fake"],
                "optimized_test_recall_fake": test_opt["recall_fake"],
                "optimized_test_f1_fake": test_opt["f1_fake"],
                "test_roc_auc": test_opt.get("roc_auc"),
                "test_samples": test_opt["samples"]
            })

            log(f"Selected validation threshold: {best_threshold:.6f}")
            log(f"Validation balanced accuracy at selected threshold: {best_ba:.6f}")
            log(f"Test balanced accuracy at 0.5: {test_base['balanced_accuracy']:.6f}")
            log(f"Test balanced accuracy at selected threshold: {test_opt['balanced_accuracy']:.6f}")
            log(f"Test ROC-AUC: {test_opt.get('roc_auc')}")

        except Exception as e:
            fail(f"{modality}: {type(e).__name__}: {e}")
            traceback.print_exc()
            overall["modalities"][modality] = {
                "status": "FAIL",
                "error": f"{type(e).__name__}: {e}"
            }

    # Combined summary.
    if all_summary:
        pd.DataFrame(all_summary).to_csv(OUT / "all_modalities_comparison.csv", index=False)

    # Verify expected outputs.
    expected_per_modality = [
        "phase17_metrics.json",
        "class_distribution.csv",
        "test_error_analysis.csv",
        "false_positives_false_negatives.csv",
        "threshold_comparison.csv",
        "identifier_overlap_check.json",
        "confusion_matrix_test_0.5.png",
        "confusion_matrix_test_optimized.png",
        "test_roc_curve.png",
        "test_score_distribution.png",
        "validation_threshold_curve.png"
    ]

    verification = {}
    for modality in MODALITIES:
        m_out = OUT / modality
        checks = {name: (m_out / name).is_file() and (m_out / name).stat().st_size > 0
                  for name in expected_per_modality}
        verification[modality] = {
            "checks": checks,
            "passed": sum(checks.values()),
            "total": len(checks),
            "status": "PASS" if all(checks.values()) else "INCOMPLETE"
        }

    overall["artifact_verification"] = verification
    overall["warnings"] = WARNINGS
    overall["errors"] = ERRORS

    all_three_pass = all(
        overall["modalities"].get(m, {}).get("status") == "PASS"
        for m in MODALITIES
    )
    all_artifacts_pass = all(
        verification[m]["status"] == "PASS" for m in MODALITIES
    )

    overall["phase17_status"] = (
        "COMPLETE_STRUCTURAL_AND_ANALYTICAL_RUN"
        if all_three_pass and all_artifacts_pass and not ERRORS
        else "INCOMPLETE_REQUIRES_REVIEW"
    )
    overall["scientific_validity"] = (
        "REQUIRES_MANUAL_REVIEW_OF_DATA_SPLITS_PREPROCESSING_AND_AUDIO_SHORTCUT_RISKS"
    )

    save_json(OUT / "PHASE17_FINAL_REPORT.json", overall)

    report = [
        "PHASE 17 - FINAL ERROR ANALYSIS REPORT",
        "=" * 65,
        f"Created: {datetime.now().isoformat()}",
        f"Phase 16 source: {phase16}",
        f"Phase 17 output: {OUT}",
        f"Overall status: {overall['phase17_status']}",
        "",
        "CLASS CONVENTION: 0=REAL, 1=FAKE",
        "THRESHOLD POLICY: tuned on validation only; applied to test afterwards",
        "",
        "MODALITY SUMMARY",
        "-" * 65
    ]

    for m in MODALITIES:
        result = overall["modalities"].get(m)
        if not result or result.get("status") != "PASS":
            report.append(f"{m.upper()}: INCOMPLETE")
            continue
        report.extend([
            f"{m.upper()}: PASS",
            f"Selected threshold: {result['selected_threshold']:.6f}",
            f"Test balanced accuracy @ 0.5: {result['test_metrics_at_0_5']['balanced_accuracy']:.6f}",
            f"Test balanced accuracy @ selected threshold: {result['test_metrics_at_validation_threshold']['balanced_accuracy']:.6f}",
            f"Test ROC-AUC: {result['test_metrics_at_validation_threshold'].get('roc_auc')}",
            f"Test FP @ selected threshold: {result['test_metrics_at_validation_threshold']['false_positive']}",
            f"Test FN @ selected threshold: {result['test_metrics_at_validation_threshold']['false_negative']}",
            ""
        ])

    report.extend(["ARTIFACT VERIFICATION", "-" * 65])
    for m, v in verification.items():
        report.append(f"{m.upper()}: {v['passed']}/{v['total']} - {v['status']}")
        for name, ok in v["checks"].items():
            report.append(f"  {'PASS' if ok else 'FAIL'}: {name}")

    report.extend(["", "WARNINGS", "-" * 65])
    report.extend(WARNINGS if WARNINGS else ["None"])
    report.extend(["", "ERRORS", "-" * 65])
    report.extend(ERRORS if ERRORS else ["None"])
    report.extend([
        "",
        "SCIENTIFIC LIMITATIONS",
        "-" * 65,
        "1. This script checks exact identifiers only where those columns exist.",
        "2. It does not prove the absence of source, identity or perceptual leakage.",
        "3. High audio ROC-AUC requires manual review of audio preprocessing and labels.",
        "4. Thresholds are selected using validation data only.",
        "5. Test metrics are reported at the fixed validation-selected threshold.",
        "6. No model checkpoints are trained, changed or overwritten.",
        "",
        "END OF REPORT"
    ])

    (OUT / "PHASE17_FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "execution_log.txt").write_text("\n".join(LOG), encoding="utf-8")

    # Final verification includes the top-level reports.
    final_checks = {
        "PHASE17_FINAL_REPORT.json": (OUT / "PHASE17_FINAL_REPORT.json").is_file(),
        "PHASE17_FINAL_REPORT.md": (OUT / "PHASE17_FINAL_REPORT.md").is_file(),
        "execution_log.txt": (OUT / "execution_log.txt").is_file(),
        "all_modalities_comparison.csv": (OUT / "all_modalities_comparison.csv").is_file()
    }
    save_json(OUT / "PHASE17_ARTIFACT_VERIFICATION.json", {
        "modalities": verification,
        "top_level": final_checks,
        "all_three_modalities_pass": all_three_pass,
        "all_modality_artifacts_pass": all_artifacts_pass,
        "errors": ERRORS,
        "warnings": WARNINGS
    })

    log("")
    log("=" * 65)
    log("PHASE 17 EXECUTION FINISHED")
    log("=" * 65)
    log(f"Status: {overall['phase17_status']}")
    log(f"Output: {OUT}")
    log(f"Errors: {len(ERRORS)}")
    log(f"Warnings: {len(WARNINGS)}")
    for m, v in verification.items():
        log(f"{m.upper()} artifacts: {v['passed']}/{v['total']} - {v['status']}")
    log("Final report: " + str(OUT / "PHASE17_FINAL_REPORT.md"))
    log("JSON report: " + str(OUT / "PHASE17_FINAL_REPORT.json"))

    (OUT / "execution_log.txt").write_text("\n".join(LOG), encoding="utf-8")

    if not all_three_pass or not all_artifacts_pass or ERRORS:
        return 1
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print("\nFATAL PHASE 17 ERROR:", repr(e))
        traceback.print_exc()
        sys.exit(2)
