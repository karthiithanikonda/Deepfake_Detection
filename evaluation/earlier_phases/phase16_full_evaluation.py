import os, sys, json, csv, hashlib, traceback, importlib.util
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    classification_report, precision_recall_fscore_support,
    roc_auc_score, average_precision_score, roc_curve,
    brier_score_loss
)
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
MANIFEST = ROOT / "data" / "processed" / "phase9" / "processed_manifest.jsonl"
CKPT = ROOT / "models" / "checkpoints"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_VIDEO = 4
BATCH_AUDIO = 16
BATCH_IMAGE = 32
NUM_WORKERS = 0
CLASS_NAMES = ["FAKE", "REAL"]
MEAN = [0.4489, 0.3352, 0.3106]
STD = [0.2380, 0.1965, 0.1962]

ERRORS = []
WARNINGS = []
CHECKS = []
RESULTS = {}
CHECKPOINT_HASHES_BEFORE = {}

def log(s):
    print(str(s), flush=True)

def check(name, passed, detail=""):
    CHECKS.append({
        "name": name,
        "passed": bool(passed),
        "detail": str(detail)
    })
    log(("PASS " if passed else "CHECK ") + name + " " + str(detail))

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def resolve_path(value):
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p

def import_file(name, path):
    if not path.is_file():
        raise FileNotFoundError(f"Required source file missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest missing: {MANIFEST}")

    records = []
    with MANIFEST.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                raise RuntimeError(
                    f"Invalid JSONL at line {line_no}: {e}"
                )
            records.append(row)

    if not records:
        raise RuntimeError("Processed manifest is empty.")

    required = [
        "relative_path", "split", "video_label",
        "audio_label", "frames", "spectrogram"
    ]

    for i, row in enumerate(records):
        missing = [k for k in required if k not in row]
        if missing:
            raise RuntimeError(
                f"Manifest record {i} missing fields: {missing}"
            )

        if row["split"] not in ("train", "validation", "test"):
            raise RuntimeError(
                f"Invalid split in record {i}: {row['split']}"
            )

        if str(row["video_label"]).upper() not in CLASS_NAMES:
            raise RuntimeError(f"Invalid video label in record {i}")

        if str(row["audio_label"]).upper() not in CLASS_NAMES:
            raise RuntimeError(f"Invalid audio label in record {i}")

        if not isinstance(row["frames"], list) or not row["frames"]:
            raise RuntimeError(f"No frames in record {i}")

    return records

def audit_splits(records):
    log("\n[1] DATASET SPLIT AND LEAKAGE AUDIT")

    split_rows = {
        s: [r for r in records if r["split"] == s]
        for s in ("train", "validation", "test")
    }

    for split, rows in split_rows.items():
        check(
            f"{split} split exists",
            len(rows) > 0,
            f"{len(rows)} records"
        )

    path_sets = {}
    identity_sets = {}
    artifact_sets = {}
    identity_field = None

    for split, rows in split_rows.items():
        path_sets[split] = {
            str(r["relative_path"]).replace("\\", "/").lower()
            for r in rows
        }

        identity_values = set()
        artifact_values = set()

        for r in rows:
            identity = (
                r.get("source_identity")
                or r.get("identity_group")
            )
            if identity:
                identity_values.add(str(identity).strip())

            for frame in r["frames"]:
                artifact_values.add(
                    str(resolve_path(frame)).replace("\\", "/").lower()
                )

            artifact_values.add(
                str(resolve_path(r["spectrogram"])).replace("\\", "/").lower()
            )

        identity_sets[split] = identity_values
        artifact_sets[split] = artifact_values

    path_overlap = {}
    artifact_overlap = {}
    identity_overlap = {}

    names = ["train", "validation", "test"]

    for i in range(3):
        for j in range(i + 1, 3):
            a, b = names[i], names[j]
            key = a + "_vs_" + b

            path_overlap[key] = len(path_sets[a] & path_sets[b])
            artifact_overlap[key] = len(
                artifact_sets[a] & artifact_sets[b]
            )

            identity_overlap[key] = len(
                identity_sets[a] & identity_sets[b]
            )

    path_ok = all(v == 0 for v in path_overlap.values())
    artifact_ok = all(v == 0 for v in artifact_overlap.values())

    check("No relative video path overlap", path_ok, path_overlap)
    check("No processed artifact path overlap", artifact_ok, artifact_overlap)

    identity_available = all(
        len(identity_sets[s]) > 0 for s in names
    )

    identity_ok = (
        identity_available
        and all(v == 0 for v in identity_overlap.values())
    )

    check(
        "Source identity separation verified",
        identity_ok,
        identity_overlap if identity_available
        else "Source identity field unavailable in manifest"
    )

    counts = {}
    for split, rows in split_rows.items():
        counts[split] = {
            "records": len(rows),
            "video_labels": dict(Counter(
                str(r["video_label"]).upper() for r in rows
            )),
            "audio_labels": dict(Counter(
                str(r["audio_label"]).upper() for r in rows
            )),
            "unique_source_identities": len(identity_sets[split])
        }

    return {
        "split_counts": counts,
        "relative_path_overlap": path_overlap,
        "processed_artifact_path_overlap": artifact_overlap,
        "source_identity_overlap": identity_overlap,
        "source_identity_field_available": identity_available,
        "source_identity_separation_passed": identity_ok,
        "path_separation_passed": path_ok,
        "artifact_path_separation_passed": artifact_ok
    }, split_rows

def check_files(rows, split_name):
    missing = []
    checked = 0

    for row in rows:
        files = list(row["frames"]) + [row["spectrogram"]]
        for value in files:
            p = resolve_path(value)
            checked += 1
            if not p.is_file():
                missing.append(str(p))

    check(
        f"{split_name} media files exist",
        len(missing) == 0,
        f"Checked {checked}; missing {len(missing)}"
    )

    return missing

class VideoEvalDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = []

        for frame_path in row["frames"]:
            with Image.open(resolve_path(frame_path)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im = im.resize((224, 224), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32) / 255.0

            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            frames.append((tensor - self.mean) / self.std)

        video = torch.stack(frames)

        label = 1 if str(row["video_label"]).upper() == "REAL" else 0
        return video, label, str(row["relative_path"])

class AudioEvalDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(resolve_path(row["spectrogram"])) as im:
            im = im.convert("L").resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            arr = np.asarray(im, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(arr).unsqueeze(0).contiguous()
        label = 1 if str(row["audio_label"]).upper() == "REAL" else 0

        return tensor, label, str(row["relative_path"])

class ImageEvalDataset(Dataset):
    def __init__(self, rows, transform):
        self.items = []
        self.transform = transform

        for row in rows:
            label = 1 if str(row["video_label"]).upper() == "REAL" else 0
            for frame_path in row["frames"]:
                self.items.append((
                    str(frame_path),
                    label,
                    str(row["relative_path"])
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label, video_id = self.items[index]

        with Image.open(resolve_path(path)) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            tensor = self.transform(image)

        return tensor, label, video_id

def load_checkpoint_model(modality, module):
    filenames = {
        "video": "phase12_video_best.pt",
        "audio": "phase13_audio_best.pt",
        "image": "phase14_image_best.pt"
    }

    path = CKPT / filenames[modality]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {path}")

    CHECKPOINT_HASHES_BEFORE[modality] = sha256(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"{modality} checkpoint is not a dictionary.")

    if checkpoint.get("class_mapping") != {"FAKE": 0, "REAL": 1}:
        raise RuntimeError(
            f"{modality} checkpoint class mapping mismatch."
        )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"{modality} checkpoint has no model_state_dict."
        )

    if modality == "video":
        model = module.VideoDeepfakeNet()
    elif modality == "audio":
        model = module.AudioNet()
    else:
        if checkpoint.get("model_name") != "MobileNetV3SmallImage":
            raise RuntimeError("Image checkpoint architecture mismatch.")
        model = module.build_model()

        if checkpoint.get("mean") != MEAN or checkpoint.get("std") != STD:
            raise RuntimeError("Image checkpoint normalization mismatch.")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    check(
        f"{modality} checkpoint strict load",
        True,
        f"{path.name}; epoch={checkpoint.get('epoch', 'unknown')}"
    )

    return model

def predict_video(model, rows, split_name):
    ds = VideoEvalDataset(rows)
    loader = DataLoader(
        ds, batch_size=BATCH_VIDEO, shuffle=False,
        num_workers=NUM_WORKERS
    )

    labels, scores, ids = [], [], []

    with torch.inference_mode():
        for batch_no, (x, y, video_ids) in enumerate(loader, 1):
            logits = model(x.to(DEVICE))
            probability = torch.softmax(logits, dim=1)[:, 1]

            labels.extend(y.numpy().tolist())
            scores.extend(probability.cpu().numpy().tolist())
            ids.extend(list(video_ids))

            if batch_no % 100 == 0:
                log(f"Video {split_name}: {batch_no}/{len(loader)} batches")

    return labels, scores, ids

def predict_audio(model, rows, split_name):
    ds = AudioEvalDataset(rows)
    loader = DataLoader(
        ds, batch_size=BATCH_AUDIO, shuffle=False,
        num_workers=NUM_WORKERS
    )

    labels, scores, ids = [], [], []

    with torch.inference_mode():
        for batch_no, (x, y, video_ids) in enumerate(loader, 1):
            logits = model(x.to(DEVICE))
            probability = torch.softmax(logits, dim=1)[:, 1]

            labels.extend(y.numpy().tolist())
            scores.extend(probability.cpu().numpy().tolist())
            ids.extend(list(video_ids))

            if batch_no % 100 == 0:
                log(f"Audio {split_name}: {batch_no}/{len(loader)} batches")

    return labels, scores, ids

def predict_image(model, rows, split_name, transform):
    ds = ImageEvalDataset(rows, transform)
    loader = DataLoader(
        ds, batch_size=BATCH_IMAGE, shuffle=False,
        num_workers=NUM_WORKERS
    )

    per_video_scores = defaultdict(list)
    per_video_labels = {}

    with torch.inference_mode():
        for batch_no, (x, y, video_ids) in enumerate(loader, 1):
            logits = model(x.to(DEVICE))
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            probabilities = probabilities.cpu().numpy()
            labels = y.numpy().tolist()

            for i, video_id in enumerate(video_ids):
                per_video_scores[video_id].append(float(probabilities[i]))

                if video_id in per_video_labels:
                    if per_video_labels[video_id] != int(labels[i]):
                        raise RuntimeError(
                            f"Inconsistent image labels: {video_id}"
                        )
                else:
                    per_video_labels[video_id] = int(labels[i])

            if batch_no % 100 == 0:
                log(f"Image {split_name}: {batch_no}/{len(loader)} batches")

    ids = sorted(per_video_scores.keys())
    labels = [per_video_labels[x] for x in ids]
    scores = [
        float(np.mean(per_video_scores[x])) for x in ids
    ]

    return labels, scores, ids

def choose_threshold(y_true, scores):
    best = None

    for threshold in np.arange(0.05, 0.951, 0.01):
        pred = (np.asarray(scores) >= threshold).astype(int)
        score = balanced_accuracy_score(y_true, pred)

        candidate = {
            "threshold": float(round(threshold, 3)),
            "validation_balanced_accuracy": float(score)
        }

        if (
            best is None
            or score > best["validation_balanced_accuracy"]
            or (
                score == best["validation_balanced_accuracy"]
                and abs(threshold - 0.5) < abs(best["threshold"] - 0.5)
            )
        ):
            best = candidate

    return best

def calculate_metrics(y_true, scores, threshold):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)

    cm = confusion_matrix(y_true, predictions, labels=[0, 1])

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, labels=[0, 1], zero_division=0
    )

    result = {
        "samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(
            y_true, predictions
        )),
        "precision_fake": float(precision[0]),
        "recall_fake": float(recall[0]),
        "f1_fake": float(f1[0]),
        "support_fake": int(support[0]),
        "precision_real": float(precision[1]),
        "recall_real": float(recall[1]),
        "f1_real": float(f1[1]),
        "support_real": int(support[1]),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, predictions,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        ),
        "roc_auc": None,
        "average_precision": None,
        "brier_score": float(brier_score_loss(y_true, scores))
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["average_precision"] = float(
            average_precision_score(y_true, scores)
        )

    return result

def draw_confusion(path, matrix, title):
    image = Image.new("RGB", (620, 430), "white")
    draw = ImageDraw.Draw(image)

    draw.text((20, 15), title, fill="black")
    draw.text((220, 65), "Predicted FAKE / REAL", fill="black")
    draw.text((25, 155), "Actual", fill="black")

    x0, y0, cell = 180, 115, 150
    labels = [["TN", "FP"], ["FN", "TP"]]

    maximum = max(1, max(max(row) for row in matrix))

    for i in range(2):
        for j in range(2):
            value = matrix[i][j]
            shade = int(245 - 100 * value / maximum)
            color = (shade, shade, shade)
            x = x0 + j * cell
            y = y0 + i * cell
            draw.rectangle(
                [x, y, x + cell, y + cell],
                fill=color, outline="black", width=2
            )
            draw.text(
                (x + 45, y + 45),
                f"{labels[i][j]}: {value}",
                fill="black"
            )

    draw.text((x0 + 35, 80), "FAKE", fill="black")
    draw.text((x0 + cell + 35, 80), "REAL", fill="black")
    draw.text((70, y0 + 65), "FAKE", fill="black")
    draw.text((70, y0 + cell + 65), "REAL", fill="black")

    image.save(path)

def draw_roc(path, y_true, scores, title):
    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)

    draw.text((20, 15), title, fill="black")
    left, top, width, height = 75, 55, 500, 340

    draw.line(
        [(left, top), (left, top + height), (left + width, top + height)],
        fill="black", width=2
    )

    draw.line(
        [(left, top + height), (left + width, top)],
        fill="gray", width=1
    )

    if len(set(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, scores)
        points = [
            (
                left + int(float(x) * width),
                top + height - int(float(y) * height)
            )
            for x, y in zip(fpr, tpr)
        ]
        if len(points) > 1:
            draw.line(points, fill="black", width=3)

    draw.text((left + 190, top + height + 35), "False positive rate", fill="black")
    draw.text((left, top + 5), "True positive rate", fill="black")
    image.save(path)

def save_predictions(path, ids, labels, scores, threshold):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "relative_path", "true_label", "real_probability",
            "predicted_label", "threshold"
        ])

        for video_id, label, score in zip(ids, labels, scores):
            prediction = 1 if score >= threshold else 0
            writer.writerow([
                video_id,
                CLASS_NAMES[int(label)],
                round(float(score), 8),
                CLASS_NAMES[prediction],
                threshold
            ])

def evaluate_modality(name, model, predict_function, val_rows, test_rows, **kwargs):
    log(f"\n[Evaluation] {name.upper()}")

    yv, sv, iv = predict_function(
        model, val_rows, "validation", **kwargs
    )
    yt, st, it = predict_function(
        model, test_rows, "test", **kwargs
    )

    if not (len(yv) == len(sv) == len(iv)) or not (len(yt) == len(st) == len(it)):
        raise RuntimeError(f"{name}: prediction labels, scores, and IDs have inconsistent lengths.")

    if len(yv) == 0 or len(yt) == 0:
        raise RuntimeError(f"{name}: validation or test predictions are empty.")

    if not np.isfinite(np.asarray(sv, dtype=float)).all():
        raise RuntimeError(f"{name}: validation scores contain NaN or infinity.")

    if not np.isfinite(np.asarray(st, dtype=float)).all():
        raise RuntimeError(f"{name}: test scores contain NaN or infinity.")

    if len(set(yv)) != 2:
        raise RuntimeError(
            f"{name}: validation split must contain both classes."
        )

    if len(set(yt)) != 2:
        raise RuntimeError(
            f"{name}: test split must contain both classes."
        )

    threshold_info = choose_threshold(yv, sv)
    threshold = threshold_info["threshold"]

    validation_default = calculate_metrics(yv, sv, 0.5)
    validation_tuned = calculate_metrics(yv, sv, threshold)

    test_default = calculate_metrics(yt, st, 0.5)
    test_tuned = calculate_metrics(yt, st, threshold)

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)

    save_predictions(
        folder / "validation_predictions.csv",
        iv, yv, sv, threshold
    )
    save_predictions(
        folder / "test_predictions.csv",
        it, yt, st, threshold
    )

    draw_confusion(
        folder / "test_confusion_matrix.png",
        test_tuned["confusion_matrix"],
        f"{name.upper()} Test Confusion Matrix"
    )

    draw_roc(
        folder / "test_roc_curve.png",
        yt, st, f"{name.upper()} Test ROC Curve"
    )

    result = {
        "modality": name,
        "validation_samples": len(yv),
        "test_samples": len(yt),
        "validation_threshold_selection": threshold_info,
        "validation_at_0_5": validation_default,
        "validation_at_selected_threshold": validation_tuned,
        "test_at_0_5": test_default,
        "test_at_validation_selected_threshold": test_tuned,
        "prediction_files": [
            "validation_predictions.csv",
            "test_predictions.csv"
        ],
        "charts": [
            "test_confusion_matrix.png",
            "test_roc_curve.png"
        ]
    }

    with (folder / "evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    check(
        f"{name} independent validation and test evaluation",
        True,
        f"Validation={len(yv)}, Test={len(yt)}, "
        f"Test ROC-AUC={test_default['roc_auc']}"
    )

    return result

def main():
    log("=" * 68)
    log("PHASE 16 - FULL INDEPENDENT MODEL EVALUATION")
    log("=" * 68)
    log("Project: " + str(ROOT))
    log("Device: " + str(DEVICE))
    log("Output: " + str(OUT))
    OUT.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

    import sklearn
    import torchvision

    check("Required ML libraries available", True,
          f"PyTorch={torch.__version__}; sklearn={sklearn.__version__}; "
          f"torchvision={torchvision.__version__}")

    records = load_manifest()
    split_audit, splits = audit_splits(records)

    val_rows = splits["validation"]
    test_rows = splits["test"]

    if not val_rows or not test_rows:
        raise RuntimeError("Validation or test split is empty.")

    missing_val = check_files(val_rows, "validation")
    missing_test = check_files(test_rows, "test")

    if missing_val or missing_test:
        raise RuntimeError(
            "Missing validation/test media files. See console output."
        )

    log("\n[2] LOADING EXACT TRAINING MODEL ARCHITECTURES")

    video_module = import_file(
        "phase12_video_module",
        ROOT / "phase12_video_train.py"
    )
    audio_module = import_file(
        "phase13_audio_module",
        ROOT / "phase13_audio_train.py"
    )
    image_module = import_file(
        "phase14_image_module",
        ROOT / "phase14_image_train.py"
    )

    video_model = load_checkpoint_model("video", video_module)
    audio_model = load_checkpoint_model("audio", audio_module)
    image_model = load_checkpoint_model("image", image_module)

    log("\n[3] INDEPENDENT VALIDATION AND TEST EVALUATION")

    RESULTS["video"] = evaluate_modality(
        "video", video_model, predict_video, val_rows, test_rows
    )

    RESULTS["audio"] = evaluate_modality(
        "audio", audio_model, predict_audio, val_rows, test_rows
    )

    RESULTS["image"] = evaluate_modality(
        "image", image_model, predict_image, val_rows, test_rows,
        transform=image_module.eval_transform
    )

    log("\n[4] VERIFYING CHECKPOINTS WERE NOT MODIFIED")

    hashes_after = {}
    unchanged = True

    for modality, old_hash in CHECKPOINT_HASHES_BEFORE.items():
        filename = {
            "video": "phase12_video_best.pt",
            "audio": "phase13_audio_best.pt",
            "image": "phase14_image_best.pt"
        }[modality]

        new_hash = sha256(CKPT / filename)
        hashes_after[modality] = new_hash

        same = old_hash == new_hash
        unchanged = unchanged and same
        check(f"{modality} checkpoint unchanged", same)

    check("All three modality evaluations generated",
          len(RESULTS) == 3)

    all_auc = all(
        RESULTS[m]["test_at_0_5"]["roc_auc"] is not None
        for m in ("video", "audio", "image")
    )

    check("ROC-AUC available for all test evaluations", all_auc)

    audit_ok = (
        split_audit["source_identity_separation_passed"]
        and split_audit["path_separation_passed"]
        and split_audit["artifact_path_separation_passed"]
    )

    evaluation_ok = (
        len(RESULTS) == 3
        and all_auc
        and unchanged
    )

    fully_completed = audit_ok and evaluation_ok

    final = {
        "phase": 16,
        "generated_at": datetime.now().isoformat(),
        "device": str(DEVICE),
        "manifest": str(MANIFEST),
        "total_manifest_records": len(records),
        "split_audit": split_audit,
        "model_evaluations": RESULTS,
        "checkpoint_sha256_before": CHECKPOINT_HASHES_BEFORE,
        "checkpoint_sha256_after": hashes_after,
        "checkpoints_unchanged": unchanged,
        "checks": CHECKS,
        "errors": ERRORS,
        "warnings": WARNINGS,
        "phase16_fully_completed": fully_completed,
        "completion_explanation": (
            "All required split-isolation and independent evaluation "
            "checks passed."
            if fully_completed else
            "Evaluation ran, but one or more required audit conditions "
            "remain unverified or failed. Review the checklist."
        )
    }

    with (OUT / "PHASE16_FINAL_REPORT.json").open("w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)

    with (OUT / "PHASE16_CHECKLIST.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "passed", "detail"]
        )
        writer.writeheader()
        writer.writerows(CHECKS)

    lines = [
        "# PHASE 16 - FINAL MODEL EVALUATION",
        "",
        f"Generated: {final['generated_at']}",
        f"Device: {DEVICE}",
        f"Manifest records: {len(records)}",
        "",
        "## Split audit",
        "",
        f"- Source identity separation: {split_audit['source_identity_separation_passed']}",
        f"- Relative path separation: {split_audit['path_separation_passed']}",
        f"- Artifact path separation: {split_audit['artifact_path_separation_passed']}",
        "",
        "## Model test results (threshold 0.5)",
        "",
        "| Model | Samples | Accuracy | Balanced accuracy | REAL precision | REAL recall | REAL F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]

    for modality, result in RESULTS.items():
        m = result["test_at_0_5"]
        lines.append(
            f"| {modality} | {m['samples']} | {m['accuracy']:.4f} | "
            f"{m['balanced_accuracy']:.4f} | {m['precision_real']:.4f} | "
            f"{m['recall_real']:.4f} | {m['f1_real']:.4f} | "
            f"{m['roc_auc']:.4f} |"
        )

    lines += [
        "",
        "## Validation-selected threshold results",
        "",
        "| Model | Threshold | Test accuracy | Test balanced accuracy | REAL recall | REAL F1 |",
        "|---|---:|---:|---:|---:|---:|"
    ]

    for modality, result in RESULTS.items():
        m = result["test_at_validation_selected_threshold"]
        t = result["validation_threshold_selection"]["threshold"]
        lines.append(
            f"| {modality} | {t:.2f} | {m['accuracy']:.4f} | "
            f"{m['balanced_accuracy']:.4f} | {m['recall_real']:.4f} | "
            f"{m['f1_real']:.4f} |"
        )

    lines += [
        "",
        "## Checkpoint integrity",
        "",
        f"- All checkpoints unchanged: {unchanged}",
        "",
        "## Completion",
        "",
        f"- Phase 16 fully completed: **{fully_completed}**",
        "",
        final["completion_explanation"],
        "",
        "## Important interpretation",
        "",
        "- Test metrics at threshold 0.5 are the primary unadjusted results.",
        "- The selected threshold was chosen using validation data only.",
        "- The validation-selected threshold results are reported separately.",
        "- Image results are aggregated from frame probabilities to video level.",
        "- ROC-AUC measures ranking performance, not threshold-specific accuracy.",
        "- This audit checks exact paths and source identities, not perceptual near-duplicates.",
        "- Results apply to this dataset split and do not prove generalization to other datasets.",
        ""
    ]

    (OUT / "PHASE16_FINAL_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    log("\n" + "=" * 68)
    log("PHASE 16 EVALUATION FINISHED")
    log("=" * 68)
    log("Output folder: " + str(OUT))
    log("Phase 16 fully completed: " + str(fully_completed))
    log("Final report: " + str(OUT / "PHASE16_FINAL_REPORT.md"))

    if not fully_completed:
        log("Some audit requirements need review. Do not proceed as if all checks passed.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("\nPHASE 16 FAILED: " + type(exc).__name__ + ": " + str(exc))
        traceback.print_exc()
        sys.exit(1)
