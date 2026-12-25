import os
import json
import random
import time
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models

# ============================================================
# PHASE 14 - IMAGE DEEPFAKE TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/phase9/processed_manifest.jsonl"

CHECKPOINT_DIR = ROOT / "models/checkpoints"
RESULTS_DIR = ROOT / "backend/results"

BEST_PATH = CHECKPOINT_DIR / "phase14_image_best.pt"
LAST_PATH = CHECKPOINT_DIR / "phase14_image_last.pt"
REPORT_PATH = RESULTS_DIR / "phase14_image_training_report.json"
HISTORY_PATH = RESULTS_DIR / "phase14_image_history.json"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 100
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
SEED = 42

# Set True to continue from phase14_image_last.pt if it exists.
RESUME = True

CLASS_MAPPING = {"FAKE": 0, "REAL": 1}
MEAN = [0.4489, 0.3352, 0.3106]
STD = [0.2380, 0.1965, 0.1962]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPU settings for this laptop.
if DEVICE.type == "cpu":
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATA TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

# ============================================================
# DATASET
# ============================================================

def read_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest missing: {MANIFEST}")

    result = []

    with MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)

                split = row.get("split")
                label = str(row.get("video_label", "")).upper().strip()

                if split not in ("train", "validation", "test"):
                    raise ValueError(f"Invalid split: {split}")

                if label not in CLASS_MAPPING:
                    raise ValueError(f"Invalid image label: {label}")

                if not row.get("relative_path"):
                    raise ValueError("A manifest record has no relative_path.")

                if not row.get("frames"):
                    raise ValueError(
                        f"No frames for {row['relative_path']}"
                    )

                for frame_path in row["frames"]:
                    if not Path(frame_path).is_file():
                        raise FileNotFoundError(frame_path)

                result.append(row)

    return result


class ImageFrameDataset(Dataset):
    def __init__(self, records, split, transform):
        self.items = []
        self.transform = transform

        for row in records:
            if row["split"] != split:
                continue

            label = CLASS_MAPPING[
                str(row["video_label"]).upper().strip()
            ]

            for frame_path in row["frames"]:
                self.items.append({
                    "path": frame_path,
                    "label": label,
                    "video_id": row["relative_path"]
                })

        if not self.items:
            raise RuntimeError(f"No image frames in {split} split.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]

        try:
            with Image.open(item["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                tensor = self.transform(image)

        except Exception as exc:
            raise RuntimeError(
                f"Cannot load image: {item['path']}"
            ) from exc

        return (
            tensor,
            item["label"],
            item["video_id"]
        )

# ============================================================
# MODEL
# ============================================================

def build_model():
    # No pretrained download required.
    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        2
    )

    return model

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    tn = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 0 and b == 0
    )

    fp = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 0 and b == 1
    )

    fn = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 1 and b == 0
    )

    tp = sum(
        1 for a, b in zip(y_true, y_pred)
        if a == 1 and b == 1
    )

    total = max(1, len(y_true))

    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    f1 = (
        2 * precision * recall /
        max(1e-12, precision + recall)
    )

    recall_fake = tn / max(1, tn + fp)

    balanced_accuracy = (
        recall_fake + recall
    ) / 2

    return {
        "accuracy": accuracy,
        "precision_real": precision,
        "recall_real": recall,
        "f1_real": f1,
        "recall_fake": recall_fake,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "samples": len(y_true)
    }

# ============================================================
# EVALUATION - VIDEO LEVEL
# ============================================================

def evaluate(model, loader, criterion):
    model.eval()

    video_probabilities = defaultdict(list)
    video_labels = {}
    total_loss = 0.0
    total_images = 0

    with torch.inference_mode():
        for images, labels, video_ids in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)

            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)

            probabilities = probabilities.cpu().numpy()
            labels = labels.cpu().numpy()

            for i, video_id in enumerate(video_ids):
                video_probabilities[video_id].append(
                    probabilities[i]
                )

                current_label = int(labels[i])

                if video_id in video_labels:
                    if video_labels[video_id] != current_label:
                        raise ValueError(
                            f"Inconsistent labels for {video_id}"
                        )
                else:
                    video_labels[video_id] = current_label

    y_true = []
    y_pred = []

    for video_id, probabilities in video_probabilities.items():
        average_probability = np.mean(
            probabilities,
            axis=0
        )

        y_true.append(video_labels[video_id])
        y_pred.append(int(np.argmax(average_probability)))

    metrics = calculate_metrics(y_true, y_pred)

    metrics["average_frame_loss"] = (
        total_loss / max(1, total_images)
    )

    metrics["videos"] = len(y_true)
    metrics["frames"] = total_images

    return metrics

# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, epoch):
    model.train()

    total_loss = 0.0
    total_images = 0
    correct = 0

    start = time.time()

    for batch_index, (images, labels, _) in enumerate(loader, start=1):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss detected.")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_images += images.size(0)

        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        if batch_index % 100 == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {batch_index}/{len(loader)} | "
                f"Loss {loss.item():.4f}"
            )

    return {
        "loss": total_loss / max(1, total_images),
        "accuracy": correct / max(1, total_images),
        "seconds": time.time() - start
    }

# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("PHASE 14 - IMAGE DEEPFAKE MODEL TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)
    print("PyTorch:", torch.__version__)
    print("Architecture: MobileNetV3-Small")
    print("Image size:", IMAGE_SIZE)
    print("Class mapping:", CLASS_MAPPING)
    print("Resume enabled:", RESUME)

    records = read_manifest()

    train_ds = ImageFrameDataset(
        records, "train", train_transform
    )

    val_ds = ImageFrameDataset(
        records, "validation", eval_transform
    )

    test_ds = ImageFrameDataset(
        records, "test", eval_transform
    )

    train_labels = [
        item["label"] for item in train_ds.items
    ]

    counts = Counter(train_labels)

    if set(counts.keys()) != {0, 1}:
        raise RuntimeError(
            f"Both classes required. Found: {dict(counts)}"
        )

    # Balanced sampling compensates for the REAL/FAKE imbalance.
    sample_weights = [
        1.0 / counts[label]
        for label in train_labels
    ]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": DEVICE.type == "cuda"
    }

    train_loader = DataLoader(
        train_ds,
        sampler=sampler,
        **loader_options
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        **loader_options
    )

    print("\nDATASET SUMMARY")
    print("-" * 50)
    print(f"Train frames: {len(train_ds):,}")
    print(f"Train FAKE: {counts[0]:,}")
    print(f"Train REAL: {counts[1]:,}")
    print(f"Validation frames: {len(val_ds):,}")
    print(f"Test frames: {len(test_ds):,}")

    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    history = []
    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    no_improve = 0

    # Resume safely from this phase's own checkpoint only.
    if RESUME and LAST_PATH.is_file():
        print("\nResuming Phase 14 image training...")

        checkpoint = torch.load(
            LAST_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        if checkpoint.get("model_name") != "MobileNetV3SmallImage":
            raise RuntimeError("Checkpoint architecture mismatch.")

        if checkpoint.get("class_mapping") != CLASS_MAPPING:
            raise RuntimeError("Checkpoint class mapping mismatch.")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        history = checkpoint.get("history", [])
        best_score = checkpoint.get("best_score", -1.0)
        best_epoch = checkpoint.get("best_epoch", 0)
        no_improve = checkpoint.get("no_improve", 0)

        start_epoch = checkpoint["epoch"] + 1

        print("Resumed after epoch:", start_epoch - 1)

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(start_epoch, EPOCHS + 1):
        print("\n" + "=" * 65)
        print(f"IMAGE TRAINING EPOCH {epoch}/{EPOCHS}")
        print("=" * 65)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        # Select the best checkpoint using video-level
        # balanced accuracy, not frame-level accuracy.
        score = val_metrics["balanced_accuracy"]

        scheduler.step(score)

        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation_video_level": val_metrics
        }

        history.append(row)

        print("\nEPOCH RESULTS")
        print("-" * 50)
        print(f"Train loss: {train_metrics['loss']:.4f}")
        print(f"Train frame accuracy: {train_metrics['accuracy']:.4f}")
        print(f"Validation video accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation REAL precision: {val_metrics['precision_real']:.4f}")
        print(f"Validation REAL recall: {val_metrics['recall_real']:.4f}")
        print(f"Validation REAL F1: {val_metrics['f1_real']:.4f}")
        print(f"Validation balanced accuracy: {score:.4f}")
        print(f"Epoch time: {train_metrics['seconds']/60:.1f} minutes")

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0

            best_checkpoint = {
                "phase": 14,
                "model_name": "MobileNetV3SmallImage",
                "class_mapping": CLASS_MAPPING,
                "input_shape": [3, 224, 224],
                "mean": MEAN,
                "std": STD,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "model_state_dict": model.state_dict()
            }

            torch.save(best_checkpoint, BEST_PATH)
            print("[SAVED] New best image model.")

        else:
            no_improve += 1

        last_checkpoint = {
            "phase": 14,
            "model_name": "MobileNetV3SmallImage",
            "class_mapping": CLASS_MAPPING,
            "input_shape": [3, 224, 224],
            "mean": MEAN,
            "std": STD,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "no_improve": no_improve,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history
        }

        torch.save(last_checkpoint, LAST_PATH)

        with HISTORY_PATH.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print("[SAVED] Latest training checkpoint.")

        if no_improve >= PATIENCE:
            print("\nEarly stopping activated.")
            break

    # ========================================================
    # FINAL TEST - LOAD BEST CHECKPOINT
    # ========================================================

    if not BEST_PATH.is_file():
        raise RuntimeError("Best image checkpoint was not created.")

    print("\nLoading best image model for final test...")

    best_checkpoint = torch.load(
        BEST_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    test_metrics = evaluate(
        model,
        test_loader,
        criterion
    )

    report = {
        "phase": 14,
        "status": "PASS",
        "task": "image_deepfake_classification",
        "model": "MobileNetV3-Small",
        "class_mapping": CLASS_MAPPING,
        "input_shape": [3, 224, 224],
        "device": str(DEVICE),
        "pytorch_version": torch.__version__,
        "dataset": {
            "train_frames": len(train_ds),
            "validation_frames": len(val_ds),
            "test_frames": len(test_ds),
            "train_class_counts": {
                "FAKE": counts[0],
                "REAL": counts[1]
            }
        },
        "training": {
            "requested_epochs": EPOCHS,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_balanced_accuracy": best_score,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "early_stopping_patience": PATIENCE
        },
        "test_video_level_metrics": test_metrics,
        "checkpoint": str(BEST_PATH)
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print("PHASE 14 - IMAGE TRAINING COMPLETED")
    print("=" * 65)

    print("Best epoch:", best_epoch)
    print(f"Test video accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test REAL precision: {test_metrics['precision_real']:.4f}")
    print(f"Test REAL recall: {test_metrics['recall_real']:.4f}")
    print(f"Test REAL F1: {test_metrics['f1_real']:.4f}")
    print(f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print("Video-level confusion matrix:", test_metrics["confusion_matrix"])

    print("\nBest checkpoint:", BEST_PATH)
    print("Last checkpoint:", LAST_PATH)
    print("Training report:", REPORT_PATH)
    print("History:", HISTORY_PATH)
    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()

