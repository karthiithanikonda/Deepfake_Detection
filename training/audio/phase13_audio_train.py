import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "phase9" / "processed_manifest.jsonl"
CHECKPOINTS = ROOT / "models" / "checkpoints"
RESULTS = ROOT / "backend" / "results"

SEED = 42
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.0003
PATIENCE = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def label_id(value):
    value = str(value).strip().upper()
    if value == "FAKE":
        return 0
    if value == "REAL":
        return 1
    raise ValueError("Unknown audio label: " + value)

class AudioDataset(Dataset):
    def __init__(self, split):
        self.records = []

        if not MANIFEST.exists():
            raise FileNotFoundError(MANIFEST)

        with MANIFEST.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") == split:
                    path = Path(row["spectrogram"])
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    self.records.append(row)

        if not self.records:
            raise RuntimeError("No records for split: " + split)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        with Image.open(row["spectrogram"]) as image:
            image = image.convert("L").resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(array).unsqueeze(0).contiguous()

        return (
            tensor,
            torch.tensor(label_id(row["audio_label"]), dtype=torch.long)
        )

class AudioNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def metrics(targets, predictions):
    tn = sum(a == 0 and b == 0 for a, b in zip(targets, predictions))
    fp = sum(a == 0 and b == 1 for a, b in zip(targets, predictions))
    fn = sum(a == 1 and b == 0 for a, b in zip(targets, predictions))
    tp = sum(a == 1 and b == 1 for a, b in zip(targets, predictions))

    accuracy = (tn + tp) / max(1, len(targets))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    return {
        "accuracy": accuracy,
        "precision_real": precision,
        "recall_real": recall,
        "f1_real": f1,
        "specificity_fake": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "samples": len(targets)
    }

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)

    total_loss = 0.0
    total = 0
    targets_all = []
    predictions_all = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=2.0
                )
                optimizer.step()

        count = labels.size(0)
        total_loss += loss.item() * count
        total += count

        predictions = logits.detach().argmax(dim=1)

        targets_all.extend(labels.cpu().tolist())
        predictions_all.extend(predictions.cpu().tolist())

    result = metrics(targets_all, predictions_all)
    result["loss"] = total_loss / max(1, total)

    return result

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)

    temporary.replace(path)

def main():
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("PHASE 13 - AUDIO DEEPFAKE MODEL TRAINING")
    print("=" * 60)
    print("Device:", device)
    print("PyTorch:", torch.__version__)

    train_ds = AudioDataset("train")
    val_ds = AudioDataset("validation")
    test_ds = AudioDataset("test")

    labels = [
        label_id(row["audio_label"])
        for row in train_ds.records
    ]

    counts = Counter(labels)

    if len(counts) != 2:
        raise RuntimeError("Both FAKE and REAL audio classes are required.")

    weights = [1.0 / counts[label] for label in labels]

    sampler = WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Train:", len(train_ds))
    print("Validation:", len(val_ds))
    print("Test:", len(test_ds))
    print("Audio classes:", dict(counts))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Starting audio training...")

    model = AudioNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    best_path = CHECKPOINTS / "phase13_audio_best.pt"
    last_path = CHECKPOINTS / "phase13_audio_last.pt"
    history_path = RESULTS / "phase13_audio_history.json"
    report_path = RESULTS / "phase13_audio_report.json"

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_started = time.time()

        train_result = run_epoch(
            model, train_loader, criterion, optimizer, device, True
        )

        val_result = run_epoch(
            model, val_loader, criterion, optimizer, device, False
        )

        scheduler.step(val_result["f1_real"])

        history.append({
            "epoch": epoch,
            "train": train_result,
            "validation": val_result,
            "learning_rate": optimizer.param_groups[0]["lr"]
        })

        save_json(history_path, history)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train loss={train_result['loss']:.4f} | "
            f"Train F1={train_result['f1_real']:.4f} | "
            f"Val loss={val_result['loss']:.4f} | "
            f"Val F1={val_result['f1_real']:.4f} | "
            f"Time={(time.time()-epoch_started)/60:.1f} min",
            flush=True
        )

        improved = val_result["f1_real"] > best_f1

        if improved:
            best_f1 = val_result["f1_real"]
            best_epoch = epoch
            no_improve = 0

            torch.save({
                "phase": 13,
                "model_name": "AudioNet",
                "class_mapping": {"FAKE": 0, "REAL": 1},
                "input_shape": [1, 224, 224],
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_f1": best_f1
            }, best_path)

            print("Saved best audio checkpoint:", best_path, flush=True)

        else:
            no_improve += 1

        torch.save({
            "phase": 13,
            "model_name": "AudioNet",
            "class_mapping": {"FAKE": 0, "REAL": 1},
            "input_shape": [1, 224, 224],
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history
        }, last_path)

        if no_improve >= PATIENCE:
            print("Early stopping triggered.", flush=True)
            break

    if not best_path.exists():
        raise RuntimeError("Best audio checkpoint was not created.")

    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_result = run_epoch(
        model, test_loader, criterion, optimizer, device, False
    )

    report = {
        "phase": 13,
        "status": "PASS",
        "task": "audio_deepfake_classification",
        "model": "AudioNet",
        "class_mapping": {"FAKE": 0, "REAL": 1},
        "device": str(device),
        "dataset": {
            "train": len(train_ds),
            "validation": len(val_ds),
            "test": len(test_ds),
            "training_class_counts": {
                "FAKE": counts[0],
                "REAL": counts[1]
            }
        },
        "training": {
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_f1_real": best_f1,
            "elapsed_seconds": time.time() - started
        },
        "test_metrics": test_result,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path)
    }

    save_json(report_path, report)

    print("\n" + "=" * 60)
    print("PHASE 13 AUDIO TRAINING COMPLETE")
    print("=" * 60)
    print("Best epoch:", best_epoch)
    print("Test accuracy:", round(test_result["accuracy"], 4))
    print("Test precision:", round(test_result["precision_real"], 4))
    print("Test recall:", round(test_result["recall_real"], 4))
    print("Test F1:", round(test_result["f1_real"], 4))
    print("Confusion matrix:", test_result["confusion_matrix"])
    print("Checkpoint:", best_path)
    print("Report:", report_path)
    print("STATUS: PASS")

if __name__ == "__main__":
    main()
