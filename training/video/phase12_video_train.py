#!/usr/bin/env python
"""
PHASE 12 - Video Deepfake Model Training
Uses the validated Phase 9 manifest and reusable Phase 11 dataset module.
Run from the project root on Windows or Linux.

This phase trains VIDEO classification only (FAKE=0, REAL=1).
Audio training and multimodal fusion are separate later phases.
"""

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "phase9" / "processed_manifest.jsonl"
DATASET_MODULE = ROOT / "training" / "video" / "phase11_dataset.py"
OUT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "backend" / "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_class():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Processed manifest not found: {MANIFEST}")
    if not DATASET_MODULE.is_file():
        raise FileNotFoundError(f"Phase 11 dataset module not found: {DATASET_MODULE}")

    spec = importlib.util.spec_from_file_location("phase11_dataset", DATASET_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "FakeAVCelebDataset"):
        raise RuntimeError("FakeAVCelebDataset class is missing from the Phase 11 module.")
    return module.FakeAVCelebDataset


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_ch),
            )
        )
        self.pool = nn.MaxPool2d(2) if stride == 1 else nn.Identity()

    def forward(self, x):
        x = self.block(x) + self.skip(x)
        return self.pool(x)


class VideoDeepfakeNet(nn.Module):
    """
    Shared frame encoder + temporal mean pooling + binary classifier.
    Input: [batch, frames, 3, 224, 224]
    Output: logits [batch, 2], with class 0=FAKE and class 1=REAL.
    """
    def __init__(self, dropout=0.35):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, stride=2),   # 112 -> 56
            ConvBlock(32, 64),            # 56 -> 28
            ConvBlock(64, 128),           # 28 -> 14
            ConvBlock(128, 192),          # 14 -> 7
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, video):
        if video.ndim != 5:
            raise ValueError(f"Expected video tensor [B,T,C,H,W], got {tuple(video.shape)}")
        batch, frames, channels, height, width = video.shape
        x = video.reshape(batch * frames, channels, height, width)
        features = self.encoder(x)
        features = features.reshape(batch, frames, -1).mean(dim=1)
        return self.classifier(features)


def calculate_metrics(y_true, y_pred):
    # Positive class is REAL (1); FAKE is class 0.
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)

    total = max(1, len(y_true))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    specificity = tn / max(1, tn + fp)
    balanced_accuracy = (recall + specificity) / 2

    return {
        "accuracy": accuracy,
        "precision_real": precision,
        "recall_real": recall,
        "f1_real": f1,
        "specificity_fake": specificity,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "samples": len(y_true),
    }


def run_epoch(model, loader, criterion, optimizer, device, scaler, training):
    model.train(training)
    total_loss = 0.0
    total_seen = 0
    all_targets, all_predictions = [], []

    for batch in loader:
        videos = batch["video"].to(device, non_blocking=True)
        targets = batch["video_label"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(videos)
                loss = criterion(logits, targets)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

        batch_size = targets.size(0)
        total_loss += float(loss.detach().item()) * batch_size
        total_seen += batch_size
        predictions = logits.detach().argmax(dim=1)
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    metrics = calculate_metrics(all_targets, all_predictions)
    metrics["loss"] = total_loss / max(1, total_seen)
    return metrics


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Phase 12 video model training")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from phase12_video_last.pt if it exists")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs and batch-size must be >=1; num-workers must be >=0")

    set_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch installation cannot access a GPU.")
    device = torch.device(
        "cuda" if (args.device == "cuda" or
                   (args.device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )

    print("=" * 64)
    print("PHASE 12 - VIDEO DEEPFAKE MODEL TRAINING")
    print("=" * 64)
    print(f"Project: {ROOT}")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CPU training selected. Full-dataset training may take a long time.")

    DatasetClass = load_dataset_class()
    train_ds = DatasetClass(MANIFEST, "train")
    val_ds = DatasetClass(MANIFEST, "validation")
    test_ds = DatasetClass(MANIFEST, "test")

    train_labels = [int(r["video_label"].strip().upper() == "REAL") for r in train_ds.records]
    counts = Counter(train_labels)
    if len(counts) != 2:
        raise RuntimeError(f"Training split must contain both classes; found {dict(counts)}")

    # Balanced sampling for the imbalanced video labels. Validation/test remain natural.
    sample_weights = [1.0 / counts[label] for label in train_labels]
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_options["persistent_workers"] = True

    train_loader = DataLoader(train_ds, sampler=sampler, **loader_options)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_options)

    print(f"Train records: {len(train_ds):,} (FAKE={counts[0]:,}, REAL={counts[1]:,})")
    print(f"Validation records: {len(val_ds):,}")
    print(f"Test records: {len(test_ds):,}")
    print(f"Batch size: {args.batch_size}; epochs: {args.epochs}")
    print("Starting training...")

    model = VideoDeepfakeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    start_epoch = 1
    history = []

    best_path = OUT_DIR / "phase12_video_best.pt"
    last_path = OUT_DIR / "phase12_video_last.pt"
    history_path = RESULTS_DIR / "phase12_video_training_history.json"
    report_path = RESULTS_DIR / "phase12_video_training_report.json"

    if args.resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_f1 = float(checkpoint.get("best_validation_f1", -1.0))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        history = checkpoint.get("history", [])
        print(f"Resuming from epoch {start_epoch}")

    training_started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device, scaler, training=True
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, optimizer, device, scaler, training=False
        )
        scheduler.step(val_metrics["f1_real"])

        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": val_metrics,
            "epoch_seconds": time.time() - epoch_started,
        }
        history.append(row)
        save_json(history_path, history)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss={train_metrics['loss']:.4f}, "
            f"train F1={train_metrics['f1_real']:.4f} | "
            f"val loss={val_metrics['loss']:.4f}, "
            f"val F1={val_metrics['f1_real']:.4f}, "
            f"val balanced acc={val_metrics['balanced_accuracy']:.4f} | "
            f"{row['epoch_seconds']/60:.1f} min"
        )

        checkpoint_data = {
            "phase": 12,
            "model_name": "VideoDeepfakeNet",
            "class_mapping": {"FAKE": 0, "REAL": 1},
            "input_shape": [4, 3, 224, 224],
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_f1": max(best_f1, val_metrics["f1_real"]),
            "best_epoch": best_epoch,
            "history": history,
            "args": vars(args),
        }
        torch.save(checkpoint_data, last_path)

        if val_metrics["f1_real"] > best_f1:
            best_f1 = val_metrics["f1_real"]
            best_epoch = epoch
            no_improve = 0
            checkpoint_data["best_validation_f1"] = best_f1
            checkpoint_data["best_epoch"] = best_epoch
            torch.save(checkpoint_data, best_path)
            print(f"  Saved new best checkpoint: {best_path}")
        else:
            no_improve += 1

        if no_improve >= args.patience:
            print(f"Early stopping: validation F1 did not improve for {args.patience} epochs.")
            break

    if not best_path.is_file():
        raise RuntimeError("Training ended without creating a best checkpoint.")

    # Final test evaluation uses the best validation checkpoint, never the last epoch by default.
    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = run_epoch(
        model, test_loader, criterion, optimizer, device, scaler, training=False
    )

    total_seconds = time.time() - training_started
    report = {
        "phase": 12,
        "status": "PASS",
        "task": "video_deepfake_classification",
        "model": "VideoDeepfakeNet",
        "class_mapping": {"FAKE": 0, "REAL": 1},
        "device": str(device),
        "pytorch_version": torch.__version__,
        "dataset": {
            "train": len(train_ds),
            "validation": len(val_ds),
            "test": len(test_ds),
            "train_class_counts": {"FAKE": counts[0], "REAL": counts[1]},
        },
        "training": {
            "requested_epochs": args.epochs,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_f1_real": best_f1,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "early_stopping_patience": args.patience,
            "elapsed_seconds": total_seconds,
        },
        "test_metrics": test_metrics,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history_file": str(history_path),
        "note": "This is video-only training. Audio and multimodal fusion are not trained in Phase 12.",
    }
    save_json(report_path, report)

    print("\n" + "=" * 64)
    print("PHASE 12 TRAINING COMPLETE")
    print("=" * 64)
    print(f"Best epoch: {best_epoch}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test precision (REAL): {test_metrics['precision_real']:.4f}")
    print(f"Test recall (REAL): {test_metrics['recall_real']:.4f}")
    print(f"Test F1 (REAL): {test_metrics['f1_real']:.4f}")
    print(f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {test_metrics['confusion_matrix']}")
    print(f"Best model: {best_path}")
    print(f"Report: {report_path}")
    print("STATUS: PASS")
    print("Note: Audio model and multimodal fusion are still pending.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. If a checkpoint was saved, resume with --resume.")
        raise
    except Exception as exc:
        print(f"\nPHASE 12 FAILED: {type(exc).__name__}: {exc}")
        raise
