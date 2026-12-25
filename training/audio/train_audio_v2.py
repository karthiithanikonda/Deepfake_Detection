"""Train AudioNet again, without the clues that are not about the voice.

FakeAVCeleb fakes start with near silence, so the first model learned the silence. Here every clip loses
its start, each pass uses a random piece of random length (so length is no clue), and loudness, bandwidth
and noise are varied. A sound that also occurs in validation or test is not used for training.

    python -m training.audio.train_audio_v2 --manifest data/processed/phase9/processed_manifest.jsonl

The old checkpoint is not touched. The new one is written to models/checkpoints/audio_v2_best.pt.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from backend.services import pipeline
from preprocessing import media
from backend.services.inference import CHECKPOINTS, SAMPLE_RATE, MediaValidationError
from training.audio.phase13_audio_train import AudioNet

FAKE, REAL = 0, 1


def read(path: str) -> np.ndarray:
    _, samples = wavfile.read(path)
    return media.strip_lead(samples.astype(np.float32) / 32768.0)[0]


def unique_sounds(manifest: Path) -> dict[str, list[tuple[str, int]]]:
    """One entry for each different sound: {split: [(path, label)]}."""
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    out, seen = {}, set()
    for split in ("test", "validation", "train"):  # evaluation splits first, so training loses the shared ones
        out[split] = []
        for row in rows:
            if row["split"] != split:
                continue
            key = row.get("audio_hash") or hashlib.sha256(Path(row["audio_wav"]).read_bytes()).hexdigest()
            if key not in seen:
                seen.add(key)
                out[split].append((row["audio_wav"], FAKE if row["audio_label"].upper() == "FAKE" else REAL))
    return out


def vary(samples: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shortest = int(1.5 * SAMPLE_RATE)
    if samples.size > shortest:
        size = int(rng.integers(shortest, min(samples.size, 6 * SAMPLE_RATE) + 1))
        start = int(rng.integers(0, samples.size - size + 1))
        samples = samples[start:start + size]
    if rng.random() < 0.5:
        cut = rng.uniform(3000, 7800)
        samples = sosfilt(butter(4, cut, fs=SAMPLE_RATE, output="sos"), samples).astype(np.float32)
    if rng.random() < 0.5:
        level = np.sqrt(np.mean(samples ** 2)) * 10 ** (-rng.uniform(20, 45) / 20)
        samples = samples + rng.normal(0, level, samples.size).astype(np.float32)
    if rng.random() < 0.3:
        silence = np.zeros(int(rng.uniform(0, 0.4) * SAMPLE_RATE), np.float32)
        samples = np.concatenate([silence, samples] if rng.random() < 0.5 else [samples, silence])
    peak = max(float(np.abs(samples).max()), 1e-6)
    return samples * min(10 ** (rng.uniform(-12, 6) / 20), 0.99 / peak)


class Sounds(Dataset):
    def __init__(self, items: list[tuple[str, int]], training: bool):
        self.items, self.training = items, training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        samples = read(path)
        if self.training:
            rng = np.random.default_rng()
            for _ in range(5):  # a random piece can fall into a pause, so try another one
                try:
                    return pipeline._audio_net_input(vary(samples, rng))[0], label
                except MediaValidationError:
                    continue
        return pipeline._audio_net_input(samples)[0], label


def scores(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    margins, labels = [], []
    with torch.inference_mode():
        for batch, label in loader:
            output = model(batch)
            margins.append((output[:, FAKE] - output[:, REAL]).numpy())
            labels.append(label.numpy())
    return np.concatenate(margins), (np.concatenate(labels) == FAKE).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--minutes", type=float, default=240, help="stop after this time")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only this many sounds, for a quick try")
    parser.add_argument("--out", type=Path, default=CHECKPOINTS / "audio_v2_best.pt")
    args = parser.parse_args()
    torch.manual_seed(42)

    sounds = unique_sounds(args.manifest)
    sounds["train"] = [s for s in sounds["train"] if read(s[0]).size > SAMPLE_RATE][:args.limit]
    sounds["validation"] = [s for s in sounds["validation"] if read(s[0]).size > SAMPLE_RATE][:args.limit]
    labels = torch.tensor([label for _, label in sounds["train"]])
    counts = torch.bincount(labels, minlength=2)
    print("Unique sounds:", {k: len(v) for k, v in sounds.items()}, "training fake/real:", counts.tolist(), flush=True)
    sampler = torch.utils.data.WeightedRandomSampler((1.0 / counts)[labels], len(labels))
    train = DataLoader(Sounds(sounds["train"], True), 32, sampler=sampler, num_workers=args.workers)
    validation = DataLoader(Sounds(sounds["validation"], False), 32, num_workers=args.workers)

    model = AudioNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=args.epochs * len(train))
    best, started = 0.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch, label in train:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), label, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(label)
        margins, truth = scores(model, validation)
        auc = roc_auc_score(truth, margins)
        print(f"epoch {epoch} loss {total / len(labels):.4f} validation AUC {auc:.4f} balanced accuracy "
              f"{balanced_accuracy_score(truth, margins > 0):.4f} minutes {(time.time() - started) / 60:.1f}", flush=True)
        if auc > best:
            best = auc
            torch.save({"phase": "audio_v2", "model_name": "AudioNet", "class_mapping": {"FAKE": 0, "REAL": 1},
                        "input_shape": [1, 224, 224], "epoch": epoch, "model_state_dict": model.state_dict(),
                        "best_validation_auc": auc}, args.out)
        if (time.time() - started) / 60 > args.minutes:
            print("Time limit reached", flush=True)
            break
    print("Best validation AUC", round(best, 4), "saved to", args.out)


if __name__ == "__main__":
    main()
