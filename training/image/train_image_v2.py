"""Train the frame model again, with real and fake faces prepared in exactly the same way.

The first model wrongly flags many real clips. Here both classes go through the same steps the app uses
(preprocessing in media.py), each batch holds as many real as fake faces, and faces are recompressed, reframed and
recoloured at random, so that picture quality alone is less of a clue.

    python -m training.image.train_image_v2 --root DATASET_FOLDER --train training_clips.txt --validation validation_clips.txt

The lists hold one clip per line, relative to the dataset folder. The clips must come from the matching split.
The old checkpoint is only read as the starting point. The new one is models/checkpoints/image_v2_best.pt.
"""
import argparse
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from preprocessing import media
from backend.services.inference import CHECKPOINTS, MEAN, SIZE, STD, _tensor_rgb
from training.image.phase14_image_train import build_model

FAKE, REAL = 0, 1
FACES_PER_REAL, FACES_PER_FAKE = 16, 4  # there are far fewer real clips


def label_of(clip: str) -> int:
    return FAKE if clip.startswith("FakeVideo") else REAL


def training_faces(job: tuple[Path, str, Path]) -> str:
    """Save faces from evenly spread moments of one clip."""
    root, clip, cache = job
    target = cache / (clip.replace("/", "__") + ".npy")
    if target.is_file():
        return "ok"
    try:
        info = media.probe(root / clip)
        raw = subprocess.run([media.ffmpeg_path(), "-nostdin", "-loglevel", "error", "-i", str(root / clip), "-map",
                              "0:v:0", "-t", "20", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=False)
        frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, info.height, info.width, 3)
        count = FACES_PER_REAL if label_of(clip) == REAL else FACES_PER_FAKE
        faces = []
        for index in np.unique(np.linspace(0, len(frames) - 1, count + 2)[1:-1].astype(int)):
            found = media.detect_face(frames[index])
            if found:
                faces.append(media.crop_face(frames[index], found[0]))
    except (media.MediaValidationError, ValueError) as error:
        return f"{clip}: {error}"
    if faces:
        np.save(target, np.stack(faces))
    return "ok" if faces else f"{clip}: no face"


def validation_faces(job: tuple[Path, str]) -> tuple[int, np.ndarray]:
    """The same faces the app would score."""
    root, clip = job
    path = root / clip
    windows = media.face_windows(path, media.probe(path).duration)
    faces = [f.crop for window in windows for f in window if f.crop is not None]
    return label_of(clip), np.stack(faces) if faces else np.empty((0, 160, 160, 3), np.uint8)


def vary(face: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild changes only: stronger blur and compression also hid the traces of the fakes and scored worse."""
    if rng.random() < 0.5:
        face = face[:, ::-1]
    if rng.random() < 0.5:  # a slightly different framing
        side = int(rng.integers(146, 161))
        top, left = rng.integers(0, 161 - side, 2)
        face = cv2.resize(face[top:top + side, left:left + side], (160, 160), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        change = face.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
        face = np.clip(change * rng.uniform(0.96, 1.04, 3), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        _, data = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
        face = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(face)


class Faces(Dataset):
    """One random face from a random clip, real and fake in turn."""

    def __init__(self, files: list[Path], size: int):
        self.clips = {label: [np.load(f) for f in files if label_of(f.name) == label] for label in (FAKE, REAL)}
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        rng, label = np.random.default_rng(), index % 2
        clip = self.clips[label][rng.integers(len(self.clips[label]))]
        return _tensor_rgb(vary(clip[rng.integers(len(clip))], rng)), label


def clip_scores(model: torch.nn.Module, clips: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """FAKE minus REAL score of each clip, averaged over its faces as in the app."""
    model.eval()
    margins = []
    with torch.inference_mode():
        for _, faces in clips:
            output = model(torch.stack([_tensor_rgb(face) for face in faces]))
            margins.append(float((output[:, FAKE] - output[:, REAL]).mean()))
    return np.array(margins), np.array([label == FAKE for label, _ in clips]).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, help="when the validation clips are in another folder")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/faces_v2"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rate", type=float, default=4e-4)
    parser.add_argument("--faces-per-epoch", type=int, default=9600)
    parser.add_argument("--minutes", type=float, default=240, help="stop after this time")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true", help="only cut out the faces")
    parser.add_argument("--out", type=Path, default=CHECKPOINTS / "image_v2_best.pt")
    args = parser.parse_args()
    torch.manual_seed(42)

    train_clips, validation_clips = ([line.strip() for line in p.read_text(encoding="utf-8").splitlines()
                                      if line.strip()] for p in (args.train, args.validation))
    if set(train_clips) & set(validation_clips):
        raise SystemExit("The training and validation lists share clips.")
    args.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max(1, args.workers)) as pool:
        notes = [n for n in pool.map(training_faces, [(args.root, c, args.cache) for c in train_clips], chunksize=16)
                 if n != "ok"]
        print(f"Faces ready for {len(train_clips) - len(notes)} of {len(train_clips)} training clips.", *notes[:20],
              sep="\n", flush=True)
        if args.prepare_only:
            return
        jobs = [(args.validation_root or args.root, c) for c in validation_clips]
        validation = [item for item in pool.map(validation_faces, jobs, chunksize=8) if len(item[1])]

    files = [f for f in (args.cache / (c.replace("/", "__") + ".npy") for c in train_clips) if f.is_file()]
    loader = DataLoader(Faces(files, args.faces_per_epoch), 48, shuffle=True, num_workers=args.workers)
    model = build_model()
    start = torch.load(CHECKPOINTS / "phase14_image_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(start["model_state_dict"])
    margins, truth = clip_scores(model, validation)
    print(f"First model: validation AUC {roc_auc_score(truth, margins):.4f} on {len(truth)} clips", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=2e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, total_steps=args.epochs * len(loader),
                                                   pct_start=0.15)
    best, started = 0.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), label, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(label)
        margins, truth = clip_scores(model, validation)
        auc = roc_auc_score(truth, margins)
        print(f"epoch {epoch} loss {total / args.faces_per_epoch:.4f} validation AUC {auc:.4f} balanced accuracy "
              f"{balanced_accuracy_score(truth, margins > 0):.4f} minutes {(time.time() - started) / 60:.1f}", flush=True)
        if auc > best:
            best = auc
            torch.save({"phase": "image_v2", "model_name": "MobileNetV3-Small", "class_mapping": {"FAKE": 0, "REAL": 1},
                        "input_shape": [3, SIZE, SIZE], "mean": MEAN, "std": STD, "epoch": epoch,
                        "model_state_dict": model.state_dict(), "best_validation_auc": auc}, args.out)
        if (time.time() - started) / 60 > args.minutes:
            print("Time limit reached", flush=True)
            break
    print("Best validation AUC", round(best, 4), "saved to", args.out)


if __name__ == "__main__":
    main()
