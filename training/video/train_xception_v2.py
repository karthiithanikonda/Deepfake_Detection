"""Train a copy of the FakeAVCeleb Xception video model on normal and compressed videos.

The architecture is unchanged and training starts from the original checkpoint, which is only read.

Both classes go through the same steps the app uses (preprocessing in media.py), and each batch holds as many real as
fake faces. Every training clip is also compressed again like in messaging apps, with random strength and size, so the
model learns traces that survive compression and cannot use picture quality as a clue.

    python -m training.video.train_xception_v2 --root DATASET_FOLDER --train training_clips.txt --validation validation_clips.txt

The lists hold one clip per line, relative to the dataset folder. The clips must come from the matching split.
The new checkpoint is models/checkpoints/Xception_video_v2_best.pt.

Add --second-round to continue from the new checkpoint. That round mixes pairs of faces, uses more compressed copies
and saves Xception_video_v2_round2.pt.
"""
import argparse
import subprocess
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset

from preprocessing import media
from backend.services.inference import CHECKPOINTS, MEAN, SIZE, STD, _tensor_rgb
from models.architectures.xception_origin import xception

FAKE, REAL = 0, 1
FACES_PER_REAL, FACES_PER_FAKE = 16, 4  # there are far fewer real clips
COMPRESSED_COPIES = 3
VALIDATION_COPIES = {"normal": None, "compressed": (30, 224), "small": (28, 112)}  # strength and size


def label_of(clip: str) -> int:
    return FAKE if clip.startswith("FakeVideo") else REAL


def compress(source: Path, target: Path, quality: int, size: int, preset: str = "veryfast") -> None:
    """Encode the picture again with H.264. A higher quality number means stronger compression."""
    subprocess.run([media.ffmpeg_path(), "-nostdin", "-loglevel", "error", "-y", "-i", str(source), "-an", "-t", "20",
                    "-vf", f"scale={size}:{size}", "-c:v", "libx264", "-preset", preset, "-threads", "1", "-crf",
                    str(quality), "-pix_fmt", "yuv420p", str(target)], check=True, capture_output=True)


def spread_faces(path: Path, count: int) -> list[np.ndarray]:
    """Faces from evenly spread moments of one clip."""
    info = media.probe(path)
    raw = subprocess.run([media.ffmpeg_path(), "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-t",
                          "20", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=False)
    frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, info.height, info.width, 3)
    faces = []
    for index in np.unique(np.linspace(0, len(frames) - 1, count + 2)[1:-1].astype(int)):
        found = media.detect_face(frames[index])
        if found:
            faces.append(media.crop_face(frames[index], found[0]))
    return faces


def training_faces(job: tuple[Path, str, Path]) -> str:
    """Save faces of the normal clip and of its compressed copies."""
    root, clip, cache = job
    name = clip.replace("/", "__")
    count = FACES_PER_REAL if label_of(clip) == REAL else FACES_PER_FAKE
    rng = np.random.default_rng(zlib.crc32(clip.encode()))
    try:
        for copy in range(COMPRESSED_COPIES + 1):
            quality, size = int(rng.integers(24, 38)), 2 * int(rng.integers(56, 113))
            target = cache / (f"{name}.npy" if copy == 0 else f"{name}.copy{copy}.npy")
            if target.is_file():
                continue
            with tempfile.TemporaryDirectory() as folder:
                path = root / clip
                if copy:
                    path = Path(folder) / "copy.mp4"
                    compress(root / clip, path, quality, size)
                faces = spread_faces(path, count)
            if faces:
                np.save(target, np.stack(faces))
            elif copy == 0:
                return f"{clip}: no face"
    except (media.MediaValidationError, ValueError, subprocess.CalledProcessError) as error:
        return f"{clip}: {error}"
    return "ok"


def validation_faces(job: tuple[Path, str, tuple[int, int] | None]) -> tuple[int, np.ndarray]:
    """The same faces the app would score, from the clip itself or from a compressed copy."""
    root, clip, copy = job
    with tempfile.TemporaryDirectory() as folder:
        path = root / clip
        if copy:
            path = Path(folder) / "copy.mp4"
            compress(root / clip, path, *copy, preset="medium")
        windows = media.face_windows(path, media.probe(path).duration)
    faces = [f.crop for window in windows for f in window if f.crop is not None][::2]  # every second one, to save time
    return label_of(clip), np.stack(faces) if faces else np.empty((0, 160, 160, 3), np.uint8)


def vary(face: np.ndarray, rng: np.random.Generator) -> np.ndarray:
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
    """One random face from a random clip, real and fake in turn, from the clip itself or a compressed copy."""

    def __init__(self, clips: list[str], cache: Path, size: int, normal_share: float):
        self.normal_share = normal_share
        self.clips = {FAKE: [], REAL: []}
        for clip in clips:
            name = clip.replace("/", "__")
            files = [cache / f"{name}.npy", *(cache / f"{name}.copy{n + 1}.npy" for n in range(COMPRESSED_COPIES))]
            if files[0].is_file():
                self.clips[label_of(clip)].append([np.load(f, mmap_mode="r") for f in files if f.is_file()])
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        rng, label = np.random.default_rng(), index % 2
        copies = self.clips[label][rng.integers(len(self.clips[label]))]
        faces = copies[0] if rng.random() < self.normal_share or len(copies) == 1 else copies[rng.integers(1, len(copies))]
        return _tensor_rgb(vary(faces[rng.integers(len(faces))], rng)), label


def clip_scores(model: torch.nn.Module, clips: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """FAKE minus REAL score of each clip, averaged over its faces as in the app."""
    model.eval()
    margins = []
    with torch.inference_mode():
        for _, faces in clips:
            batch = torch.stack([_tensor_rgb(face) for face in faces]).to(memory_format=torch.channels_last)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                output = model(batch).float()
            margins.append(float((output[:, FAKE] - output[:, REAL]).mean()))
    return np.array(margins), np.array([label == FAKE for label, _ in clips]).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, help="when the validation clips are in another folder")
    parser.add_argument("--second-round", action="store_true")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/faces_xception_v2"))
    parser.add_argument("--epochs", type=int, default=13)
    parser.add_argument("--faces-per-epoch", type=int, default=9600)
    parser.add_argument("--minutes", type=float, default=240, help="stop after this time")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true", help="only cut out the faces")
    args = parser.parse_args()
    torch.manual_seed(42)
    start, out, rate = CHECKPOINTS / "Xception_realA_fakeC.pt", CHECKPOINTS / "Xception_video_v2_best.pt", 1.5e-4
    if args.second_round:
        start, out, rate = out, CHECKPOINTS / "Xception_video_v2_round2.pt", 1e-4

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
        validation = {}
        for name, copy in VALIDATION_COPIES.items():
            jobs = [(args.validation_root or args.root, c, copy) for c in validation_clips]
            validation[name] = [item for item in pool.map(validation_faces, jobs, chunksize=8) if len(item[1])]

    def check() -> dict[str, float]:
        areas = {}
        for name, clips in validation.items():
            margins, truth = clip_scores(average.module, clips)
            areas[name] = round(float(roc_auc_score(truth, margins)), 4)
        return areas

    faces = Faces(train_clips, args.cache, args.faces_per_epoch, 0.2 if args.second_round else 0.35)
    loader = DataLoader(faces, 32, shuffle=True, num_workers=args.workers)
    weights = torch.load(start, map_location="cpu", weights_only=False)["state_dict"]
    model = xception(num_classes=2, pretrained="")
    model.load_state_dict({name.removeprefix("module."): value for name, value in weights.items()}, strict=True)
    model = model.to(memory_format=torch.channels_last)
    # The running average of the weights is more stable than the weights of the last step, so it is what gets saved.
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)
    print("Starting model, validation AUC:", check(), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=2e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=args.epochs * len(loader),
                                                   pct_start=0.15)
    best, started = 0.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch, label in loader:
            optimizer.zero_grad(set_to_none=True)
            target = torch.nn.functional.one_hot(label, 2).float()
            if args.second_round:  # blend each face with another one, so single people cannot be learned by heart
                share, other = float(np.random.beta(0.4, 0.4)), torch.randperm(len(label))
                batch, target = share * batch + (1 - share) * batch[other], share * target + (1 - share) * target[other]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                output = model(batch.to(memory_format=torch.channels_last))
            loss = torch.nn.functional.cross_entropy(output.float(), target, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            average.update_parameters(model)
            total += loss.item() * len(label)
        areas = check()
        auc = (areas["compressed"] + areas["small"]) / 2  # the app uses this model for compressed videos only
        print(f"epoch {epoch} loss {total / args.faces_per_epoch:.4f} validation AUC {areas} copies {auc:.4f} "
              f"minutes {(time.time() - started) / 60:.1f}", flush=True)
        if auc > best:
            best = auc
            torch.save({"phase": "xception_video_v2", "model_name": "Xception", "class_mapping": {"FAKE": 0, "REAL": 1},
                        "input_shape": [3, SIZE, SIZE], "mean": MEAN, "std": STD, "epoch": epoch,
                        "state_dict": average.module.state_dict(), "validation_auc": areas}, out)
        if (time.time() - started) / 60 > args.minutes:
            print("Time limit reached", flush=True)
            break
    print("Best validation AUC", round(best, 4), "saved to", out)


if __name__ == "__main__":
    main()
