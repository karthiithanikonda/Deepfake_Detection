import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class FakeAVCelebDataset(Dataset):
    def __init__(self, manifest_path, split):
        self.records = []
        with Path(manifest_path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get("split") == split:
                        self.records.append(row)
        if not self.records:
            raise RuntimeError(f"No records for split {split}")
        self.mean = torch.tensor([0.4489, 0.3352, 0.3106]).view(3, 1, 1)
        self.std = torch.tensor([0.2380, 0.1965, 0.1962]).view(3, 1, 1)

    def __len__(self):
        return len(self.records)

    @staticmethod
    def label_id(value):
        value = str(value).strip().upper()
        if value == "FAKE":
            return 0
        if value == "REAL":
            return 1
        raise ValueError(f"Unknown label: {value}")

    def __getitem__(self, index):
        row = self.records[index]
        frame_tensors = []
        for path in row["frames"]:
            with Image.open(path) as im:
                im = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            frame_tensors.append((tensor - self.mean) / self.std)
        video = torch.stack(frame_tensors)
        with Image.open(row["spectrogram"]) as im:
            im = im.convert("L").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        audio = torch.from_numpy(arr).unsqueeze(0).contiguous()
        return {
            "video": video,
            "audio": audio,
            "video_label": torch.tensor(self.label_id(row["video_label"]), dtype=torch.long),
            "audio_label": torch.tensor(self.label_id(row["audio_label"]), dtype=torch.long),
            "relative_path": row["relative_path"],
        }
