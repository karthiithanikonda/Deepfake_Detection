import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "backend/results/phase7_corrected_verification/phase7_training_manifest.csv"
METADATA = ROOT / "data/raw/FakeAVCeleb/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv"

OUT = ROOT / "backend/results/phase8_source_disjoint"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
ATTEMPTS = 2000

def fail(message):
    raise RuntimeError(message)

def normalize_path(value):
    value = str(value).replace("\\", "/").strip()
    while value.startswith("./"):
        value = value[2:]
    if value.startswith("FakeAVCeleb/"):
        value = value[len("FakeAVCeleb/"):]
    return value.strip("/")

def identity(value):
    value = str(value).strip()
    return value if re.fullmatch(r"id\d+", value, re.I) else None

print("Loading files...")

if not MANIFEST.is_file() or not METADATA.is_file():
    fail("Manifest or metadata file is missing.")

m = pd.read_csv(MANIFEST, dtype=str).fillna("")
d = pd.read_csv(METADATA, dtype=str).fillna("")

required_m = [
    "relative_path", "category", "video_label", "audio_label"
]
required_d = [
    "source", "target1", "target2", "path", "Unnamed: 9"
]

for c in required_m:
    if c not in m.columns:
        fail(f"Manifest missing column: {c}")

for c in required_d:
    if c not in d.columns:
        fail(f"Metadata missing column: {c}")

m["relative_path"] = m["relative_path"].map(normalize_path)

d["relative_path"] = (
    d["Unnamed: 9"].map(normalize_path)
    + "/"
    + d["path"].map(normalize_path)
).map(normalize_path)

if m["relative_path"].duplicated().any():
    fail("Duplicate paths in manifest.")

if len(m) != 21544:
    fail(f"Unexpected manifest row count: {len(m)}")

if set(m["video_label"]) != {"FAKE", "REAL"}:
    fail("Unexpected video labels.")

if set(m["audio_label"]) != {"FAKE", "REAL"}:
    fail("Unexpected audio labels.")

# Group metadata rows by exact video path.
metadata_by_path = {}

for row in d.to_dict("records"):
    path = row["relative_path"]

    source = identity(row["source"])
    target1 = identity(row["target1"])
    target2 = identity(row["target2"])

    item = metadata_by_path.setdefault(
        path, {"sources": set(), "targets": set()}
    )

    if source:
        item["sources"].add(source)

    for value in (target1, target2):
        if value:
            item["targets"].add(value)

# Each manifest path must have exactly one source identity.
sources = []
targets = []

for path in m["relative_path"]:
    info = metadata_by_path.get(path)

    if not info or not info["sources"]:
        fail(f"Missing source identity for: {path}")

    if len(info["sources"]) != 1:
        fail(
            f"Multiple source identities for {path}: "
            f"{sorted(info['sources'])}"
        )

    sources.append(next(iter(info["sources"])))
    targets.append(sorted(info["targets"]))

m["source_identity"] = sources
m["target_identities"] = [
    ";".join(x) for x in targets
]

print("Unique source identities:", m["source_identity"].nunique())

# Try deterministic group-disjoint splits.
groups = m["source_identity"].to_numpy()
indices = list(range(len(m)))

def both_classes(frame):
    return (
        set(frame.video_label) == {"FAKE", "REAL"}
        and set(frame.audio_label) == {"FAKE", "REAL"}
    )

selected = None

for seed in range(SEED, SEED + ATTEMPTS):
    outer = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=seed
    )

    trainval_idx, test_idx = next(
        outer.split(indices, groups=groups)
    )

    trainval = m.iloc[trainval_idx]
    test = m.iloc[test_idx]

    inner = GroupShuffleSplit(
        n_splits=1, test_size=0.1765,
        random_state=seed + 10000
    )

    train_idx, val_idx = next(
        inner.split(
            trainval,
            groups=trainval.source_identity.to_numpy()
        )
    )

    train = trainval.iloc[train_idx].copy()
    val = trainval.iloc[val_idx].copy()
    test = test.copy()

    if all(both_classes(x) for x in (train, val, test)):
        selected = (train, val, test, seed)
        break

if selected is None:
    fail("Unable to create valid source-disjoint splits.")

train, val, test, seed = selected

for name, frame in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    frame["split"] = name

# Check source identity separation.
source_sets = {
    "train": set(train.source_identity),
    "validation": set(val.source_identity),
    "test": set(test.source_identity)
}

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:
    overlap = source_sets[a] & source_sets[b]
    if overlap:
        fail(f"Source identity leakage: {a}/{b}: {sorted(overlap)}")

combined = pd.concat(
    [train, val, test], ignore_index=True
)

if len(combined) != len(m):
    fail("Not all manifest records were assigned.")

if combined.relative_path.nunique() != len(m):
    fail("Duplicate or missing video paths in final split.")

# Audit target identity overlap separately.
target_sets = {}

for name, frame in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    target_sets[name] = {
        x
        for cell in frame.target_identities
        for x in cell.split(";")
        if x
    }

target_overlap = {}

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:
    overlap = sorted(target_sets[a] & target_sets[b])
    target_overlap[f"{a}_vs_{b}"] = overlap

    pd.DataFrame(
        {"overlapping_target_identity": overlap}
    ).to_csv(
        OUT / f"target_overlap_{a}_{b}.csv",
        index=False
    )

combined.to_csv(
    OUT / "phase8_source_disjoint_manifest.csv",
    index=False
)

report = {
    "phase": 8,
    "status": "PASS_SOURCE_DISJOINT",
    "seed": seed,
    "total_records": len(combined),
    "unique_source_identities": int(
        combined.source_identity.nunique()
    ),
    "source_identity_overlap": False,
    "target_identity_overlap_counts": {
        key: len(value)
        for key, value in target_overlap.items()
    },
    "splits": {}
}

for name, frame in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    report["splits"][name] = {
        "records": len(frame),
        "source_identities": int(
            frame.source_identity.nunique()
        ),
        "video_labels": frame.video_label.value_counts().to_dict(),
        "audio_labels": frame.audio_label.value_counts().to_dict(),
        "categories": frame.category.value_counts().to_dict()
    }

(OUT / "phase8_source_disjoint_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("\nPHASE 8 SOURCE-DISJOINT SPLIT PASS")
print("Output:", OUT)
