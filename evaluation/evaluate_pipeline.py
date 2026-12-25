"""Measure the finished pipeline on held-out TEST scores and draw the plots.

    python -m evaluation.evaluate_pipeline --scores test_scores.csv --out evaluation/results_v4
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from backend.services import pipeline
from training.fusion.calibrate_fusion import probability

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESAMPLES = 2000


def measure(truth: np.ndarray, fake: np.ndarray) -> dict:
    """FAKE is the positive class. FPR is real files called fake, FNR is fake files called real."""
    called = (fake >= 0.5).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(truth, called, labels=[0, 1]).ravel())
    rng, areas = np.random.default_rng(0), []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(truth), len(truth))
        if 0 < truth[pick].sum() < len(pick):
            areas.append(roc_auc_score(truth[pick], fake[pick]))
    return {
        "clips": len(truth), "real": int((truth == 0).sum()), "fake": int((truth == 1).sum()),
        "accuracy": accuracy_score(truth, called), "balanced_accuracy": balanced_accuracy_score(truth, called),
        "precision": precision_score(truth, called), "recall": recall_score(truth, called),
        "f1": f1_score(truth, called), "roc_auc": roc_auc_score(truth, fake),
        "roc_auc_95_low": float(np.percentile(areas, 2.5)), "roc_auc_95_high": float(np.percentile(areas, 97.5)),
        "fpr": fp / (fp + tn), "fnr": fn / (fn + tp), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def draw(name: str, truth: np.ndarray, fake: np.ndarray, numbers: dict, folder: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.1), layout="constrained")
    false_alarm, caught, _ = roc_curve(truth, fake)
    left.plot([0, 1], [0, 1], color="#b6bdca", lw=1, ls="--")
    left.plot(false_alarm, caught, color="#4a3aa7", lw=2)
    left.plot(numbers["fpr"], numbers["recall"], "o", color="#4a3aa7", ms=8)
    left.annotate("threshold used", (numbers["fpr"], numbers["recall"]), xytext=(12, -14), textcoords="offset points")
    left.set(title=f"ROC curve, AUC {numbers['roc_auc']:.3f}", xlabel="Real files called fake",
             ylabel="Fake files caught", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    left.spines[["top", "right"]].set_visible(False)
    cells = np.array([[numbers["tn"], numbers["fp"]], [numbers["fn"], numbers["tp"]]])
    right.imshow(cells / cells.sum(axis=1, keepdims=True), cmap="Purples", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(cells):
        share = count / cells[row].sum()
        right.text(column, row, f"{count}\n{share:.0%}", ha="center", va="center", fontsize=13,
                   color="white" if share > 0.55 else "#172033")
    right.set(title="Confusion matrix", xticks=[0, 1], yticks=[0, 1], xticklabels=["Called real", "Called fake"],
              yticklabels=["Real", "Fake"])
    right.spines[:].set_visible(False)
    right.tick_params(length=0)
    figure.suptitle(name)
    figure.savefig(folder / f"{name.lower().replace(' ', '_')}.png", dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([pd.read_csv(p) for p in args.scores], ignore_index=True)
    setup = pipeline.calibration()
    rows["category"] = rows.relative_path.str.split("/").str[0]
    visual = pipeline.VISUAL_FEATURES + pipeline.COMPRESSED_FEATURES
    skipped = int(rows[visual + pipeline.AUDIO_FEATURES].isna().any(axis=1).sum())
    rows = rows.dropna(subset=visual + pipeline.AUDIO_FEATURES)
    # As in the app: strongly compressed videos are scored by the model that was trained for them.
    rows["p_video"] = np.where(rows.compressed == 1, probability(rows, setup["visual_compressed"]),
                               probability(rows, setup["visual"]))
    rows["p_audio"] = probability(rows, setup["audio"])
    rows["p_final"] = [pipeline.fuse(v, a, bool(c)) for v, a, c in zip(rows.p_video, rows.p_audio, rows.compressed)]
    rows["any_fake"] = rows[["video_fake", "audio_fake"]].max(axis=1)

    out = {"clips": len(rows), "skipped": skipped, "strongly_compressed": int(rows.compressed.sum()),
           "models": {}, "single_models_auc": {}}
    for name, label, column in (("Video", "video_fake", "p_video"), ("Audio", "audio_fake", "p_audio"),
                                ("Video and audio", "any_fake", "p_final")):
        truth, fake = rows[label].to_numpy(), rows[column].to_numpy()
        out["models"][name] = measure(truth, fake)
        draw(name, truth, fake, out["models"][name], args.out)
    for label, features in (("video_fake", visual), ("audio_fake", pipeline.AUDIO_FEATURES)):
        for feature in features:
            out["single_models_auc"][feature] = roc_auc_score(rows[label], rows[feature])
    called = rows.assign(video=rows.p_video >= 0.5, audio=rows.p_audio >= 0.5, final=rows.p_final >= 0.5)
    out["called_fake_by_category"] = {
        c: {"clips": len(g), **{k: float(g[k].mean()) for k in ("video", "audio", "final")}}
        for c, g in called.groupby("category")}
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    rows.drop(columns="category").to_csv(args.out / "test_predictions.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
