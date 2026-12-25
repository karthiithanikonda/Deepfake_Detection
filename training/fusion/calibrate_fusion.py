"""Fit the calibration and fusion threshold on VALIDATION scores. The base models are not changed.

    python -m training.fusion.calibrate_fusion --scores val_scores.csv --compressed-scores val_compressed_scores.csv

The second file holds the scores of the same clips after strong compression. Those are hard to judge, and calling a
real person's video fake is the worse mistake, so there the limits allow at most 10% of the real clips to be called fake.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_curve

from backend.services.pipeline import AUDIO_FEATURES, CALIBRATION_PATH, COMPRESSED_FEATURES, VISUAL_FEATURES

FALSE_ALARMS_COMPRESSED = 0.10


def fit(rows: pd.DataFrame, features: list[str], label: str) -> dict:
    """Logistic regression in which no weight is negative: a model that says "fake" can never argue for "real"."""
    rows = rows.dropna(subset=features)
    scores, truth = rows[features].to_numpy(float), rows[label].to_numpy(float)
    middle, spread = scores.mean(axis=0), scores.std(axis=0)
    inputs = (scores - middle) / spread
    # Balanced classes: a score of 50% means both kinds of mistakes matter equally.
    importance = np.where(truth == 1, 0.5 / truth.mean(), 0.5 / (1 - truth.mean()))

    def loss(values: np.ndarray) -> tuple[float, np.ndarray]:
        margin = inputs @ values[1:] + values[0]
        error = importance * (expit(margin) - truth)
        value = (importance * (np.logaddexp(0, margin) - truth * margin)).sum() + 0.5 * values[1:] @ values[1:]
        return value, np.r_[error.sum(), inputs.T @ error + values[1:]]

    best = minimize(loss, np.zeros(len(features) + 1), jac=True, method="L-BFGS-B",
                    bounds=[(None, None)] + [(0, None)] * len(features)).x
    weights = best[1:] / spread
    return {"features": features, "weights": [round(float(w), 6) for w in weights],
            "intercept": round(float(best[0] - weights @ middle), 6), "clips": len(rows)}


def probability(rows: pd.DataFrame, part: dict) -> np.ndarray:
    return 1 / (1 + np.exp(-(part["intercept"] + rows[part["features"]].to_numpy() @ np.array(part["weights"]))))


def limit(truth: pd.Series, fake: np.ndarray, false_alarms: float | None = None) -> float:
    """The limit with the best balance of both mistakes, or the lowest one that keeps to the allowed false alarms."""
    alarm, caught, thresholds = roc_curve(truth, fake, drop_intermediate=False)
    best = np.argmax(caught - alarm) if false_alarms is None else np.flatnonzero(alarm <= false_alarms)[-1]
    return float(thresholds[best])


def fusion_threshold(rows: pd.DataFrame, visual: dict, audio: dict, false_alarms: float | None = None) -> float:
    both = rows.dropna(subset=visual["features"] + audio["features"])
    either = 1 - (1 - probability(both, visual)) * (1 - probability(both, audio))
    return round(limit(both[["video_fake", "audio_fake"]].max(axis=1), either, false_alarms), 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--compressed-scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    args = parser.parse_args()
    rows, copies = (pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
                    for paths in (args.scores, args.compressed_scores))
    visual, audio = fit(rows, VISUAL_FEATURES, "video_fake"), fit(rows, AUDIO_FEATURES, "audio_fake")
    compressed = fit(copies, COMPRESSED_FEATURES, "video_fake")
    scored = copies.dropna(subset=COMPRESSED_FEATURES)
    at = limit(scored["video_fake"], probability(scored, compressed), FALSE_ALARMS_COMPRESSED)
    compressed["intercept"] = round(compressed["intercept"] - float(logit(at)), 6)  # puts that limit at 50%
    args.out.write_text(json.dumps({
        "fitted_on": f"{len(rows)} clips from the validation split, and {len(copies)} compressed copies",
        "visual": visual, "visual_compressed": compressed, "audio": audio,
        "fusion": {"rule": "1-(1-video)*(1-audio)", "threshold": fusion_threshold(rows, visual, audio),
                   "threshold_compressed": fusion_threshold(
                       copies, compressed, audio, FALSE_ALARMS_COMPRESSED)}}, indent=2), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
