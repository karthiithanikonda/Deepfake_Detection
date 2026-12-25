"""Fit the calibration and fusion threshold on VALIDATION scores. The base models are not changed.

    python -m training.fusion.calibrate_fusion --scores val_scores.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_curve

from backend.services.pipeline import AUDIO_FEATURES, CALIBRATION_PATH, VISUAL_FEATURES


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    args = parser.parse_args()
    rows = pd.concat([pd.read_csv(p) for p in args.scores], ignore_index=True)
    visual, audio = fit(rows, VISUAL_FEATURES, "video_fake"), fit(rows, AUDIO_FEATURES, "audio_fake")

    both = rows.dropna(subset=VISUAL_FEATURES + AUDIO_FEATURES)
    either = 1 - (1 - probability(both, visual)) * (1 - probability(both, audio))
    truth = both[["video_fake", "audio_fake"]].max(axis=1)
    false_alarm, caught, thresholds = roc_curve(truth, either)
    threshold = float(thresholds[np.argmax(caught - false_alarm)])
    args.out.write_text(json.dumps({
        "fitted_on": f"{len(rows)} clips from the validation split", "visual": visual, "audio": audio,
        "fusion": {"rule": "1-(1-video)*(1-audio)", "threshold": round(threshold, 6)}}, indent=2), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
