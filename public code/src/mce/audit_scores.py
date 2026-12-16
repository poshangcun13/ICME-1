"""Apply MCE to a CSV of paired scores from an already frozen binary classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import CouplingDomain, METRICS, OFFSET_PROBABILITIES, RankReference, evaluate_unit


SCORE_COLUMNS = ["score_early", "score_center", "score_late"]
PROBABILITY_COLUMNS = ["prob_early", "prob_center", "prob_late"]


def audit(calibration_file, test_file, offset):
    calibration = pd.read_csv(calibration_file)[SCORE_COLUMNS].to_numpy(dtype=float)
    if not len(calibration) or not np.isfinite(calibration).all():
        raise ValueError("Calibration score reference must be nonempty and finite.")
    target = pd.read_csv(test_file, dtype={"unit": str})
    if target.empty or target["unit"].isna().any():
        raise ValueError("Expected at least one test unit, with a unit ID on every row.")
    reference = RankReference.fit(calibration, np.asarray(offset))
    units = []
    for group, trials in target.groupby("unit", sort=False):
        labels = trials["label"].to_numpy()
        scores = trials[SCORE_COLUMNS].to_numpy(dtype=float)
        probs = trials[PROBABILITY_COLUMNS].to_numpy(dtype=float)
        result = evaluate_unit(labels, scores, probs, reference.percentile(scores),
                               CouplingDomain.make(labels.mean(), offset))
        result = {key: value.tolist() if isinstance(value, np.ndarray) else float(value)
                  for key, value in result.items()}
        units.append(dict(unit=group, trials=len(trials), **result))
    return dict(offset_mass=list(offset), macro={key: np.mean([u[key] for u in units]) for key in METRICS},
                units=units)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="Independent source reference scores.")
    parser.add_argument("--test", type=Path, required=True, help="Labels, units, scores and calibrated probabilities.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset-mass", nargs=3, type=float, default=OFFSET_PROBABILITIES)
    args = parser.parse_args()
    audited = audit(args.calibration, args.test, args.offset_mass)
    args.output.write_text(json.dumps(audited, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
