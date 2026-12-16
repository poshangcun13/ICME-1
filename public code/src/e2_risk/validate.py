"""Blocked, source-only prediction with a separate scoring stage."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent / "results"
DATASETS = ("mcd", "physio", "p300", "ecg")
KEYS = ["dataset", "task", "fold", "architecture", "dose_ms", "rho_train", "rho_test"]
METHODS = ("historical_mean", "dose_strength", "source_rank", "source_gaussian",
           "mechanism_ridge", "mechanism_anchored")
SEVERE = .05


@dataclass(frozen=True)
class Holdout:
    protocol: str
    partition: str
    train: np.ndarray
    test: np.ndarray


def assign_splits(frame):
    eeg = (frame.dataset != "ecg").to_numpy()
    all_splits = []
    for col, name in (("dataset", "dataset"), ("architecture", "architecture"),
                      ("dose_ms", "dose"), ("rho_test", "association")):
        for value in frame.loc[eeg, col].unique():
            matching = (frame[col] == value).to_numpy()
            left = eeg & ~matching
            # For a strength holdout, exclude that value on both sides of the training/target pair.
            if col == "rho_test":
                left &= (frame.rho_train != value).to_numpy()
            label = f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
            all_splits.append(Holdout(name, label, left, eeg & matching))
    for dataset in frame.loc[eeg, "dataset"].unique():
        for arch in frame.loc[eeg, "architecture"].unique():
            different_data = (frame.dataset != dataset).to_numpy()
            different_model = (frame.architecture != arch).to_numpy()
            all_splits.append(Holdout("joint_dataset_architecture", f"{dataset}/{arch}",
                                      eeg & different_data & different_model,
                                      eeg & ~different_data & ~different_model))
    all_splits.append(Holdout("eeg_to_ecg", "mitbih", eeg, ~eeg))
    for split in all_splits:
        assert split.train.any() and split.test.any() and not np.any(split.train & split.test)
        size = frame.loc[split.train, "dataset"].nunique()
        assert size >= 2 and not (frame.loc[split.train, "dataset"] == "ecg").any()
    return all_splits


def feature_key(row):
    return (row["dataset"], row["task"], int(row["fold"]), row["architecture"],
            round(float(row["dose_ms"]), 9), float(row["rho_train"]), float(row["rho_test"]))


def read_training_truth(fitting):
    keys = {feature_key(row) for row in fitting.to_dict("records")}
    grouped = {k: [] for k in keys}
    fit_domains = fitting.dataset.unique()
    for dataset in fit_domains:
        # Each prediction call sees only outcome values whose key is in its fit mask.
        with (OUT / f"{dataset}_truth_units.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = feature_key(row)
                if key in grouped:
                    grouped[key].append(float(row["observed_I"]))
    assert all(v for v in grouped.values())
    return np.array([np.mean(grouped[feature_key(row)]) for row in fitting.to_dict("records")])


def covariates(frame):
    values = frame.copy()
    values["log_dose"] = np.log1p(values.dose_ms)
    values["dose_by_width"] = np.log1p(values.dose_ms / values.response_width_ms)
    values["dose_by_window"] = np.log1p(values.dose_ms / values.window_ms)
    values["rho_product"] = values.rho_train * values.rho_test
    values["relative_product"] = values.rho_product * values.dose_by_width**2
    values["relative_derivative"] = np.log1p(values.velocity_per_ms * values.window_ms)
    values["scaled_latency"] = values.latency_ms / values.window_ms
    values["shift_contrast"] = values.assoc_odd - values.ind_odd
    values["source_model_gap"] = values.base_auc - values.control_auc
    return values


def historical_weights(fit):
    count = fit.groupby("task", sort=False)["task"].transform("size")
    return len(fit) / (fit.task.nunique()*count.to_numpy())


def anchor_gate(frame):
    coupling = frame.rho_product.to_numpy() / (.35*.35)
    normalized = frame.dose_ms.to_numpy() / (.25 * frame.response_width_ms.to_numpy())
    return coupling * np.tanh(normalized**2)


def fit_predictions(train, y, test):
    x, z = covariates(train), covariates(test)
    weights = historical_weights(train)
    configuration = ["log_dose", "rho_train", "rho_test", "rho_product"]
    mechanism = ["source_gaussian", "source_rank", "log_dose", "rho_train", "rho_test",
                 "dose_by_width", "dose_by_window", "relative_product", "relative_derivative",
                 "latency_frac", "scaled_latency", "response_snr", "shift_contrast",
                 "assoc_sensitivity", "ind_sensitivity", "assoc_even", "ind_even", "assoc_margin",
                 "ind_margin", "base_auc", "control_auc", "source_model_gap"]
    design = HistGradientBoostingRegressor(max_iter=110, max_leaf_nodes=12, min_samples_leaf=22,
                                           l2_regularization=1.0, early_stopping=False, random_state=8621)
    design.fit(x[configuration], y, sample_weight=weights)
    residual = make_pipeline(StandardScaler(), Ridge(alpha=100.))
    residual.fit(x[mechanism], y - x.source_gaussian, ridge__sample_weight=weights)
    normalizer = StandardScaler().fit(x[mechanism], sample_weight=weights)
    fit_gate, test_gate = anchor_gate(x), anchor_gate(z)
    raw, target = (normalizer.transform(batch[mechanism]) for batch in (x, z))
    gated_design = lambda d, gate: np.column_stack((np.ones(len(d)), d)) * gate[:, None]
    anchored = Ridge(alpha=30., fit_intercept=False)
    anchored.fit(gated_design(raw, fit_gate), y - x.source_gaussian, sample_weight=weights)
    gaussian = z.source_gaussian.to_numpy()
    return dict(historical_mean=np.full(len(z), np.average(y, weights=weights)),
                dose_strength=design.predict(z[configuration]), source_rank=z.source_rank.to_numpy(),
                source_gaussian=gaussian,
                mechanism_ridge=np.clip(gaussian + residual.predict(z[mechanism]), -2., 2.),
                mechanism_anchored=np.clip(gaussian + anchored.predict(gated_design(target, test_gate)), -2., 2.))


def predict():
    inputs = pd.concat([pd.read_csv(OUT / f"{name}_features.csv") for name in DATASETS], ignore_index=True)
    assert not inputs.duplicated(KEYS).any()
    output, ledger = [], []
    for split in assign_splits(inputs):
        training, test = (inputs.loc[mask] for mask in (split.train, split.test))
        y = read_training_truth(training)
        fitted = fit_predictions(training, y, test)
        frame = test[KEYS].assign(protocol=split.protocol, partition=split.partition)
        for method, predictions in fitted.items():
            frame[method] = predictions
        output.append(frame)
        for role, data in (("train", training), ("predict", test)):
            ledger.append(data[KEYS].assign(protocol=split.protocol, partition=split.partition, role=role))
    predictions = pd.concat(output, ignore_index=True)
    assert np.isfinite(predictions[list(METHODS)]).all().all()
    predictions.to_csv(OUT / "predictions_frozen.csv", index=False)
    pd.concat(ledger, ignore_index=True).to_csv(OUT / "split_ledger.csv", index=False)
    conditional_ranges(predictions)


def conditional_ranges(predictions):
    predictions_only = predictions[predictions.protocol.isin(["dataset", "eeg_to_ecg"])]
    conditional_key = ["protocol", "partition", "dataset", "task", "fold", "architecture", "dose_ms", "rho_train"]
    range_data = []
    for key, block in predictions_only.groupby(conditional_key, sort=False):
        scenarios = block.set_index("rho_test").sort_index()
        for method in ("source_gaussian", "source_rank", "mechanism_anchored"):
            vals = scenarios[method]
            row = dict(zip(conditional_key, key), method=method, rho_0=0., conditional_min=min(0., vals.min()),
                       conditional_max=max(0., vals.max()))
            row.update({f"rho_{r:g}": estimate for r, estimate in vals.items()})
            range_data.append(row)
    pd.DataFrame(range_data).to_csv(OUT / "unknown_rho_scenarios.csv", index=False)


def measures(frame, column):
    risk = frame.observed_I.to_numpy()
    pred = frame[column].to_numpy()
    residual = pred - risk
    severe = risk >= SEVERE
    order = spearmanr(risk, pred).statistic if np.ptp(pred) and np.ptp(risk) else np.nan
    return dict(mae=np.abs(residual).mean(), rmse=np.sqrt(np.square(residual).mean()),
                bias=residual.mean(), spearman=order,
                p90_absolute_error=np.quantile(abs(residual), .90),
                severe_mae=np.abs(residual[severe]).mean() if severe.any() else np.nan,
                severe_auroc=roc_auc_score(severe, pred) if severe.any() and (~severe).any() else np.nan)


def cluster_summary(frame, cluster, candidate, baseline):
    residuals = frame.assign(delta=abs(frame.observed_I-frame[baseline])
                             - abs(frame.observed_I-frame[candidate]))
    grouped = residuals.groupby(cluster, sort=False).delta.agg(["sum", "count"])
    rng = np.random.default_rng(8622)
    picks = rng.integers(len(grouped), size=(5000, len(grouped)))
    delta = grouped["sum"].to_numpy()[picks].sum(axis=1) / grouped["count"].to_numpy()[picks].sum(axis=1)
    low, high = np.quantile(delta, [.025, .975])
    return dict(method=candidate, baseline=baseline, clusters=len(grouped),
                mae_gain=residuals.delta.mean(), gain_low=low, gain_high=high)


def score():
    predictions = pd.read_csv(OUT / "predictions_frozen.csv")
    measured = pd.concat([pd.read_csv(OUT / f"{name}_truth_units.csv") for name in DATASETS], ignore_index=True)
    actual = measured.groupby(KEYS, sort=False).agg(observed_I=("observed_I", "mean"), units=("unit", "size"))
    combined = predictions.join(actual, on=KEYS, how="left", validate="many_to_one")
    assert combined["observed_I"].notna().all()
    cell_keys = ["protocol", "partition", *[k for k in KEYS if k != "fold"]]
    cols = [*METHODS, "observed_I"]
    weighted = combined[cols].mul(combined.units, axis=0)
    weighted[cell_keys] = combined[cell_keys]
    values = weighted.groupby(cell_keys, sort=False)[cols].sum()
    weights = combined.groupby(cell_keys, sort=False).units.sum()
    cells = values.div(weights, axis=0).reset_index()
    cells["group_units"] = weights.to_numpy()
    cells.to_csv(OUT / "scored_cells.csv", index=False)
    summaries, paired = [], []
    def partitions_for(protocol, block):
        common_doses = np.isclose(block.dose_ms.to_numpy()[:, None], [10., 20., 100/3]).any(axis=1)
        return [("all", block), *block.groupby("partition", sort=False)] if protocol != "eeg_to_ecg" else [
            ("all", block),
            ("same_dose_grid", block[common_doses]),
            ("new_ECG_dose_grid", block[~common_doses]),
        ]

    for protocol, block in cells.groupby("protocol", sort=False):
        for name, batch in partitions_for(protocol, block):
            for method in METHODS:
                summaries.append(dict(protocol=protocol, partition=name, method=method, cells=len(batch),
                                      severe_cells=(batch.observed_I >= SEVERE).sum(), **measures(batch, method)))
            for method in ("source_gaussian", "source_rank", "mechanism_anchored", "mechanism_ridge"):
                paired.append(dict(protocol=protocol, partition=name, **cluster_summary(
                    batch, ["task", "dose_ms"], method, "dose_strength")))
    pd.DataFrame(summaries).to_csv(OUT / "validation_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_mae_vs_config.csv", index=False)
    fits = [dict(protocol=protocol, partition=name, method=method, fits=len(batch),
                 severe_fits=(batch.observed_I >= SEVERE).sum(), **measures(batch, method))
            for protocol, block in combined.groupby("protocol", sort=False)
            for name, batch in partitions_for(protocol, block) for method in METHODS]
    pd.DataFrame(fits).to_csv(OUT / "fold_level_summary.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (predict if args.stage == "predict" else score)()
