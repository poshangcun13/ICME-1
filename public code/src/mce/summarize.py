"""Build comparable held-out summaries with paired, unit-level intervals."""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import CouplingDomain, GOALS, METRICS, pareto_mask


RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = ("mcd", "physio", "p300")
SELECTED = ("MCE_selected", "MCE_guarded")
BASELINES = ("wave_associated_sampled", "wave_independent_sampled", "wave_penalty_0", "temporal_0_ep12")


def intervals(values, seed=35231):
    indices = np.random.default_rng(seed).integers(len(values), size=(5000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [.025, .975], axis=0)


def verify_witnesses(rows):
    for row in rows.itertuples():
        d = CouplingDomain.make(row.positive_mass)
        b = np.fromstring(row.auc_cells, sep=";").reshape(3, 3)
        loss = np.fromstring(row.loss_cells, sep=";").reshape(2, 3)
        witnesses = [np.fromstring(x, sep=";") for x in
                     (row.worst_positive, row.best_positive, row.risk_positive)]
        for x in witnesses:
            np.testing.assert_allclose(x.sum(), d.positive, atol=1e-10)
            assert min(x) >= -1e-10 and max(x - d.offset) <= 1e-10
        lo, hi, x = witnesses
        np.testing.assert_allclose([d.auc(b, lo), d.auc(b, hi), np.sum(np.stack((d.offset - x, x))*loss)],
                                   [row.worst_auroc, row.best_auroc, row.certified_brier], atol=1e-9)
        assert row.worst_auroc <= min(row.same_auroc, row.independence_auroc, row.reverse_auroc) + 1e-10
        assert row.best_auroc >= max(row.same_auroc, row.independence_auroc, row.reverse_auroc) - 1e-10


def build():
    dev = pd.concat([pd.read_csv(RESULTS / f"{name}_development.csv") for name in DATASETS], ignore_index=True)
    test = pd.concat([pd.read_csv(RESULTS / f"{name}_units.csv") for name in DATASETS], ignore_index=True)
    verify_witnesses(test)
    comparison, extremes, held_out = [], [], []
    for task, block in test.groupby("task", sort=False):
        complete = block[block["model"] == "MCE_selected"].set_index(["fold", "unit"]).index
        estimates = []
        for name, data in block.groupby("model", sort=False):
            data = data.set_index(["fold", "unit"])
            if len(complete) != len(data) or not complete.isin(data.index).all():
                # An adaptive recipe label can occur on only a subset of the outer folds.
                continue
            mean = data[list(METRICS)].mean().to_numpy()
            ci = intervals(data[list(METRICS)].to_numpy())
            summary = dict(task=task, model=name, units=len(data),
                           extra_beyond_three=data["extra_beyond_three"].mean(),
                           **dict(zip(METRICS, mean)))
            for i, metric in enumerate(METRICS):
                summary[f"{metric}_low"], summary[f"{metric}_high"] = ci[:, i]
            estimates.append(summary)
        values = np.array([[x[k] for k in METRICS] for x in estimates])
        frontier = pareto_mask(values)
        for i, estimate in enumerate(estimates):
            estimate["heldout_pareto_descriptive"] = frontier[i]
        held_out += estimates
        optimal = np.isclose(values * GOALS, (values * GOALS).max(axis=0), atol=1e-10, rtol=0.)
        for i, metric in enumerate(METRICS):
            alternatives = [estimates[j]["model"] for j in np.flatnonzero(optimal[:, i])]
            extremes.append(dict(task=task, metric=metric, best_value=values[optimal[:, i], i][0],
                                 models=" | ".join(alternatives), any_joint_optimum=bool(optimal.all(axis=1).any())))
        by_model = {name: data.set_index(["fold", "unit"]).loc[complete, list(METRICS)].to_numpy()
                    for name, data in block.groupby("model") if name in SELECTED + BASELINES}
        for name in SELECTED:
            for base in BASELINES:
                if base not in by_model:
                    continue
                gains = (by_model[name] - by_model[base]) * GOALS
                low, high = intervals(gains)
                comparison += [dict(task=task, model=name, baseline=base, units=len(gains), metric=metric,
                                    improvement=gains[:, i].mean(), low=low[i], high=high[i])
                               for i, metric in enumerate(METRICS)]
    pd.DataFrame(held_out).to_csv(RESULTS / "heldout_summary.csv", index=False)
    pd.DataFrame(comparison).to_csv(RESULTS / "paired_comparisons.csv", index=False)
    pd.DataFrame(extremes).to_csv(RESULTS / "heldout_metric_optima.csv", index=False)
    selection = dev[dev["chosen"] | dev["guarded"]].copy()
    selection.to_csv(RESULTS / "source_selections.csv", index=False)
    print(f"Verified {len(test)} coupling witnesses on {sum(test[test.model == 'MCE_selected'].groupby('task').size())} evaluation units.")


if __name__ == "__main__":
    build()
