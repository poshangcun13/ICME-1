"""Source-only derivative forecasts and paired time-direction ablations."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "five_experiments"))
from common import assign, ridge_fit, unit_scores
from dose_surface import GRID, splits


OUT = HERE / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RHO = (0., .05, .10, .20, .28, .35)
Q = (.4, .2, .4)


def balanced_geometry(center, label, ridge=.12):
    """Source within-class covariance in one source-standardized coordinate system."""
    x = torch.as_tensor(np.ascontiguousarray(center), device=DEVICE)
    labels = torch.as_tensor(label, device=DEVICE)
    means = [x[labels == c].mean(0) for c in (0, 1)]
    shift = (means[1] - means[0]) / 2
    within = [x[labels == c] - means[c] for c in (0, 1)]
    scale = ((within[0].square().mean(0) + within[1].square().mean(0)) / 2
             + shift.square() + 1e-6).sqrt()
    parts = [r / scale for r in within]
    covariance = sum(z.T @ z / (2*len(z)) for z in parts)
    covariance.diagonal().add_(ridge)
    return scale, torch.linalg.cholesky(covariance), shift


def association_weights(y, block):
    _, inv = np.unique(block, return_inverse=True)
    p = np.bincount(inv, weights=y) / np.bincount(inv)
    least = np.minimum(p, 1-p)[inv]
    return least / np.where(y == 1, p[inv], 1-p[inv])


def contrasts(trials):
    """Independent half contrast and its exact odd-direction increment per unit rho."""
    x = trials.wave.reshape(len(trials.y), 3, -1)
    weights = association_weights(trials.y, trials.block)
    classes = [x[trials.y == c].mean(axis=0, dtype=np.float64) for c in (0, 1)]
    means = sum(q*(classes[1][d] - classes[0][d]) for d, q in enumerate(Q)) / 2
    odd = x[:, 0].astype(float) - x[:, 2]
    odd *= weights[:, None]
    movement = (odd[trials.y == 1].mean(0) + odd[trials.y == 0].mean(0)) / 2
    return means, movement


class Geometry:
    def __init__(self, source, reference_dose):
        x = source.wave.reshape(len(source.y), 3, -1)
        self.scale, self.lower, contrast = balanced_geometry(x[:, 1], source.y)
        self.u = self.whiten(contrast)
        self.g = self.whiten(contrasts(source)[1]) / reference_dose

    def whiten(self, raw_contrast):
        z = torch.as_tensor(raw_contrast, dtype=self.scale.dtype, device=self.scale.device) / self.scale
        return torch.linalg.solve_triangular(self.lower, z[:, None], upper=False).flatten()

    def to_raw(self, weights):
        z = torch.linalg.solve_triangular(self.lower.T, weights[:, None], upper=True).flatten()
        return (z / self.scale).cpu().numpy()

    def weights_in_noise_geometry(self, beta):
        return self.lower.T @ (torch.as_tensor(beta, device=self.scale.device) * self.scale)


def gaussian_scores(true, shift, weights):
    """Three population AUROCs with common covariance in whitened coordinates."""
    norm = np.linalg.norm(weights)
    if norm == 0:
        return np.full(3, .5)
    return ndtr(np.sqrt(2) * (np.stack((true+shift, true, true-shift)) @ weights) / norm)


def phase_predictions(u, shift):
    u, shift = u.cpu().numpy().astype(float), shift.cpu().numpy().astype(float)
    assoc = gaussian_scores(u, shift, u + shift)
    control = gaussian_scores(u, shift, u)
    return float(assoc[2]), float(assoc[0] - assoc[2] - control[0] + control[2])


def remove_axis(w, g):
    return w - (w @ g) * g


def sham_axes(signal, direction, seed, count=12):
    """Random unit axes with the same signed cosine to the class mean contrast."""
    signal = signal / signal.norm().clamp_min(1e-9)
    align = (signal @ direction).clamp(-1, 1)
    rng = np.random.default_rng(seed)
    for row in rng.standard_normal((count, len(signal))):
        candidate = torch.as_tensor(row, dtype=signal.dtype, device=signal.device)
        residual = candidate - (candidate @ signal) * signal
        yield align*signal + (1-align.square()).sqrt()*residual/residual.norm()


def predict(trials, betas):
    matrix = torch.as_tensor(trials.wave.reshape(len(trials.y), 3, -1), device=DEVICE)
    name, weights = zip(*betas.items())
    weights = torch.as_tensor(np.stack(weights, axis=1), device=matrix.device)
    scores = (matrix @ weights).cpu().numpy()
    return {key: scores[:, :, i] for i, key in enumerate(name)}


def auc_interaction(frame, assoc, control):
    p, z = (frame[frame.model == model].set_index("unit") for model in (assoc, control))
    return p.same - p.reverse - z.same + z.reverse


def ablate(models, geom, source_signal, finite_direction, seed):
    directions = {"taylor": geom.g, "finite": finite_direction}
    ablations = {}
    for family, raw in directions.items():
        if raw.norm() < 1e-9:
            continue
        axis = raw / raw.norm()
        axes = [(family, axis), *((f"{family}_sham_{i}", r)
                                 for i, r in enumerate(sham_axes(source_signal, axis, seed)))]
        for train, beta in models.items():
            w = geom.weights_in_noise_geometry(beta)
            for tag, g in axes:
                ablations[f"{train}_{tag}"] = geom.to_raw(remove_axis(w, g))
    return ablations


def evaluate_projection(target, scores, seed):
    frame = unit_scores(target, scores, .35, seed)
    output = []
    for tag in ("taylor", "finite"):
        control = auc_interaction(frame, f"associated_{tag}", f"independent_{tag}")
        associated = frame[frame.model == f"associated_{tag}"].set_index("unit")
        shams = pd.concat([auc_interaction(frame, f"associated_{tag}_sham_{i}",
                                           f"independent_{tag}_sham_{i}") for i in range(12)], axis=1).mean(axis=1)
        unaltered = auc_interaction(frame, "associated", "independent")
        baseline = frame[frame.model == "associated"].set_index("unit")
        output.append(pd.DataFrame(dict(axis=tag, raw_I=unaltered, removed_I=control, sham_I=shams,
                                       drop=unaltered-control, gain_vs_sham=shams-control,
                                       reverse_gain=associated.reverse-baseline.reverse,
                                       independence_change=associated.independent-baseline.independent,
                                       same_change=associated.same-baseline.same)).reset_index())
    return pd.concat(output, ignore_index=True)


def evaluate_fold(task, fold, source, target, geom, dose, run_projection):
    seed = 66103 + fold
    u_d, v_d = map(geom.whiten, contrasts(source))
    betas = {}
    controls = assign(source.y, source.block, 0, seed)
    ids = np.arange(len(source.y))
    betas["independent"] = ridge_fit(source.wave[ids, controls], source.y)[0]
    betas["taylor_ind"] = geom.to_raw(geom.u)
    betas["finite_ind"] = geom.to_raw(u_d)
    for rho in RHO:
        if rho == 0 or dose == 0:
            betas[f"free_{rho:g}"] = betas["independent"]
        else:
            slots = assign(source.y, source.block, rho, seed)
            betas[f"free_{rho:g}"] = ridge_fit(source.wave[ids, slots], source.y)[0]
        betas[f"taylor_{rho:g}"] = geom.to_raw(geom.u + rho*dose*geom.g)
        betas[f"finite_{rho:g}"] = geom.to_raw(u_d + rho*v_d)
    projections = {}
    if run_projection:
        raw = {"associated": betas["free_0.35"], "independent": betas["independent"]}
        projections = ablate(raw, geom, u_d, v_d, 53981 + fold)
    score = predict(target, {**betas, **projections})
    forecasts, units = [], []
    for rho in RHO:
        tag = f"{rho:g}"
        pairs = [("free", f"free_{tag}", "independent"), ("taylor", f"taylor_{tag}", "taylor_ind"),
                 ("finite", f"finite_{tag}", "finite_ind")]
        names = {model for _, a, b in pairs for model in (a, b)}
        current = unit_scores(target, {n: score[n] for n in names}, rho, seed+3000)
        for kind, p, z in pairs:
            a = current[current.model == p].set_index("unit")
            interaction = auc_interaction(current, p, z)
            units.append(pd.DataFrame(dict(kind=kind, interaction=interaction,
                                           same=a.same, independence=a.independent,
                                           reverse=a.reverse)).reset_index().assign(rho=rho))
        v = rho*dose*geom.g
        finite = rho*v_d
        t_auc, t_int = phase_predictions(geom.u, v)
        f_auc, f_int = phase_predictions(u_d, finite)
        beta_free = geom.weights_in_noise_geometry(betas[f"free_{tag}"])
        beta_ind = geom.weights_in_noise_geometry(betas["independent"])
        learned_change = beta_free - beta_ind
        direction = geom.g / geom.g.norm().clamp_min(1e-9)
        alignment = (learned_change @ direction) / learned_change.norm().clamp_min(1e-9)
        forecasts.append(dict(rho=rho, train_n=len(source.y),
                              u_norm=float(geom.u.norm()), g_norm_per_ms=float(geom.g.norm()),
                              taylor_ratio=float(v.norm()/geom.u.norm()),
                              finite_ratio=float(finite.norm()/u_d.norm()),
                              taylor_auc=t_auc, taylor_I=t_int, finite_auc=f_auc, finite_I=f_int,
                              taylor_chord_cosine=float(torch.nn.functional.cosine_similarity(
                                  v_d, geom.g, dim=0)),
                              learned_change_cosine=float(alignment),
                              learned_shift_gain=float(learned_change @ direction),
                              taylor_chord_ratio=float(v_d.norm()/(dose*geom.g.norm())) if dose else np.nan))
    projected = None
    if run_projection:
        projected = evaluate_projection(target, {"associated": score["free_0.35"],
                                                  "independent": score["independent"],
                                                  **{k: score[k] for k in projections}}, seed+3000)
        projected = projected.assign(task=task, fold=fold, dose_ms=dose)
    return ([dict(row, task=task, fold=fold, dose_ms=dose) for row in forecasts],
            pd.concat(units).assign(task=task, fold=fold, dose_ms=dose), projected)


def smooth_test(dataset):
    """A preselected temporal smoothing intervention, using equal train and test processing."""
    from common import Trials
    all_units, all_ratios = [], []
    for task, fold, src, tgt in splits(dataset, 3):
        for sigma in (0., 16.7, 33.3, 66.7):
            step = 450/27 if dataset == "p300" else 3300/30
            if sigma:
                source = Trials(gaussian_filter1d(src.wave, sigma/step, axis=-1, mode="reflect"),
                                src.y, src.block, src.cluster)
                target = Trials(gaussian_filter1d(tgt.wave, sigma/step, axis=-1, mode="reflect"),
                                tgt.y, tgt.block, tgt.cluster)
            else:
                source, target = src, tgt
            x = source.wave.reshape(len(source.y), 3, -1)
            scale, lower, _ = balanced_geometry(x[:, 1], source.y)
            u, v = contrasts(source)
            both = torch.as_tensor(np.column_stack((u, .35*v)), dtype=scale.dtype, device=scale.device)
            whitened = torch.linalg.solve_triangular(lower, both / scale[:, None], upper=False)
            norms = whitened.norm(dim=0).cpu().numpy()
            all_ratios.append(dict(task=task, fold=fold, sigma_ms=sigma, true_norm=norms[0],
                                   shift_norm=norms[1], ratio=norms[1]/norms[0]))
            seed = 66103 + fold
            models = {name: ridge_fit(source.wave[np.arange(len(source.y)),
                                                  assign(source.y, source.block, rho, seed)], source.y)[0]
                      for name, rho in (("associated", .35), ("independent", 0.))}
            frame = unit_scores(target, predict(target, models), .35, seed+3000)
            assoc = frame[frame.model == "associated"].set_index("unit")
            effect = auc_interaction(frame, "associated", "independent")
            all_units.append(pd.DataFrame(dict(interaction=effect, reverse=assoc.reverse,
                                               independence=assoc.independent)).reset_index().assign(
                                                   task=task, fold=fold, sigma_ms=sigma))
    pd.DataFrame(all_ratios).to_csv(OUT / f"{dataset}_smoothing_geometry.csv", index=False)
    pd.concat(all_units).to_csv(OUT / f"{dataset}_smoothing_units.csv", index=False)


def run(dataset):
    geometry = {(task, fold): Geometry(source, 2.) for task, fold, source, _ in splits(dataset, 2)}
    estimates, units, projections = [], [], []
    levels = GRID[:6] if dataset == "p300" else GRID
    for code, dose in levels:
        for task, fold, source, target in splits(dataset, code):
            a, b, c = evaluate_fold(task, fold, source, target, geometry[task, fold], dose,
                                    code in (3, levels[-1][0]))
            estimates.extend(a)
            units.append(b)
            if c is not None:
                projections.append(c)
        print(f"{dataset}: {dose:g} ms complete", flush=True)
    pd.DataFrame(estimates).to_csv(OUT / f"{dataset}_forecasts.csv", index=False)
    pd.concat(units).to_csv(OUT / f"{dataset}_linear_units.csv", index=False)
    pd.concat(projections).to_csv(OUT / f"{dataset}_projection_units.csv", index=False)
    smooth_test(dataset)
    print(f"{dataset}: smoothing complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("mcd", "physio", "p300"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    for dataset_name in args.datasets:
        run(dataset_name)
