"""Source-selected MCE benchmark on the three existing EEG datasets."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "five_experiments"))
from common import assign
from dose_surface import splits
from evaluation import (CouplingDomain, GOALS, METRICS, OFFSET_PROBABILITIES, RankReference,
                        calibrated, choose, evaluate_unit, pareto_mask)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PENALTIES = (0., .03, .1, .3, 1., 3., 10., 30., 100., 300., 1000.)
BASELINE = "wave_independent_sampled"
RESULTS = ROOT / "results"


def source_partitions(source, seed):
    groups = np.random.default_rng(seed).permutation(np.unique(source.cluster))
    count = max(2, len(groups)//5)
    cal = np.isin(source.cluster, groups[:count])
    dev = np.isin(source.cluster, groups[count:2*count])
    return np.flatnonzero(~(cal | dev)), np.flatnonzero(cal), np.flatnonzero(dev)


def pooled_features(waves):
    chunks = []
    channels = waves.shape[-2]
    row, col = torch.triu_indices(channels, channels, offset=1, device=waves.device)
    for batch in waves.split(512):
        centered = batch - batch.mean(dim=-1, keepdim=True)
        power = centered.square().mean(dim=-1).clamp_min(1e-10)
        standardized = centered * power.rsqrt()[..., None]
        corr = standardized @ standardized.transpose(-1, -2) / batch.shape[-1]
        power_diff = centered.diff(dim=-1).square().mean(dim=-1).clamp_min(1e-10)
        autocorr = [(standardized[..., lag:] * standardized[..., :-lag]).mean(dim=-1) for lag in (1, 3)]
        chunks.append(torch.cat((power.log(), power_diff.log(), *autocorr, corr[..., row, col]), dim=-1))
    return torch.cat(chunks)


def spatial_projection(waves, y, fit, q):
    train = waves[fit]
    contrasts, noise = [], []
    for label in (0, 1):
        v = train[y == label]
        template = (v.mean(dim=0) * q[:, None, None]).sum(dim=0)
        residual = (v - template) * q.sqrt()[None, :, None, None]
        covariance = torch.einsum("ndct,ndkt->ck", residual, residual) / (len(v)*waves.shape[-1])
        contrasts.append(template)
        noise.append(covariance)
    covariance = (noise[0] + noise[1]) / 2
    eigenvalues, vectors = torch.linalg.eigh(covariance)
    spectrum = (.9*eigenvalues + .1*eigenvalues.mean()).clamp_min(1e-8)
    whiten = (vectors * spectrum.rsqrt()) @ vectors.T
    directions, _, _ = torch.linalg.svd(whiten @ (contrasts[1] - contrasts[0]), full_matrices=False)
    return whiten @ directions


def normalize_features(source, y, target, fit, q):
    # Fit one transform across all offsets, using a class-balanced source prior.
    fit_y = y[fit]
    average = sum((source[fit[fit_y == label]].mean(dim=0) * q[:, None]).sum(dim=0)
                  for label in (0, 1)) / 2
    variance = sum(((source[fit[fit_y == label]] - average).square().mean(dim=0) * q[:, None]).sum(dim=0)
                   for label in (0, 1)) / 2
    scale = variance.clamp_min(1e-6).rsqrt()
    source.sub_(average).mul_(scale)
    target.sub_(average).mul_(scale)


def extend_intercept(features):
    return torch.cat((features, torch.ones_like(features[..., :1])), dim=-1)


def ridge_single(x, labels, ridge):
    signs = 2*labels - 1
    class_sizes = torch.stack([(labels == c).sum() for c in (0, 1)])
    weights = (.5 / class_sizes)[labels.long()]
    weighted = x * weights.sqrt()[:, None]
    return torch.linalg.solve(weighted.T @ weighted + ridge, x.T @ (weights * signs))


class RobustRidge:
    """Normal equations and a dual lower bound for worst-coupling ridge."""

    def __init__(self, x, labels, q):
        conditional = [x[labels == c, d] for c in (0, 1) for d in range(3)]
        self.gram = torch.stack([v.T @ v / len(v) for v in conditional])
        self.cross = torch.stack([(2*(k//3)-1)*v.mean(dim=0) for k, v in enumerate(conditional)])
        self.independent = q.repeat(2) / 2
        self.penalty = torch.eye(x.shape[-1], device=x.device) * .12
        self.penalty[-1, -1] = 0.
        mean = x.transpose(1, 2) @ q
        centered = (x - mean[:, None]) * q.sqrt()[None, :, None]
        pooled = [centered[labels == c].flatten(0, 1) for c in (0, 1)]
        self.sensitivity = sum(v.T @ v / (2*(len(v)//3)) for v in pooled)

    def solve(self, mass, regularizer):
        gram = (mass @ self.gram.flatten(1)).reshape(self.gram.shape[1:])
        return torch.linalg.solve(gram + regularizer, mass @ self.cross)

    def ordinary(self, weight):
        return self.solve(self.independent, self.penalty + weight*self.sensitivity)

    def minimax(self, weight, domain):
        regularizer = self.penalty + weight * self.sensitivity
        vertices = np.column_stack((domain.offset - domain.vertices, domain.vertices))
        vertices_gpu = torch.as_tensor(vertices, dtype=self.gram.dtype, device=self.gram.device)

        def evaluate(w):
            mass = torch.as_tensor(w, dtype=self.gram.dtype, device=self.gram.device) @ vertices_gpu
            beta = self.solve(mass, regularizer)
            risks = 1 + (self.gram @ beta) @ beta - 2 * (self.cross @ beta)
            risks = (vertices_gpu @ risks + beta @ regularizer @ beta).double().cpu().numpy()
            return beta, risks

        def objective(w):
            _, risks = evaluate(w)
            return -float(w @ risks), -risks

        n = len(vertices)
        initial = np.ones(n) / n
        search = minimize(objective, initial, method="SLSQP", jac=True, bounds=[(0., 1.)] * n,
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.,
                                        "jac": lambda w: np.ones_like(w)}],
                          options={"ftol": 1e-10, "maxiter": 60})
        # Recompute both bounds at an explicitly feasible dual point.
        w = np.clip(search.x, 0, 1)
        w = w / w.sum()
        beta, costs = evaluate(w)
        return beta, max(0., float(costs.max() - w @ costs))


class TemporalDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.filters = nn.Sequential(nn.Conv1d(channels, 32, 1, bias=False), nn.BatchNorm1d(32),
                                     nn.Conv1d(32, 32, 5, padding=2, groups=32, bias=False),
                                     nn.Conv1d(32, 24, 1, bias=False), nn.BatchNorm1d(24), nn.GELU())
        self.readout = nn.Linear(24*5, 1)

    def forward(self, views):
        f = self.filters(views)
        position = F.adaptive_avg_pool1d(f, 4).flatten(1)
        energy = f.square().mean(dim=-1)
        return self.readout(torch.cat((position, energy), dim=1)).flatten()


def temporal_bank(source, target, fit, labels, q, seed):
    train = source[fit]
    scale = train.square().mean(dim=(0, 1, 3)).clamp_min(1e-10).rsqrt()[None, None, :, None]
    train.mul_(scale)
    class_weight = len(labels) / (2 * torch.bincount(labels))
    predictions = {}

    def predict(data, model):
        outputs = []
        for batch in data.split(256):
            normalized = (batch * scale).flatten(0, 1)
            outputs.append(model(normalized).reshape(-1, 3).cpu().numpy())
        return np.concatenate(outputs)

    for strength in (0., .1, 1.):
        torch.manual_seed(seed)
        model = TemporalDecoder(train.shape[-2]).to(train.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
        for epoch in range(1, 13):
            model.train()
            for i in torch.randperm(len(fit), device=train.device).split(192):
                logit = model(train[i].flatten(0, 1)).reshape(-1, 3)
                yy = labels[i]
                per_view = F.softplus((1-2*yy[:, None]) * logit)
                variability = logit - (logit @ q)[:, None]
                objective = (class_weight[yy] * ((per_view + strength*variability.square()) @ q)).mean()
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
            if epoch in (6, 12):
                model.eval()
                with torch.inference_mode():
                    predictions[f"temporal_{strength:g}_ep{epoch}"] = predict(source, model), predict(target, model)
    return predictions


def score_bank(source, target, fit, fold, temporal=True):
    sw = torch.tensor(source.wave, dtype=torch.float32, device=DEVICE)
    tw = torch.tensor(target.wave, dtype=torch.float32, device=DEVICE)
    labels = torch.as_tensor(source.y[fit], device=DEVICE)
    q = torch.as_tensor(OFFSET_PROBABILITIES, dtype=torch.float32, device=DEVICE)
    predictions, dual_gaps = {}, {}

    def record(name, beta, x, t):
        predictions[name] = ((x @ beta).cpu().numpy(), (t @ beta).cpu().numpy())

    for family in ("wave", "pooled"):
        if family == "wave":
            x, t = sw.flatten(2).clone(), tw.flatten(2).clone()
        else:
            x, t = pooled_features(sw), pooled_features(tw)
        normalize_features(x, source.y, t, fit, q)
        x, t = extend_intercept(x), extend_intercept(t)
        train = x[fit]
        equations = RobustRidge(train, labels, q)
        if family == "wave":
            for method, coupling in (("associated_sampled", .35), ("independent_sampled", 0.)):
                slots = assign(source.y[fit], source.block[fit], coupling, 68193 + fold)
                beta = ridge_single(train[np.arange(len(fit)), slots], labels, equations.penalty)
                record(f"{family}_{method}", beta, x, t)
            record("wave_center_only", ridge_single(train[:, 1], labels, equations.penalty), x, t)
        for weight in PENALTIES:
            record(f"{family}_penalty_{weight:g}", equations.ordinary(weight), x, t)
        domain = CouplingDomain.make(.5)
        for weight in (0., .3, 3., 30.):
            beta, gap = equations.minimax(weight, domain)
            name = f"{family}_minimax_{weight:g}"
            dual_gaps[name] = gap
            record(name, beta, x, t)
        del x, t, train, equations
    projection = spatial_projection(sw, labels, fit, q)
    for components in (6, 12, 24):
        filters = projection[:, :components].T
        x, t = (filters @ sw).flatten(2), (filters @ tw).flatten(2)
        normalize_features(x, source.y, t, fit, q)
        x, t = extend_intercept(x), extend_intercept(t)
        equations = RobustRidge(x[fit], labels, q)
        for weight in (0., .1, 1., 10., 100.):
            record(f"projected_{components}_penalty_{weight:g}", equations.ordinary(weight), x, t)
        del x, t, equations
    if temporal:
        predictions.update(temporal_bank(sw, tw, fit, labels, q, 14429 + fold))
    return predictions, dual_gaps


def calibrator(scores, labels, robust=False):
    """Freeze either source log-loss calibration or worst-coupling Brier calibration."""
    q = OFFSET_PROBABILITIES
    prior = labels.mean()
    center = (scores.mean(axis=0) @ q)
    scale = max(np.sqrt((np.square(scores - center).mean(axis=0) @ q)), 1e-9)
    normalized = (scores.astype(float) - center) / scale
    yy = labels[:, None]

    def nll(theta):
        z = theta[0]*normalized + theta[1]
        residual = expit(z) - yy
        value = np.mean(np.logaddexp(0, z) - yy*z, axis=0) @ q
        derivative = np.array([np.mean(residual*normalized, axis=0) @ q, np.mean(residual, axis=0) @ q])
        return value, derivative

    solution = minimize(nll, [1., np.log(prior/(1-prior))], jac=True, method="L-BFGS-B",
                        bounds=((1e-6, 20.), (-20., 20.)), options={"ftol": 1e-11})
    slope, bias = solution.x
    if robust:
        domain = CouplingDomain.make(prior)
        masses = np.stack((q - domain.vertices, domain.vertices), axis=1)

        def costs(theta):
            probs = expit(theta[0]*normalized + theta[1])
            err = probs - yy
            grad_bias = 2 * err * probs * (1 - probs)
            pieces = [np.stack([a[labels == c].mean(axis=0) for c in (0, 1)])
                      for a in (err**2, grad_bias*normalized, grad_bias)]
            return [np.einsum("vyd,yd->v", masses, loss) for loss in pieces]

        def constraint(theta):
            return theta[2] - costs(theta)[0]

        def jac(theta):
            _, a, b = costs(theta)
            return np.column_stack((-a, -b, np.ones_like(a)))

        initial = np.r_[solution.x, costs(solution.x)[0].max()]
        minimax = minimize(lambda v: v[2], initial, jac=lambda v: np.array([0., 0., 1.]),
                           method="SLSQP", bounds=((1e-6, 20.), (-20., 20.), (0., 1.)),
                           constraints=[{"type": "ineq", "fun": constraint, "jac": jac}],
                           options={"ftol": 1e-10, "maxiter": 40})
        if costs(minimax.x)[0].max() < initial[2]:
            slope, bias = minimax.x[:2]
    return slope/scale, bias - slope*center/scale


def units(labels, cluster):
    return [(int(g), np.flatnonzero(cluster == g), CouplingDomain.make(labels[cluster == g].mean()))
            for g in np.unique(cluster) if np.unique(labels[cluster == g]).size == 2]


def rows_for(scores, probability, ranks, y, blocks):
    return [dict(unit=group, **evaluate_unit(y[rows], scores[rows], probability[rows], ranks[rows], domain))
            for group, rows, domain in blocks]


def means(rows):
    return np.array([np.mean([r[k] for r in rows]) for k in METRICS])


def freeze_outputs(scores, held, cal, y, robust=False):
    reference = RankReference.fit(scores[cal].astype(float))
    calibration = calibrator(scores[cal], y[cal], robust)
    return (calibrated(scores, calibration), calibrated(held, calibration),
            reference.percentile(scores), reference.percentile(held))


def normalize_for_blend(scores, target, cal):
    center = scores[cal].mean()
    scale = max(float(scores[cal].std()), 1e-9)
    return (scores - center) / scale, (target - center) / scale


def run_task(dataset, task, fold, source, target, temporal):
    start = perf_counter()
    fit, cal, dev = source_partitions(source, 48037 + fold)
    predictions, gaps = score_bank(source, target, fit, fold, temporal)
    dev_blocks = units(source.y[dev], source.cluster[dev])
    validation = {}
    frozen = {}

    def validate(name, source_score, target_score, robust=False):
        probability, test_probability, ranks, test_ranks = freeze_outputs(
            source_score, target_score, cal, source.y, robust)
        validation[name] = means(rows_for(source_score[dev], probability[dev], ranks[dev],
                                          source.y[dev], dev_blocks))
        frozen[name] = (target_score, test_probability, test_ranks)

    for name, (scores, held) in predictions.items():
        validate(name, scores, held)
    floor = validation[BASELINE][2]
    # Search blends of the source-selected endpoints from each family.
    endpoints = {}
    for family in ("wave", "pooled", "projected", "temporal"):
        candidates = [name for name in validation if name.startswith(family)]
        if not candidates:
            continue
        vals = np.array([validation[name] for name in candidates])
        if vals[:, 2].max() > .5:
            index, _ = choose(vals, min(floor, vals[:, 2].max()))
        else:
            index = vals[:, 2].argmax()
        selected = candidates[index]
        endpoints[family] = normalize_for_blend(*predictions[selected], cal)
        validate(f"{selected}_risk_cal", *predictions[selected], True)
    pairs = [("wave", "pooled"), ("wave", "temporal"), ("pooled", "temporal"),
             ("wave", "projected"), ("projected", "temporal")]
    for left, right in pairs:
        if right not in endpoints:
            continue
        for alpha in np.linspace(.1, .9, 9):
            first, second = (alpha*a + (1-alpha)*b for a, b in zip(endpoints[left], endpoints[right]))
            validate(f"blend_{left}_{right}_{alpha:.1f}", first, second)
            validate(f"blend_{left}_{right}_{alpha:.1f}_risk_cal", first, second, True)
    pre_names = list(validation)
    provisional, _ = choose([validation[name] for name in pre_names], floor)
    provisional_name = pre_names[provisional]
    if provisional_name.startswith("blend_"):
        _, left, right, weight, *_ = provisional_name.split("_")
        alpha = float(weight)
        for refined in np.arange(max(0., alpha-.08), min(1., alpha+.08)+.001, .02):
            first, second = (refined*a + (1-refined)*b for a, b in zip(endpoints[left], endpoints[right]))
            validate(f"blend_refined_{left}_{right}_{refined:.2f}", first, second, provisional_name.endswith("_cal"))
    names = list(validation)
    values = np.array(list(validation.values()))
    chosen, eligible = choose(values, floor)
    selected = names[chosen]
    anchor = "wave_penalty_0"
    gains = (values - validation[anchor]) * GOALS
    dominating = np.flatnonzero((gains >= -1e-10).all(axis=1) & (gains > 1e-10).any(axis=1)
                                & (values[:, 2] > .5))
    guarded = anchor
    if len(dominating):
        candidate, _ = choose(values[dominating], validation[anchor][2])
        guarded = names[dominating[candidate]]
    test_blocks = units(target.y, target.cluster)
    is_pareto = pareto_mask(values)
    metrics = [dict(task=task, fold=fold, model=name, eligible=bool(eligible[i]), pareto=bool(is_pareto[i]),
                    chosen=i == chosen, guarded=name == guarded, fit_units=len(np.unique(source.cluster[fit])),
                    calibration_units=len(np.unique(source.cluster[cal])),
                    selection_units=len(dev_blocks), test_units=len(test_blocks),
                    dual_gap=gaps.get(name, np.nan), **dict(zip(METRICS, validation[name])))
               for i, name in enumerate(names)]

    # All fixed recipes are reported descriptively. The primary method uses only the source-selected recipe.
    eval_names = [n for n in predictions] + [selected, guarded]
    result = []
    for name in dict.fromkeys(eval_names):
        score, probability, rank = frozen[name]
        cells = rows_for(score, probability, rank, target.y, test_blocks)
        result += [dict(task=task, fold=fold, model=name, **r) for r in cells]
        if name == selected:
            result += [dict(task=task, fold=fold, model="MCE_selected", **r) for r in cells]
        if name == guarded:
            result += [dict(task=task, fold=fold, model="MCE_guarded", **r) for r in cells]
    const = np.full((len(target.y), 3), source.y[fit].mean())
    result += [dict(task=task, fold=fold, model="constant", **r)
               for r in rows_for(const, const, np.full_like(const, .5), target.y, test_blocks)]
    print(f"{dataset} {task} fold {fold}: {len(names)} candidates, selected {selected}, guard {guarded}, "
          f"worst dual gap {max(gaps.values()):.2g}, {perf_counter()-start:.1f} s", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(result)


def write_results(dataset, temporal):
    RESULTS.mkdir(exist_ok=True)
    validations, tests = [], []
    for task, fold, source, target in splits(dataset, 5 if dataset == "p300" else 7):
        validation, test = run_task(dataset, task, fold, source, target, temporal)
        validations.append(validation)
        tests.append(test)
        pd.concat(validations, ignore_index=True).to_csv(RESULTS / f"{dataset}_development.csv", index=False)
        reports = pd.concat(tests, ignore_index=True)
        for key in ("auc_cells", "loss_cells", "worst_positive", "best_positive", "risk_positive"):
            reports[key] = reports[key].map(lambda a: ";".join(f"{x:.12g}" for x in a.flat))
        reports.to_csv(RESULTS / f"{dataset}_units.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("mcd", "physio", "p300"))
    parser.add_argument("--linear-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for data in args.datasets:
        write_results(data, not args.linear_only)
