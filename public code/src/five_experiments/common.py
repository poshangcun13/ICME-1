"""Shared matched-marginal comparisons for the five follow-up experiments."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

from association_followup import Trials


def assign(y, groups, coupling, seed):
    """Allocate the same three offset totals separately within each group."""
    slots = np.empty(len(y), dtype=np.int8)
    for group in np.unique(groups):
        mask = groups == group
        sub = y[mask]
        count = len(sub)
        n1 = int(sub.sum())
        total = np.round(count * np.array([.4, .2, .4])).astype(int)
        total[1] += count - total.sum()
        mid = round(total[1] * n1 / count)
        base = round(total[0] * n1 / count)
        early = np.clip(base + round(min(n1, count - n1) * abs(coupling)) * np.sign(coupling),
                        max(0, n1 - mid - total[2]), min(total[0], n1 - mid))
        positive = np.array([early, mid, n1 - mid - early], dtype=int)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(group)]))
        positions = np.flatnonzero(mask)
        for label, counts in ((0, total - positive), (1, positive)):
            selected = rng.permutation(positions[sub == label])
            slots[selected] = np.repeat(np.arange(3), counts)
        np.testing.assert_array_equal(np.bincount(slots[mask], minlength=3), total)
    return slots


def auc(y, score):
    ranks = rankdata(score)
    n = int(y.sum())
    return (ranks[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def unit_scores(trials, predictions, coupling, seed, draws=6):
    units = [(group, np.flatnonzero(trials.cluster == group)) for group in np.unique(trials.cluster)]
    cases = [assign(trials.y, trials.block, sign * coupling, seed + draw)
             for draw in range(draws) for sign in (1, 0, -1)]
    output = []
    for model, values in predictions.items():
        evaluated = values[np.arange(len(trials.y))[None, :], np.stack(cases)]
        for group, idx in units:
            labels = trials.y[idx]
            if not 0 < labels.sum() < len(labels):
                continue
            averages = np.array([auc(labels, view[idx]) for view in evaluated]).reshape(draws, 3).mean(axis=0)
            output.append((group, model, *averages))
    return pd.DataFrame(output, columns=["unit", "model", "same", "independent", "reverse"])


def summarize(frame, keys):
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        paired = group.pivot(index=["fold", "unit"], columns="model", values=["same","independent","reverse"])
        p, z = (paired.xs(x, axis=1, level=1) for x in ("associated", "independent"))
        effect = (p.same - p.reverse - z.same + z.reverse).to_numpy()
        lo, hi = interval(effect)
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), units=len(effect),
                         **{f"A_{m}_{k}": d[k].mean() for m,d in (("plus",p),("zero",z)) for k in d},
                         delta_plus=(p.same-p.reverse).mean(), delta_zero=(z.same-z.reverse).mean(),
                         interaction=effect.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def interval(values, repeat=5000):
    values = np.asarray(values)
    rng = np.random.default_rng(6218)
    return np.quantile(rng.choice(values, size=(repeat, len(values))).mean(axis=1), [.025,.975])


def ridge_fit(wave, labels, family="ridge", fix_group=None):
    """Class-balanced, source-standardized linear ridge with intercept."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    f = torch.as_tensor(np.ascontiguousarray(wave.reshape(len(labels), -1), dtype=np.float32), device=device)
    y = torch.as_tensor(labels.astype(np.float32), device=device)
    weights = torch.where(y > .5, .5 / y.mean(), .5 / (1 - y.mean()))
    mean = (weights[:, None] * f).mean(dim=0)
    scale = ((weights[:, None] * (f - mean).square()).mean(dim=0) + 1e-6).sqrt()
    x = (f - mean) / scale
    penalty = .12
    if family == "ridge":
        d = x * weights.sqrt()[:, None]
        gram = d.T @ d / len(y)
        gram.diagonal().add_(penalty)
        beta = torch.linalg.solve(gram, x.T @ (weights * (2*y-1)) / len(y))
        bias = torch.zeros((), device=device)
    elif family in ("logistic", "group_dro"):
        beta = torch.zeros(x.shape[1], device=device, requires_grad=True)
        bias = torch.zeros((), device=device, requires_grad=True)
        opt = torch.optim.Adam([beta, bias], lr=.015)
        if family == "group_dro":
            groups = torch.as_tensor(fix_group, device=device, dtype=torch.long)
            q = torch.zeros(6, device=device)
            sizes = torch.bincount(groups, minlength=6)
            q[sizes == 0] = -torch.inf
        for _ in range(75):
            margin = (2*y-1) * (x @ beta + bias)
            per = torch.nn.functional.softplus(-margin)
            if family == "group_dro":
                loss = torch.zeros(6, device=device).scatter_add_(0, groups, per) / sizes.clamp_min(1)
                q += .08 * loss.detach()
                risk = q.softmax(0) @ loss
            else:
                risk = (weights * per).mean()
            obj = risk + .015 * beta.square().sum()
            opt.zero_grad()
            obj.backward()
            opt.step()
    else:
        raise ValueError(family)
    return (beta.detach() / scale).cpu().numpy(), float((bias.detach() - mean @ (beta.detach() / scale)).cpu())


def score_linear(waves, fit):
    beta, bias = fit
    matrix = waves.reshape(*waves.shape[:2], -1)
    return matrix.astype(np.float32) @ beta + bias
