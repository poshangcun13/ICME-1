"""Repeat the contiguous-crop experiment with a shared convolutional decoder."""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from contiguous_clock import BINS, PROTOCOL, estimate_law, splits
from prepare_eeg import OUT
from summarize_evidence import paired_interval


class EEGDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 24, 1, bias=False), nn.BatchNorm1d(24),
            nn.Conv1d(24, 24, 5, padding=2, groups=24, bias=False),
            nn.Conv1d(24, 32, 1, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2, groups=32, bias=False),
            nn.Conv1d(32, 24, 1, bias=False), nn.BatchNorm1d(24), nn.GELU(),
            nn.AvgPool1d(2), nn.Dropout(.25), nn.Flatten(), nn.Linear(24 * (BINS // 2), 4),
        )

    def forward(self, x):
        return self.layers(x)


def train_decoder(waves, labels, device, seed):
    torch.manual_seed(seed)
    examples = torch.as_tensor(waves, dtype=torch.float32, device=device)
    assignments = torch.arange(3, device=device).repeat(len(examples))
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device).repeat_interleave(3)
    examples = examples.reshape(len(targets), -1, BINS)
    model = EEGDecoder(examples.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    likelihood = nn.BCEWithLogitsLoss(pos_weight=(targets == 0).sum() / (targets == 1).sum())
    epochs = 14
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(targets), device=device)
        for idx in order.split(256):
            if len(idx) < 2:
                continue
            scores = model(examples[idx])
            conditional = scores[:, :3].gather(1, assignments[idx, None])[:, 0]
            loss = (likelihood(conditional, targets[idx]) + likelihood(scores[:, 3], targets[idx])) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def check(train, target, groups, device, seed, p300):
    y, wave, _ = train
    labels, target_wave, _ = target
    scale = np.std(wave, axis=(0, 1), keepdims=True).clip(.03)
    source, destination = wave / scale, target_wave / scale
    source_mean = source.mean(axis=0, keepdims=True, dtype=np.float64)
    model = train_decoder(source, y, device, seed)
    rng = np.random.default_rng(seed)
    cohorts = np.array_split(rng.permutation(np.unique(groups)), 2)
    data = []
    for scenario, law in PROTOCOL.items():
        slots = rng.choice(3, len(labels), p=law)
        target_signal = destination[np.arange(len(labels)), slots]
        matrix = torch.as_tensor(target_signal, device=device).reshape(len(labels), -1, BINS)
        with torch.inference_mode():
            prediction = torch.cat([model(x) for x in matrix.split(500)]).cpu().numpy()
        for index, test_groups in enumerate(cohorts):
            adapt = np.isin(groups, cohorts[1 - index])
            inferred = estimate_law(source_mean, target_signal[adapt].astype(np.float64))
            methods = dict(jitter_retrained=prediction[:, 3], uniform_mixture=prediction[:, :3].mean(axis=-1),
                           unlabeled_mixture=prediction[:, :3] @ inferred, nominal_only=prediction[:, 1],
                           single_offset=prediction[:, inferred.argmax()])
            for group in test_groups:
                mask = group == groups
                for name, score in methods.items():
                    char = np.nan
                    if p300:
                        targets = labels[mask].reshape(-1, 15, 2, 6)[:, 0].argmax(axis=-1)
                        char = (score[mask].reshape(-1, 15, 2, 6).sum(axis=1).argmax(axis=-1) == targets).all(axis=-1).mean()
                    data.append(dict(group=group, method=name, scenario=scenario, character_accuracy=char,
                                     auc=roc_auc_score(labels[mask], score[mask])))
    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    parser.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    completed = []
    for name, fold, source, target, group in splits(args.dataset, args.nested):
        frame = check(source, target, group, device, 560101 + fold, args.dataset == 'p300')
        completed.append(frame.assign(task=name, fold=fold))
        print(name, fold, 'done', flush=True)
    results = pd.concat(completed, ignore_index=True)
    results.to_csv(OUT / f'contiguous_neural_{args.dataset}{"_nested" if args.nested else ""}.csv', index=False)
    biased = results[results.scenario.isin(['early', 'late', 'mostly_early', 'mostly_late'])]
    for task, observations in biased.groupby('task'):
        grouped = observations.groupby(['group', 'method']).auc.mean().unstack()
        change = (grouped.unlabeled_mixture - grouped.jitter_retrained).to_numpy()
        print(task, grouped.mean().round(4).to_dict(), round(change.mean(), 4), paired_interval([change]).round(4), flush=True)


if __name__ == '__main__':
    main()
