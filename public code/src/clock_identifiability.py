"""Construct population clock/prevalence collisions on observed EEG class templates."""

import argparse

import numpy as np
import pandas as pd

from joint_clock_prior import conditional_templates
from prepare_eeg import OUT
from unlabeled_clock import experiments


def counterexamples(waves, labels):
    x = waves - waves.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(x ** 2, axis=(0, 2), keepdims=True)).clip(.03)
    centers = conditional_templates((x / rms).astype(np.float64), labels)
    length = centers.shape[-1]
    baseline_prior = .5
    base_mean = centers.mean(axis=0)
    u, _, _ = np.linalg.svd(base_mean, full_matrices=False)
    sensor = u[:, 0]
    q0 = np.full(length, .6 / length)
    q0[0] += .4
    h0 = np.fft.rfft(q0)
    f0 = np.fft.rfft(base_mean, axis=-1)
    observed = f0 * h0
    single_observed = sensor @ observed
    rows = []
    rank = [np.linalg.svd(np.fft.rfft(centers, axis=-1)[..., f].T, compute_uv=False)
            for f in range(1, len(h0))]
    for prior in np.linspace(.03, .97, 95):
        template = (1 - prior) * centers[0] + prior * centers[1]
        wave = np.fft.rfft(template, axis=-1)
        collapsed = sensor @ wave
        if np.min(np.abs(collapsed[1:])) < 1e-12:
            continue
        detected = np.ones(len(h0), dtype=np.complex128)
        detected[1:] = single_observed[1:] / collapsed[1:]
        recovered = np.fft.irfft(detected, n=length)
        if np.min(recovered) < .002:
            continue
        together = wave * detected
        observed1 = sensor @ together
        narrow = np.linalg.norm(observed1[1:] - single_observed[1:]) / np.linalg.norm(single_observed[1:])
        broad = np.linalg.norm(together[None, :, 1:] - observed[None, :, 1:]) / np.linalg.norm(observed[:, 1:])
        assert narrow < 1e-10
        assert np.isclose(recovered.sum(), 1)
        rows.append(dict(prior=prior, prior_delta=abs(prior - baseline_prior), q_tv=np.abs(recovered - q0).sum() / 2,
                         projection_residual=narrow, multisensor_residual=broad, min_probability=recovered.min(),
                         mean_normalized_second_singular=float(np.mean([x[1] / x[0] for x in rank]))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300'])
    args = parser.parse_args()
    reports = []
    for task, fold, source, _, _ in experiments(args.dataset, args.dataset != 'p300'):
        waves, _, labels = source
        frame = counterexamples(waves, labels)
        result = frame.sort_values('prior_delta', ascending=False).iloc[0]
        print(task, fold, result.round(7).to_dict(), flush=True)
        reports.append(frame.assign(task=task, fold=fold))
    pd.concat(reports, ignore_index=True).to_csv(OUT / f'clock_identifiability_{args.dataset}.csv', index=False)


if __name__ == '__main__':
    main()
