"""Build exact time-origin controls and translation-invariant phase features."""

import argparse
import json

import numpy as np
from scipy import fft

from prepare_eeg import OUT, collect, mcd_nback, mcd_stage, p300, physio, power, waveform


BANDS = ((1, 4), (4, 8), (8, 13), (13, 21), (21, 32), (32, 45))
PHASE_PAIRS = ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3))


def shift_trials(x, displacement):
    indices = (np.arange(x.shape[-1])[None, None, :] + displacement[:, None, None]) % x.shape[-1]
    return np.take_along_axis(x, indices, axis=-1)


def cross_spectral(spectrum, n, fs):
    freq = fft.rfftfreq(n, 1 / fs)
    channel_power = np.abs(spectrum) ** 2
    connection = []
    for offset in (1, 7):
        other = np.roll(spectrum, offset, axis=1)
        other_power = np.roll(channel_power, offset, axis=1)
        cross = spectrum * other.conj()
        for start, end in BANDS:
            selected = (freq >= start) & (freq < end)
            norm = channel_power[..., selected].sum(axis=-1) * other_power[..., selected].sum(axis=-1)
            normalized = cross[..., selected].sum(axis=-1) / np.maximum(norm ** .5, 1e-6)
            connection.extend((normalized.real, normalized.imag))
    return np.column_stack(connection)


def closure(spectrum, n, fs):
    """Bispectral closure phase, pooled over frequency triples in each band pair."""
    frequencies = fft.rfftfreq(n, 1 / fs)
    bins = [np.flatnonzero((frequencies >= a) & (frequencies < b)) for a, b in BANDS]
    signal_floor = np.maximum(np.mean(np.abs(spectrum), axis=-1, keepdims=True) * .35, 1e-5)
    normalized = spectrum / np.sqrt(np.abs(spectrum) ** 2 + signal_floor ** 2)
    features = []
    for a, b in PHASE_PAIRS:
        f, g = map(np.ravel, np.meshgrid(bins[a], bins[b]))
        allowed = f + g < (n + 1) // 2
        f, g = f[allowed], g[allowed]
        if len(f) == 0:
            continue
        values = (normalized[..., f] * normalized[..., g] * normalized[..., f + g].conj()).mean(axis=-1)
        features.extend((values.real, values.imag))
    return np.column_stack(features)


def shape_features(x, spectrum, fs):
    third = (x ** 3).mean(axis=-1)
    fourth = (x ** 4).mean(axis=-1)
    rms = np.maximum(np.mean(x * x, axis=-1), 1e-8)
    skew = np.clip(third / rms ** 1.5, -12, 12)
    kurt = np.log(np.maximum(fourth / (rms * rms), 1))
    return np.column_stack((closure(spectrum, x.shape[-1], fs), skew, kurt))


def make_extractor(audit):
    def extract(x, fs, rng):
        n = x.shape[-1]
        spec = fft.rfft(x, axis=-1)
        phase = rng.uniform(-np.pi, np.pi, (len(x), 1, spec.shape[-1]))
        phase[..., 0] = 0
        if n % 2 == 0:
            phase[..., -1] = 0
        rotated_spec = spec * np.exp(1j * phase).astype(spec.dtype)
        rotated = fft.irfft(rotated_spec, n=n, axis=-1)
        varied_shifts = rng.integers(0, n, size=len(x))
        shifted = shift_trials(x, varied_shifts)
        medium = np.maximum(1, np.round(n * rng.uniform(.065, .135, size=len(x))).astype(int))
        signs = rng.choice([-1, 1], size=len(x))
        jittered = shift_trials(x, signs * medium)
        extents = (n // 5, n // 4)
        early = x[..., :extents[0]]
        late = x[..., extents[1]:]
        if not audit:
            initial = spec[:4]
            transformed = fft.rfft(rotated[:4], axis=-1)
            shifted_spec = fft.rfft(shifted[:4], axis=-1)

            def csd(z):
                return z[:, :, None] * z[:, None, :].conj()

            original_csd = csd(initial)
            denominator = np.linalg.norm(original_csd)
            audit.update(
                original_vs_phase_cross_spectral_relative_error=float(np.linalg.norm(csd(transformed) - original_csd) / denominator),
                original_vs_shift_cross_spectral_relative_error=float(np.linalg.norm(csd(shifted_spec) - original_csd) / denominator),
                original_vs_shift_closure_max_error=float(np.max(np.abs(closure(initial, n, fs) - closure(shifted_spec, n, fs)))),
            )
            assert max(audit.values()) < 5e-5, audit

        late_spectrum = fft.rfft(late, axis=-1)
        return dict(
            original=waveform(x), shifted=waveform(shifted), scrambled=waveform(rotated), jitter=waveform(jittered),
            early=waveform(early, 5), late=waveform(late, 12),
            static=np.column_stack((power(spec, n, fs), cross_spectral(spec, n, fs))),
            late_psd=power(late_spectrum, late.shape[-1], fs),
            shape=shape_features(x, spec, fs), shape_scrambled=shape_features(rotated, rotated_spec, fs),
        )
    return extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'nback', 'physio', 'p300_train', 'p300_test'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    audit = {}
    transform = make_extractor(audit)
    if args.dataset == 'mcd':
        data = mcd_stage(transform)
    elif args.dataset == 'nback':
        data = mcd_nback(transform)
    elif args.dataset == 'physio':
        data = physio(transform)
    else:
        data = p300(args.dataset.removeprefix('p300_'), transform)
    target = OUT / f'timing_{args.dataset}.npz'
    collect(data, target)
    (OUT / f'timing_{args.dataset}_numeric_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('Saved', target, audit, flush=True)


if __name__ == '__main__':
    main()
