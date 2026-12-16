"""Extract local EEG features for blocked experiments. Raw files are read-only."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.io import loadmat


PROJECT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('EEG_DATA_DIR', PROJECT / 'data')).expanduser().resolve()
OUT = Path(os.environ.get('EEG_RUN_DIR', PROJECT / 'evidence_runs')).expanduser().resolve()
PHASE_SEED = 47119


def normalize(x):
    x = x - x.mean(axis=-2, keepdims=True)
    x -= x.mean(axis=-1, keepdims=True)
    x /= np.maximum(np.sqrt(np.mean(x * x, axis=(-2, -1), keepdims=True)), 1e-15)
    return x


def waveform(x, bins=15):
    ends = np.round(np.linspace(0, x.shape[-1], bins + 1)).astype(int)
    return np.stack([x[..., a:b].mean(axis=-1) for a, b in zip(ends[:-1], ends[1:])], axis=-1).reshape(len(x), -1)


def power(spec, n, fs):
    freq = fft.rfftfreq(n, 1 / fs)
    p = np.abs(spec) ** 2 / n ** 2
    bands = ((1, 4), (4, 8), (8, 13), (13, 21), (21, 32), (32, 45))
    return np.stack([np.log(np.maximum(p[..., (freq >= a) & (freq < b)].sum(axis=-1), 1e-9))
                     for a, b in bands], axis=-1).reshape(len(spec), -1)


def phase_probe(x, fs, rng):
    spec = fft.rfft(x, axis=-1)
    random_phase = rng.uniform(-np.pi, np.pi, (len(x), 1, spec.shape[-1]))
    random_phase[..., 0] = 0
    if x.shape[-1] % 2 == 0:
        random_phase[..., -1] = 0
    rotated = spec * np.exp(1j * random_phase).astype(spec.dtype)
    surrogate = fft.irfft(rotated, n=x.shape[-1], axis=-1)
    shifts = rng.integers(x.shape[-1] // 4, x.shape[-1] * 3 // 4, size=len(x))
    indices = (np.arange(x.shape[-1])[None, None, :] + shifts[:, None, None]) % x.shape[-1]
    shifted = np.take_along_axis(x, indices, axis=-1)
    return dict(erp=waveform(x), phase=waveform(surrogate), shift=waveform(shifted),
                psd=power(spec, x.shape[-1], fs))


def window_features(x, fs):
    width = fs
    starts = range(0, x.shape[-1] - width + 1, fs // 4)
    taper = signal.windows.hann(width, sym=False).astype(np.float32)
    windows = []
    for start in starts:
        window = x[..., start:start + width]
        z = (window - window.mean(axis=-1, keepdims=True)) * taper
        spec = fft.rfft(z, axis=-1)
        windows.append(power(spec, width, fs))
    return np.stack(windows, axis=1)


def reduce_trials(x, source_fs, dest_fs, high=40):
    from math import gcd

    div = gcd(source_fs, dest_fs)
    sos = signal.butter(3, [1, high], btype='bandpass', fs=source_fs, output='sos')
    x = signal.sosfiltfilt(sos, x, axis=-1)
    x = signal.resample_poly(x, dest_fs // div, source_fs // div, axis=-1).astype(np.float32)
    return normalize(x)


def collect(groups, output):
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    parts = {}
    for arrays in groups:
        for key, value in arrays.items():
            parts.setdefault(key, []).append(value)
    np.savez(output, **{key: np.concatenate(values) for key, values in parts.items()})


def stage_arrays(pop, n):
    """Yield paired participant arrays in the same order for both phases."""
    stage = Path(os.environ.get('MCD_STAGE_DIR', DATA / 'MCD-EEG' / 'Preprocessed EEG Data'))
    dirs = [stage / phase / pop for phase in ('Reading_Stage', 'Memory_Stage')]
    if os.environ.get('MCD_STAGE_DIR') or any(any(folder.glob('*.npy')) for folder in dirs):
        names = sorted(p.name for p in dirs[0].glob('*.npy'))
        if len(names) != n or names != sorted(p.name for p in dirs[1].glob('*.npy')):
            raise ValueError('Expected matching per-participant NPY files in the two stages.')
        for file in names:
            yield tuple(np.load(folder / file, mmap_mode='r', allow_pickle=False) for folder in dirs)
        return

    # The four stage MAT arrays have the same participant and trial ordering.
    arrays = []
    for suffix in ('', '_memory'):
        filename = f'EEG_{pop}{suffix}.mat'
        paths = list((DATA / 'MCD-EEG').rglob(filename))
        if len(paths) != 1:
            raise FileNotFoundError(f'Expected one copy of {filename} below MCD-EEG.')
        candidates = [a for k, a in loadmat(paths[0]).items()
                      if not k.startswith('_') and getattr(a, 'shape', None) == (n, 60, 1600, 64)]
        if len(candidates) != 1:
            raise ValueError(f'Unexpected array layout in {filename}')
        arrays.append(candidates[0])
    yield from zip(*arrays)


def mcd_stage(extract=None):
    rng = np.random.default_rng(PHASE_SEED)
    for population, (pop, count) in enumerate((('deaf', 22), ('hearing', 23))):
        for number, pair in enumerate(stage_arrays(pop, count)):
            for label, x in enumerate(pair):
                # Match the storage order of the per-participant NPY files before reduction.
                x = np.ascontiguousarray(x)
                if x.shape == (60, 1600, 64):
                    x = x.transpose(2, 0, 1)
                if x.shape != (64, 60, 1600):
                    raise ValueError(f'Unexpected EEG shape {x.shape}')
                x = reduce_trials(x, 400, 100)
                features = extract(x, 100, rng) if extract else dict(**phase_probe(x, 100, rng), window=window_features(x, 100))
                yield dict(**features,
                           y=np.full(len(x), label), group=np.full(len(x), population * 100 + number),
                           run=np.full(len(x), label), offset=np.arange(len(x)))
        print('MCD stage cohort processed', population, flush=True)


def physio(extract=None):
    import mne

    root = DATA / 'PhysionetMI' / 'eegmmidb'
    rng = np.random.default_rng(PHASE_SEED)
    subjects = sorted(root.glob('S[0-9][0-9][0-9]'))
    assert len(subjects) == 109
    channel_order = None
    rejected = []
    for subject in subjects:
        for run in (3, 4, 7, 8, 11, 12):
            path = subject / f'{subject.name}R{run:02d}.edf'
            raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
            fs = raw.info['sfreq']
            if fs != 160 or len(raw.ch_names) != 64:
                rejected.append((path.name, fs, 'sampling or channel count'))
                continue
            if channel_order is None:
                channel_order = raw.ch_names
            assert channel_order == raw.ch_names, path
            data = raw.get_data().astype(np.float32)
            labels, positions, trials = [], [], []
            for onset, duration, code in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
                if code not in ('T1', 'T2'):
                    continue
                start = round(onset * fs)
                end = start + 640
                if duration < 3.99 or end > raw.n_times:
                    continue
                positions.append(start)
                trials.append(data[:, start:end])
                labels.append(int(code == 'T2'))
            if not trials:
                rejected.append((path.name, fs, 'no complete four-second T1/T2 epochs'))
                continue
            x = reduce_trials(np.stack(trials), 160, 100)
            features = extract(x, 100, rng) if extract else dict(**phase_probe(x, 100, rng), window=window_features(x, 100))
            yield dict(**features,
                       y=np.asarray(labels), group=np.full(len(x), int(subject.name[1:])),
                       run=np.full(len(x), run), offset=np.asarray(positions))
        if int(subject.name[1:]) % 20 == 0:
            print('PhysioNet processed through subject', subject.name, flush=True)
    print('PhysioNet excluded runs', rejected, flush=True)


def mcd_nback(extract):
    root = DATA / 'MCD-EEG' / 'N-back' / 'N-back'
    rng = np.random.default_rng(PHASE_SEED)
    for recording in (1, 2):
        for label, load in enumerate((0, 2)):
            file = root / f'{load}-BACK-{recording}.mat'
            data = loadmat(file, variable_names=['X'])['X']
            assert data.shape == (10, 60, 800, 120), (file.name, data.shape)
            for participant, samples in enumerate(data):
                x = reduce_trials(samples.transpose(2, 0, 1), 400, 100)
                yield dict(**extract(x, 100, rng), y=np.full(len(x), label),
                           group=np.full(len(x), participant), run=np.full(len(x), recording),
                           offset=np.arange(len(x)))
            print('MCD N-back', file.name, 'processed', flush=True)


def p300_rotations(signal_epoch, fs, rng):
    x = signal_epoch.transpose(0, 2, 1)
    x = reduce_trials(x, fs, 120, high=30)
    return phase_probe(x, 120, rng)


def p300(split, extract=None, *, native_samples=False):
    import zipfile

    root = DATA / 'BCI III A'
    rng = np.random.default_rng(PHASE_SEED)
    archive_path = root / 'subject_A' / 'BCI_Comp_III_Wads_2004.zip'
    with zipfile.ZipFile(archive_path) as archive:
        for person in ('A', 'B'):
            key = f'BCI_Comp_III_Wads_2004/Subject_{person}_{split.title()}.mat'
            with archive.open(key) as mat:
                data = loadmat(mat)
            print('P300', person, split, data['Signal'].shape, flush=True)
            assert data['Signal'].shape[1:] == (7794, 64)
            for trial in range(len(data['Signal'])):
                flashing = data['Flashing'][trial].astype(np.int8)
                onsets = np.flatnonzero(np.diff(flashing, prepend=0) == 1)
                assert len(onsets) == 180, (person, trial, len(onsets))
                codes = data['StimulusCode'][trial, onsets].astype(int) - 1
                order = np.argsort(codes.reshape(15, 12), axis=-1)
                assert np.all(np.take_along_axis(codes.reshape(15, 12), order, axis=1) == np.arange(12))
                epoch_index = onsets[:, None] + np.arange(168)
                if extract is None:
                    arrays = p300_rotations(data['Signal'][trial, epoch_index], 240, rng)
                else:
                    x = data['Signal'][trial, epoch_index].transpose(0, 2, 1)
                    if native_samples:
                        arrays = extract(x, 240, rng)
                    else:
                        x = reduce_trials(x, 240, 120, high=30)
                        arrays = extract(x, 120, rng)
                for name, arr in arrays.items():
                    arrays[name] = np.take_along_axis(arr.reshape(15, 12, -1), order[..., None], axis=1)[None]
                arrays.update(group=np.array([person]), offset=np.array([trial]),
                              onsets=np.take_along_axis(onsets.reshape(15, 12), order, axis=1)[None])
                if split == 'train':
                    label = data['StimulusType'][trial, onsets].astype(int).reshape(15, 12)
                    label = np.take_along_axis(label, order, axis=1)
                    assert np.all(label == label[0]) and label[0, :6].sum() == label[0, 6:].sum() == 1
                    arrays['y'] = label[0, None]
                    arrays['char'] = np.array([str(data['TargetChar'][0])[trial]])
                yield arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['mcd', 'physio', 'p300_train', 'p300_test'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    loaders = dict(mcd=mcd_stage, physio=physio, p300_train=lambda: p300('train'),
                   p300_test=lambda: p300('test'))
    target = OUT / f'{args.dataset}.npz'
    collect(loaders[args.dataset](), target)
    print('Saved', target, flush=True)


if __name__ == '__main__':
    main()
