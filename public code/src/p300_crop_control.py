"""Create an equal-following-flash P300 control, cropping before filtering."""

import numpy as np
import pandas as pd

from association_followup import OUTPUT
from prepare_eeg import OUT, collect, p300, reduce_trials, waveform


def short_crops(wave, fs, rng):
    assert fs == 240 and wave.shape[-1] == 168
    separate = [reduce_trials(wave[..., a:a+108], 240, 120, high=30) for a in (0, 8, 16)]
    return {'wave': np.column_stack([waveform(x, 27) for x in separate]).astype(np.float16)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ('train', 'test'):
        filename = OUT/f'p300_precropped_no_third_flash_{split}.npz'
        collect(p300(split, short_crops, native_samples=True), filename)
        with np.load(filename) as result:
            lights = np.sort(result['onsets'].reshape(-1, 180), axis=1)
            assert (np.diff(lights, axis=1) == 42).all()
            for person in ('A', 'B'):
                selected = lights[result['group'] == person]
                distance = selected[:, None, :] - selected[:, :, None]
                for width in (108, 120):
                    counts = []
                    for start in (0, 8, 16):
                        following = ((distance > 0) & (distance >= start) & (distance < start + width)).sum(axis=-1)
                        counts.append(following)
                        rows.append(dict(person=person, split=split, crop_width_ms=width*1000/240,
                                         crop_start_ms=start*1000/240, flashes=following.size,
                                         following_0=(following==0).sum(), following_1=(following==1).sum(),
                                         following_2=(following==2).sum(), following_3=(following==3).sum(),
                                         nominal_300ms_inside=(start <= 72 < start + width)))
                    if width == 108:
                        assert np.array_equal(counts[0], counts[1]) and np.array_equal(counts[1], counts[2])
    outcome = pd.DataFrame(rows)
    outcome.to_csv(OUTPUT/'p300_window_audit.csv', index=False)
    print(outcome.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
