"""Measure detector-dependent alignment against adjudicated MIT-BIH beat fiducials."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import roc_auc_score


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'five_experiments'))
from ecg_transfer import RAW, ridge_fit
import wfdb
from wfdb import processing


OUT = PROJECT/'mce'/'frontier_results'/'measured_ecg_offsets'
DETECTORS = {'xqrs': processing.xqrs_detect, 'gqrs': processing.gqrs_detect}
CLASSES = ('N', 'V')
BEAT_SYMBOLS = set('NLRBAaJSVrFejnE/fQ')
FS = 360
WINDOW = np.arange(-81,81)
MATCH = 36
CENTER = 2
CALIBRATION_LIMIT = 18
SEED = 2214
SHUFFLES = 40


def read_record(path):
    name = str(path.with_suffix(''))
    header = wfdb.rdheader(name)
    if 'MLII' not in header.sig_name:
        return None
    assert header.fs == FS
    channel = header.sig_name.index('MLII')
    trace = wfdb.rdrecord(name, channels=[channel]).p_signal[:,0]
    ref = wfdb.rdann(name,'atr')
    beats = np.isin(ref.symbol,list(BEAT_SYMBOLS))
    time = ref.sample[beats]
    kind = np.asarray(ref.symbol)[beats]
    offsets = {}
    for key, detector in DETECTORS.items():
        options = {'verbose':False} if key=='xqrs' else {}
        detected = detector(sig=trace, fs=FS, **options)
        matches = processing.compare_annotations(time, detected, MATCH+1).matching_sample_nums
        matched = matches>=0
        assert np.unique(matches[matched]).size==matched.sum()
        delta = np.full(len(time),np.nan)
        delta[matched] = detected[matches[matched]]-time[matched]
        assert np.all(np.abs(delta[matched])<=MATCH)
        offsets[key] = delta
    pad = MATCH+max(abs(WINDOW))
    pair_distance = np.diff(time,prepend=-pad-1,append=len(trace)+pad+1)
    valid = (time>=pad)&(time<len(trace)-pad)&(pair_distance[:-1]>pad)&(pair_distance[1:]>pad)
    valid &= np.isin(kind,CLASSES)
    observations = pd.DataFrame(dict(record=int(path.stem),patient=201 if path.stem=='202' else int(path.stem),
                                     sample=time[valid],y=(kind[valid]=='V').astype(int),
                                     **{key:delta[valid] for key,delta in offsets.items()}))
    filt = signal.butter(3,[.5,40],fs=FS,btype='bandpass',output='sos')
    return observations, signal.sosfiltfilt(filt,trace)


def timing_bin(offsets):
    return (offsets>=-CENTER).astype(np.int8)+(offsets>CENTER)


def class_profiles(eligible):
    rows = []
    for (patient,key), group in eligible.groupby(['patient','detector'],sort=False):
        y, offsets = group.y.to_numpy(), group.offset.to_numpy()
        bins = timing_bin(offsets)
        prob = np.stack([np.bincount(bins[y==v],minlength=3)/(y==v).sum() for v in range(2)])
        d = prob[1]-prob[0]
        rows.append(dict(patient=patient,detector=key,n=len(y),pvc=sum(y),
                         normal_median_ms=np.median(offsets[y==0])*1000/FS,
                         pvc_median_ms=np.median(offsets[y==1])*1000/FS,
                         early=d[0],center=d[1],late=d[2],class_tv=np.abs(d).sum()/2))
    return pd.DataFrame(rows)


def samples(table, offsets, traces):
    waves = np.empty((len(table), len(WINDOW)//3),dtype=np.float32)
    for record, idx in table.groupby('record',sort=False).indices.items():
        x = traces[record][table['sample'].to_numpy()[idx,None]+offsets[idx,None]+WINDOW]
        x -= np.median(x,axis=1,keepdims=True)
        waves[idx] = x.reshape(len(x),-1,3).mean(axis=-1)
    return waves


def shuffled_offsets(table, offsets, seed, within_class=False):
    rng = np.random.default_rng(seed)
    groups = ['record','y'] if within_class else ['record']
    shifted = offsets.copy()
    for idx in table.groupby(groups,sort=False).indices.values():
        shifted[idx] = rng.permutation(offsets[idx])
    return shifted


def by_patient(data, traces, calibrate=False):
    units, adjusted = [], []
    folds = np.array_split(np.random.default_rng(SEED).permutation(data.patient.unique()),5)
    for fold, patients in enumerate(folds):
        train = data[~data.patient.isin(patients)].reset_index(drop=True)
        test = data[data.patient.isin(patients)].reset_index(drop=True)
        if calibrate:
            calibration = train[list(DETECTORS)].median().round().astype(int)
            assert (calibration.abs()<=CALIBRATION_LIMIT).all()
            train[list(DETECTORS)] -= calibration
            test[list(DETECTORS)] -= calibration
            for detector, bias in calibration.items():
                test[f'{detector}_source_median'] = bias
        test['fold'] = fold
        adjusted.append(test)
        y, fit_y = test.y.to_numpy(), train.y.to_numpy()
        test_groups = test.groupby('patient',sort=False).indices
        fits, odds_by_training = {}, {}
        for training in DETECTORS:
            timing = train[training].to_numpy(np.int64)
            train_shuffled = shuffled_offsets(train,timing,[SEED,fold,142])
            for alignment, delta in [('observed',timing),('pooled_shuffle',train_shuffled)]:
                fits[training,alignment] = ridge_fit(samples(train,delta,traces),fit_y)
            timing_train = timing_bin(timing)
            counts = np.stack([np.bincount(timing_train[fit_y==v],minlength=3)+.5 for v in (0,1)])
            probs = counts/counts.sum(axis=1,keepdims=True)
            odds_by_training[training] = np.log(probs[1]/probs[0])
        for detector in DETECTORS:
            offset = test[detector].to_numpy(np.int64)
            for training, odds in odds_by_training.items():
                for pid, ix in test_groups.items():
                    units.append(dict(patient=pid,fold=fold,train_detector=training,test_detector=detector,
                                      train_alignment='timing_only',test_alignment='observed',
                                      auc=roc_auc_score(y[ix],odds[timing_bin(offset[ix])])))
            cases = [('observed',[offset]),('reference',[np.zeros(len(test),dtype=int)])]
            for label in ('class_shuffle','pooled_shuffle'):
                choices = [shuffled_offsets(test,offset,[SEED,fold,719+i],label=='class_shuffle')
                           for i in range(SHUFFLES)]
                cases.append((label,choices))
            for label, deltas in cases:
                patient_aucs = {(fit,pid):[] for fit in fits for pid in patients}
                for delta in deltas:
                    wave = samples(test,delta,traces)
                    for fit,(beta,bias) in fits.items():
                        prediction = wave@beta+bias
                        for pid,ix in test_groups.items():
                            patient_aucs[fit,pid].append(roc_auc_score(y[ix],prediction[ix]))
                for ((training,alignment),pid), auc in patient_aucs.items():
                    units.append(dict(patient=pid,fold=fold,train_detector=training,test_detector=detector,
                                      train_alignment=alignment,test_alignment=label,auc=np.mean(auc)))
        print('calibrated' if calibrate else 'raw','fold',fold,'evaluated',flush=True)
    return pd.DataFrame(units), pd.concat(adjusted,ignore_index=True)


def mean_ci(values):
    values = np.asarray(values)
    samples = np.random.default_rng(SEED+91).choice(values,size=(10000,len(values)),replace=True).mean(1)
    low, high = np.quantile(samples,[.025,.975])
    return dict(mean=values.mean(),low=low,high=high,patients=len(values))


def contrasts(scores, profile):
    results = []
    for col in ('early','center','late','class_tv'):
        x = profile.pivot(index='patient',columns='detector',values=col)
        for name, v in (('xqrs',x.xqrs),('gqrs',x.gqrs),('gqrs_minus_xqrs',x.gqrs-x.xqrs)):
            results.append(dict(metric=col,comparison=name,**mean_ci(v)))
    for (train,alignment), panel in scores.groupby(['train_detector','train_alignment']):
        x = panel.pivot(index='patient',columns=['test_detector','test_alignment'],values='auc')
        other = next(iter(DETECTORS.keys()-{train}))
        for det in DETECTORS:
            results.append(dict(metric='auc',comparison=f'{train}/{alignment}/{det}',**mean_ci(x[det,'observed'])))
            if alignment=='timing_only':
                continue
            for name,a,b in (('natural_minus_ref','observed','reference'),
                             ('joint_effect','class_shuffle','pooled_shuffle'),
                             ('within_class_sorting','observed','class_shuffle')):
                results.append(dict(metric=name,comparison=f'{train}/{alignment}/{det}',
                                    **mean_ci(x[det,a]-x[det,b])))
        results.append(dict(metric='transfer_drop',comparison=f'{train}/{alignment}',
                            **mean_ci(x[train,'observed']-x[other,'observed'])))
    return pd.DataFrame(results)


def load_calibration_cohort(path):
    raw = pd.read_csv(path)
    pad = MATCH+CALIBRATION_LIMIT+max(abs(WINDOW))
    trace, cohort = {}, []
    filt = signal.butter(3,[.5,40],fs=FS,btype='bandpass',output='sos')
    for record, rows in raw.groupby('record',sort=False):
        stem = str(RAW/str(record))
        header = wfdb.rdheader(stem)
        lead = header.sig_name.index('MLII')
        wave = wfdb.rdrecord(stem,channels=[lead]).p_signal[:,0]
        ref = wfdb.rdann(stem,'atr')
        loc = ref.sample[np.isin(ref.symbol,list(BEAT_SYMBOLS))]
        distance = np.diff(loc,prepend=-pad-1,append=len(wave)+pad+1)
        valid = (loc>=pad)&(loc<len(wave)-pad)&(distance[:-1]>pad)&(distance[1:]>pad)
        isolated = rows[rows['sample'].isin(loc[valid])]
        if isolated.y.value_counts().reindex([0,1],fill_value=0).min()>=12:
            cohort.append(isolated)
            trace[record] = signal.sosfiltfilt(filt,wave)
    return pd.concat(cohort,ignore_index=True), trace


def inspect_cohort(cohort, traces, out, calibrate):
    scores, adjusted = by_patient(cohort,traces,calibrate)
    melted = adjusted.melt(id_vars=['patient','y'],value_vars=list(DETECTORS),
                           var_name='detector',value_name='offset')
    profile = class_profiles(melted)
    output = (('cohort_offsets',adjusted),('patient_associations',profile),('patient_scores',scores),
              ('summary',contrasts(scores,profile)))
    for name, frame in output:
        frame.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')
    print(len(cohort),'matched beats from',cohort.patient.nunique(),'patients',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--calibration-input',type=Path,help='Replay detected offsets with source-only latency calibration.')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    protocol = dict(reference='MIT-BIH atr adjudicated fiducial; public MIT-BIH v1.0.0, MLII only',
                    wfdb=wfdb.__version__,matched_distance_samples=MATCH,fs=FS,
                    offset_partition_samples=[-CENTER,CENTER],
                    classes=CLASSES,minimum_per_class_in_record=12,
                    cohort='Both detectors matched the same isolated beat; record 201/202 share a patient.',
                    folds='Five patient-disjoint folds, seed 2214; no tuning on confirmation folds.',
                    intervals='Paired descriptive 95% patient bootstrap conditional on these folds.',
                    shuffle='Within each record preserve the exact empirical offset multiset. Class shuffle '
                            'also preserves the empirical joint counts and removes beat-specific assignment.',
                    repetitions=SHUFFLES)
    if args.calibration_input:
        protocol['calibration'] = 'Subtract each detector median reference error fitted on training patients.'
        protocol['calibration_max_ms'] = CALIBRATION_LIMIT*1000/FS
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    if args.calibration_input:
        cohort, traces = load_calibration_cohort(args.calibration_input)
        for mode in ('raw','calibrated'):
            target = args.out/mode
            target.mkdir(exist_ok=True)
            inspect_cohort(cohort,traces,target,mode=='calibrated')
        return
    tables, traces = [],{}
    for path in sorted(RAW.glob('*.hea')):
        record = read_record(path)
        if record is not None:
            table, traces[int(path.stem)] = record
            tables.append(table)
        print(path.stem,'processed',flush=True)
    assert len(tables)>0
    annotated = pd.concat(tables,ignore_index=True)
    matched = annotated.dropna().copy()
    coverage = annotated.groupby(['record','patient','y']).agg(
        references=('sample','size'),matched_xqrs=('xqrs','count'),matched_gqrs=('gqrs','count'))
    coverage['matched_both'] = matched.groupby(['record','patient','y']).size()
    coverage['matched_both'] = coverage['matched_both'].fillna(0).astype(int)
    counts = matched.groupby(['record','y']).size().unstack(fill_value=0)
    cohort = matched[matched.record.isin(counts.index[counts.min(axis=1)>=12])].reset_index(drop=True)
    assert cohort.groupby('patient').y.nunique().min() == 2
    coverage.to_csv(args.out/'reference_matches.csv',float_format='%.12g')
    inspect_cohort(cohort,traces,args.out,False)


if __name__=='__main__':
    main()
