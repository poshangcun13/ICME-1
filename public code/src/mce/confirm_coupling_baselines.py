"""Freeze equal-radius witnesses on discovery units, then compare on untouched units."""

import argparse
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit_jitter_couplings as study
from compare_audit_decisions import cells_by_unit
from compare_coupling_baselines import ROOT, clipped, probe_points, solve, source_domain
from frontier import Frontier


OUT = ROOT/'strong_coupling_confirmation'
METHODS = ('three','five','grid11','grid21','grid41','grid81','grid161','rays21','rays81',
           'boundary21','boundary81','boundary161','exact_paths')
SEEDS = tuple(study.SEED+i for i in range(5))
THRESHOLD = .02


def save_scores(path, fit, dev, test, slots, dev_scores, test_scores):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, fit_groups=fit.cluster, fit_blocks=fit.block, fit_y=fit.y,
                            fit_slots=slots, discovery_y=dev.y, discovery_groups=dev.cluster,
                            discovery_blocks=dev.block, discovery_scores=dev_scores,
                            held_y=test.y, held_groups=test.cluster, held_blocks=test.block,
                            held_scores=test_scores)
    temporary.replace(path)


def frozen_comparison(path, task, fold, readout, seed, radius):
    lo, hi = clipped(*source_domain(task), radius)
    with np.load(path, allow_pickle=False) as frozen:
        dev_ids, dev_count, dev_cell = cells_by_unit(frozen['discovery_y'],frozen['discovery_groups'],
                                                    frozen['discovery_scores'][None])
        ids, counts, cell = cells_by_unit(frozen['held_y'],frozen['held_groups'],
                                          frozen['held_scores'][None])
        fit_ids = frozen['fit_groups']
        assert not np.intersect1d(fit_ids,dev_ids).size
        if task not in ('A','B'):
            assert not np.intersect1d(fit_ids,ids).size and not np.intersect1d(dev_ids,ids).size
    dev_domain = Frontier(dev_count[:,0]/dev_count[:,1])
    target_domain = Frontier(counts[:,0]/counts[:,1])
    assert np.all(dev_domain.lower <= lo+1e-10) and np.all(dev_domain.upper >= hi-1e-10)
    assert np.all(target_domain.lower <= lo+1e-10) and np.all(target_domain.upper >= hi-1e-10)
    source = dev_domain.polynomial(dev_cell[0]).mean()
    thresholds = source.constant[None]-np.array([[THRESHOLD],[.05]])
    solutions = [solve(source,thresholds,lo,hi,radius,method) for method in METHODS]
    points = np.vstack([probe_points(lo,hi,radius,True), *[r[1][0] for r in solutions]])
    exact = np.stack([study.integer_review(n1,n,b,points,radius) for (n1,n),b in zip(counts,cell[0])])
    hold = [dict(task=task,fold=fold,readout=readout,seed=seed,unit=int(uid),
                 **{f'observed_{key}':value for key,value in zip(('iid','early','late','centered','dispersed',
                        *METHODS),values)})
            for uid,values in zip(ids,exact)]
    audits = [dict(task=task,fold=fold,readout=readout,seed=seed,method=method,
                   source_iid=source.constant.item(),source_floor=v.item(),
                   radius_drop02=rr[0,0],radius_drop05=rr[1,0],
                   early=p[0,0],center=p[0,1],late=p[0,2],nodes=nodes)
              for method,(v,p,rr,nodes) in zip(METHODS,solutions)]
    return hold,audits


def summarize(held):
    rows = []
    for (task, readout, seed), group in held.groupby(['task','readout','seed'],sort=False):
        rng = np.random.default_rng([seed, sum(map(ord,task))])
        weights = np.zeros((10000,len(group)))
        for fold in group.fold.unique():
            idx = np.flatnonzero(group.fold==fold)
            weights[:,idx] = rng.multinomial(len(idx), np.repeat(1/len(idx),len(idx)),size=len(weights))
        weights /= len(group)
        fixed = ('iid','early','late','centered','dispersed')
        names = (*fixed,*METHODS)
        x = group[[f'observed_{name}' for name in names]].to_numpy()
        draws = weights @ x
        values = x.mean(axis=0)[None]
        for method in (*METHODS,'three_prespecified','five_prespecified'):
            if method.endswith('_prespecified'):
                length = 3 if method.startswith('three') else 5
                estimate, sample = values[:,:length].min(1), draws[:,:length].min(1)
            else:
                j = names.index(method)
                estimate,sample = values[:,j],draws[:,j]
            extra = estimate.item()-values[0,-1]
            lo,hi = np.quantile(sample-draws[:,-1],[.025,.975])
            rows.append(dict(task=task,readout=readout,seed=seed,units=len(group),method=method,
                             iid=values[0,0],held_witness=estimate.item(),
                             held_drop=values[0,0]-estimate.item(),
                             extra_exact=extra,extra_low=lo,extra_high=hi,
                             materially_more_than_baseline=(extra>=THRESHOLD and lo>0)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--replay', action='store_true', help='Recalculate from saved frozen scores.')
    p.add_argument('--scores', type=Path, default=OUT, help='Root of the frozen inputs used for replay.')
    p.add_argument('--radius',type=float,choices=(.2,1.),default=study.RADIUS,help='Audit radius, not training radius.')
    p.add_argument('--readout',choices=('all','waveform','brainpro','temporal'),default='all')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    policy = {'waveform':('mcd','physio','p300','ecg'),'brainpro':('mcd','physio','p300'),
              'temporal':('mcd','physio','p300')}
    choices = tuple(policy) if args.readout=='all' else (args.readout,)
    for readout in choices:
        out = args.out/readout
        out.mkdir(exist_ok=True)
        (out/'protocol.json').write_text(json.dumps(dict(
            radius=args.radius,training_radius=study.RADIUS,seeds=SEEDS,readout=readout,
            datasets=policy[readout],estimators=METHODS,
            training='Positive-centered variance coupling with matched integer marginals.',
            confirmation='Every estimator chooses on the same discovery scores. '
                         'Use integer quotas nearest its frozen witness on the untouched test group.',
            five_prespecified='For an additional stronger comparator, measure all five fixed pure states '
                              'on the confirmation units and take the lowest macro AUROC.',
            reporting='Separate seed-level clustered intervals; the five seeds reuse outer test subjects. '
                      'Material incremental drop threshold .02 AUROC.',
            replay='Pass --replay to recalculate using the local frozen trial scores. '
                   'The frozen score directory includes derived local data.'),indent=2)+'\n',encoding='utf-8')
        units,source = [],[]
        if args.replay:
            entries = sorted((args.scores/readout/'frozen').glob('*.npz'))
            assert len(entries)==(17 if readout=='waveform' else 12)*len(SEEDS)
            for path in entries:
                task, fold, seed = path.stem.split('_')
                held,audit = frozen_comparison(path,task,int(fold),readout,int(seed),args.radius)
                units.extend(held)
                source.extend(audit)
        else:
            for dataset in policy[readout]:
                for task,fold,fit,dev,test in study.splits(dataset,readout):
                    for seed in SEEDS:
                        path=out/'frozen'/f'{task}_{fold}_{seed}.npz'
                        slots=study.assign(fit,study.STATES[3],seed+fold)
                        ds,ts=study.predict(fit,slots,dev,test,seed+fold,readout)
                        save_scores(path,fit,dev,test,slots,ds,ts)
                        held,audit=frozen_comparison(path,task,fold,readout,seed,args.radius)
                        units.extend(held)
                        source.extend(audit)
                    print(readout,task,fold,'complete',flush=True)
        units = pd.DataFrame(units)
        summary = summarize(units)
        counts = summary[summary.seed==SEEDS[0]].groupby('method').materially_more_than_baseline.sum()
        for name, table in (('unit_results',units),('heldout_comparisons',summary),
                            ('source_witnesses',pd.DataFrame(source))):
            table.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')
        print(readout, 'primary material differences by comparator', counts.to_dict(),flush=True)


if __name__=='__main__':
    main()
