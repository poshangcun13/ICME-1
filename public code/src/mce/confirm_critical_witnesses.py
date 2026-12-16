"""Check source-selected critical ranking witnesses on held-out score banks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_coupling_baselines import ROOT, cells_by_unit
from frontier import Frontier


def run(results, scores):
    cases = pd.read_csv(results/'case_results.csv')
    witnesses = pd.read_csv(results/'radius_witnesses.csv')
    pool = cases[(cases.radius==1) & (cases.kind=='ranking') & (cases.method=='boundary21')
                 & cases.source_qualified & (cases.source_iid>=.02)].copy()
    pool = pool[np.isfinite(pool.radius_secondary) & np.isfinite(pool.optimal_radius_secondary)].copy()
    pool['radius_error'] = pool.radius_secondary-pool.optimal_radius_secondary
    selected = pool.sort_values('radius_error',ascending=False,kind='stable').drop_duplicates('task')
    keys = ['task','fold','model','other']
    critical = witnesses[(witnesses.max_radius==1) & (witnesses.criterion=='secondary')]
    selected = selected.merge(critical,on=keys,validate='one_to_one',suffixes=('','_critical'))
    rows = []
    for row in selected.itertuples(index=False):
        with np.load(scores/f'{row.task}_{row.fold}_predictions.npz',allow_pickle=False) as bank:
            models = list(bank['names'])
            ids = [models.index(name) for name in (row.model,row.other)]
            units, counts, auc = cells_by_unit(bank['y'],bank['groups'],bank['scores'][ids])
        domain = Frontier(counts[:,0]/counts[:,1])
        poly = domain.polynomial(auc[0]-auc[1])
        z = np.array([row.early_critical,row.center_critical,row.late_critical])
        held_gap = poly.evaluate(z)
        np.testing.assert_allclose(held_gap.mean(),row.held_at_radius,atol=1e-10,rtol=0)
        rng = np.random.default_rng(712239)
        index = rng.integers(len(units),size=(10000,len(units)))
        table = dict(task=row.task,fold=row.fold,first=row.model,second=row.other,units=len(units),
                     exact_radius=row.radius_critical,boundary21_radius=row.radius_secondary,
                     radius_error=row.radius_error,source_iid=row.source_iid,source_witness=row.source_at_radius,
                     z_early=z[0],z_center=z[1],z_late=z[2])
        for key, values in [('iid',poly.constant),('witness',held_gap),('change',held_gap-poly.constant)]:
            low,high = np.quantile(values[index].mean(1),[.025,.975])
            table.update({key:values.mean(),f'{key}_low':low,f'{key}_high':high})
        rows.append(table)
    target = results/'heldout_critical_ranking_examples.csv'
    pd.DataFrame(rows).to_csv(target,index=False,float_format='%.12g')
    print(target)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'strong_coupling_baselines')
    parser.add_argument('--scores',type=Path,default=ROOT/'fusion')
    args = parser.parse_args()
    run(args.results,args.scores)
