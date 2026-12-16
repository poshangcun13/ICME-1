"""Produce the 2x3 tables, model controls, and cluster-resampled audit reports."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from association_followup import OUTPUT
from summarize_evidence import paired_interval


MODELS = {'residual': 'Mean residual', 'joint_em': 'Joint-prior EM',
          'environment_classifier': 'Environment classifier'}
COLORS = {'residual': '#167785', 'joint_em': '#a84c32', 'environment_classifier': '#66458a'}


def intervals(values):
    data = np.asarray(values, dtype=float)
    return float(data.mean()), *paired_interval([data])


def with_interval(row, name, values):
    row[name], row[name + '_low'], row[name + '_high'] = intervals(values)


def factorial_reports():
    matrices, controls, p300_counts = [], [], []
    for input_path in sorted(OUTPUT.glob('auc_*_*.csv')):
        name = input_path.name.removeprefix('auc_')
        scores = pd.read_csv(input_path, dtype={'train_policy': str})
        movements = pd.read_csv(OUTPUT/f'scores_{name}', dtype={'train_policy': str})
        csd_file = OUTPUT/f'csd_{name}'
        csd = pd.read_csv(csd_file) if csd_file.exists() else None
        for keys, frame in scores.groupby(['dataset','task','operator','architecture']):
            dataset, task, operator, architecture = keys
            group = frame.groupby(['fold','cluster','train_policy','test_policy']).auc.mean().unstack('test_policy')
            linked, independent = [group.xs(i, level='train_policy').sort_index() for i in ('1', '0')]
            assert linked.index.equals(independent.index)
            row = dict(dataset=dataset, task=task, operator=operator, architecture=architecture, clusters=len(linked))
            for symbol, view in [('plus', linked), ('zero', independent)]:
                for target_symbol, orientation in [('plus', 1), ('zero', 0), ('minus', -1)]:
                    row[f'A_{symbol}_{target_symbol}'] = view[orientation].mean()
                with_interval(row, f'Delta_{symbol}', view[1]-view[-1])
            with_interval(row, 'interaction', (linked[1]-linked[-1])-(independent[1]-independent[-1]))
            with_interval(row, 'same_orientation_tradeoff', independent[1]-linked[1])
            with_interval(row, 'reverse_recovery', independent[-1]-linked[-1])
            matrices.append(row)
            for model, performance in group.groupby('train_policy'):
                delta = (performance[1] - performance[-1]).to_numpy()
                movement = movements[movements.task.eq(task) & movements.train_policy.eq(model)]
                v = movement.max_paired_score_difference.to_numpy()
                test = dict(dataset=dataset, task=task, operator=operator, architecture=architecture,
                            model=model, same=performance[1].mean(), independent=performance[0].mean(),
                            reversed=performance[-1].mean(), max_score_diff=float(v.max()),
                            mean_max_score_diff=float(v.mean()), p95_max_score_diff=float(np.quantile(v,.95)),
                            trials=len(v), clusters=len(performance))
                if csd is not None:
                    test['max_relative_csd_error'] = csd[csd.task.eq(task)].max_relative_csd_error.max()
                with_interval(test, 'drop', delta)
                controls.append(test)
        if name.startswith('p300') and name.endswith('logistic.csv'):
            counts = pd.read_csv(OUTPUT/f'counts_{name}')
            counts = counts[counts['draw'].isin([-1,0])]
            p300_counts.append(counts.groupby(['task','operator','split','orientation','label','offset_code'],
                                               as_index=False)['count'].sum())
    matrix = pd.DataFrame(matrices)
    control = pd.DataFrame(controls)
    matrix.to_csv(OUTPUT/'factorial_2x3_auroc.csv', index=False)
    control.to_csv(OUTPUT/'frozen_model_controls.csv', index=False)
    if p300_counts:
        pd.concat(p300_counts, ignore_index=True).to_csv(OUTPUT/'p300_joint_counts.csv', index=False)
    print(matrix[['dataset','task','operator','architecture','A_plus_plus','A_plus_zero','A_plus_minus',
                  'A_zero_plus','A_zero_zero','A_zero_minus','interaction','interaction_low','interaction_high']].round(4).to_string(index=False))


def subgroup_auc(data):
    negatives = {k:g.score.to_numpy() for k,g in data[data.condition.eq('independent')].groupby('unit')}
    positives = {k:g.score.to_numpy() for k,g in data[data.condition.eq('reversed')].groupby('unit')}
    keys = sorted(negatives)
    assert set(keys) == set(positives)
    n = len(keys)
    array = np.empty((n,n))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            difference = positives[a][:,None]-negatives[b][None,:]
            array[i,j] = (difference>0).mean() + .5*(difference==0).mean()
    drawn = np.random.default_rng(2274).multinomial(n, np.full(n,1/n), size=10000)/n
    boot = np.einsum('bi,ij,bj->b', drawn, array, drawn)
    return array.mean(), *np.quantile(boot,[.025,.975])


def compare_rates(batches):
    records = []
    independent_rates = batches.groupby(['cohort_mode','size','detector','unit','condition']).alarm.mean().unstack()
    for (mode, size, name), group in batches.groupby(['cohort_mode','size','detector']):
        rates = independent_rates.loc[(mode,size,name)]
        baseline = independent_rates.loc[(mode,min(batches[batches.cohort_mode.eq(mode)]['size']),name)]
        row = dict(cohort_mode=mode,size=size,detector=name,clusters=len(rates),null_batches=(group.condition=='independent').sum(),
                   reversed_batches=(group.condition=='reversed').sum(), nominal_fpr=.05)
        with_interval(row,'fpr',rates.independent)
        with_interval(row,'tpr',rates.reversed)
        with_interval(row,'tpr_minus_fpr',rates.reversed-rates.independent)
        with_interval(row,'tpr_gain_from_smallest_batch',rates.reversed-baseline.reversed)
        row['auroc'],row['auroc_low'],row['auroc_high'] = subgroup_auc(group)
        records.append(row)
    return pd.DataFrame(records)


def alarm_given(group, select):
    sliced = group[select]
    by_group = sliced.groupby('unit').alarm.agg(['sum','count']).reindex(sorted(group.unit.unique()),fill_value=0)
    if not len(sliced):
        return np.nan, np.nan, np.nan, 0
    n = len(by_group)
    weights = np.random.default_rng(68731).multinomial(n,np.full(n,1/n),size=10000)
    count=weights@by_group['count'].to_numpy()
    ratios=(weights@by_group['sum'].to_numpy())[count>0]/count[count>0]
    return sliced.alarm.mean(), *np.quantile(ratios,[.025,.975]), len(sliced)


def row_correlations(x, y):
    a,b = (rankdata(v, axis=1) for v in (x,y))
    a = a-a.mean(axis=1,keepdims=True)
    b = b-b.mean(axis=1,keepdims=True)
    d = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    return np.divide((a*b).sum(axis=1),d,out=np.full(len(d),np.nan),where=d>0)


def score_relations(batches):
    records=[]
    for keys, group in batches[batches.condition.eq('reversed')].groupby(['cohort_mode','size','detector']):
        for model in ('waveform','covariance'):
            delta=group[f'{model}_drop']
            means=group.groupby('unit')[['calibration_percentile',f'{model}_drop']].mean().to_numpy()
            picked=np.random.default_rng(51027).integers(0,len(means),(10000,len(means)))
            rho = row_correlations(means[None,:,0], means[None,:,1])[0]
            boot = row_correlations(means[picked,0], means[picked,1])
            row=dict(zip(('cohort_mode','size','detector'),keys),model=model,rho=rho,
                     rho_low=np.nanquantile(boot,.025),rho_high=np.nanquantile(boot,.975))
            with_interval(row,'mean_drop', means[:,1])
            row['harmful_alarm'],row['harmful_low'],row['harmful_high'],row['harmful_batches']=alarm_given(group,delta>=.05)
            row['stable_alarm'],row['stable_low'],row['stable_high'],row['stable_batches']=alarm_given(group,delta.abs()<=.02)
            records.append(row)
    return pd.DataFrame(records)


def paired_harm_cases(batches):
    results = []
    for keys, group in batches[batches.condition.eq('reversed')].groupby(['cohort_mode','size','detector']):
        waveform = group.waveform_drop
        covariance = group.covariance_drop
        cases = {'waveform_harmed_covariance_stable': (waveform>=.05)&(covariance.abs()<=.02),
                 'covariance_harmed_waveform_stable': (covariance>=.05)&(waveform.abs()<=.02),
                 'both_harmed': (waveform>=.05)&(covariance>=.05),
                 'both_stable': (waveform.abs()<=.02)&(covariance.abs()<=.02)}
        for case, selection in cases.items():
            alarm, low, high, count = alarm_given(group, selection)
            results.append(dict(zip(('cohort_mode','size','detector'),keys),case=case,batches=count,
                                alarm_rate=alarm, alarm_low=low, alarm_high=high))
    return pd.DataFrame(results)


def load_power():
    tables=[]
    for mode,suffix in [('single_subject','_diagnostic'),('three_subject_pool','_pooled_diagnostic')]:
        path=OUTPUT/f'audit_power_batches{suffix}.csv'
        if not path.exists():
            if mode=='single_subject':
                suffix=''
                path=OUTPUT/'audit_power_batches.csv'
            else:
                continue
        batch=pd.read_csv(path)
        cal=pd.read_csv(OUTPUT/f'audit_calibration_null{suffix}.csv')
        batch['calibration_percentile']=np.nan
        for key, group in cal.groupby(['fold','size','detector']):
            a,b,c=key
            mask=(batch.fold==a)&(batch['size']==b)&(batch.detector==c)
            q=np.sort(group.score.to_numpy())
            batch.loc[mask,'calibration_percentile']=np.searchsorted(q,batch.loc[mask,'score'],side='right')/len(q)
        batch['unit']=batch.fold.astype(str)+'_'+batch.group.astype(str)
        tables.append(batch.assign(cohort_mode=mode))
    return pd.concat(tables,ignore_index=True)


def plot_power(summary):
    fig, axes=plt.subplots(2,2,figsize=(9.4,6.2),layout='constrained',sharey=True)
    for row,(mode,title) in enumerate([('single_subject','One subject per batch'),('three_subject_pool','Three subjects per batch')]):
        for col,metric in enumerate(['tpr','fpr']):
            ax=axes[row,col]
            for name,data in summary[summary.cohort_mode.eq(mode)].groupby('detector'):
                data=data.sort_values('size')
                y=data[metric].to_numpy()*100
                ax.errorbar(data['size'],y,yerr=[np.maximum(0,y-data[metric+'_low']*100),
                                                 np.maximum(0,data[metric+'_high']*100-y)],fmt='o-',color=COLORS[name],
                            label=MODELS[name],capsize=3,lw=1.5)
            ax.axhline(5,color='#8494a4',linestyle='--',lw=1)
            ax.set_title(title+' · '+('Detection' if col==0 else 'False alarms'),loc='left',fontsize=11,fontweight='semibold')
            ax.set_xlabel('Unique trials per batch')
            ax.set_xticks(sorted(summary[summary.cohort_mode.eq(mode)]['size'].unique()))
            if col==0:
                ax.set_ylabel('Rate (%)')
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=3,frameon=False)
    fig.savefig(OUTPUT/'mcd_fixed_fpr_power.png',dpi=240,facecolor='white')
    plt.close(fig)


def plot_relationship(data):
    selected=data[data.cohort_mode.eq('single_subject')&data['size'].eq(120)&data.condition.eq('reversed')]
    fig,axes=plt.subplots(1,len(selected.detector.unique()),figsize=(10.6,3.5),layout='constrained',sharey=True,squeeze=False)
    fig.suptitle('MCD-EEG · Moderate association reversal · 120 unique trials per subject',fontsize=11,fontweight='semibold')
    for ax,(name,g) in zip(axes[0],selected.groupby('detector')):
        pair=g.sample(min(len(g),380),random_state=81021)
        for model,color in [('waveform','#8e432f'),('covariance','#167785')]:
            ax.scatter(pair.calibration_percentile,pair[f'{model}_drop'],s=6,alpha=.26,color=color,label=model.title(),edgecolors='none')
        ax.axvline(.95,color='#8191a1',lw=1,linestyle='--')
        ax.axhline(.05,color='#8191a1',lw=1,linestyle=':')
        ax.set_title(MODELS[name],loc='left',fontsize=11,fontweight='semibold')
        ax.set_xlabel('Null calibration percentile')
    axes[0,0].set_ylabel('Paired AUROC drop')
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=2,frameon=False)
    fig.savefig(OUTPUT/'mcd_score_vs_decoding_loss.png',dpi=240,facecolor='white')
    plt.close(fig)


def power_reports():
    data=load_power()
    summary=compare_rates(data)
    summary.to_csv(OUTPUT/'mcd_fixed_fpr_power.csv',index=False)
    score_relations(data).to_csv(OUTPUT/'mcd_score_vs_decoding_loss.csv',index=False)
    paired_harm_cases(data).to_csv(OUTPUT/'mcd_paired_harm_cases.csv',index=False)
    data[['cohort_mode','fold','size','detector','threshold']].drop_duplicates().to_csv(OUTPUT/'mcd_frozen_thresholds.csv',index=False)
    plot_power(summary)
    plot_relationship(data)
    print(summary[['cohort_mode','size','detector','tpr','tpr_low','tpr_high','fpr','fpr_low','fpr_high',
                   'auroc','auroc_low','auroc_high']].round(4).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',choices=['factorial','power','all'])
    args=parser.parse_args()
    if args.report in ('factorial','all'):
        factorial_reports()
    if args.report in ('power','all'):
        power_reports()
