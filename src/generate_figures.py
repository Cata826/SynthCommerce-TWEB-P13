"""Export publication-ready figures from existing SynthCommerce experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
FINAL = ROOT / 'results_final'
HOLD = ROOT / 'results_holdout'
DEV = ROOT / 'results_v2'
EXP = ROOT / 'experiments'
MODELS = ['baseline', 'ctgan', 'tvae']
ORDER = ['dummy', 'real', *MODELS]
COLORS = {'dummy':'#a3a3a3','real':'#374151','real_train':'#374151','real_test':'#64748b','real_holdout':'#64748b','baseline':'#d97706','ctgan':'#2563eb','tvae':'#059669'}
LABELS = {'dummy':'Dummy','real':'Real train','real_train':'Real train','real_test':'Real validation','real_holdout':'Real holdout','baseline':'Baseline','ctgan':'CTGAN','tvae':'TVAE'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True,'figure.dpi':110,'pdf.fonttype':42})

def read(path):
    return pd.read_csv(path, dtype={'StockCode':str})

def save(fig, name):
    fig.tight_layout()
    for suffix in ('png','pdf'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(name, flush=True)

def bars(df, metric, ylabel, ax, order=ORDER, summary=True, factor=1):
    d = df.set_index('model').loc[[m for m in order if m in set(df.model)]]
    vals = d[metric + '_mean' if summary else metric] * factor
    err = d[metric+'_std'] * factor if summary else None
    ax.bar([LABELS[m] for m in d.index], vals, yerr=err, capsize=4, color=[COLORS[m] for m in d.index])
    ax.set_ylabel(ylabel)
    ax.axhline(0,color='#555555',linewidth=.6)

def panel(df, metrics, name, title, order=ORDER):
    fig, axes = plt.subplots(1,len(metrics),figsize=(5*len(metrics),4.6),squeeze=False)
    for ax,(metric,label) in zip(axes.ravel(),metrics):
        bars(df,metric,label,ax,order)
        ax.tick_params(axis='x',labelrotation=20)
    fig.suptitle(title)
    save(fig,name)

def experiment_table(table):
    dev=read(DEV / f'{table}.csv')
    frames=[]
    for i,epochs in enumerate((30,100,300),1):
        d=dev[dev.epochs==epochs].copy(); d['experiment']=f'E{i}'; frames.append(d)
    for i,top in ((4,200),(5,1000)):
        d=read(EXP/f'rows_100000_top_{top}_seed_42'/'results_v2'/f'{table}.csv'); d['experiment']=f'E{i}'; frames.append(d)
    return pd.concat(frames,ignore_index=True)

def evolution(df, metric, ylabel, name, title):
    fig,ax=plt.subplots(figsize=(8,4.7))
    for m in MODELS:
        d=df[df.model==m].set_index('experiment').reindex(['E1','E2','E3','E4','E5'])
        ax.plot(d.index,d[metric],marker='o',label=LABELS[m],color=COLORS[m])
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.set_xlabel('E1–E3: 20k rows; E4–E5: 100k rows')
    save(fig,name)

def comparison(table, metric, ylabel, name):
    a=read(FINAL/f'{table}_summary.csv').set_index('model').loc[ORDER]
    b=read(HOLD/f'{table}_summary.csv').set_index('model').loc[ORDER]
    x=np.arange(len(ORDER)); fig,ax=plt.subplots(figsize=(8,4.7))
    for offset,d,label,color in [(-.19,a,'Validation','#64748b'),(.19,b,'Final holdout','#0f766e')]:
        ax.bar(x+offset,d[metric+'_mean'],.38,yerr=d[metric+'_std'],capsize=3,label=label,color=color)
    ax.set_xticks(x,[LABELS[m] for m in ORDER]); ax.set_ylabel(ylabel); ax.legend(); save(fig,name)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    folder=EXP/'rows_100000_top_1000_seed_42'
    data={'real':read(folder/'processed'/'real_train.csv'),**{m:read(folder/'synthetic'/f'{m}.csv') for m in MODELS}}
    for d in data.values(): d['TransactionValue']=d.Quantity*d.Price
    for col,name in [('Quantity','01_quantity'),('Price','02_price'),('TransactionValue','03_transaction_value')]:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for m,d in data.items():
            x=np.sort(d[col].to_numpy()); ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=LABELS[m],color=COLORS[m])
        ax.set_xscale('log'); ax.set_xlabel(f'{col} (log scale)'); ax.set_ylabel('Empirical cumulative probability'); ax.set_title(f'{col} distribution — seed 42'); ax.legend(); save(fig,name)
    for col,name in [('Country','04_country'),('Month','05_month')]:
        cats=data['real'][col].value_counts().head(8).index.tolist() if col=='Country' else list(range(1,13))
        fig,ax=plt.subplots(figsize=(10,4.7)); x=np.arange(len(cats)+(col=='Country'))
        for i,(m,d) in enumerate(data.items()):
            v=d[col].value_counts(normalize=True).reindex(cats,fill_value=0).to_numpy()*100
            if col=='Country': v=np.r_[v,100*(~d[col].isin(cats)).mean()]
            ax.bar(x+(i-1.5)*.19,v,.19,color=COLORS[m],label=LABELS[m])
        ax.set_xticks(x,[str(c) for c in cats]+(['Other countries'] if col=='Country' else []),rotation=30,ha='right'); ax.set_ylabel('Rows (%)'); ax.set_title(f'{col} distribution — seed 42'); ax.legend(); save(fig,name)
    cols=['Quantity','Price','Month','DayOfWeek','Hour']
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for ax,(m,d) in zip(axes.ravel(),data.items()):
        corr=d[cols].corr(method='spearman'); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); ax.grid(False)
        ax.set_xticks(range(len(cols)),cols,rotation=35,ha='right'); ax.set_yticks(range(len(cols)),cols); ax.set_title(LABELS[m])
        for i in range(len(cols)):
            for j in range(len(cols)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(corr.iloc[i,j])>.65 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8); fig.suptitle('Spearman correlations — seed 42')
    for suffix in ('png','pdf'): fig.savefig(OUT/f'06_correlations.{suffix}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig); print('06_correlations')
    f=read(FINAL/'fidelity_summary.csv')
    panel(f,[('mean_ks','Mean KS'),('mean_tvd','Mean TVD')],'07_fidelity','Marginal fidelity (lower is better)',MODELS)
    panel(f,[('spearman_mean_abs_difference','Mean absolute difference')],'08_correlation_error','Correlation fidelity (lower is better)',MODELS)
    panel(f,[('product_price_median_mae','Weighted median price MAE')],'09_product_price','Product–price fidelity (lower is better)',MODELS)
    d=experiment_table('diagnostics'); d['coverage_pct']=d.stockcode_count / d.experiment.map({'E1':201,'E2':201,'E3':201,'E4':201,'E5':1001})*100
    evolution(d,'coverage_pct','Category coverage (%)','10_category_coverage','Product category coverage across experiments')
    # Development diagnostics do not contain OTHER; calculate it from archived CSVs.
    rows=[]
    for i,ep in enumerate((30,100,300),1):
        for m in MODELS:
            p=ROOT/'archives'/f'development_{ep}_epochs'/'synthetic'/f'{m}.csv'
            if not p.exists(): p=ROOT/'archives'/f'development_{ep}_epochs'/'data'/'synthetic'/f'{m}.csv'
            if p.exists(): rows.append({'experiment':f'E{i}','model':m,'other_pct':100*read(p).StockCode.eq('OTHER').mean()})
            else: print(f'WARNING: missing archive CSV {p}; OTHER point omitted')
    rows.extend(d[d.experiment.isin(['E4','E5']) & d.model.isin(MODELS)][['experiment','model','other_pct']].to_dict('records'))
    evolution(pd.DataFrame(rows),'other_pct','OTHER rows (%)','11_other','OTHER frequency across experiments')
    evolution(experiment_table('classification'),'f1','F1-score','12_experiment_f1','Classification utility across experiments')
    panel(read(FINAL/'classification_summary.csv'),[('f1','F1-score'),('auc','ROC-AUC'),('balanced_accuracy','Balanced accuracy')],'13_classification','Validation classification — mean ± SD')
    panel(read(FINAL/'regression_summary.csv'),[('mae','MAE'),('rmse','RMSE'),('r2','R²')],'14_regression','Validation regression — mean ± SD')
    p=read(FINAL/'privacy_summary.csv'); robust=p[p.scale=='q05_q95']; privacy_order=['real_test',*MODELS]
    panel(robust,[('exact_match_pct','Exact matches (%)')],'15_exact_match','Exact match against real training data',privacy_order)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for ax,(metric,label) in zip(axes,[('median_dcr','Median DCR'),('p05_dcr','5th percentile DCR')]):
        x=np.arange(len(privacy_order))
        for offset,scale,color in [(-.19,'minmax','#64748b'),(.19,'q05_q95','#0f766e')]:
            z=p[p.scale==scale].set_index('model').loc[privacy_order]; ax.bar(x+offset,z[metric+'_mean'],.38,yerr=z[metric+'_std'],capsize=3,label=scale,color=color)
        ax.set_xticks(x,[LABELS[m] for m in privacy_order],rotation=20); ax.set_ylabel(label); ax.legend()
    fig.suptitle('Nearest-record distance — scaling sensitivity'); save(fig,'16_dcr')
    panel(robust,[('median_nndr','Median NNDR')],'17_nndr','Robust nearest-neighbor distance ratio',privacy_order)
    perf=read(FINAL/'performance_summary.csv'); panel(perf,[('training_seconds','Training time (s)'),('generation_seconds','Generation time (s)')],'18_performance','Computational performance — mean ± SD',MODELS)
    comparison('classification','f1','F1-score','19_validation_holdout_f1')
    comparison('regression','mae','MAE','20_validation_holdout_mae')
    print(f'FIGURES COMPLETED: {OUT}')

if __name__=='__main__': main()

