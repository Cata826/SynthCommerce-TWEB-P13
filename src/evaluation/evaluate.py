"""SynthCommerce: evaluate existing synthetic CSVs. Run from project root."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
NUM = ['Quantity', 'Price']
CAT = ['StockCode', 'Country', 'Month', 'DayOfWeek', 'Hour']
COLS = NUM + CAT
MODELS = ['baseline', 'ctgan', 'tvae']
SEED = 42


def load(path):
    df = pd.read_csv(path, dtype={'StockCode': str, 'Country': str})[COLS].copy()
    for c in NUM + CAT[2:]:
        df[c] = pd.to_numeric(df[c], errors='raise')
    if df.isna().any().any() or not np.isfinite(df[NUM + CAT[2:]].to_numpy()).all():
        raise ValueError(f'Missing or non-finite data: {path}')
    for c in CAT:
        df[c] = df[c].astype(str)
    return df


def value(df):
    return df.Quantity * df.Price


def fidelity(real, syn, name):
    stats, distances = [], []
    for c in NUM + ['TransactionValue']:
        a, b = (value(real), value(syn)) if c == 'TransactionValue' else (real[c], syn[c])
        for label, fn in [('mean', lambda x:x.mean()), ('std', lambda x:x.std()), ('median', lambda x:x.median()), ('q25',lambda x:x.quantile(.25)), ('q75',lambda x:x.quantile(.75)), ('q95',lambda x:x.quantile(.95))]:
            stats.append(dict(model=name, column=c, statistic=label, real=fn(a), synthetic=fn(b)))
        distances.append(dict(model=name, column=c, metric='KS', distance=ks_2samp(a,b).statistic))
    for c in CAT:
        a,b = real[c].value_counts(normalize=True).align(syn[c].value_counts(normalize=True), fill_value=0)
        distances.append(dict(model=name,column=c,metric='TVD',distance=(a-b).abs().sum()/2))
    def corr(df):
        return df[NUM].assign(TransactionValue=value(df)).corr(method='spearman')
    diff = (corr(real)-corr(syn)).abs()
    off = diff.to_numpy()[np.triu_indices(3,k=1)]
    valid = (syn.Quantity.gt(0) & syn.Price.gt(0) & np.isclose(syn.Quantity, np.round(syn.Quantity)))
    for c, lo, hi in [('Month',1,12),('DayOfWeek',0,6),('Hour',0,23)]:
        x = pd.to_numeric(syn[c]); valid &= x.between(lo,hi) & np.isclose(x,np.round(x))
    # Association between product and price: weighted absolute difference in per-product median price.
    a,b = real.groupby('StockCode').Price.median(), syn.groupby('StockCode').Price.median()
    shared = a.index.intersection(b.index)
    weights = real.StockCode.value_counts(normalize=True).reindex(shared)
    product_price = float(np.average((a[shared]-b[shared]).abs(),weights=weights)) if len(shared) else None
    summary = dict(model=name, mean_ks=np.mean([d['distance'] for d in distances if d['metric']=='KS']), mean_tvd=np.mean([d['distance'] for d in distances if d['metric']=='TVD']), spearman_mean_abs_difference=float(np.nanmean(off)) if np.isfinite(off).any() else None, valid_rows_pct=100*valid.mean(), product_price_median_mae=product_price, product_price_coverage=float(weights.sum()))
    return stats, distances, summary


def utility(train, test, source, name, threshold):
    y = (value(source)>threshold).astype(int)
    yt = (value(test)>threshold).astype(int)
    if y.nunique()!=2 or yt.nunique()!=2:
        raise ValueError(f'Both classes required for utility: {name}')
    prep = ColumnTransformer([('categories',OneHotEncoder(handle_unknown='ignore'),CAT)])
    pipe = make_pipeline(prep, RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1, class_weight='balanced'))
    pipe.fit(source[CAT],y)
    pred = pipe.predict(test[CAT]); prob=pipe.predict_proba(test[CAT])[:,1]
    tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
    return dict(model=name, accuracy=accuracy_score(yt,pred), precision=precision_score(yt,pred,zero_division=0), recall=recall_score(yt,pred,zero_division=0), f1=f1_score(yt,pred,zero_division=0), auc=roc_auc_score(yt,prob), tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),train_positive_rate=float(y.mean()),test_positive_rate=float(yt.mean()),threshold=float(threshold),training_rows=len(source))


def exact_keys(df):
    # Monetary values compared at two decimal places; other fields unchanged.
    out=df[COLS].copy(); out['Price']=out.Price.round(2)
    return pd.MultiIndex.from_frame(out)


def nearest(query, ref, ranges, batch=128):
    # Gower-style distance: equal weights, clipped normalized numeric differences,
    # categorical mismatch; same reference and ranges for all comparisons.
    qn=query[NUM].to_numpy(dtype=np.float64); rn=ref[NUM].to_numpy(dtype=np.float64)
    qc=query[CAT].to_numpy(); rc=ref[CAT].to_numpy()
    d1=[]; d2=[]
    for start in range(0,len(query),batch):
        end=start+batch
        dist=np.zeros((len(qn[start:end]),len(ref)),dtype=np.float64)
        for i in range(len(NUM)):
            dist += np.minimum(np.abs(qn[start:end,i,None]-rn[None,:,i])/ranges[i],1)
        for i in range(len(CAT)):
            dist += qc[start:end,i,None]!=rc[None,:,i]
        dist /= len(COLS)
        two=np.partition(dist,1,axis=1)[:,:2]; two.sort(axis=1)
        d1.extend(two[:,0]); d2.extend(two[:,1])
    return np.asarray(d1),np.asarray(d2)


def privacy(df, train, ref, ranges, name, n):
    exact=exact_keys(df).isin(exact_keys(train).unique()).mean()
    sample=df.sample(n=min(n,len(df)),random_state=SEED)
    d1,d2=nearest(sample,ref,ranges)
    ratio=np.divide(d1,d2,out=np.full_like(d1,np.nan),where=d2>0)
    return dict(model=name,exact_match_pct=100*exact,median_dcr=np.median(d1),p05_dcr=np.quantile(d1,.05),zero_dcr_pct=100*np.mean(d1==0),median_nndr=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,nndr_undefined_pct=100*np.mean(d2==0),query_rows=len(sample),reference_rows=len(ref)),pd.DataFrame({'model':name,'dcr':d1,'nndr':ratio})


def figures(real, synth, utility_df, privacy_df, out):
    for c in NUM + ['TransactionValue']:
        fig, ax=plt.subplots(figsize=(8,4))
        for name,df in [('real',real),*synth.items()]:
            a=np.sort(value(df).to_numpy() if c=='TransactionValue' else df[c].to_numpy())
            ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=name)
        ax.set_xscale('symlog'); ax.set(xlabel=c,ylabel='Cumulative fraction',title=f'Empirical distributions: {c}'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{c}_ecdf.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); utility_df.set_index('model')[['accuracy','f1','auc']].plot.bar(ax=ax); ax.set_ylim(0,1); ax.set_ylabel('Score'); fig.tight_layout(); fig.savefig(out/'utility.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for name,g in privacy_df.groupby('model'):
        a=np.sort(g.dcr.to_numpy()); ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=name)
    ax.set(xlabel='DCR',ylabel='Cumulative fraction',title='Distance to sampled training reference'); ax.legend(); fig.tight_layout(); fig.savefig(out/'privacy_dcr.png',dpi=150); plt.close(fig)
    for name,df in [('real',real),*synth.items()]:
        corr=df[NUM].assign(TransactionValue=value(df)).corr(method='spearman'); fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(3),corr.columns,rotation=25); ax.set_yticks(range(3),corr.columns); fig.colorbar(im,ax=ax)
        for i in range(3):
            for j in range(3): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
        ax.set_title(name); fig.tight_layout(); fig.savefig(out/f'correlation_{name}.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--privacy-queries',type=int,default=2000); p.add_argument('--privacy-reference',type=int,default=5000); args=p.parse_args()
    if args.privacy_queries<1 or args.privacy_reference<2: p.error('Positive query count and at least 2 reference rows required')
    out=ROOT/'results'; figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    train=load(ROOT/'data/processed/real_train.csv'); test=load(ROOT/'data/processed/real_test.csv')
    synth={m:load(ROOT/f'data/synthetic/{m}.csv') for m in MODELS}
    if any(len(d)!=len(train) for d in synth.values()): raise ValueError('Generate equal-sized datasets using train --model all without --rows before evaluating.')
    if min(len(train),len(test))<2: raise ValueError('Insufficient real data')
    threshold=value(train).quantile(.75)
    ref=train.sample(n=min(args.privacy_reference,len(train)),random_state=SEED)
    ranges=(train[NUM].max()-train[NUM].min()).to_numpy(dtype=float); ranges[ranges==0]=1
    stats=[]; distances=[]; summaries=[]; utils=[]; priv=[]; raw=[]
    utils.append(utility(train,test,train,'real',threshold))
    for name,df in [('real_test',test),*synth.items()]:
        print(f'Evaluating {name}',flush=True)
        if name!='real_test':
            s,d,f=fidelity(train,df,name); stats+=s; distances+=d; summaries.append(f); utils.append(utility(train,test,df,name,threshold))
        row,records=privacy(df,train,ref,ranges,name,args.privacy_queries); priv.append(row); raw.append(records)
    tables={'descriptive_statistics':stats,'distribution_metrics':distances,'fidelity_summary':summaries,'utility_metrics':utils,'privacy_metrics':priv}
    for name,rows in tables.items(): pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    raw=pd.concat(raw,ignore_index=True); raw.to_csv(out/'privacy_distances.csv',index=False)
    perf=[json.loads((out/f'{m}_performance.json').read_text(encoding='utf-8')) for m in MODELS]
    for row in perf:
        if row['training_rows']!=len(train) or row['synthetic_rows']!=len(synth[row['model']]): raise ValueError('Performance metadata does not match data sizes')
    pd.DataFrame(perf).to_csv(out/'performance_metrics.csv',index=False)
    summary=pd.DataFrame(summaries).merge(pd.DataFrame(utils),on='model').merge(pd.DataFrame(priv),on='model').merge(pd.DataFrame(perf),on='model',suffixes=('_ml','_generator'))
    summary.to_csv(out/'comparison.csv',index=False)
    figures(train,synth,pd.DataFrame(utils),raw,figs)
    (out/'evaluation_config.json').write_text(json.dumps({'seed':SEED,'value_threshold':float(threshold),'privacy_query_limit':args.privacy_queries,'privacy_reference_limit':args.privacy_reference,'numeric_ranges':dict(zip(NUM,ranges.tolist())),'exact_match_price_decimals':2,'fidelity_reference':'real_train','utility_test':'real_test'},indent=2),encoding='utf-8')
    for name in ['fidelity_summary','utility_metrics','privacy_metrics','performance_metrics']:
        print('\n'+name+'\n'+pd.read_csv(out/f'{name}.csv').round(4).to_string(index=False))
    print('\nEvaluation completed:',out)

if __name__=='__main__': main()

