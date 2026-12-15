"""Locked final holdout evaluation for SynthCommerce. No generator retraining."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .evaluation import evaluate as v1, evaluate_v2 as v2

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)
MODELS = ('baseline', 'ctgan', 'tvae')
OUT = ROOT / 'results_holdout'

def folder(seed):
    return ROOT / 'experiments' / f'rows_100000_top_1000_seed_{seed}'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    names = ['real_train.csv','real_test.csv','real_holdout.csv','train_invoices.csv','test_invoices.csv','holdout_invoices.csv','excluded_development_invoices.csv','top_products.csv']
    base = folder(42) / 'processed'
    hashes = {n: sha(base/n) for n in names}
    for seed in SEEDS:
        for n in names:
            if sha(folder(seed)/'processed'/n) != hashes[n]:
                raise ValueError(f'Processed data mismatch: {seed}/{n}')
    ids = [set(pd.read_csv(base/n, dtype=str)['Invoice']) for n in names[3:7]]
    for i, a in enumerate(ids):
        for b in ids[i+1:]:
            if a & b: raise ValueError('Invoice overlap detected')
    return hashes

def run(seed, hashes):
    exp = folder(seed)
    target = OUT / f'seed_{seed}'
    if target.exists(): raise FileExistsError(f'Completed output exists: {target}')
    train = v1.load(exp/'processed'/'real_train.csv')
    test = v1.load(exp/'processed'/'real_holdout.csv')
    if len(train)!=80128 or len(test)!=193903: raise ValueError('Unexpected dataset size')
    synth = {}
    for m in MODELS:
        data = v1.load(exp/'synthetic'/f'{m}.csv')
        p = json.loads((exp/'results'/f'{m}_performance.json').read_text(encoding='utf-8-sig'))
        if p['model']!=m or p['seed']!=seed or p['epochs']!=(0 if m=='baseline' else 300) or p['batch_size']!=500 or p['training_rows']!=len(train) or p['synthetic_rows']!=len(data) or len(data)!=len(train):
            raise ValueError(f'Metadata mismatch: {seed}/{m}')
        synth[m]=data
    threshold=float(v1.value(train).quantile(.75))
    ref=train.sample(n=5000,random_state=42)
    full=(train[v1.NUM].max()-train[v1.NUM].min()).to_numpy(float); full[full==0]=1
    robust=(train[v1.NUM].quantile(.95)-train[v1.NUM].quantile(.05)).to_numpy(float)
    robust=np.where(robust>0,robust,full)
    tables={k:[] for k in ('classification','regression','privacy')}
    for name,data in [('dummy',train),('real',train),*synth.items()]:
        print(f'Seed {seed}: ML {name}',flush=True)
        tables['classification'].append(dict(model=name,**v2.classification(data,test,threshold,name=='dummy')))
        tables['regression'].append(dict(model=name,**v2.regression(data,test,name=='dummy')))
    for name,data in [('real_holdout',test),*synth.items()]:
        print(f'Seed {seed}: Privacy {name}',flush=True)
        for scale,ranges in [('minmax',full),('q05_q95',robust)]:
            row,_=v1.privacy(data,train,ref,ranges,name,2000)
            tables['privacy'].append(dict(scale=scale,**row))
    OUT.mkdir(exist_ok=True)
    tmp=OUT/f'seed_{seed}.partial'
    tmp.mkdir(exist_ok=False)
    for name,rows in tables.items():
        df=pd.DataFrame(rows); df.to_csv(tmp/f'{name}.csv',index=False)
        print(name+'\n'+df.round(4).to_string(index=False),flush=True)
    (tmp/'config.json').write_text(json.dumps(dict(seed=seed, evaluation_seed=42,epochs=300,batch_size=500,train_rows=len(train),holdout_rows=len(test),threshold=threshold,processed_hashes=hashes,test_role='final holdout',privacy_queries=2000,privacy_reference_rows=5000),indent=2),encoding='utf-8')
    tmp.rename(target)
    print('HOLDOUT COMPLETED:',target,flush=True)

def aggregate():
    for name in ('classification','regression','privacy'):
        frames=[pd.read_csv(OUT/f'seed_{s}'/f'{name}.csv').assign(seed=s) for s in SEEDS]
        combined=pd.concat(frames,ignore_index=True)
        keys=['model']+(['scale'] if name=='privacy' else [])
        nums=[c for c in combined.select_dtypes(include='number') if c!='seed']
        summary=combined.groupby(keys)[nums].agg(['mean','std']).reset_index()
        summary.columns=['_'.join(str(x) for x in c if x) for c in summary.columns]
        combined.to_csv(OUT/f'{name}_all_seeds.csv',index=False)
        summary.to_csv(OUT/f'{name}_summary.csv',index=False)
        print(name+'\n'+summary.round(4).to_string(index=False))
    print('HOLDOUT AGGREGATION COMPLETED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    if (a.seed is None)==(not a.aggregate): p.error('Choose --seed or --aggregate')
    hashes=verify()
    if a.aggregate: aggregate()
    else: run(a.seed,hashes)

if __name__=='__main__': main()

