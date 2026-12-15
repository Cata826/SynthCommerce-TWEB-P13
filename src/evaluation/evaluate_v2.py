"""Evaluate archived SynthCommerce experiments without changing V1 results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (balanced_accuracy_score, average_precision_score,
    mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score)
from . import evaluate as v1

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def classification(source, test, threshold, dummy=False):
    y = (v1.value(source) > threshold).astype(int)
    yt = (v1.value(test) > threshold).astype(int)
    if y.nunique() != 2 or yt.nunique() != 2:
        raise ValueError('Both classes required')
    estimator = (DummyClassifier(strategy='most_frequent') if dummy else
        v1.RandomForestClassifier(n_estimators=100, random_state=SEED,
                                  n_jobs=-1, class_weight='balanced'))
    model = make_pipeline(OneHotEncoder(handle_unknown='ignore'), estimator)
    model.fit(source[v1.CAT], y)
    pred = model.predict(test[v1.CAT]); prob = model.predict_proba(test[v1.CAT])[:,1]
    return dict(accuracy=accuracy_score(yt,pred), balanced_accuracy=balanced_accuracy_score(yt,pred),
        precision=precision_score(yt,pred,zero_division=0), recall=recall_score(yt,pred,zero_division=0),
        f1=f1_score(yt,pred,zero_division=0), auc=roc_auc_score(yt,prob),
        average_precision=average_precision_score(yt,prob), train_positive_rate=y.mean(),
        test_positive_rate=yt.mean(), threshold=threshold)


def regression(source,test,dummy=False):
    # Price is the target; neither Price nor TransactionValue is a predictor.
    cols = v1.CAT + ['Quantity']
    prep = ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),v1.CAT),
                              ('num','passthrough',['Quantity'])])
    estimator = (DummyRegressor(strategy='median') if dummy else
        RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=SEED,n_jobs=-1))
    model=make_pipeline(prep,estimator)
    model.fit(source[cols],source.Price); pred=model.predict(test[cols])
    return dict(mae=mean_absolute_error(test.Price,pred),rmse=np.sqrt(mean_squared_error(test.Price,pred)),
                r2=r2_score(test.Price,pred))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',nargs='+',type=int,default=[30,100,300]);
    p.add_argument('--privacy-queries',type=int,default=2000); p.add_argument('--privacy-reference',type=int,default=5000)
    args=p.parse_args()
    if args.privacy_queries<1 or args.privacy_reference<2: p.error('Invalid sample sizes')
    out=ROOT/'results_v2'; out.mkdir(exist_ok=True)
    classification_rows=[]; regression_rows=[]; privacy_rows=[]; diagnostics=[]; fidelity=[]; perf=[]; configs=[]
    for epochs in args.epochs:
        archive=ROOT/'archives'/f'development_{epochs}_epochs'
        processed=archive/'processed'
        # The original 30-epoch archive did not necessarily include processed data.
        if not (processed/'real_train.csv').exists():
            processed=ROOT/'archives'/'development_100_epochs'/'processed'
            print(f'WARNING: {epochs} epochs: using 100-epoch archived processed data; verify identical original split.',flush=True)
        train=v1.load(processed/'real_train.csv'); test=v1.load(processed/'real_test.csv')
        sources={m:v1.load(archive/'synthetic'/f'{m}.csv') for m in v1.MODELS}
        if any(len(d)!=len(train) for d in sources.values()): raise ValueError('Dataset size mismatch')
        threshold=float(v1.value(train).quantile(.75))
        ref=train.sample(n=min(args.privacy_reference,len(train)),random_state=SEED)
        full=(train[v1.NUM].max()-train[v1.NUM].min()).to_numpy(float); full[full==0]=1
        robust=(train[v1.NUM].quantile(.95)-train[v1.NUM].quantile(.05)).to_numpy(float)
        robust=np.where(robust>0,robust,full)
        configs.append(dict(epochs=epochs,processed=str(processed.relative_to(ROOT)),full_ranges=full.tolist(),robust_ranges=robust.tolist(),train_rows=len(train),test_rows=len(test)))
        print(f'Evaluating {epochs} epochs',flush=True)
        for name,source in [('dummy',train),('real',train),*sources.items()]:
            print(f'  ML: {name}',flush=True)
            classification_rows.append(dict(epochs=epochs,model=name,**classification(source,test,threshold,name=='dummy')))
            regression_rows.append(dict(epochs=epochs,model=name,**regression(source,test,name=='dummy')))
            if name in sources:
                _,_,summary=v1.fidelity(train,source,name); fidelity.append(dict(epochs=epochs,**summary))
        for name,source in [('real_test',test),*sources.items()]:
            print(f'  Privacy: {name}',flush=True)
            for scale,ranges in [('minmax',full),('q05_q95',robust)]:
                row,_=v1.privacy(source,train,ref,ranges,name,args.privacy_queries)
                privacy_rows.append(dict(epochs=epochs,scale=scale,**row))
            diagnostics.append(dict(epochs=epochs,model=name,unique_row_pct=100*len(source.drop_duplicates())/len(source),
                stockcode_count=source.StockCode.nunique(),country_count=source.Country.nunique(),
                quantity_q95=source.Quantity.quantile(.95),quantity_max=source.Quantity.max(),
                price_q95=source.Price.quantile(.95),price_max=source.Price.max()))
        for m in v1.MODELS:
            row=json.loads((archive/'results'/f'{m}_performance.json').read_text(encoding='utf-8-sig'))
            if row['epochs'] != (0 if m=='baseline' else epochs) or row['training_rows']!=len(train) or row['synthetic_rows']!=len(sources[m]):
                raise ValueError(f'Archived metadata mismatch: {epochs}/{m}')
            perf.append(dict(experiment_epochs=epochs,**row))
    tables={'classification':classification_rows,'regression':regression_rows,'privacy':privacy_rows,
            'diagnostics':diagnostics,'fidelity':fidelity,'performance':perf}
    for name,rows in tables.items():
        df=pd.DataFrame(rows); df.to_csv(out/f'{name}.csv',index=False)
        if name in ('classification','regression','privacy'): print('\n'+name+'\n'+df.round(4).to_string(index=False))
    (out/'config.json').write_text(json.dumps(dict(seed=SEED,privacy_queries=args.privacy_queries,privacy_reference=args.privacy_reference,experiments=configs,classification_features=v1.CAT,regression_features=v1.CAT+['Quantity'],privacy_numeric_scaling=['minmax','q05_q95'],note='Exploratory evaluation on existing development test data; not independent final validation.'),indent=2),encoding='utf-8')
    print('Evaluation V2 completed:',out)

if __name__=='__main__': main()

