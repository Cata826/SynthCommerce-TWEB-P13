"""Read-only experiment dashboard; live generation stays in session memory."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 2026]
MODELS = ['baseline', 'ctgan', 'tvae']
FINAL = ROOT / 'results_final'
HOLDOUT = ROOT / 'results_holdout'
DEV = ROOT / 'results_v2'
COLORS = {'dummy':'#9ca3af','real':'#334155','real_train':'#334155','real_test':'#64748b','real_holdout':'#64748b','baseline':'#d97706','ctgan':'#2563eb','tvae':'#059669'}
st.set_page_config(page_title='SynthCommerce | P13', layout='wide')
st.title('SynthCommerce | P13')
st.caption('Synthetic tabular data generation • E-business • Experimental evaluation')

@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path, dtype={'StockCode':str})

def load(path):
    if not path.is_file():
        st.warning(f'Missing: {path.relative_to(ROOT)}')
        return pd.DataFrame()
    return read_csv(str(path), path.stat().st_mtime_ns)

def config(path):
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8-sig'))
    st.warning(f'Missing: {path.relative_to(ROOT)}')
    return {}

def show(df, name):
    if df.empty: return
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button('Download '+name, df.to_csv(index=False).encode(), name+'.csv', 'text/csv', key='download_'+name)

def bar(df, metric, title, x='model', color='model'):
    if df.empty: return
    y = metric+'_mean' if metric+'_mean' in df else metric
    if y not in df or x not in df: return
    err = metric+'_std' if metric+'_std' in df else None
    fig = px.bar(df, x=x, y=y, color=color if color in df else None, error_y=err,
                 barmode='group', title=title, color_discrete_map=COLORS,
                 labels={y:metric.replace('_',' ')})
    st.plotly_chart(fig, use_container_width=True)

def value(df, model, metric):
    if df.empty or metric not in df: return float('nan')
    s = df.loc[df.model.eq(model), metric]
    return float(s.iloc[0]) if len(s) else float('nan')

def experiment(seed=42, top=1000):
    return ROOT/'experiments'/f'rows_100000_top_{top}_seed_{seed}'

page = st.sidebar.radio('Navigation', ['Overview','Generation','Dataset Explorer','Experiments','Statistical Fidelity','ML Utility','Privacy','Computational Performance','Final Validation'])
seed = st.sidebar.selectbox('Generator seed / dataset', SEEDS)
exp = experiment(seed)
if st.sidebar.button('Refresh results'):
    st.cache_data.clear(); st.rerun()
st.sidebar.caption('Selected configuration: Top 1000, 300 epochs. Summary charts use all three seeds unless explicitly labelled.')

def ml(folder, label):
    st.subheader(label)
    c = load(folder/'classification_summary.csv')
    r = load(folder/'regression_summary.csv')
    a,b = st.columns(2)
    with a: bar(c,'f1','F1-score ↑')
    with b: bar(c,'auc','ROC-AUC ↑')
    bar(c,'balanced_accuracy','Balanced accuracy ↑')
    show(c,label+'_classification')
    a,b = st.columns(2)
    with a: bar(r,'mae','Price prediction MAE ↓')
    with b: bar(r,'rmse','Price prediction RMSE ↓')
    bar(r,'r2','R² ↑')
    show(r,label+'_regression')
    st.caption('Error bars: sample standard deviation across generator seeds, not confidence intervals. Real and dummy use the same fixed data and evaluation seed. Accuracy alone is misleading for imbalanced labels.')

if page == 'Overview':
    cfg = config(HOLDOUT/'seed_42'/'config.json')
    val = config(experiment()/'results_v2'/'config.json')
    a,b,c = st.columns(3)
    a.metric('Training rows', f"{cfg.get('train_rows',0):,}")
    b.metric('Validation rows', f"{val.get('validation_rows',0):,}")
    c.metric('Independent holdout rows',f"{cfg.get('holdout_rows',0):,}")
    f = load(HOLDOUT/'classification_summary.csv'); r = load(HOLDOUT/'regression_summary.csv')
    p = load(FINAL/'privacy_summary.csv')
    if not p.empty: p = p[p.scale.eq('q05_q95')]
    real = value(f,'real','f1_mean'); tv = value(f,'tvae','f1_mean')
    a,b,c = st.columns(3)
    a.metric('TVAE / real F1 (holdout)',f'{100*tv/real:.2f}%' if real>0 else 'N/A')
    b.metric('TVAE holdout MAE',f"{value(r,'tvae','mae_mean'):.4f}")
    c.metric('CTGAN exact match',f"{value(p,'ctgan','exact_match_pct_mean'):.4f}%")
    bar(f,'f1','Final holdout F1 • mean ± SD')
    st.info('Baseline independently resamples columns; CTGAN and TVAE learn joint distributions. Fidelity, utility and privacy proxies measure different trade-offs.')
    with st.expander('Preprocessing report'): st.json(config(exp/'processed'/'preprocessing_report.json'))
    with st.expander('Final holdout configuration'): st.json(cfg)
elif page == 'Generation':
    st.header('Generate new synthetic data')
    name = st.selectbox('Generator', MODELS)
    n = st.number_input('Rows',1,100000,1000,100)
    st.caption('Uses the selected seed model. Generated data stays in memory; no experimental files are overwritten. Only load trusted local pickle models.')
    if st.button('Generate',type='primary'):
        st.session_state.pop('generated',None)
        try:
            start=time.perf_counter()
            with st.spinner('Generating...'):
                if name=='baseline':
                    train=load(exp/'processed'/'real_train.csv')
                    if train.empty: raise ValueError('Missing training dataset')
                    rng=np.random.default_rng()
                    df=pd.DataFrame({c:rng.choice(train[c].to_numpy(),size=int(n),replace=True) for c in train})
                else:
                    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
                    cls=CTGANSynthesizer if name=='ctgan' else TVAESynthesizer
                    df=cls.load(str(exp/'models'/f'{name}.pkl')).sample(num_rows=int(n))
            st.session_state['generated']=(seed,name,df,time.perf_counter()-start)
        except Exception as exc: st.error(f'Generation failed: {exc}')
    if 'generated' in st.session_state:
        s,m,df,elapsed=st.session_state['generated']
        if s==seed and m==name:
            st.success(f'{m}, seed {s}: {len(df):,} rows in {elapsed:.2f}s including model loading')
            st.dataframe(df.head(100),hide_index=True)
            st.download_button('Download synthetic CSV',df.to_csv(index=False).encode(),f'{m}_seed_{s}_demo.csv','text/csv')
    with st.expander('Saved experimental data'):
        st.dataframe(load(exp/'synthetic'/f'{name}.csv').head(50),hide_index=True)
elif page == 'Dataset Explorer':
    sources={'Real train':exp/'processed'/'real_train.csv','Real validation':exp/'processed'/'real_test.csv','Real holdout':exp/'processed'/'real_holdout.csv',**{m:exp/'synthetic'/f'{m}.csv' for m in MODELS}}
    name=st.selectbox('Dataset',list(sources)); df=load(sources[name])
    if not df.empty:
        a,b,c=st.columns(3); a.metric('Rows',f'{len(df):,}'); b.metric('Columns',len(df.columns)); c.metric('Product categories',df.StockCode.nunique())
        st.dataframe(df.head(100),hide_index=True)
        st.dataframe(df.describe(include='all').T,use_container_width=True)
        col=st.selectbox('Explore attribute',list(df.columns))
        if pd.api.types.is_numeric_dtype(df[col]):
            st.plotly_chart(px.histogram(df,x=col,nbins=60),use_container_width=True)
        else:
            counts=df[col].value_counts().head(20).rename_axis(col).reset_index(name='count')
            st.plotly_chart(px.bar(counts,x=col,y='count'),use_container_width=True)
elif page == 'Experiments':
    metric=st.selectbox('Metric',['f1','auc','mae','mean_ks','mean_tvd','spearman_mean_abs_difference','training_seconds'])
    table={'f1':'classification','auc':'classification','mae':'regression','training_seconds':'performance'}.get(metric,'fidelity')
    old=load(DEV/f'{table}.csv'); frames=[]
    if not old.empty:
        epoch_col='experiment_epochs' if 'experiment_epochs' in old else 'epochs'
        for i,e in enumerate([30,100,300],1):
            d=old[old[epoch_col].eq(e)].copy(); d['experiment']=f'E{i} | {e} epochs'; frames.append(d)
    for i,top in [(4,200),(5,1000)]:
        d=load(experiment(42,top)/'results_v2'/f'{table}.csv').copy(); d['experiment']=f'E{i} | Top {top}'; frames.append(d)
    if frames:
        df=pd.concat(frames,ignore_index=True); bar(df,metric,'Development and configuration experiments',x='experiment'); show(df,'experiment_comparison')
    st.caption('E1–E3 use development data; E4–E5 use a larger split. Category grouping also differs. These are exploratory comparisons, not a controlled estimate of sample-size effects.')
    df=load(FINAL/f'{table}_all_seeds.csv')
    if not df.empty:
        df=df.copy(); df['seed']=df.seed.astype(str); bar(df,metric,'Selected configuration across seeds',x='seed'); show(df,'seed_comparison')
elif page == 'Statistical Fidelity':
    df=load(FINAL/'fidelity_summary.csv')
    for m,t in [('mean_ks','Numerical KS ↓'),('mean_tvd','Categorical TVD ↓'),('spearman_mean_abs_difference','Correlation difference ↓'),('product_price_median_mae','Weighted product-price median MAE ↓')]: bar(df,m,t)
    show(df,'fidelity_summary'); show(load(FINAL/'diagnostics_summary.csv'),'diversity_summary')
    with st.expander('Per-column metrics • selected seed'): show(load(exp/'results_v2'/'distribution_metrics.csv'),'distribution_metrics')
    with st.expander('Descriptive statistics • selected seed'): show(load(exp/'results_v2'/'descriptive_statistics.csv'),'descriptive_statistics')
    train=load(exp/'processed'/'real_train.csv'); frames=[]
    for name in ['real_train',*MODELS]:
        d=train if name=='real_train' else load(exp/'synthetic'/f'{name}.csv')
        if not d.empty: frames.append(d.assign(model=name))
    if frames:
        d=pd.concat(frames,ignore_index=True); d['TransactionValue']=d.Quantity*d.Price
        col=st.selectbox('Distribution attribute',['Quantity','Price','TransactionValue','Month','DayOfWeek','Hour','StockCode','Country'])
        if col in ['StockCode','Country']:
            top=d[d.model.eq('real_train')][col].value_counts().head(15).index
            freq=d.groupby('model')[col].value_counts(normalize=True).rename('share').reset_index()
            st.plotly_chart(px.bar(freq[freq[col].isin(top)],x=col,y='share',color='model',barmode='group',color_discrete_map=COLORS),use_container_width=True)
        else:
            st.plotly_chart(px.ecdf(d,x=col,color='model',color_discrete_map=COLORS),use_container_width=True)
        cols=['Quantity','Price','Month','DayOfWeek','Hour']
        st.subheader('Spearman correlations • selected seed')
        for name,part in d.groupby('model'):
            st.plotly_chart(px.imshow(part[cols].corr(method='spearman'),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title=name),use_container_width=True)
elif page == 'ML Utility':
    ml(FINAL,'Validation')
elif page == 'Privacy':
    role=st.radio('Real reference dataset',['Validation','Final holdout'],horizontal=True)
    scale=st.radio('Numerical scaling',['q05_q95','minmax'],horizontal=True)
    df=load((FINAL if role=='Validation' else HOLDOUT)/'privacy_summary.csv')
    if not df.empty:
        df=df[df.scale.eq(scale)]
        for m,t in [('exact_match_pct','Exact matches (%)'),('median_dcr','Median nearest-record distance'),('p05_dcr','5th percentile nearest-record distance'),('median_nndr','Nearest-neighbor distance ratio')]: bar(df,m,t)
        show(df,'privacy_summary')
    st.warning('Empirical privacy proxies, not differential privacy or a formal anonymization guarantee. Larger distances can reflect poor fidelity. Synthetic-to-train comparisons are identical in validation and holdout.')
elif page == 'Computational Performance':
    df=load(FINAL/'performance_summary.csv')
    bar(df,'training_seconds','Training time (seconds)'); bar(df,'generation_seconds','Generation time (seconds)'); show(df,'performance_summary')
    show(load(FINAL/'performance_all_seeds.csv'),'performance_all_seeds')
    st.caption('Observed wall-clock times; hardware load and other runtime factors may vary.')
else:
    ml(HOLDOUT,'Final holdout')
    for metric,table in [('f1','classification'),('mae','regression')]:
        frames=[]
        for folder,role in [(FINAL,'Validation'),(HOLDOUT,'Holdout')]:
            df=load(folder/f'{table}_summary.csv')
            if not df.empty: frames.append(df.assign(split=role))
        if frames: bar(pd.concat(frames,ignore_index=True),metric,f'{metric.upper()} by evaluation split',color='split')
    with st.expander('Holdout configuration • selected seed'): st.json(config(HOLDOUT/f'seed_{seed}'/'config.json'))
    st.caption('Independent final evaluation; configuration was selected using validation data only.')

