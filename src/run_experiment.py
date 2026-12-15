"""Run isolated SynthCommerce experiments using the existing V1/V2 modules."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['baseline', 'ctgan', 'tvae']


def train(args, folder):
    from .generators import train as generator
    names = MODELS if args.model == 'all' else [args.model]
    for name in names:
        outputs = [folder / 'synthetic' / f'{name}.csv',
                   folder / 'results' / f'{name}_performance.json']
        if name != 'baseline':
            outputs.append(folder / 'models' / f'{name}.pkl')
        if any(p.exists() for p in outputs):
            raise FileExistsError(f'Existing outputs for {name}; archive or rename them before rerunning. Use --model to run only a missing model.')
    generator.DATA_DIR = folder
    generator.MODELS_DIR = folder / 'models'
    generator.RESULTS_DIR = folder / 'results'
    generator.SEED = args.seed
    original = sys.argv[:]
    try:
        sys.argv = [original[0], '--model', args.model, '--epochs', str(args.epochs), '--batch-size', str(args.batch_size)]
        generator.main()
    finally:
        sys.argv = original


def evaluate(args, folder):
    import numpy as np
    import pandas as pd
    from .evaluation import evaluate as v1
    from .evaluation import evaluate_v2 as v2
    processed = folder / 'processed'
    train = v1.load(processed / 'real_train.csv')
    test = v1.load(processed / 'real_test.csv')  # validation only; never reads holdout
    synth = {m: v1.load(folder / 'synthetic' / f'{m}.csv') for m in MODELS}
    perf = []
    for m, data in synth.items():
        row = json.loads((folder / 'results' / f'{m}_performance.json').read_text(encoding='utf-8-sig'))
        if (row['model'] != m or row['epochs'] != (0 if m == 'baseline' else args.epochs)
            or row['seed'] != args.seed or row['batch_size'] != args.batch_size
            or row['training_rows'] != len(train) or row['synthetic_rows'] != len(data)
            or len(data) != len(train)):
            raise ValueError(f'Inconsistent experiment metadata: {m}')
        perf.append(row)
    out = folder / 'results_v2'
    if out.exists():
        raise FileExistsError(f'Preserve or rename existing evaluation: {out}')
    out.mkdir()
    threshold = float(v1.value(train).quantile(.75))
    ref = train.sample(n=min(5000, len(train)), random_state=42)
    full = (train[v1.NUM].max() - train[v1.NUM].min()).to_numpy(float)
    full[full == 0] = 1
    robust = (train[v1.NUM].quantile(.95) - train[v1.NUM].quantile(.05)).to_numpy(float)
    robust = np.where(robust > 0, robust, full)
    tables = {k: [] for k in ['classification','regression','privacy','diagnostics','fidelity','distribution_metrics','descriptive_statistics']}
    for name, data in [('dummy', train), ('real', train), *synth.items()]:
        print(f'ML: {name}', flush=True)
        tables['classification'].append(dict(model=name, **v2.classification(data,test,threshold,name=='dummy')))
        tables['regression'].append(dict(model=name, **v2.regression(data,test,name=='dummy')))
        if name in synth:
            stats, distances, summary = v1.fidelity(train,data,name)
            tables['fidelity'].append(summary)
            tables['distribution_metrics'].extend(distances)
            tables['descriptive_statistics'].extend(stats)
    real_codes = set(train.StockCode.unique())
    for name, data in [('real_train',train),('real_test',test),*synth.items()]:
        print(f'Diagnostics/privacy: {name}', flush=True)
        codes = set(data.StockCode.unique())
        tables['diagnostics'].append(dict(model=name, rows=len(data), stockcode_count=len(codes),
            stockcode_coverage=len(codes & real_codes)/len(real_codes), other_pct=100*data.StockCode.eq('OTHER').mean(),
            country_count=data.Country.nunique(), unique_row_pct=100*len(data.drop_duplicates())/len(data),
            quantity_q95=data.Quantity.quantile(.95),quantity_max=data.Quantity.max(),price_q95=data.Price.quantile(.95),price_max=data.Price.max()))
        if name != 'real_train':
            for scale, ranges in [('minmax',full),('q05_q95',robust)]:
                row,_ = v1.privacy(data,train,ref,ranges,name,2000)
                tables['privacy'].append(dict(scale=scale,**row))
    tables['performance'] = perf
    for name, rows in tables.items():
        df = pd.DataFrame(rows)
        df.to_csv(out / f'{name}.csv',index=False)
        if name in ['classification','regression','privacy','diagnostics','fidelity','performance']:
            print('\n'+name+'\n'+df.round(4).to_string(index=False),flush=True)
    (out / 'config.json').write_text(json.dumps(dict(experiment=folder.name,epochs=args.epochs,generator_seed=args.seed,
        batch_size=args.batch_size,evaluation_seed=42,train_rows=len(train),validation_rows=len(test),threshold=threshold,
        full_ranges=full.tolist(),robust_ranges=robust.tolist(),privacy_queries=2000,privacy_reference_rows=len(ref),
        test_role='configuration validation only; final holdout not read'),indent=2),encoding='utf-8')
    print('Evaluation completed:',out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--experiment',required=True)
    p.add_argument('--model',choices=['all',*MODELS],default='all')
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--batch-size',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 10 or args.batch_size % 10 or args.seed < 0:
        p.error('Positive epochs, batch size divisible by 10, and nonnegative seed required.')
    if Path(args.experiment).name != args.experiment or args.experiment in ('.','..'):
        p.error('Supply a directory name under experiments, not a path.')
    folder = ROOT / 'experiments' / args.experiment
    for name in ['real_train.csv','real_test.csv']:
        if not (folder / 'processed' / name).is_file():
            raise FileNotFoundError(folder / 'processed' / name)
    print('Experiment:',folder,flush=True)
    if args.action == 'train': train(args,folder)
    else: evaluate(args,folder)


if __name__ == '__main__':
    main()

