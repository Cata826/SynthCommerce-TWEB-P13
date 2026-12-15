"""Reproducible invoice-level preprocessing; keeps original files intact."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from . import preprocessing as v1

ROOT = Path(__file__).resolve().parents[1]
COLS = ['StockCode', 'Quantity', 'Price', 'Country', 'Month', 'DayOfWeek', 'Hour']


def clean(raw):
    df = raw[['Invoice', 'StockCode', 'Quantity', 'Price', 'InvoiceDate', 'Country']].copy()
    for c in ['Quantity', 'Price']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df = df.dropna().copy()
    for c in ['Invoice', 'StockCode', 'Country']:
        df[c] = df[c].astype(str)
    df = df.loc[~df.Invoice.str.upper().str.startswith('C') & (df.Quantity > 0) & (df.Price > 0) & df.StockCode.str.match(r'^\d{5}[A-Za-z]*$')].drop_duplicates().copy()
    df['Month'] = df.InvoiceDate.dt.month
    df['DayOfWeek'] = df.InvoiceDate.dt.dayofweek
    df['Hour'] = df.InvoiceDate.dt.hour
    return df


def select(df, limit, seed):
    if limit == 0 or len(df) <= limit:
        return df.copy()
    sizes = df.groupby('Invoice').size().sample(frac=1, random_state=seed)
    ids = sizes[sizes.cumsum() <= limit].index
    return df[df.Invoice.isin(ids)].copy()


def split(df, seed, fraction=.2):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(df, groups=df.Invoice))
    return df.iloc[a].copy(), df.iloc[b].copy()


def encode(df, top):
    out = df[COLS].copy()
    out['StockCode'] = out.StockCode.where(out.StockCode.isin(top), 'OTHER')
    return out.reset_index(drop=True)


def verify_old(raw, development):
    # Compare reconstructed V1 outputs to actual archived CSVs before claiming disjointness.
    a, b, _ = v1.preprocess(raw, max_rows=20000)
    for name, actual in [('real_train.csv', a), ('real_test.csv', b)]:
        expected = pd.read_csv(development / name, dtype={'StockCode': str})
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-rows', type=int, default=100000)
    p.add_argument('--top-products', type=int, nargs='+', default=[200, 1000])
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.max_rows < 0 or any(k < 1 for k in args.top_products) or len(set(args.top_products)) != len(args.top_products):
        p.error('Use nonnegative max-rows and distinct positive top-products.')
    paths = [ROOT / 'experiments' / f'rows_{args.max_rows}_top_{k}_seed_{args.seed}' / 'processed' for k in args.top_products]
    if any(path.exists() for path in paths):
        raise FileExistsError('An output directory already exists; preserve or rename it before rerunning.')
    raw = v1.load_dataset()
    archive = ROOT / 'archives' / 'development_300_epochs' / 'processed'
    verify_old(raw, archive)
    print('Archived V1 train/test verified successfully.')
    df = clean(raw)
    old = select(df, 20000, 42)
    old_ids = set(old.Invoice)
    remaining = df[~df.Invoice.isin(old_ids)].copy()
    pool, reserve = split(remaining, args.seed, .2)
    selected = select(pool, args.max_rows, args.seed)
    train, test = split(selected, args.seed)
    sets = [old_ids, set(train.Invoice), set(test.Invoice), set(reserve.Invoice)]
    assert all(not a.intersection(b) for i,a in enumerate(sets) for b in sets[i+1:])
    if min(len(train), len(test), len(reserve)) == 0:
        raise ValueError('Empty split')
    source = next((ROOT / 'data' / 'raw').glob('*.xlsx'))
    h = hashlib.sha256()
    with source.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    for k, path in zip(args.top_products, paths):
        top = train.StockCode.value_counts().head(k).index
        path.mkdir(parents=True, exist_ok=False)
        report = {'original_rows':len(raw), 'cleaned_rows':len(df), 'selected_rows':len(selected), 'training_rows':len(train), 'testing_rows':len(test), 'training_fraction':len(train)/len(selected), 'final_columns':COLS, 'random_state':args.seed, 'top_products_requested':k, 'top_products_actual':len(top), 'development_rows_excluded':len(old), 'development_invoices_excluded':len(old_ids), 'reserve_rows':len(reserve), 'reserve_invoices':len(sets[3]), 'raw_sha256':h.hexdigest(), 'test_role':'validation for configuration selection', 'reserve_role':'untouched final holdout'}
        for name, part in [('train',train), ('test',test), ('holdout',reserve)]:
            mapped = encode(part,top)
            mapped.to_csv(path / f'real_{name}.csv', index=False)
            pd.Series(sorted(part.Invoice.unique()), name='Invoice').to_csv(path / f'{name}_invoices.csv', index=False)
            # Do not inspect final holdout feature statistics during tuning.
            if name != 'holdout':
                report[f'{name}_other_pct'] = float(100*mapped.StockCode.eq('OTHER').mean())
                report[f'{name}_stockcode_count'] = int(mapped.StockCode.nunique())
        pd.Series(sorted(old_ids),name='Invoice').to_csv(path/'excluded_development_invoices.csv',index=False)
        pd.Series(top,name='StockCode').to_csv(path/'top_products.csv',index=False)
        (path/'preprocessing_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(path)
        print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()

