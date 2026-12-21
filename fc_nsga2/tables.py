"""Recompute report tables using paired map means, without rerunning search."""
import argparse
from pathlib import Path
import pandas as pd
from solver.io import read_json
from solver.report_e1e2_analysis import comparisons, METRICS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('tables-local'))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    protocol = read_json(ROOT/'protocol.json')
    def load(name):
        return pd.read_csv(ROOT/'measurements'/name, float_precision='round_trip')
    df = load('per_run.csv')
    if (len(df) != 2880 or df.id.duplicated().any() or not df.audit.eq('passed').all()
            or not df.groupby(['case','seed']).method.nunique().eq(12).all()):
        raise ValueError('Incomplete or invalid measurements')
    comparisons(df, protocol, out)
    df.groupby('method')[METRICS].mean().to_csv(out/'means.csv')
    load('effort.csv').groupby('method')[
        ['hv_9800','igd_9800','hv_matched','igd_matched','hv_30s','igd_30s']
    ].mean().to_csv(out/'E2_effort.csv')
    dcc = load('E2_dcc_per_run.csv')
    cols = dcc.columns.difference(['id','map_id','case','seed','method','scenario'])
    dcc.groupby('method')[cols].mean().to_csv(out/'E2_dcc_summary.csv')
    dcc.groupby(['scenario','method'])[cols].mean().to_csv(out/'E2_dcc_by_regime.csv')
    load('checkpoints.csv').groupby(['scenario','method','seconds']).hv.agg(
        ['mean','std']).to_csv(out/'convergence.csv')
    print(df.groupby('method')[['hv','igd_plus','p_max','nfe']].mean().round(6))
    print(f'Wrote tables to {out.resolve()}')


if __name__ == '__main__':
    main()
