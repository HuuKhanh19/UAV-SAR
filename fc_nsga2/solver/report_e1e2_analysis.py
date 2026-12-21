import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from .research_analysis import holm


METRICS = ['hv','igd_plus','p_max','p_at_25','p_at_50','p_at_75','nfe','cpu_wall_ratio',
           'runtime_s','archive_size','max_error','feasible_output_rate']


def comparisons(data, protocol, out):
    """The statistical unit is one source map, averaging its matched seeds and regimes."""
    for experiment in ('E1','E2'):
        methods = protocol[experiment]
        part = data[data.method.isin(methods)]
        summary = part.groupby(['case','method'])[METRICS].agg(['mean','std'])
        summary.columns = ['_'.join(pair) for pair in summary.columns]
        summary.to_csv(out/f'{experiment}_per_instance.csv')
        part.groupby(['scenario','method'])[METRICS].mean().to_csv(out/f'{experiment}_by_regime.csv')
        effects, ranks = [], []
        for metric in ('hv','igd_plus'):
            values = part.groupby(['map_id','method'])[metric].mean().unstack()[methods]
            matrix = values.to_numpy()
            higher = metric == 'hv'
            scores = matrix if higher else -matrix
            if experiment == 'E1':
                friedman = (1. if (np.ptp(scores,axis=1)==0).all() else
                            float(friedmanchisquare(*scores.T).pvalue))
                for method, rank in zip(methods,rankdata(-scores, axis=1).mean(axis=0)):
                    ranks.append(dict(metric=metric,method=method,mean_rank=rank,friedman_p=friedman))
            tests = []
            for method in methods:
                if method == 'M7':
                    continue
                delta = values['M7'] - values[method]
                diff = np.round(delta.to_numpy(),12)
                gain = diff if higher else -diff
                p = float(wilcoxon(diff, alternative='two-sided').pvalue) if np.any(diff) else 1.
                tests.append(dict(metric=metric, target='M7', other=method, maps=len(diff),
                                  mean_delta=delta.mean(), wins=int(sum(gain>0)),
                                  ties=int(sum(gain==0)), losses=int(sum(gain<0)), p=p))
            for item, adjusted in zip(tests, holm([r['p'] for r in tests])):
                effects.append(dict(item,p_holm=adjusted))
        pd.DataFrame(effects).to_csv(out/f'{experiment}_comparisons.csv', index=False)
        if ranks:
            pd.DataFrame(ranks).to_csv(out/'E1_ranks.csv',index=False)
