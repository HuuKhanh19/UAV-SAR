"""Run the report algorithms on a frozen instance or the full benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from pymoo.indicators.igd_plus import IGDPlus
from solver.io import read_json, write_json, sha256
from solver.problem import Instance
from solver.report_benchmark import completed_attempt
from solver.report_e1e2 import execute

ROOT = Path(__file__).resolve().parent
PROTOCOL = read_json(ROOT / 'protocol.json')
CASES = {f'S{m}_{s}': (m, s) for m, s in product(PROTOCOL['maps'], PROTOCOL['scenarios'])}


def run_one(task):
    output, job, seconds = task
    instance_file = ROOT / 'instances' / (job['case'] + '.json')
    folder = completed_attempt(output, job)
    if folder is None:
        parent = output / 'runs' / job['id']
        folder = parent / f'attempt_{1+len(list(parent.glob("attempt_*"))):03d}'
        row = execute(Instance.load(instance_file), job, dict(PROTOCOL, seconds=seconds,
                      checkpoints=[t for t in PROTOCOL['checkpoints'] if t < seconds]+[seconds]), folder)
        with np.load(folder / 'archive.npz') as archive:
            front = archive['F']
        ref = np.load(ROOT / 'reference' / f'reference_{job["case"]}.npy')
        row['igd_plus'] = float(IGDPlus(ref)(front))
        write_json(folder / 'summary.json', row)
        hashes = {f.name: sha256(f) for f in folder.iterdir() if f.is_file()}
        write_json(folder / 'COMPLETE.json', dict(job=job, sha256=hashes))
    else:
        row = read_json(folder / 'summary.json')
    row.pop('work')
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method', default='A0', choices=[*PROTOCOL['methods'], 'A0','E1','E2','all'])
    ap.add_argument('--case', default='S7_nominal', choices=[*CASES, 'all'])
    ap.add_argument('--seed', default='2601', help='Integer or all (2601 to 2610)')
    ap.add_argument('--seconds', type=float, default=30)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--output', type=Path, default=Path('runs-local'))
    args = ap.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 1 or args.workers < 1:
        ap.error('Use at least one second and one worker.')
    methods = {'E1': PROTOCOL['E1'], 'E2': PROTOCOL['E2'], 'all': list(PROTOCOL['methods'])}.get(
        args.method, [PROTOCOL['alias'].get(args.method, args.method)])
    cases = list(CASES) if args.case == 'all' else [args.case]
    seeds = PROTOCOL['seeds'] if args.seed == 'all' else [int(args.seed)]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(seconds=args.seconds, protocol=PROTOCOL,
                    sources={p.name:sha256(p) for p in (ROOT/'solver').glob('*.py')},
                    inputs={p.name:sha256(p) for d in ('instances','reference') for p in (ROOT/d).glob('*')})
    config = output / 'settings.json'
    if config.exists() and read_json(config) != settings:
        ap.error('Output already contains a different experiment. Choose another --output.')
    write_json(config, settings)
    jobs = []
    for case, seed, method in product(cases, seeds, methods):
        number, scenario = CASES[case]
        jobs.append(dict(id=f'{case}/seed_{seed}/{method}', case=case, map_id=number,
                         scenario=scenario, seed=seed, method=method))
    np.random.default_rng(20261220).shuffle(jobs)
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for row in pool.map(run_one, [(output, j, args.seconds) for j in jobs]):
            rows.append(row)
            print(f'{len(rows)}/{len(jobs)} {row["id"]} HV={row["hv"]:.6f} '
                  f'IGD+={row["igd_plus"]:.6f} audit={row["audit"]}', flush=True)
    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(output / f'{args.method}_latest.csv', index=False)
    if args.method == 'all' and args.case == args.seed == 'all':
        from solver.report_e1e2_analysis import comparisons
        comparisons(table, PROTOCOL, output)


if __name__ == '__main__':
    main()
