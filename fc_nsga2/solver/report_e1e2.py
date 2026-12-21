from pathlib import Path
import random
import time
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.indicators.hv import HV
from . import halns, reactive_grasp, report_search
from .committed_archive import EventLedger, EventProblem
from .cost_study import array_digest
from .cost_variation import MinimalMutation, MinimalSampler
from .decision_study import save_csv
from .decision_variation import Work, BudgetExhausted, Options, assignments
from .directed_variation import DirectedDependencyCrossover
from .donor_variation import DonorCrossover
from .io import write_json
from .optimize import initial_population
from .partition_crossover import PartitionCrossover, PartitionEducation
from .problem import nondominated_indices
from .report_dcc import diagnostics
from .report_operators import PbinSampler, ReportPatchCrossover
from .route_operators import route_move
from .top_problem import independent_evaluation


KEYS = {'M1':'nsga2', 'M2':'moead', 'M3':'nsga2_route_ls'}


DCC = ('M7', 'A2', 'A3')


DIRECT = ('M4', *DCC, 'A1', 'A4', 'A5')


CONSTRUCTIVE = {'M5':halns.run, 'M6':reactive_grasp.run}


def route_population(ins, size, seed):
    """Match the initial plans of the key-based baselines exactly, once."""
    rows = np.empty((size, ins.k), dtype=object)
    for i, keys in enumerate(initial_population(ins, size, seed)):
        rows[i] = ins.decode(keys)[0]
    return rows


class RouteMoveMutation(Mutation):
    """A3: one applicable route edit, retaining the original if infeasible."""
    def __init__(self, work):
        super().__init__(prob=1.)
        self.work = work

    def _do(self, problem, x, **kwargs):
        out = x.copy()
        for index, row in enumerate(x):
            self.work.check()
            plan, meta = route_move(problem.instance, row.tolist(), np.random)
            self.work.counts['move_' + meta['operator']] += 1
            self.work.counts['insertion_position_checks'] += meta['position_checks']
            if problem.instance.evaluate_routes(plan)['feasible']:
                out[index] = plan
            else:
                self.work.counts['infeasible_move_rejected'] += 1
        return out


def make_direct(ins, method, seed, settings, work):
    if method not in DIRECT or not work.direct_routes:
        raise ValueError('Expected a direct-route method')
    size = settings['population']
    sampler = None
    if method == 'M4':
        cross = PartitionCrossover(work)
        cross.prob = .9
        mutation = PartitionEducation(work)
    else:
        options = Options(**settings['patch'])
        sampler_cls = PbinSampler if method == 'A2' else MinimalSampler
        sampler = sampler_cls(work, settings['hv_reference'], settings['exploit_probability'],
                              options.front_bins)
        if method == 'A1':
            cross = ReportPatchCrossover(work, options, sampler, settings)
        elif method == 'A4':
            # One tournament per child. Always copy X into a fresh, unevaluated
            # individual so pymoo never mutates or reuses a parent's fitness.
            cross = Crossover(1, 1, prob=0.)
        elif method == 'A5':
            cross = DonorCrossover(work, options, sampler, 'component_real', settings)
        else:
            cross = DirectedDependencyCrossover(work, sampler, settings['components'])
        mutation = (RouteMoveMutation(work) if method == 'A3' else
                    MinimalMutation(work, options, sampler, settings, 'joint', 0., seed))
        if method in ('A2', 'A4'):
            sampler = None  # neither method reads the population front
    return NSGA2(pop_size=size, sampling=route_population(ins, size, seed),
                 crossover=cross, mutation=mutation, eliminate_duplicates=False), sampler


def evolve(ins, method, seed, settings, work):
    work.direct_routes = method in DIRECT
    observer = None
    if method in DCC:
        work.parent_scores = {}
        def observer(pop, elapsed, batch):
            # All three variants record the same diagnostic. Selection never
            # reads this snapshot, even on A2 where front guidance is off.
            work.parent_scores[batch + 1] = pop.get('F').copy()
    return report_search.run_ea(ins, KEYS.get(method, method), seed, settings, work,
                                problem_type=EventProblem, observer=observer,
                                factory=make_direct if work.direct_routes else None)


def search(ins, method, seed, settings):
    assignments.cache_clear()
    np_state, random_state = np.random.get_state(), random.getstate()
    cpu = time.process_time()
    work = Work(settings['seconds'])
    try:
        if method in CONSTRUCTIVE:
            problem = EventLedger(ins, work)
            try:
                problem.evaluate([[] for _ in range(ins.k)])
                CONSTRUCTIVE[method](ins, np.random.default_rng(seed), settings, work, problem)
            except BudgetExhausted:
                pass
            elapsed = time.perf_counter() - work.start
            pop_x = pop_f = None
        else:
            problem, pop_x, pop_f, _, elapsed, _ = evolve(ins, method, seed, settings, work)
        cpu = time.process_time() - cpu
    finally:
        np.random.set_state(np_state)
        random.setstate(random_state)
    if not problem.committed_evaluations or len(problem.events) != problem.committed_evaluations:
        raise AssertionError('Missing committed evaluations')
    if method in DIRECT and work.counts['decode_calls']:
        raise AssertionError('Key decoding in a direct operator')
    return problem, pop_x, pop_f, elapsed, cpu


def audit(ins, plans, scores, *, checks=None):
    if len(plans) != len(scores) or not np.isfinite(scores).all():
        raise AssertionError('Invalid score array')
    worst = 0.
    for plan, score in zip(plans, scores):
        result = independent_evaluation(ins, plan)
        if checks is not None:
            checks.append(result['feasible'])
        error = float(np.max(np.abs(score - result['F'])))
        if not result['feasible'] or error > 1e-10:
            raise AssertionError('Physical audit failed')
        worst = max(worst, error)
    return worst


def store_plans(path, plans, scores, k):
    # Numerical arrays only. -1 pads each UAV's ordered list, ID 0 is valid.
    width = max(len(r) for plan in plans for r in plan)
    cells = np.full((len(plans), k, width), -1, dtype=np.int32)
    for i, plan in enumerate(plans):
        for j, route in enumerate(plan):
            cells[i,j,:len(route)] = route
    np.savez_compressed(path, X=cells, F=scores)


def checkpoint_rows(times, scores, checkpoints, metric):
    front = np.empty((0, 2))
    rows, start = [], 0
    for t in checkpoints:
        stop = int(np.searchsorted(times, t, side='right'))
        pool = np.vstack([front, scores[start:stop]])
        front = pool[nondominated_indices(pool)]
        rows.append(dict(seconds=t, nfe=stop, hv=float(metric(front)) if len(front) else 0.,
                         archive_size=len(front)))
        start = stop
    return rows, front


def execute(ins, job, protocol, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    method = job['method']
    seconds = protocol['seconds']
    settings = dict(protocol['settings'], seconds=seconds)
    problem, pop_x, pop_f, elapsed, cpu = search(ins, method, job['seed'], settings)
    work, front = problem.work, problem.archive_f
    times = np.asarray([e[0] for e in problem.events])
    scores = np.asarray([e[1] for e in problem.events])
    if method in DCC:
        write_json(folder/'dcc.json', diagnostics(work, scores, settings['hv_reference']))
    if times[-1] >= seconds or np.any(np.diff(times) < 0) or not np.isfinite(scores).all():
        raise AssertionError('Invalid event stream')
    metric = HV(ref_point=np.asarray(settings['hv_reference']))
    rows, final = checkpoint_rows(times, scores, protocol['checkpoints'], metric)
    if len(final) != len(front) or not np.array_equal(final, front[nondominated_indices(front)]):
        raise AssertionError('Archive and event prefix disagree')
    if method in CONSTRUCTIVE:
        plans = problem.plans
        population = []
        init_hash = None
    else:
        def unpack(x):
            return x.tolist() if work.direct_routes else [ins.decode(v)[0] for v in x]
        plans, population = unpack(problem.archive_x), unpack(pop_x)
        size = settings['population']
        if len(times) < size or len(population) != size:
            raise AssertionError('Incomplete population')
        init_hash = array_digest(scores[:size])
    feasibility = []
    worst = audit(ins, plans, front, checks=feasibility)
    if population:
        worst = max(worst, audit(ins, population, pop_f, checks=feasibility))
        store_plans(folder/'population.npz', population, pop_f, ins.k)
    store_plans(folder/'archive.npz', plans, front, ins.k)
    np.savez_compressed(folder/'events.npz', seconds=times, F=scores)
    save_csv(folder/'checkpoints.csv', rows)
    summary = dict(**job, seconds=seconds, status='completed', audit='passed',
                   nfe=len(times), archive_size=len(front), population_size=len(population),
                   audited_plans=len(feasibility), feasible_output_rate=float(np.mean(feasibility)),
                   repaired_by_decoder=getattr(problem, 'repaired', 0),
                   initial_objectives_sha256=init_hash, hv=rows[-1]['hv'],
                   p_max=float((1.-front[:,0].min())*ins.probability_upper_bound),
                   max_error=worst, last_commit_s=float(times[-1]), runtime_s=elapsed,
                   cpu_s=cpu, cpu_wall_ratio=cpu/elapsed, work=dict(work.counts),
                   direct_routes=work.direct_routes, proposal_timeouts=sum(
                       row.get('status')=='proposal_time_cap' for row in work.events))
    for cap in (25, 50, 75):
        eligible = front[front[:,1] <= cap/100+1e-12]
        summary[f'p_at_{cap}'] = float((1.-eligible[:,0].min())*ins.probability_upper_bound) if len(eligible) else 0.
    write_json(folder/'summary.json', summary)
    return summary
