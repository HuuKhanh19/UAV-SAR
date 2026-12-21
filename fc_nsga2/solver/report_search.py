import time
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from .cost_study import FingerprintProblem, array_digest
from .decision_study import BudgetProblem, snapshot
from .decision_variation import BudgetExhausted, LoggedRouteCrossover, Options
from .optimize import initial_population
from .report_operators import ReportRouteMutation


def make_algorithm(instance, name, seed, settings, work):
    options = Options(**settings['patch'])
    size = settings['population']
    sampler = None
    crossover = SBX(prob=.9, eta=settings['sbx_eta'])
    mutation = PM(prob=1., prob_var=1/(3*instance.n), eta=settings['mutation_eta'])
    if name == 'nsga2_route_ls':
        crossover, mutation = LoggedRouteCrossover(work), ReportRouteMutation(work)
    sampling = initial_population(instance, size, seed)
    if name == 'moead':
        w = np.linspace(0, 1, size)
        algorithm = MOEAD(ref_dirs=np.column_stack([w, 1-w]),
            n_neighbors=min(size, settings['neighbors']), decomposition=Tchebicheff(),
            prob_neighbor_mating=settings['neighbor_mating'], sampling=sampling,
            crossover=crossover, mutation=mutation)
    else:
        algorithm = NSGA2(pop_size=size, sampling=sampling, crossover=crossover,
                          mutation=mutation, eliminate_duplicates=False)
    return algorithm, sampler


def observe(problem, work, metric, history):
    row = snapshot(problem, work, metric)
    # Availability timestamp, AFTER metric computation. Do not backdate an
    # entire generation's archive to the time of its last evaluated child.
    row['available_s'] = time.perf_counter()-work.start
    history.append(row)


def run_ea(instance, name, seed, settings, work, observer=None, *, problem_type=None, factory=None):
    if problem_type is None:
        problem_type = FingerprintProblem if settings.get('record_trajectory') else BudgetProblem
    problem = problem_type(instance, work)
    algorithm, sampler = (factory or make_algorithm)(instance, name, seed, settings, work)
    cap, size = settings['max_evaluations'], settings['population']
    algorithm.setup(problem, termination=('n_eval', cap), seed=seed, verbose=False)
    metric = HV(ref_point=np.asarray(settings['hv_reference']))
    history, generations = [], []
    last_observed = 0
    try:
        while algorithm.has_next() and problem.committed_evaluations < cap:
            work.check()
            work.batch += 1
            work.lineage = {}
            if algorithm.is_initialized:
                if name != 'moead':
                    algorithm.n_offsprings = min(size, cap-problem.committed_evaluations)
                if sampler is not None:
                    sampler.update(algorithm.pop.get('F'))
            offspring = algorithm.ask()
            work.check()
            algorithm.evaluator.eval(problem, offspring)
            work.check()
            algorithm.tell(infills=offspring)
            rows = getattr(algorithm.mating.crossover, 'rows', {})
            if rows:
                retained = {id(ind) for ind in algorithm.pop}
                for index, ind in enumerate(offspring):
                    if index in rows:
                        rows[index].update(generation_completed=1, survived=int(id(ind) in retained))
            if settings.get('record_trajectory'):
                generations.append(dict(batch=work.batch, evaluations=problem.committed_evaluations,
                    population=array_digest(algorithm.pop.get('X'), algorithm.pop.get('F')),
                    archive=array_digest(problem.archive_x, problem.archive_f)))
            if problem.committed_evaluations-last_observed >= size:
                observe(problem, work, metric, history)
                last_observed = problem.committed_evaluations
            if observer is not None:
                # Optional experimental instrumentation; default search is unchanged.
                observer(algorithm.pop, time.perf_counter()-work.start, work.batch)
    except BudgetExhausted:
        pass
    elapsed = time.perf_counter()-work.start
    final = algorithm.pop
    x, f = ((final.get('X'), final.get('F')) if final is not None
            else (problem.archive_x, problem.archive_f))
    observe(problem, work, metric, history)
    return problem, x, f, history, elapsed, generations
