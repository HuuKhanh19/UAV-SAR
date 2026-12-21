import csv
from pathlib import Path
import time
import numpy as np
from .decision_variation import BudgetExhausted
from .local_search import RouteLedger
from .problem import SearchProblem, nondominated_indices


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checked_commit_elapsed(work):
    """Use the same clock sample to admit and timestamp a fully scored result."""
    finished = time.perf_counter()
    if work.deadline is not None and finished >= work.deadline:
        raise BudgetExhausted
    return finished-work.start


class BudgetProblem(SearchProblem):
    """Commit only fully scored children completed before the deadline.

    A partial last generation can add scored children to the external archive,
    but cannot enter NSGA-II survival. Work on discarded children is charged.
    """
    def __init__(self, instance, work):
        super().__init__(instance)
        if work.direct_routes:
            self.n_var, self.xl, self.xu = instance.k, None, None
            self.archive_x = np.empty((0, instance.k), dtype=object)
        self.work = work
        self.committed_evaluations = 0
        self.last_commit_s = 0.

    def _evaluate(self, x, out, *args, **kwargs):
        values, retained = [], []
        try:
            for chromosome in x:
                self.work.check()
                self.work.counts['full_evaluations'] += 1
                self.evaluations += 1
                routes, rejected = self.work.read_plan(self.instance, chromosome)
                result = self.instance.evaluate_routes(routes)
                if not result['feasible']:
                    raise AssertionError('Infeasible decoded plan')
                f = self.instance.objectives(result)
                commit_elapsed = checked_commit_elapsed(self.work)
                values.append(f)
                retained.append(chromosome)
                self.repaired += int(rejected > 0)
                self.committed_evaluations += 1
                self.work.committed[self.work.batch] += 1
                self.last_commit_s = commit_elapsed
        finally:
            if values:
                all_f = np.vstack([self.archive_f, values])
                all_x = np.vstack([self.archive_x, retained])
                keep = nondominated_indices(all_f)
                self.archive_f, self.archive_x = all_f[keep], all_x[keep]
        out['F'] = np.asarray(values)


def snapshot(problem, work, metric):
    f = problem.archive_f
    return dict(evaluations=problem.evaluations,
                committed_evaluations=problem.committed_evaluations,
                elapsed_s=problem.last_commit_s,
                search_clock_s=time.perf_counter()-work.start,
                hypervolume=float(metric(f)) if len(f) else 0.,
                best_p_detect=float((1-f[:, 0].min())*problem.instance.probability_upper_bound) if len(f) else 0.,
                archive_size=len(f), **dict(work.counts))


class DirectBudgetLedger(RouteLedger):
    def __init__(self, instance, work):
        super().__init__(instance)
        self.work, self.committed_evaluations, self.last_commit_s = work, 0, 0.

    def evaluate(self, routes, meta=None):
        self.work.check()
        old_f, old_plans = self.archive_f, self.plans
        self.work.counts['full_evaluations'] += 1
        value = super().evaluate(routes, meta)
        if meta:
            self.work.counts['insertion_position_checks'] += meta['position_checks']
        try:
            commit_elapsed = checked_commit_elapsed(self.work)
        except BudgetExhausted:
            self.archive_f, self.plans = old_f, old_plans
            raise
        self.committed_evaluations += 1
        self.work.committed[self.work.batch] += 1
        self.last_commit_s = commit_elapsed
        return value
