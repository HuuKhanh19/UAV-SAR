import time
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from .cost_variation import MinimalSampler, validate
from .decision_variation import BudgetExhausted, bounded_two_opt, build_patch, solve_patch
from .online_variation import ProposalExhausted, ProposalWork
from .route_operators import encode_routes, route_move


class PbinSampler(MinimalSampler):
    def select(self, f, rng, mode):
        return super().select(f, rng, 'pbin')


def patch_proposal(instance, base, donor, rng, options, work, sampler, settings, index=0):
    started = time.perf_counter()
    row = dict(batch=work.batch, child_index=index,
               operator='crossover' if donor is not None else 'neighborhood',
               kind='patch', sampler='front', status='started',
               generation_completed=0, survived=None)
    work.events.append(row)
    work.counts[row['operator'] + '_attempts'] += 1
    local = ProposalWork(work, settings['components']['proposal_seconds'])
    child = [list(r) for r in base]
    try:
        patch, reason = build_patch(instance, base, rng, options, local, donor)
        expected = None
        if patch is None:
            row['status'] = reason
        else:
            menu = solve_patch(instance, base, patch, options, local)
            indices = np.flatnonzero(menu.base_valid)
            choice, info = sampler.select(menu.objectives[indices], rng, 'front')
            row.update(info, status='selected', patch_size=len(patch.cells))
            if choice is not None:
                chosen = int(indices[choice])
                child, expected = menu.plan(chosen), menu.objectives[chosen]
            else:
                row['status'] = 'no_feasible_candidate'
        local.check()
        validate(instance, child, expected, work)
        local.check()
    except ProposalExhausted:
        child = [list(r) for r in base]
        row.update(status='proposal_time_cap', selection='fallback_parent')
        validate(instance, child, None, work)
    except BudgetExhausted:
        row['status'] = 'run_time_cap'
        raise
    finally:
        row['proposal_elapsed_s'] = time.perf_counter() - started
    return child, row


class ReportPatchCrossover(Crossover):
    def __init__(self, work, options, sampler, settings):
        super().__init__(2, 2, prob=1.)
        self.work, self.options, self.sampler, self.settings = work, options, sampler, settings
        self.rows = {}

    def _do(self, problem, x, **kwargs):
        self.rows = {}
        out, n = x.copy(), x.shape[1]
        for mating in range(n):
            self.work.check()
            perform = np.random.random() < .9
            a, _ = self.work.read_plan(problem.instance, x[0, mating])
            b, _ = self.work.read_plan(problem.instance, x[1, mating])
            for i, (base, donor) in enumerate(((a, b), (b, a))):
                index = i*n + mating
                if perform:
                    child, row = patch_proposal(problem.instance, base, donor, np.random,
                        self.options, self.work, self.sampler, self.settings, index)
                    out[i, mating] = self.work.store_plan(problem.instance, child)
                else:
                    row = dict(batch=self.work.batch, child_index=index, operator='crossover',
                        kind='patch', status='gate_skipped', generation_completed=0, survived=None)
                    self.work.events.append(row)
                    self.work.counts['crossover_gate_skipped_children'] += 1
                self.rows[index] = row
        return out


class ReportRouteMutation(Mutation):
    """Same move, repair and two-opt as EducatedRouteMutation; no counterfactuals."""
    def __init__(self, work):
        super().__init__(prob=1.)
        self.work = work

    def _do(self, problem, x, **kwargs):
        moved = []
        for chromosome in x:
            self.work.check()
            routes, _ = self.work.decode(problem.instance, chromosome)
            child, meta = route_move(problem.instance, routes, np.random)
            self.work.counts['insertion_position_checks'] += meta['position_checks']
            self.work.counts['route_mutation_attempts'] += 1
            moved.append(encode_routes(problem.instance, child))
        children = []
        for value in moved:
            decoded, _ = self.work.decode(problem.instance, value)
            child = bounded_two_opt(problem.instance, decoded, self.work)
            children.append(encode_routes(problem.instance, child))
        return np.asarray(children)
