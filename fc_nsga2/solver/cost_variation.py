import numpy as np
from pymoo.core.mutation import Mutation
from .cost_menu import build_union
from .decision_variation import BudgetExhausted, build_patch, choose_candidate, solve_patch
from .online_variation import FrontSampler, evaluate_plan
from .problem import nondominated_indices
from .route_operators import integer


class MinimalSampler(FrontSampler):
    def select(self, f, rng, mode):
        if mode not in ('pbin', 'front'):
            raise ValueError(mode)
        f = np.asarray(f)
        indices = nondominated_indices(f)
        if not len(indices):
            return None, dict(selection='empty', menu_size=0)
        exploit = mode == 'front' and rng.random() < self.exploit_probability
        if exploit:
            gains = self.gains(f[indices])
            best = float(gains.max())
        else:
            best = None
        if exploit and best > 1e-12:
            choices = np.flatnonzero(np.abs(gains-best) <= 1e-15)
            position = int(choices[integer(rng, len(choices))])
            branch = 'hv'
        else:
            bins = np.clip(np.floor((1-f[indices, 0])*self.bins).astype(int), 0, self.bins-1)
            occupied = np.unique(bins)
            chosen_bin = occupied[integer(rng, len(occupied))]
            choices = np.flatnonzero(bins == chosen_bin)
            position = int(choices[integer(rng, len(choices))])
            branch = 'pbin' if mode == 'pbin' else 'explore' if not exploit else 'zero_gain_fallback'
        self.work.counts['sampler_calls'] += 1
        self.work.counts['sampler_menu_points'] += len(indices)
        return int(indices[position]), dict(selection=branch, menu_size=len(indices),
            reference_version=self.version, reference_size=len(self.front))


def validate(instance, child, expected, work):
    actual = evaluate_plan(instance, child, work)
    if expected is not None and not np.allclose(actual, expected, atol=1e-10, rtol=0):
        raise AssertionError('Minimal operator objective mismatch')
    work.check_round_trip(instance, child)


def minimal_patch(instance, base, rng, options, work, row):
    patch, kind = build_patch(instance,base,rng,options,work)
    if patch is None:
        row['status'] = kind
        return [list(r) for r in base]
    menu = solve_patch(instance,base,patch,options,work)
    choice = choose_candidate(menu,rng,options,conditioned=False)
    if choice is None:
        row['status'] = 'no_feasible_candidate'
        return [list(r) for r in base]
    child = menu.plan(choice)
    validate(instance,child,menu.objectives[choice],work)
    row.update(status='selected',selected_source='patch')
    return child


class MinimalMutation(Mutation):
    def __init__(self, work, options, sampler, settings, scope, probability, seed):
        super().__init__(prob=1.)
        if scope not in ('single','joint') or not 0 <= probability <= 1:
            raise ValueError('Invalid augmentation gate')
        self.work, self.options, self.sampler, self.settings = work, options, sampler, settings
        self.scope, self.probability = scope, probability
        self.gate_rng = np.random.default_rng(np.random.SeedSequence([seed,260616]))

    def _do(self, problem, x, **kwargs):
        out = x.copy()
        instance, work = problem.instance, self.work
        for index, encoded in enumerate(x):
            work.check()
            base, _ = work.read_plan(instance,encoded)
            active = self.probability == 1 or (self.probability > 0 and self.gate_rng.random() < self.probability)
            row = dict(batch=work.batch,child_index=index,operator='mutation',kind='minimal',
                scope=self.scope, augmentation_active=int(active), status='started',
                reference_version=self.sampler.version)
            work.events.append(row)
            work.counts['mutation_attempts'] += 1
            work.counts['augmentation_gate_active' if active else 'augmentation_gate_inactive'] += 1
            try:
                if active:
                    menu, info = build_union(instance,base,np.random,self.options,work,self.settings,'random')
                    # Retain cheap menu availability/timeout metadata, not counterfactual gains.
                    row.update(info)
                    offered = np.flatnonzero(menu.singles) if self.scope == 'single' else np.arange(len(menu.objectives))
                    choice, info = self.sampler.select(menu.objectives[offered],np.random,'pbin')
                    if choice is None:
                        raise AssertionError('Feasible patch/parent was lost')
                    chosen = int(offered[choice])
                    child = menu.plan(chosen)
                    source, _ = menu.references[chosen]
                    row.update(info,status='selected',selected_source=source,selected_joint=int(not menu.singles[chosen]))
                    validate(instance,child,menu.objectives[chosen],work)
                else:
                    child = minimal_patch(instance,base,np.random,self.options,work,row)
                work.check()
                out[index] = work.store_plan(instance,child)
            except BudgetExhausted:
                row['status'] = 'run_time_cap'
                raise
        return out
