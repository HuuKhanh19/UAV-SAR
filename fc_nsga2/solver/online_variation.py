import time
import numpy as np
from .problem import nondominated_indices
from .route_operators import integer


class ProposalExhausted(Exception):
    pass


class IntegerRNGAdapter:
    """Keep pymoo's legacy RNG stream when calling the Generator-style oracle."""
    def __init__(self, rng):
        self.rng = rng

    def integers(self, *args, **kwargs):
        return self.rng.randint(*args, **kwargs)


class ProposalWork:
    def __init__(self, parent, seconds):
        self.parent, self.counts = parent, parent.counts
        self.deadline = None if seconds is None else time.perf_counter()+seconds

    def check(self):
        self.parent.check()
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise ProposalExhausted


class FrontSampler:
    """Exact 2-D marginal HV by integration over the reference staircase."""
    def __init__(self, work, reference=(1.1, 1.1), exploit_probability=.8, bins=20):
        if not 0 <= exploit_probability <= 1 or bins < 1:
            raise ValueError('Invalid sampler configuration')
        self.work, self.reference = work, np.asarray(reference, dtype=float)
        if self.reference.shape != (2,) or not np.all(np.isfinite(self.reference)):
            raise ValueError('A finite two-objective HV reference is required')
        self.exploit_probability, self.bins = exploit_probability, bins
        self.version = 0
        self.update(np.empty((0, 2)))

    def update(self, f):
        self.work.check()
        f = np.asarray(f, dtype=float).reshape(-1, 2)
        if not np.all(np.isfinite(f)):
            raise ValueError('Nonfinite reference objectives')
        f = f[np.all(f < self.reference, axis=1)]
        self.front = f[nondominated_indices(f)].copy()
        self.front.flags.writeable = False
        self.left = np.r_[-np.inf, self.front[:, 0]]
        self.right = np.r_[self.front[:, 0], self.reference[0]]
        self.ceiling = np.r_[self.reference[1], self.front[:, 1]]
        self.version += 1
        self.work.counts['reference_updates'] += 1

    def gains(self, f):
        self.work.check()
        f = np.asarray(f, dtype=float).reshape(-1, 2)
        if not np.all(np.isfinite(f)):
            raise ValueError('Nonfinite candidate objectives')
        result = np.zeros(len(f))
        for start in range(0, len(f), 128):
            self.work.check()
            block = f[start:start+128]
            width = np.maximum(0., self.right-np.maximum(self.left, block[:, 0, None]))
            height = np.maximum(0., self.ceiling-block[:, 1, None])
            result[start:start+len(block)] = np.sum(width*height, axis=1)
            self.work.counts['hv_rectangle_tests'] += len(block)*len(self.right)
        return result

    def select(self, f, rng, mode):
        if mode not in ('pbin', 'front'):
            raise ValueError(mode)
        f = np.asarray(f)
        indices = nondominated_indices(f)
        if not len(indices):
            return None, dict(selection='empty', menu_size=0)
        gains = self.gains(f[indices])
        best = float(gains.max())
        exploit = mode == 'front' and rng.random() < self.exploit_probability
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
            menu_best_gain=best, selected_gain=float(gains[position]), reference_version=self.version,
            reference_size=len(self.front))


def evaluate_plan(instance, plan, work):
    work.check()
    work.counts['diagnostic_full_plan_evaluations'] += 1
    result = instance.evaluate_routes(plan)
    if not result['feasible']:
        raise AssertionError('Infeasible operator output')
    return np.asarray(instance.objectives(result))
