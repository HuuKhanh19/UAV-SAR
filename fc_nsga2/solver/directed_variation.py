from dataclasses import dataclass
import time
import numpy as np
from pymoo.core.crossover import Crossover
from .cost_variation import validate
from .decision_variation import BudgetExhausted
from .directed_components import decompose_directed, sample_directed_components
from .online_variation import ProposalExhausted, ProposalWork


@dataclass(frozen=True)
class CrossoverMetadata:
    decomposition: object
    mask: int
    routes: tuple
    profile: tuple
    objectives: tuple
    hv_gain: float
    reference_version: int
    batch: int

    @property
    def origins(self):
        """A/B source for each variable interval; common intervals have no source."""
        return tuple(None if i not in self.decomposition.membership else
                     ('B' if (self.mask >> self.decomposition.membership[i]) & 1 else 'A')
                     for i in range(len(self.decomposition.intervals)))


def propose_directed(instance, base, donor, rng, work, sampler, settings, index=0):
    started = time.perf_counter()
    row = dict(batch=work.batch, child_index=index, operator='crossover', kind='ddc',
               sampler='front', reference_version=sampler.version, status='started',
               generation_completed=0, survived=None)
    work.events.append(row)
    work.counts['crossover_attempts'] += 1
    local = ProposalWork(work, settings['proposal_seconds'])
    child, metadata = [list(r) for r in base], None
    try:
        decomposition = decompose_directed(instance, base, donor, local)
        row.update(groups=len(decomposition.groups), anchors=sum(map(len, decomposition.anchors)),
                   dependency_edges=len(decomposition.dependencies), dag_edges=len(decomposition.dag))
        direct = work.direct_routes
        masks, z, f = sample_directed_components(
            instance, decomposition, rng, local, settings['random_masks'],
            feasible_observer=(lambda values: row.update(feasible_masks=values)) if direct else None)
        choice, info = sampler.select(f, rng, 'front')
        if choice is None:
            raise AssertionError('Directed menu lost both feasible parents')
        mask = masks[choice]
        child = decomposition.plan(mask)
        if not direct:
            gain = float(sampler.gains(f[choice:choice+1])[0])
        local.check()
        validate(instance, child, f[choice], work)
        local.check()
        if direct:
            # The report uses ordinary patch/move mutation, without CAPM. Defer
            # gain diagnostics until after search, including for P-bin only A2.
            row.update(dag=decomposition.dag, selected_f=tuple(f[choice]))
        else:
            metadata = CrossoverMetadata(decomposition, mask, tuple(tuple(r) for r in child),
                                         tuple(z[choice]), tuple(f[choice]), gain, sampler.version, work.batch)
            row.update(hv_gain=gain)
        row.update(info, status='selected', selected_mask=mask, selected_b_groups=mask.bit_count())
    except ProposalExhausted:
        child = [list(r) for r in base]
        row.update(status='proposal_time_cap', selection='fallback_parent')
        validate(instance, child, None, work)
    except BudgetExhausted:
        row['status'] = 'run_time_cap'
        raise
    finally:
        row['proposal_elapsed_s'] = time.perf_counter() - started
    row.update(returned_parent=int(child == base), returned_donor=int(child == donor))
    return child, row, metadata


class DirectedDependencyCrossover(Crossover):
    def __init__(self, work, sampler, settings):
        super().__init__(2, 2, prob=1.)
        self.work, self.sampler, self.settings = work, sampler, settings
        self.rows, self.metadata = {}, {}

    def _do(self, problem, x, **kwargs):
        # pymoo flattens [child-side, mating] in this order before mutation.
        self.rows, self.metadata = {}, {}
        out, n = x.copy(), x.shape[1]
        for mating in range(n):
            self.work.check()
            perform = np.random.random() < .9
            a, _ = self.work.read_plan(problem.instance, x[0, mating])
            b, _ = self.work.read_plan(problem.instance, x[1, mating])
            for side, (base, donor) in enumerate(((a, b), (b, a))):
                index = side*n + mating
                if perform:
                    child, row, metadata = propose_directed(problem.instance, base, donor, np.random,
                        self.work, self.sampler, self.settings, index)
                    out[side, mating] = self.work.store_plan(problem.instance, child)
                    if metadata is not None:
                        self.metadata[index] = metadata
                else:
                    row = dict(batch=self.work.batch, child_index=index, operator='crossover', kind='ddc',
                               sampler='front', reference_version=self.sampler.version, status='gate_skipped',
                               generation_completed=0, survived=None, returned_parent=1, returned_donor=int(base == donor))
                    self.work.events.append(row)
                    self.work.counts['crossover_gate_skipped_children'] += 1
                self.rows[index] = row
        return out
