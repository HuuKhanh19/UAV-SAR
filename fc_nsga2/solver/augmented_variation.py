from dataclasses import dataclass
import numpy as np
from .online_variation import evaluate_plan


@dataclass
class UnionMenu:
    base: list
    patch: object
    bundle: object
    references: list  # (source, original menu index); parent only if patch empty
    objectives: np.ndarray
    singles: np.ndarray
    patch_mask: np.ndarray

    def plan(self, index):
        source, i = self.references[index]
        if source == 'patch':
            return self.patch.plan(i)
        if source == 'bundle':
            return self.bundle.plan(i)
        return [list(r) for r in self.base]


def assemble(instance, base, patch, bundle, work):
    references, f, singles, patch_mask = [], [], [], []
    if patch is not None:
        for i in np.flatnonzero(patch.base_valid):
            references.append(('patch', int(i)))
            f.append(patch.objectives[i])
            singles.append(True)
            patch_mask.append(True)
    if not references:
        references.append(('parent', -1))
        f.append(evaluate_plan(instance, base, work))
        singles.append(True)
        patch_mask.append(True)
    if bundle is not None:
        for i in np.flatnonzero(bundle.feasible):
            references.append(('bundle', int(i)))
            f.append(bundle.objectives[i])
            singles.append(bool(bundle.singles[i]))
            patch_mask.append(False)
    work.check()
    work.counts['union_candidates'] += len(f)
    return UnionMenu(base, patch, bundle, references, np.asarray(f), np.asarray(singles), np.asarray(patch_mask))
