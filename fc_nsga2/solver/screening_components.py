from dataclasses import dataclass
import bisect
import numpy as np
from .decision_variation import Work, edge
from .problem import nondominated_indices


def common_anchors(a, b):
    """Deterministic LCS of unique cell lists, using LIS of positions in b."""
    positions = {j:i for i, j in enumerate(b)}
    shared = [j for j in a if j in positions]
    tails, tail_indices, previous = [], [], [-1]*len(shared)
    for i, j in enumerate(shared):
        value = positions[j]
        slot = bisect.bisect_left(tails, value)
        if slot:
            previous[i] = tail_indices[slot-1]
        if slot == len(tails):
            tails.append(value)
            tail_indices.append(i)
        else:
            tails[slot], tail_indices[slot] = value, i
    path, i = [], tail_indices[-1] if tails else -1
    while i >= 0:
        path.append(shared[i])
        i = previous[i]
    return path[::-1]


@dataclass(frozen=True)
class Interval:
    uav: int
    left: int
    right: int
    a: tuple
    b: tuple


@dataclass
class Decomposition:
    intervals: list
    groups: list
    membership: dict
    fixed: np.ndarray
    alternatives: np.ndarray
    anchors: list

    def plan(self, mask):
        routes = [[] for _ in self.anchors]
        for i, interval in enumerate(self.intervals):
            component = self.membership.get(i)
            use_b = component is not None and (mask >> component) & 1
            routes[interval.uav].extend(interval.b if use_b else interval.a)
            if interval.right != -1:
                routes[interval.uav].append(interval.right)
        return routes

    def vector(self, mask):
        result = self.fixed.copy()
        for i, pair in enumerate(self.alternatives):
            result += pair[(mask >> i) & 1]
        return result


def interval_vector(instance, interval, side):
    k = interval.uav
    cells = interval.a if side == 0 else interval.b
    path = (interval.left, *cells, interval.right)
    distance = sum(edge(instance, k, a, b) for a, b in zip(path, path[1:]))
    travel, observe = distance/instance.speed[k], len(cells)*instance.tau
    z = np.zeros(1+2*instance.k)
    z[0] = sum(float(instance.pi[j]*instance.q[k, j]) for j in cells)
    z[1+k] = (travel*instance.fly_w[k]+observe*instance.obs_w[k])/3600
    z[1+instance.k+k] = travel+observe
    return z


def decompose(instance, a, b, work=None):
    work = work or Work()
    work.check()
    for parent in (a, b):
        work.counts['component_parent_evaluations'] += 1
        if not instance.evaluate_routes(parent)['feasible']:
            raise ValueError('Both parents must be feasible unique routing plans')
    anchors, intervals = [], []
    fixed = np.zeros(1+2*instance.k)
    for k, (route_a, route_b) in enumerate(zip(a, b)):
        work.check()
        common = common_anchors(route_a, route_b)
        anchors.append(common)
        fixed[0] += sum(float(instance.pi[j]*instance.q[k, j]) for j in common)
        fixed[1+k] += len(common)*instance.tau*instance.obs_w[k]/3600
        fixed[1+instance.k+k] += len(common)*instance.tau
        positions_a, positions_b = {j:i for i,j in enumerate(route_a)}, {j:i for i,j in enumerate(route_b)}
        left, lo_a, lo_b = -1, 0, 0
        for right in [*common, -1]:
            hi_a = positions_a[right] if right != -1 else len(route_a)
            hi_b = positions_b[right] if right != -1 else len(route_b)
            intervals.append(Interval(k, left, right, tuple(route_a[lo_a:hi_a]), tuple(route_b[lo_b:hi_b])))
            left, lo_a, lo_b = right, hi_a+1, hi_b+1
    variable = [i for i,v in enumerate(intervals) if v.a != v.b]
    roots = {i:i for i in variable}
    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i
    occurrences = {}
    for i in variable:
        for cell in set(intervals[i].a) | set(intervals[i].b):
            work.counts['component_cell_checks'] += 1
            if cell in occurrences:
                u, v = root(i), root(occurrences[cell])
                roots[max(u, v)] = min(u, v)
            else:
                occurrences[cell] = i
    grouped = {}
    for i in variable:
        grouped.setdefault(root(i), []).append(i)
    groups = sorted(grouped.values(), key=lambda g:g[0])
    membership = {i:g for g, indices in enumerate(groups) for i in indices}
    alternatives = np.zeros((len(groups), 2, len(fixed)))
    for i, interval in enumerate(intervals):
        work.check()
        if i in membership:
            for side in (0, 1):
                alternatives[membership[i], side] += interval_vector(instance, interval, side)
        else:
            fixed += interval_vector(instance, interval, 0)
    work.counts['component_intervals'] += len(intervals)
    work.counts['component_groups'] += len(groups)
    result = Decomposition(intervals, groups, membership, fixed, alternatives, anchors)
    if result.plan(0) != a or result.plan((1 << len(groups))-1) != b:
        raise AssertionError('Component menu does not reconstruct both parents')
    return result


def feasible_vectors(instance, z):
    return (np.all(z[:, 1:1+instance.k] <= instance.budget+1e-9, axis=1)
            & np.all(z[:, 1+instance.k:] <= instance.deadline+1e-9, axis=1))


def objectives(instance, z):
    return np.column_stack([1-z[:, 0]/instance.probability_upper_bound,
                            z[:, 1:1+instance.k].sum(axis=1)/instance.budget.sum()])


def sample_components(instance, decomposition, rng, work, attempts=128, mask_observer=None):
    """Finite random-mask control; includes both parents, counts infeasible trials."""
    size = len(decomposition.groups)
    masks = [0, (1 << size)-1]
    if mask_observer is not None:
        for mask in masks: mask_observer(mask)
    for _ in range(attempts):
        work.check()
        masks.append(sum(int(v) << i for i,v in enumerate(rng.integers(2, size=size))))
        if mask_observer is not None: mask_observer(masks[-1])
    z = np.array([decomposition.vector(mask) for mask in masks])
    work.counts['sampled_component_masks'] += len(masks)
    valid = np.flatnonzero(feasible_vectors(instance, z))
    f = objectives(instance, z[valid])
    keep = valid[nondominated_indices(f)]
    return [masks[j] for j in keep], z[keep], objectives(instance, z[keep])
