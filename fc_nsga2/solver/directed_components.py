from dataclasses import dataclass
import heapq
import numpy as np
from .decision_variation import Work
from .problem import nondominated_indices
from .screening_components import Decomposition, Interval, common_anchors, feasible_vectors, interval_vector, objectives


def strongly_connected_components(nodes, edges, work):
    """Deterministic iterative Kosaraju; no recursion limit on long routes."""
    forward = {i: [] for i in nodes}
    reverse = {i: [] for i in nodes}
    for u, v in edges:
        forward[u].append(v)
        reverse[v].append(u)
    visited, order = set(), []
    for start in nodes:
        work.check()
        if start in visited:
            continue
        visited.add(start)
        stack = [(start, iter(forward[start]))]
        while stack:
            work.check()
            u, children = stack[-1]
            v = next(children, None)
            if v is None:
                order.append(u)
                stack.pop()
            elif v not in visited:
                visited.add(v)
                stack.append((v, iter(forward[v])))
    visited, groups = set(), []
    for start in reversed(order):
        if start in visited:
            continue
        group, stack = [], [start]
        visited.add(start)
        while stack:
            work.check()
            u = stack.pop()
            group.append(u)
            for v in reverse[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        groups.append(sorted(group))
    return sorted(groups, key=lambda g: g[0])


def dependency_closures(size, edges, work):
    """Return topological order and inclusive successor/predecessor bitsets."""
    forward, reverse = [[] for _ in range(size)], [[] for _ in range(size)]
    for u, v in edges:
        forward[u].append(v)
        reverse[v].append(u)
    degrees = [len(r) for r in reverse]
    ready = [i for i, degree in enumerate(degrees) if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        work.check()
        u = heapq.heappop(ready)
        order.append(u)
        for v in forward[u]:
            degrees[v] -= 1
            if degrees[v] == 0:
                heapq.heappush(ready, v)
    if len(order) != size:
        raise ValueError('Condensed dependency graph must be acyclic')
    successors = [1 << i for i in range(size)]
    predecessors = successors.copy()
    for u in reversed(order):
        work.check()
        for v in forward[u]:
            successors[u] |= successors[v]
    for u in order:
        work.check()
        for v in forward[u]:
            predecessors[v] |= predecessors[u]
    return tuple(order), tuple(successors), tuple(predecessors)


@dataclass
class DirectedDecomposition(Decomposition):
    dependencies: tuple          # interval-level edges: B occurrence -> A occurrence
    dag: tuple                   # edges between SCCs, same implication direction
    topological: tuple
    successors: tuple            # inclusive transitive closure, as integer bitsets
    predecessors: tuple

    def valid_mask(self, mask):
        return (isinstance(mask, (int, np.integer)) and 0 <= mask < (1 << len(self.groups))
                and all(not ((mask >> u) & 1) or ((mask >> v) & 1) for u, v in self.dag))

    def plan(self, mask):
        if not self.valid_mask(mask):
            raise ValueError('Mask violates directed dependencies')
        return super().plan(mask)

    def vector(self, mask):
        if not self.valid_mask(mask):
            raise ValueError('Mask violates directed dependencies')
        return super().vector(mask)

    def flip_closed(self, mask, component):
        """Minimal dependency-closed flip; all other bits remain unchanged."""
        if not self.valid_mask(mask) or not 0 <= component < len(self.groups):
            raise ValueError('Invalid mask or component')
        if (mask >> component) & 1:
            return int(mask) & ~self.predecessors[component]
        return int(mask) | self.successors[component]

    def windows(self, mask):
        """Selected variable intervals in child coordinates, including empty gaps."""
        if not self.valid_mask(mask):
            raise ValueError('Mask violates directed dependencies')
        cursor = [0] * len(self.anchors)
        result = {}
        for i, interval in enumerate(self.intervals):
            group = self.membership.get(i)
            side = 0 if group is None else (mask >> group) & 1
            cells = interval.b if side else interval.a
            lo = cursor[interval.uav]
            if group is not None:
                result[i] = (interval.uav, lo, lo + len(cells))
            cursor[interval.uav] += len(cells) + (interval.right != -1)
        return result


def decompose_directed(instance, a, b, work=None):
    work = work or Work()
    for parent in (a, b):
        work.check()
        work.counts['ddc_parent_evaluations'] += 1
        if not instance.evaluate_routes(parent)['feasible']:
            raise ValueError('Both parents must be feasible unique routing plans')
    anchors, intervals = [], []
    fixed = np.zeros(1 + 2 * instance.k)
    for k, (route_a, route_b) in enumerate(zip(a, b)):
        work.check()
        common = common_anchors(route_a, route_b)
        anchors.append(common)
        fixed[0] += sum(float(instance.pi[j] * instance.q[k, j]) for j in common)
        fixed[1+k] += len(common) * instance.tau * instance.obs_w[k] / 3600
        fixed[1+instance.k+k] += len(common) * instance.tau
        pa, pb = {j: i for i, j in enumerate(route_a)}, {j: i for i, j in enumerate(route_b)}
        left, lo_a, lo_b = -1, 0, 0
        for right in [*common, -1]:
            hi_a = pa[right] if right != -1 else len(route_a)
            hi_b = pb[right] if right != -1 else len(route_b)
            intervals.append(Interval(k, left, right, tuple(route_a[lo_a:hi_a]), tuple(route_b[lo_b:hi_b])))
            left, lo_a, lo_b = right, hi_a+1, hi_b+1

    variable = [i for i, interval in enumerate(intervals) if interval.a != interval.b]
    occurrences_a, occurrences_b = {}, {}
    for i in variable:
        work.check()
        for side, occurrences in ((intervals[i].a, occurrences_a), (intervals[i].b, occurrences_b)):
            for cell in side:
                occurrences[cell] = i
                work.counts['ddc_cell_checks'] += 1
    dependencies = tuple(sorted({(occurrences_b[cell], i) for cell, i in occurrences_a.items()
                                 if cell in occurrences_b and occurrences_b[cell] != i}))
    groups = strongly_connected_components(variable, dependencies, work)
    membership = {i: g for g, indices in enumerate(groups) for i in indices}
    dag = tuple(sorted({(membership[u], membership[v]) for u, v in dependencies
                        if membership[u] != membership[v]}))
    topological, successors, predecessors = dependency_closures(len(groups), dag, work)
    alternatives = np.zeros((len(groups), 2, len(fixed)))
    for i, interval in enumerate(intervals):
        work.check()
        if i in membership:
            for side in (0, 1):
                alternatives[membership[i], side] += interval_vector(instance, interval, side)
        else:
            fixed += interval_vector(instance, interval, 0)
    work.counts['ddc_intervals'] += len(intervals)
    work.counts['ddc_variable_intervals'] += len(variable)
    work.counts['ddc_sccs'] += len(groups)
    work.counts['ddc_dependency_edges'] += len(dependencies)
    work.counts['ddc_dag_edges'] += len(dag)
    result = DirectedDecomposition(intervals, groups, membership, fixed, alternatives, anchors,
                                   dependencies, dag, topological, successors, predecessors)
    if result.plan(0) != a or result.plan((1 << len(groups))-1) != b:
        raise AssertionError('Directed menu does not reconstruct both parents')
    return result


def sample_directed_masks(decomposition, rng, work, attempts=128, mask_observer=None):
    """Bounded, nonuniform sampling with both parental masks always included.

    Alternate upward closure of B choices and downward closure of A choices to
    avoid systematically favoring one endpoint. No rejected duplicate-cell masks.
    """
    if not isinstance(attempts, (int, np.integer)) or attempts < 0:
        raise ValueError('Mask count must be a nonnegative integer')
    size = len(decomposition.groups)
    full = (1 << size)-1
    masks = dict.fromkeys((0, full))
    if mask_observer is not None:
        mask_observer(0); mask_observer(full)
    for trial in range(attempts if size else 0):
        work.check()
        mask, forced = (0 if trial % 2 == 0 else full), 0
        order = decomposition.topological if trial % 2 == 0 else reversed(decomposition.topological)
        for g in order:
            if forced & (1 << g):
                continue
            if rng.random() < .5:
                closure = decomposition.successors[g] if trial % 2 == 0 else decomposition.predecessors[g]
                forced |= closure
                mask = mask | closure if trial % 2 == 0 else mask & ~closure
        masks[mask] = None
        if mask_observer is not None: mask_observer(mask)
    work.counts['ddc_mask_trials'] += (attempts if size else 0) + 2
    work.counts['ddc_unique_masks'] += len(masks)
    return list(masks)


def sample_directed_components(instance, decomposition, rng, work, attempts=128, mask_observer=None,
                               *, feasible_observer=None):
    masks = sample_directed_masks(decomposition, rng, work, attempts, mask_observer)
    vectors = []
    for mask in masks:
        work.check()
        vectors.append(decomposition.vector(mask))
    z = np.asarray(vectors)
    valid = np.flatnonzero(feasible_vectors(instance, z))
    if feasible_observer is not None:
        # Unique, resource-feasible masks before objective dominance filtering.
        feasible_observer(tuple(masks[j] for j in valid))
    work.counts['ddc_infeasible_masks'] += len(z) - len(valid)
    f = objectives(instance, z[valid])
    keep = valid[nondominated_indices(f)]
    work.counts['ddc_front_candidates'] += len(keep)
    return [masks[j] for j in keep], z[keep], objectives(instance, z[keep])
