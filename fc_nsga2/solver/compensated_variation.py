from dataclasses import dataclass
import numpy as np
from .decision_variation import edge, profile


@dataclass
class Region:
    k: int
    lo: int
    hi: int
    paths: list
    delta: np.ndarray  # P, Wh, seconds, relative to the original window


def region_menu(instance, routes, k, lo, hi, cells, work):
    """Exact subset paths with an explicit original-path option at index zero."""
    work.check()
    route = routes[k]
    if not 0 <= lo <= hi <= len(route) or len(cells) > 6:
        raise ValueError('Invalid region bounds or unbounded subset menu')
    a, b = route[lo-1] if lo else -1, route[hi] if hi < len(route) else -1
    old = tuple(route[lo:hi])
    if not set(old).issubset(cells) or len(set(cells)) != len(cells):
        raise ValueError('Region omits opened cells or repeats cells')
    fixed = {j for u, r in enumerate(routes) for pos, j in enumerate(r)
             if u != k or not lo <= pos < hi}
    if fixed.intersection(cells):
        raise ValueError('Variable cells overlap fixed cells')
    lengths, previous, ends = profile(instance, k, cells, a, b, work)
    paths, distances = [old], []
    old_path = (a, *old, b)
    old_distance = sum(edge(instance, k, u, v) for u, v in zip(old_path, old_path[1:]))
    distances.append(old_distance)
    for mask in range(1 << len(cells)):
        original, end, path = mask, int(ends[mask]), []
        while mask:
            path.append(cells[end])
            prev = int(previous[mask, end])
            mask ^= 1 << end
            end = prev
        path = tuple(path[::-1])
        if path not in paths:
            paths.append(path)
            distances.append(lengths[original])
    flight = (np.asarray(distances)-old_distance)/instance.speed[k]
    observations = (np.array([len(p) for p in paths])-len(old))*instance.tau
    reward = lambda p: float(sum(instance.pi[j]*instance.q[k, j] for j in p))
    delta = np.column_stack(([reward(p)-reward(old) for p in paths],
        (flight*instance.fly_w[k]+observations*instance.obs_w[k])/3600, flight+observations))
    work.counts['region_profiles'] += 1
    work.counts['region_options'] += len(paths)
    return Region(k, lo, hi, paths, delta)


@dataclass
class Bundle:
    routes: list
    benefit: Region
    compensation: Region
    pairs: np.ndarray
    objectives: np.ndarray
    feasible: np.ndarray
    singles: np.ndarray
    rescue: np.ndarray
    positive_rescue: np.ndarray

    def plan(self, index):
        plan = [list(r) for r in self.routes]
        ia, ib = self.pairs[index]
        # Original coordinates stay valid when replacements proceed right to left.
        edits = [(self.benefit, ia), (self.compensation, ib)]
        for region, choice in sorted(edits, key=lambda item: item[0].lo, reverse=True):
            plan[region.k][region.lo:region.hi] = region.paths[choice]
        return plan
