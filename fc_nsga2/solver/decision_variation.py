from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import time
import numpy as np
from .problem import nondominated_indices
from .route_operators import RouteCrossover, encode_routes, insertion_position, integer


class BudgetExhausted(Exception):
    pass


class Work:
    direct_routes = False

    def __init__(self, seconds=None):
        self.start = time.perf_counter()
        self.deadline = None if seconds is None else self.start + seconds
        self.counts = Counter()
        self.events = []
        self.batch = 0
        self.lineage = {}
        self.committed = Counter()

    def check(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise BudgetExhausted

    def decode(self, instance, x):
        self.counts['decode_calls'] += 1
        return instance.decode(x)

    def read_plan(self, instance, x):
        """Read one pymoo row. Operators build new lists when editing a parent."""
        if self.direct_routes:
            return x.tolist(), 0
        return self.decode(instance, x)

    def store_plan(self, instance, routes):
        if self.direct_routes:
            return routes
        return encode_routes(instance, routes)

    def check_round_trip(self, instance, routes):
        # Each caller already checked resources and objective consistency.
        if not self.direct_routes:
            decoded, rejected = self.decode(instance, encode_routes(instance, routes))
            if rejected or decoded != routes:
                raise AssertionError('Decoder changed the proposed plan')


def labels(instance, routes):
    y = np.zeros(instance.n, dtype=np.int16)
    for k, route in enumerate(routes):
        y[route] = k + 1
    return y


@dataclass(frozen=True)
class Options:
    max_cells: int = 6
    max_routes: int = 2
    max_changes: int = 4
    window_cells: int = 2
    second_route_probability: float = .5
    front_bins: int = 20

    def __post_init__(self):
        if not (1 <= self.max_cells <= 10 and 1 <= self.max_routes <= 2
                and 1 <= self.max_changes <= self.max_cells and self.window_cells >= 1
                and 0 <= self.second_route_probability <= 1 and self.front_bins >= 1):
            raise ValueError('Invalid bounded variation options')


@dataclass(frozen=True)
class Patch:
    # (UAV, start inclusive, stop exclusive); anchors stay outside each window.
    windows: tuple
    cells: tuple
    kind: str
    intent: tuple = ()             # (global cell ID, required label)
    donor_labels: tuple = ()       # labels in cells order, crossover only


def build_patch(instance, routes, rng, options, work, donor=None):
    """One attempt; wide/invalid windows are charged failures, never retried."""
    work.check()
    y = labels(instance, routes)
    donor_y = None if donor is None else labels(instance, donor)
    if donor is not None:
        differences = np.flatnonzero(y != donor_y)
        if len(differences) < 2:
            return None, 'insufficient_disagreement'
        j = int(differences[integer(rng, len(differences))])
        affected = {int(v)-1 for v in (y[j], donor_y[j]) if v}
        candidates = [int(i) for i in differences if i != j
                      and len(affected | {int(v)-1 for v in (y[i], donor_y[i]) if v}) <= options.max_routes]
        work.counts['candidate_cell_checks'] += len(differences)
        if not candidates:
            return None, 'no_compatible_disagreement'
        near = sorted(candidates, key=lambda i: (instance.distance[j, i], i))[:8]
        other = near[integer(rng, len(near))]
        affected |= {int(v)-1 for v in (y[other], donor_y[other]) if v}
        seeds, intent, kind = [j, other], (), 'crossover'
    else:
        visited, available = np.flatnonzero(y), np.flatnonzero(y == 0)
        kinds = (['add'] if len(available) else []) + (['drop'] if len(visited) else [])
        if len(visited) and instance.k > 1 and options.max_routes > 1:
            kinds.append('transfer')
        if not kinds:
            return None, 'no_applicable_edit'
        kind = kinds[integer(rng, len(kinds))]
        pool = available if kind == 'add' else visited
        j = int(pool[integer(rng, len(pool))])
        if kind == 'drop':
            target = 0
        elif kind == 'add':
            target = 1 + integer(rng, instance.k)
        else:
            choices = [k+1 for k in range(instance.k) if k+1 != y[j]]
            target = choices[integer(rng, len(choices))]
        affected = {int(v)-1 for v in (y[j], target) if v}
        if len(affected) < min(options.max_routes, instance.k) and rng.random() < options.second_route_probability:
            choices = [k for k in range(instance.k) if k not in affected]
            affected.add(choices[integer(rng, len(choices))])
        seeds, intent = [j], (j, target)
    windows, cells = [], set(seeds)
    for k in sorted(affected):
        route = routes[k]
        positions = [route.index(i) for i in seeds if y[i] == k+1]
        if positions:
            lo, hi = min(positions), max(positions)+1
        else:
            pos, checks = insertion_position(instance, route, k, seeds[0], rng)
            work.counts['insertion_position_checks'] += checks
            lo = hi = pos
        while hi-lo < min(options.window_cells, len(route)):
            if lo > 0:
                lo -= 1
            elif hi < len(route):
                hi += 1
            else:
                break
        cells.update(route[lo:hi])
        windows.append((k, lo, hi))
    if len(cells) > options.max_cells:
        return None, 'window_too_wide'
    # No duplicates with fixed outside routes. A donor may introduce only its
    # currently unvisited cells on an affected vehicle, never silently move fixed cells.
    eligible = [i for i in range(instance.n) if y[i] == 0 and i not in cells
                and (donor_y is None or int(donor_y[i])-1 in affected)]
    work.counts['candidate_cell_checks'] += instance.n
    near = sorted(eligible, key=lambda i: (instance.distance[seeds[0], i], i))
    cells.update(near[:options.max_cells-len(cells)])
    ordered = tuple(sorted(cells))
    donor_values = () if donor_y is None else tuple(int(donor_y[i]) for i in ordered)
    patch = Patch(tuple(windows), ordered, 'crossover' if donor is not None else 'mutation', intent, donor_values)
    return patch, kind


def edge(instance, k, a, b):
    if hasattr(instance, 'route_edge'):
        return instance.route_edge(k, a, b)
    if a == -1:
        return 0. if b == -1 else float(instance.base_distance[k, b])
    return float(instance.base_distance[k, a] if b == -1 else instance.distance[a, b])


def profile(instance, k, cells, a, b, work):
    """Held-Karp paths for every subset, between fixed anchors."""
    m, size = len(cells), 1 << len(cells)
    dp = [[float('inf')]*m for _ in range(size)]
    predecessor = np.full((size, m), -1, dtype=np.int16)
    lengths, ends = np.zeros(size), np.full(size, -1, dtype=np.int16)
    lengths[0] = edge(instance, k, a, b)
    start = [edge(instance, k, a, j) for j in cells]
    finish = [edge(instance, k, j, b) for j in cells]
    dist = instance.distance[np.ix_(cells, cells)].tolist()
    states = transitions = 0
    for mask in range(1, size):
        if mask % 16 == 0:
            work.check()
        best_length, end = float('inf'), -1
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            j = bit.bit_length()-1
            remaining -= bit
            previous = mask ^ bit
            states += 1
            if not previous:
                best, prev = start[j], -1
            else:
                best, prev, rest = float('inf'), -1, previous
                while rest:
                    pbit = rest & -rest
                    i = pbit.bit_length()-1
                    rest -= pbit
                    value = dp[previous][i] + dist[i][j]
                    transitions += 1
                    if value < best:
                        best, prev = value, i
            dp[mask][j], predecessor[mask, j] = best, prev
            if best + finish[j] < best_length:
                best_length, end = best + finish[j], j
        lengths[mask], ends[mask] = best_length, end
        # Charge completed work even if a later deadline interrupts this profile.
        work.counts['dp_states'] += states
        work.counts['dp_transitions'] += transitions
        states = transitions = 0
    return lengths, predecessor, ends


@lru_cache(maxsize=20)
def assignments(m, r):
    codes = np.arange((r+1)**m, dtype=np.int64)
    digits = (codes[:, None] // ((r+1)**np.arange(m))[None, :]) % (r+1)
    masks = np.column_stack([((digits == k+1)*(1 << np.arange(m))).sum(axis=1) for k in range(r)])
    counts = np.array([i.bit_count() for i in range(1 << m)])
    return digits, masks, counts


@dataclass
class Candidates:
    patch: Patch
    routes: list
    profiles: list
    masks: np.ndarray
    labels: np.ndarray
    objectives: np.ndarray
    base_valid: np.ndarray
    condition: np.ndarray
    changes: np.ndarray

    def frontier(self, conditioned=True):
        indices = np.flatnonzero(self.base_valid & (self.condition if conditioned else True))
        return indices[nondominated_indices(self.objectives[indices])]

    def plan(self, index):
        result = [list(r) for r in self.routes]
        for column, (k, lo, hi) in enumerate(self.patch.windows):
            _, previous, ends = self.profiles[column]
            mask = int(self.masks[index, column])
            end, path = int(ends[mask]), []
            while mask:
                path.append(self.patch.cells[end])
                prev = int(previous[mask, end])
                mask ^= 1 << end
                end = prev
            result[k][lo:hi] = path[::-1]
        return result


def solve_patch(instance, routes, patch, options, work):
    """Compute identical geometric/objective work for both condition ablations."""
    work.check()
    cells, windows = patch.cells, patch.windows
    if not cells or len(cells) > options.max_cells or len(set(cells)) != len(cells):
        raise ValueError('Invalid patch cells')
    if not windows or len(windows) > options.max_routes or len({w[0] for w in windows}) != len(windows):
        raise ValueError('Invalid patch windows')
    for k, lo, hi in windows:
        if not 0 <= lo <= hi <= len(routes[k]):
            raise ValueError('Invalid window bounds')
    fixed = {j for k, route in enumerate(routes) for pos, j in enumerate(route)
             if not any(k == u and lo <= pos < hi for u, lo, hi in windows)}
    opened = {j for k, lo, hi in windows for j in routes[k][lo:hi]}
    if fixed.intersection(cells) or not opened.issubset(cells):
        raise ValueError('Patch overlaps fixed cells or omits opened cells')
    if patch.kind not in ('mutation', 'crossover'):
        raise ValueError('Invalid patch kind')
    if patch.kind == 'mutation' and (len(patch.intent) != 2 or patch.intent[0] not in cells):
        raise ValueError('Invalid mutation intent')
    if patch.kind == 'crossover' and len(patch.donor_labels) != len(cells):
        raise ValueError('Invalid donor labels')
    work.counts['kernel_calls'] += 1
    work.counts['internal_full_plan_evaluations'] += 1
    evaluation = instance.evaluate_routes(routes)
    if not evaluation['feasible']:
        raise ValueError('Patch parent must be feasible')
    digits, masks, counts = assignments(len(cells), len(windows))
    mapping = np.array([0] + [k+1 for k, _, _ in windows], dtype=np.int16)
    proposed = mapping[digits]
    old = labels(instance, routes)[list(cells)]
    changes = (proposed != old).sum(axis=1)
    valid = changes <= options.max_changes
    objectives = np.zeros((len(digits), 2))
    probabilities = np.full(len(digits), evaluation['p_detect'])
    energies = np.full(len(digits), evaluation['energy_wh'])
    profiles = []
    for column, (k, lo, hi) in enumerate(windows):
        work.check()
        route = routes[k]
        a, b = route[lo-1] if lo else -1, route[hi] if hi < len(route) else -1
        old_path = [a, *route[lo:hi], b]
        old_distance = sum(edge(instance, k, u, v) for u, v in zip(old_path, old_path[1:]))
        values = profile(instance, k, cells, a, b, work)
        profiles.append(values)
        distance = evaluation['routes'][k]['distance_m'] - old_distance + values[0][masks[:, column]]
        n = len(route) - (hi-lo) + counts[masks[:, column]]
        duration = distance/instance.speed[k] + n*instance.tau
        energy = (distance/instance.speed[k]*instance.fly_w[k] + n*instance.tau*instance.obs_w[k])/3600
        valid &= (duration <= instance.deadline+1e-9) & (energy <= instance.budget[k]+1e-9)
        energies += energy - evaluation['routes'][k]['energy_wh']
        probabilities -= float(np.dot(instance.pi[route[lo:hi]], instance.q[k, route[lo:hi]]))
        probabilities += (proposed == k+1) @ (instance.pi[list(cells)]*instance.q[k, list(cells)])
    if patch.kind == 'crossover':
        donor = np.asarray(patch.donor_labels)
        valid &= np.all((proposed == old) | (proposed == donor), axis=1)
        different = old != donor
        condition = np.any((proposed == old) & different, axis=1) & np.any((proposed == donor) & different, axis=1)
    else:
        index = cells.index(patch.intent[0])
        condition = proposed[:, index] == patch.intent[1]
        condition &= changes >= 1
    objectives[:, 0] = 1-probabilities/instance.probability_upper_bound
    objectives[:, 1] = energies/instance.budget.sum()
    work.counts['assignment_candidates'] += len(digits)
    work.counts['internal_objective_pairs'] += len(digits)
    work.counts['feasible_allowed_candidates'] += int(valid.sum())
    work.counts['conditioned_candidates'] += int(np.count_nonzero(valid & condition))
    work.check()
    return Candidates(patch, routes, profiles, masks, proposed, objectives, valid, condition, changes)


def choose_candidate(candidates, rng, options, conditioned=True):
    front = candidates.frontier(conditioned)
    if not len(front):
        return None
    # Fixed bins in normalized P, not a fresh scaling that changes per mating.
    bins = np.minimum(options.front_bins-1,
                      np.maximum(0, np.floor((1-candidates.objectives[front, 0])*options.front_bins).astype(int)))
    occupied = np.unique(bins)
    selected_bin = occupied[integer(rng, len(occupied))]
    choices = front[bins == selected_bin]
    return int(choices[integer(rng, len(choices))])


class LoggedRouteCrossover(RouteCrossover):
    def __init__(self, work):
        super().__init__()
        self.work = work

    def _do(self, problem, x, **kwargs):
        self.work.check()
        children = super()._do(problem, x, **kwargs)
        self.work.counts['decode_calls'] += 2*x.shape[1]
        self.work.counts['route_crossover_proposals'] += 2*x.shape[1]
        return children


def bounded_two_opt(instance, routes, work, passes=2):
    """Strong geometry control, explicit finite best-improvement passes."""
    child = [list(r) for r in routes]
    for k, route in enumerate(child):
        for _ in range(passes):
            work.check()
            best, move = -1e-9, None
            for lo in range(len(route)-1):
                for hi in range(lo+1, len(route)):
                    a, b = route[lo-1] if lo else -1, route[hi+1] if hi+1 < len(route) else -1
                    delta = (edge(instance, k, a, route[hi]) + edge(instance, k, route[lo], b)
                             - edge(instance, k, a, route[lo]) - edge(instance, k, route[hi], b))
                    work.counts['two_opt_checks'] += 1
                    if delta < best:
                        best, move = delta, (lo, hi)
                work.check()
            if move is None:
                break
            lo, hi = move
            route[lo:hi+1] = route[lo:hi+1][::-1]
            work.counts['two_opt_moves'] += 1
    return child
