import numpy as np
from .report_alns import insertion_options


def construct(ins, rng, work, alpha, ceiling):
    """Choose from feasible (cell, UAV) pairs at their cheapest insertion."""
    routes = [[] for _ in range(ins.k)]
    unused = np.arange(ins.n)
    energy = 0.
    while len(unused):
        work.check()
        # With probability weight zero the gain is exactly -delta(E/B).
        gains, positions = insertion_options(ins, routes, unused, 0., work)
        costs = -gains
        rows, vehicles = np.where(energy + costs <= ceiling + 1e-12)
        if not len(rows):
            break
        reward = ins.pi[unused[rows]] * ins.q[vehicles, unused[rows]]
        scores = reward / costs[rows, vehicles]
        if scores.max() <= 0:
            break
        threshold = scores.max() - alpha * np.ptp(scores)
        candidates = np.flatnonzero(scores >= threshold)
        choice = int(rng.choice(candidates))
        i, k = rows[choice], vehicles[choice]
        routes[k].insert(int(positions[i, k]), int(unused[i]))
        energy += costs[i, k]
        unused = np.delete(unused, i)
        work.counts['grasp_insertions'] += 1
    return routes


def improve(ins, routes, neighbors, ceiling, work):
    """Best improving replacement among nearby unused cells, repeat to a local optimum."""
    result = [list(r) for r in routes]
    limit = ceiling * ins.budget.sum()
    while True:
        work.check()
        current = ins.evaluate_routes(result)
        if not current['feasible'] or current['energy_wh'] > limit + 1e-8:
            raise AssertionError('GRASP exceeded resource limits')
        used = np.zeros(ins.n, dtype=bool)
        for route in result:
            used[route] = True
        best, move = 0., None
        for k, route in enumerate(result):
            if not route:
                continue
            work.check()
            cells = np.asarray(route)
            options = neighbors[cells]
            # The depot is the predecessor/successor at the two outer edges.
            left, right = np.empty(options.shape), np.empty(options.shape)
            left[0] = ins.base_distance[k, options[0]] - ins.base_distance[k, cells[0]]
            right[-1] = ins.base_distance[k, options[-1]] - ins.base_distance[k, cells[-1]]
            old = ins.distance[cells[:-1], cells[1:]][:, None]
            left[1:] = ins.distance[cells[:-1, None], options[1:]] - old
            right[:-1] = ins.distance[cells[1:, None], options[:-1]] - old
            dt = (left + right) / ins.speed[k]
            de = dt * ins.fly_w[k] / 3600.
            info = current['routes'][k]
            valid = (~used[options] & (dt + info['return_time_s'] <= ins.deadline + 1e-9)
                     & (de + info['energy_wh'] <= ins.budget[k] + 1e-9)
                     & (de + current['energy_wh'] <= limit + 1e-9))
            scores = ins.pi[options] * ins.q[k, options] - (ins.pi[cells]*ins.q[k, cells])[:, None]
            scores[~valid] = -np.inf
            work.counts['grasp_substitution_tests'] += scores.size
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            if scores[i, j] > best:
                best, move = scores[i, j], (k, i, int(options[i, j]))
        if move is None:
            return result
        k, i, cell = move
        result[k][i] = cell
        work.counts['grasp_substitutions'] += 1


def reactive_probabilities(history, count, exploration):
    """Compare alpha quality within each energy level, with uniform exploration."""
    best = {}
    for level, _, reward in history:
        best[level] = max(best.get(level, 0.), reward)
    totals, attempts = np.zeros(count), np.zeros(count)
    for level, index, reward in history:
        if best[level] > 0:
            totals[index] += reward / best[level]
            attempts[index] += 1
    quality = np.divide(totals, attempts, out=np.ones(count), where=attempts > 0)**4
    return (1-exploration)*quality/quality.sum() + exploration/count


def run(ins, rng, settings, work, ledger):
    cfg = settings['grasp']
    neighbors = np.argsort(ins.distance, axis=1, kind='stable')[:, 1:1+cfg['nearby']]
    alphas, levels = cfg['alphas'], cfg['energy_levels']
    probabilities = np.full(len(alphas), 1./len(alphas))
    history = []
    while ledger.committed_evaluations < settings['max_evaluations']:
        for level in rng.permutation(levels) + 1:
            if ledger.committed_evaluations >= settings['max_evaluations']:
                return
            work.check()
            work.batch += 1
            alpha_id = int(rng.choice(len(alphas), p=probabilities))
            ceiling = float(level)/levels
            plan = construct(ins, rng, work, alphas[alpha_id], ceiling)
            plan = improve(ins, plan, neighbors, ceiling, work)
            f = ledger.evaluate(plan)
            if f is None or f[1] > ceiling+1e-10:
                raise AssertionError('Invalid GRASP solution')
            history.append((int(level), alpha_id, 1.-f[0]))
            work.counts[f'grasp_alpha_{alpha_id}'] += 1
            if len(history) % cfg['update_every'] == 0:
                probabilities = reactive_probabilities(history, len(alphas), cfg['exploration'])
                work.counts['grasp_reactions'] += 1
