import numpy as np


def insertion_options(instance, routes, cells, weight, work):
    """Best position for every unvisited cell/UAV, with exact resource deltas."""
    gains = np.full((len(cells), instance.k), -np.inf)
    positions = np.zeros_like(gains, dtype=int)
    baseline = instance.evaluate_routes(routes)
    work.counts['alns_internal_plan_evaluations'] += 1
    assert baseline['feasible']
    for k, route in enumerate(routes):
        work.check()
        end_distance = getattr(instance, 'end_distance', instance.base_distance)
        if not route:
            if hasattr(instance, 'end_distance'):
                delta = (instance.base_distance[k, cells]+end_distance[k, cells]-instance.empty_distance[k])[:, None]
            else:
                delta = 2*instance.base_distance[k, cells, None]
        else:
            delta = np.empty((len(cells), len(route)+1))
            delta[:, 0] = (instance.base_distance[k, cells]+instance.distance[cells, route[0]]
                           - instance.base_distance[k, route[0]])
            delta[:, -1] = (instance.distance[route[-1], cells]+end_distance[k, cells]
                            - end_distance[k, route[-1]])
            if len(route) > 1:
                delta[:, 1:-1] = (instance.distance[cells[:, None], np.array(route[:-1])]
                    + instance.distance[cells[:, None], np.array(route[1:])]
                    - instance.distance[np.array(route[:-1]), np.array(route[1:])])
        pos = np.argmin(delta, axis=1)
        length = delta[np.arange(len(cells)), pos]
        dt = length/instance.speed[k]+instance.tau
        de = (length/instance.speed[k]*instance.fly_w[k]+instance.tau*instance.obs_w[k])/3600.
        r = baseline['routes'][k]
        valid = ((r['return_time_s']+dt <= instance.deadline+1e-9)
                 & (r['energy_wh']+de <= instance.budget[k]+1e-9))
        gain = (weight*instance.pi[cells]*instance.q[k, cells]/instance.probability_upper_bound
                - (1-weight)*de/instance.budget.sum())
        gains[valid, k] = gain[valid]
        positions[:, k] = pos
        work.counts['alns_insertion_position_checks'] += delta.size
        work.counts['alns_insertion_resource_tests'] += len(cells)
    return gains, positions
