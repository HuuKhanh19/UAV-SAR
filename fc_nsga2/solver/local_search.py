import numpy as np
from .route_operators import MOVES, encode_routes


class RouteLedger:
    """Exact unique objective archive of every evaluated feasible routing plan."""
    def __init__(self, instance):
        self.instance = instance
        self.archive_f = np.empty((0, 2))
        self.plans = []
        self.evaluations = self.feasible = self.position_checks = 0
        self.moves = {move: 0 for move in MOVES}

    def evaluate(self, routes, meta=None):
        evaluation = self.instance.evaluate_routes(routes)
        self.evaluations += 1
        if meta:
            self.position_checks += meta["position_checks"]
            self.moves[meta["operator"]] += 1
        if not evaluation["feasible"] or any(r["return_time_s"] > self.instance.deadline + 1e-9
                or r["energy_wh"] > self.instance.budget[r["uav"]] + 1e-9 for r in evaluation["routes"]):
            return None
        self.feasible += 1
        f = np.asarray(self.instance.objectives(evaluation))
        # Reject dominated/equal objectives, preserving one representative.
        if not len(self.archive_f) or not np.any(np.all(self.archive_f <= f, axis=1)):
            keep = ~np.all(f <= self.archive_f, axis=1)
            self.plans = [plan for plan, retained in zip(self.plans, keep) if retained]
            self.plans.append([list(route) for route in routes])
            self.archive_f = np.vstack([self.archive_f[keep], f])
        return f

    @property
    def archive_x(self):
        return np.array([encode_routes(self.instance, routes) for routes in self.plans])
