import math
import numpy as np


def independent_evaluation(instance,routes):
    """Scalar geometry/reward audit, independent of vectorized evaluator and profiles."""
    if len(routes)!=instance.k:raise ValueError('Wrong route count')
    visited=[j for r in routes for j in r]
    if len(set(visited))!=len(visited):raise ValueError('Duplicate visit')
    if any(not isinstance(j,(int,np.integer)) or j<0 or j>=instance.n for j in visited):raise ValueError('Invalid visit')
    costs=[];rewards=[];feasible=True
    for k,route in enumerate(routes):
        end=instance.ends[k] if hasattr(instance,'ends') else instance.bases[k]
        pts=[instance.bases[k],*[instance.xy[j] for j in route],end]
        distance=math.fsum(math.dist(a,b) for a,b in zip(pts,pts[1:]))
        duration=distance/instance.speed[k]+len(route)*instance.tau
        cost=(distance/instance.speed[k]*instance.fly_w[k]+len(route)*instance.tau*instance.obs_w[k])/3600.
        feasible &= duration<=instance.deadline+1e-8 and cost<=instance.budget[k]+1e-8
        costs.append(cost);rewards.extend(float(instance.pi[j]*instance.q[k,j]) for j in route)
    return dict(feasible=bool(feasible),reward=math.fsum(rewards),cost=math.fsum(costs),
                F=[1-math.fsum(rewards)/instance.probability_upper_bound,math.fsum(costs)/instance.budget.sum()])
