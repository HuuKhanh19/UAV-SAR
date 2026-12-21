import time
import numpy as np
from .augmented_variation import assemble
from .compensated_variation import region_menu, Bundle
from .decision_variation import build_patch, edge, labels, solve_patch
from .online_variation import ProposalWork, ProposalExhausted
from .route_operators import integer


def combine_minimal(instance, routes, evaluated, benefit, compensation, work):
    a,b=benefit,compensation
    if (a.k!=b.k or a.lo!=a.hi or not (a.lo<b.lo or a.lo>b.hi)
            or set(j for p in a.paths for j in p).intersection(j for p in b.paths for j in p)):
        raise ValueError('Regions must have disjoint cells and affected edges on one UAV')
    pairs=np.array([(i,j) for i in range(len(a.paths)) for j in range(len(b.paths))])
    delta=a.delta[pairs[:,0]]+b.delta[pairs[:,1]]
    original=evaluated['routes'][a.k]
    energy,duration=original['energy_wh'],original['return_time_s']
    feasible=((energy+delta[:,1]<=instance.budget[a.k]+1e-9)
              & (duration+delta[:,2]<=instance.deadline+1e-9))
    singles=(pairs[:,0]==0)|(pairs[:,1]==0)
    f=np.column_stack((1-(evaluated['p_detect']+delta[:,0])/instance.probability_upper_bound,
                       (evaluated['energy_wh']+delta[:,1])/instance.budget.sum()))
    work.counts['bundle_combinations']+=len(pairs)
    work.counts['bundle_feasible_combinations']+=int(feasible.sum())
    # None means unmeasured, not zero rescue opportunities. plan() only needs
    # routes/regions/pairs; the minimal union never reads these diagnostic fields.
    return Bundle(routes,a,b,pairs,f,feasible,singles,None,None)


def build_random_bundle(instance,routes,rng,work,settings):
    work.check()
    unvisited=np.flatnonzero(labels(instance,routes)==0)
    if not len(unvisited): return None,dict(status='no_unvisited_cells')
    seed=int(unvisited[integer(rng,len(unvisited))])
    cells=tuple(int(j) for j in unvisited[np.argsort(instance.distance[seed,unvisited],kind='stable')[:settings['cluster_cells']]])
    k=integer(rng,instance.k); route=routes[k]
    gaps=[edge(instance,k,route[i-1] if i else -1,seed)
          +edge(instance,k,seed,route[i] if i<len(route) else -1)
          -edge(instance,k,route[i-1] if i else -1,route[i] if i<len(route) else -1)
          for i in range(len(route)+1)]
    gap=int(np.argmin(gaps))
    windows=[(lo,min(lo+settings['window_cells'],len(route))) for lo in range(len(route))]
    windows=[(lo,hi) for lo,hi in windows if gap<lo or gap>hi]
    if not windows: return None,dict(status='no_remote_window')
    take=rng.choice(len(windows),size=min(len(windows),settings['window_pool']),replace=False)
    windows=[windows[int(i)] for i in take]
    work.counts['internal_full_plan_evaluations']+=1
    evaluated=instance.evaluate_routes(routes)
    if not evaluated['feasible']: raise ValueError('Infeasible bundle parent')
    benefit=region_menu(instance,routes,k,gap,gap,cells,work)
    candidates=[]
    for lo,hi in windows:
        work.check()
        candidates.append(region_menu(instance,routes,k,lo,hi,tuple(route[lo:hi]),work))
    draw=float(rng.random())
    selected=min(int(draw*len(windows)),len(windows)-1)
    menu=combine_minimal(instance,routes,evaluated,benefit,candidates[selected],work)
    return menu,dict(status='selected',window_candidates=len(candidates),target_uav=k,gap=gap,
        compensation_lo=candidates[selected].lo,compensation_hi=candidates[selected].hi,
        cluster_size=len(cells),feasible_bundles=int(menu.feasible.sum()))


def build_union(instance,base,rng,options,work,settings,policy='random'):
    if policy!='random': raise ValueError('Minimal study only supports frozen random B2')
    local=ProposalWork(work,settings['augmentation']['menu_seconds'])
    patch_menu,bundle=None,None
    info=dict(patch_status='not_built',bundle_status='not_built',menu_time_cap=0)
    stage='patch'; started=time.perf_counter()
    try:
        patch,reason=build_patch(instance,base,rng,options,local)
        info['patch_status']=reason
        if patch is not None:
            patch_menu=solve_patch(instance,base,patch,options,local)
            info['patch_status']='built'
        stage='bundle'
        candidate,details=build_random_bundle(instance,base,rng,local,settings['bundle'])
        local.check()
        bundle=candidate
        info.update({k:v for k,v in details.items() if k!='status'})
        info['bundle_status']=details['status']
    except ProposalExhausted:
        info.update(menu_time_cap=1,**{stage+'_status':'menu_time_cap'})
    info['menu_build_seconds']=time.perf_counter()-started
    menu=assemble(instance,base,patch_menu,bundle,work)
    info.update(patch_candidates=int(menu.patch_mask.sum()),bundle_candidates=int((~menu.patch_mask).sum()),
                union_candidates=len(menu.objectives))
    return menu,info
