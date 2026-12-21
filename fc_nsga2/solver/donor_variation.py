import time
import numpy as np
from pymoo.core.crossover import Crossover
from .cost_variation import validate
from .decision_variation import BudgetExhausted, build_patch, edge, profile, solve_patch
from .online_variation import IntegerRNGAdapter, ProposalExhausted, ProposalWork
from .route_operators import integer, route_move
from .screening_components import Decomposition, Interval, decompose, interval_vector, sample_components


VARIANTS = ('component_real','parent_search_1ms','parent_search_3ms',
            'component_geo_rebuild','parent_choice')


def geometric_path(instance, k, cells, left, right, work, settings):
    """Uses the set and endpoints, never the donor's interior order."""
    cells=tuple(sorted(cells))
    if len(cells)<=settings['exact_cells']:
        _,previous,ends=profile(instance,k,cells,left,right,work)
        mask=(1<<len(cells))-1
        end=int(ends[mask]); path=[]
        while mask:
            path.append(cells[end]); prev=int(previous[mask,end])
            mask^=1<<end; end=prev
        return tuple(path[::-1]),'exact'
    remaining=set(cells); path=[]; current=left
    while remaining:
        work.check()
        cell=min(remaining,key=lambda j:(edge(instance,k,current,j),j))
        path.append(cell); remaining.remove(cell); current=cell
    for _ in range(settings['two_opt_passes']):
        best=(0.,None,None)
        for i in range(len(path)):
            work.check()
            a=left if i==0 else path[i-1]
            for j in range(i+1,len(path)):
                b=right if j+1==len(path) else path[j+1]
                delta=edge(instance,k,a,path[j])+edge(instance,k,path[i],b)-edge(instance,k,a,path[i])-edge(instance,k,path[j],b)
                if delta<best[0]-1e-12: best=(delta,i,j)
        if best[1] is None: break
        _,i,j=best; path[i:j+1]=path[i:j+1][::-1]
    return tuple(path),'nearest_two_opt'


def rebuild_segments(instance, original, work, settings):
    """Hold A/B skeleton, membership and masks; rebuild variable B interiors.

    The all-B reconstructed alternative may be infeasible. Sampling filters
    complete plans, and the all-A plan is always available. This is a conditional
    order ablation, not a donor-free or quality-matched control.
    """
    intervals=list(original.intervals)
    changed=eligible=exact=heuristic=0
    for i in original.membership:
        work.check(); v=intervals[i]
        if len(v.b)<2: continue
        eligible+=1
        path,method=geometric_path(instance,v.uav,v.b,v.left,v.right,work,settings)
        exact+=method=='exact'; heuristic+=method!='exact'; changed+=path!=v.b
        intervals[i]=Interval(v.uav,v.left,v.right,v.a,path)
    alternatives=np.zeros_like(original.alternatives)
    for i,component in original.membership.items():
        for side in (0,1): alternatives[component,side]+=interval_vector(instance,intervals[i],side)
    rebuilt=Decomposition(intervals,[list(g) for g in original.groups],dict(original.membership),
        original.fixed.copy(),alternatives,[list(a) for a in original.anchors])
    result=instance.evaluate_routes(rebuilt.plan((1<<len(rebuilt.groups))-1))
    work.counts['rebuilt_endpoint_evaluations']+=1
    return rebuilt,dict(rebuild_eligible_intervals=eligible,rebuild_changed_intervals=changed,
        rebuild_exact_intervals=exact,rebuild_heuristic_intervals=heuristic,
        rebuilt_donor_feasible=int(result['feasible']))


def parent_menu(instance, base, rng, options, work, settings, seconds):
    """A-only patch pools plus feasible route random walks; one final sampler.

    There is intentionally no donor argument. Local construction expiry salvages
    completed candidates. Final selection and validation use the run clock.
    """
    config=settings['parent_search']
    timed=config.get('timing_enabled',True)
    construction=ProposalWork(work,seconds*config['construction_fraction'] if timed else None)
    evaluated=instance.evaluate_routes(base)
    work.counts['parent_search_plan_evaluations']+=1
    f=[np.asarray(instance.objectives(evaluated))]
    entries=[('plan',base,0)]; current=[list(r) for r in base]
    trials=patches=chains=0; stopped=0
    try:
        for trial in range(config['max_trials']):
            construction.check()
            if len(entries)>=config['max_candidates']: break
            trials+=1
            if trial%2==0:
                chains+=1
                plan=[list(r) for r in (current if rng.random()<.5 else base)]
                for _ in range(1+integer(rng,config['chain_moves'])):
                    construction.check()
                    plan,meta=route_move(instance,plan,rng)
                    work.counts['parent_search_position_checks']+=meta['position_checks']
                value=instance.evaluate_routes(plan)
                work.counts['parent_search_plan_evaluations']+=1
                construction.check()
                if value['feasible']:
                    current=plan
                    entries.append(('plan',plan,0)); f.append(np.asarray(instance.objectives(value)))
            else:
                patches+=1
                patch,_=build_patch(instance,base,rng,options,construction)
                if patch is None: continue
                menu=solve_patch(instance,base,patch,options,construction)
                choices=np.flatnonzero(menu.base_valid)
                room=config['max_candidates']-len(entries)
                if len(choices)>room: choices=rng.choice(choices,size=room,replace=False)
                for j in choices:
                    entries.append(('patch',menu,int(j))); f.append(menu.objectives[j])
    except ProposalExhausted:
        stopped=1
    work.check()
    work.counts['parent_search_trials']+=trials
    work.counts['parent_search_menu_points']+=len(entries)
    return entries,np.asarray(f),dict(parent_trials=trials,parent_patch_attempts=patches,
        parent_chain_attempts=chains,parent_menu_points=len(entries),construction_time_cap=stopped,
        parent_target_seconds=seconds if timed else None)


def propose(instance, base, donor, rng, options, work, sampler, variant, settings, index=0):
    if variant not in VARIANTS: raise ValueError(variant)
    if variant.startswith('parent_search'): donor=None
    started=time.perf_counter()
    row=dict(batch=work.batch,child_index=index,operator='crossover',kind=variant,sampler='front',
        reference_version=sampler.version,status='started',generation_completed=0,survived=None)
    work.events.append(row); work.counts['crossover_attempts']+=1
    child=[list(r) for r in base]; expected=None
    local=ProposalWork(work,settings['components']['proposal_seconds'])
    try:
        if variant.startswith('parent_search'):
            seconds=.001 if variant.endswith('1ms') else .003
            entries,f,info=parent_menu(instance,base,rng,options,local,settings,seconds)
            row.update(info)
            choice,info=sampler.select(f,rng,'front')
            if choice is not None:
                source,payload,j=entries[choice]
                child=payload.plan(j) if source=='patch' else [list(r) for r in payload]
                expected=f[choice]
        elif variant=='parent_choice':
            f=np.asarray([instance.objectives(instance.evaluate_routes(p)) for p in (base,donor)])
            work.counts['parent_choice_plan_evaluations']+=2
            choice,info=sampler.select(f,rng,'front')
            child=[list(r) for r in (base if choice==0 else donor)]; expected=f[choice]
        else:
            decomposition=decompose(instance,base,donor,local)
            row.update(groups=len(decomposition.groups),anchors=sum(map(len,decomposition.anchors)))
            if variant=='component_geo_rebuild':
                decomposition,info=rebuild_segments(instance,decomposition,local,settings['rebuild'])
                row.update(info)
            mask_rng=rng if hasattr(rng,'integers') else IntegerRNGAdapter(rng)
            masks,_,f=sample_components(instance,decomposition,mask_rng,local,settings['components']['random_masks'])
            work.counts['component_menu_objective_pairs']+=len(f)
            choice,info=sampler.select(f,rng,'front')
            if choice is not None:
                mask=masks[choice]; child=decomposition.plan(mask); expected=f[choice]
                row.update(selected_mask=int(mask),selected_b_groups=int(mask).bit_count())
        row.update(info,status='selected')
        local.check(); validate(instance,child,expected,work); local.check()
    except ProposalExhausted:
        child=[list(r) for r in base]
        row.update(status='proposal_time_cap',selection='fallback_parent')
        validate(instance,child,None,work)
    except BudgetExhausted:
        row['status']='run_time_cap'
        row['proposal_elapsed_s']=time.perf_counter()-started
        raise
    row['proposal_elapsed_s']=time.perf_counter()-started
    row.update(returned_parent=int(child==base),returned_donor=int(child==donor) if donor is not None else None)
    return child,row


class DonorCrossover(Crossover):
    def __init__(self,work,options,sampler,variant,settings):
        super().__init__(2,2,prob=1.)
        self.work,self.options,self.sampler,self.variant,self.settings=work,options,sampler,variant,settings
        self.rows={}

    def _do(self,problem,x,**kwargs):
        self.rows={}; out=x.copy(); n=x.shape[1]
        for mating in range(n):
            self.work.check(); perform=np.random.random()<.9
            a,_=self.work.read_plan(problem.instance,x[0,mating]); b,_=self.work.read_plan(problem.instance,x[1,mating])
            for i,(base,donor) in enumerate(((a,b),(b,a))):
                index=i*n+mating
                if perform:
                    # Parent-only receives no B object, including for diagnostics.
                    visible=None if self.variant.startswith('parent_search') else donor
                    child,row=propose(problem.instance,base,visible,np.random,self.options,self.work,
                        self.sampler,self.variant,self.settings,index)
                    out[i,mating]=self.work.store_plan(problem.instance,child)
                else:
                    row=dict(batch=self.work.batch,child_index=index,operator='crossover',kind=self.variant,
                        sampler='front',reference_version=self.sampler.version,status='gate_skipped',
                        generation_completed=0,survived=None,returned_parent=1,
                        returned_donor=None if self.variant.startswith('parent_search') else int(base==donor))
                    self.work.events.append(row); self.work.counts['crossover_gate_skipped_children']+=1
                self.rows[index]=row
        return out
