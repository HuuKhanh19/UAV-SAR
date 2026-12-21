from collections import defaultdict
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from .decision_variation import bounded_two_opt
from .route_operators import integer, route_move


def edges(routes):
    result=set()
    for k,r in enumerate(routes):
        path=[-2*k-2,*r,-2*k-3]
        result.update(tuple(sorted((a,b))) for a,b in zip(path,path[1:]))
    return result


def partitions(a,b):
    ea,eb=edges(a),edges(b);common=ea&eb;adj=defaultdict(set)
    for u,v in ea^eb:adj[u].add(v);adj[v].add(u)
    remaining=set(adj);components=[]
    while remaining:
        pending=[min(remaining)];component=set()
        while pending:
            u=pending.pop()
            if u in component:continue
            component.add(u);pending.extend(adj[u]-component)
        remaining-=component
        components.append((tuple(sorted(e for e in ea-common if e[0] in component)),
                           tuple(sorted(e for e in eb-common if e[0] in component))))
    return common,components


def reconstruct(edge_set,k):
    adj=defaultdict(set)
    for u,v in edge_set:adj[u].add(v);adj[v].add(u)
    if any(len(v)!=(1 if u<0 else 2) for u,v in adj.items()):return None
    seen=set();routes=[]
    for vehicle in range(k):
        current=-2*vehicle-2;end=-2*vehicle-3;previous=None;route=[]
        if current not in adj or end not in adj:return None
        seen.add(current)
        while current!=end:
            choices=adj[current]-({previous} if previous is not None else set())
            if len(choices)!=1:return None
            nxt=next(iter(choices))
            if nxt in seen or (nxt<0 and nxt!=end):return None
            seen.add(nxt)
            if nxt>=0:route.append(nxt)
            previous,current=current,nxt
        routes.append(route)
    return routes if seen==set(adj) else None


def crossover(instance,a,b,rng,work,trials=128):
    common,parts=partitions(a,b);menu=[a,b];seen={tuple(map(tuple,p)) for p in menu}
    masks=range(1<<len(parts)) if len(parts)<=7 else [integer(rng,2**min(len(parts),62)) for _ in range(trials)]
    for mask in masks:
        work.check();chosen=set(common)
        # Independent bits for arbitrarily many graph components.
        bits=[(mask>>j)&1 for j in range(len(parts))] if len(parts)<=62 else [integer(rng,2) for _ in parts]
        for bit,pair in zip(bits,parts):chosen.update(pair[bit])
        plan=reconstruct(chosen,instance.k);work.counts['px_edge_assemblies']+=1
        if plan is None:continue
        sig=tuple(map(tuple,plan))
        if sig not in seen and instance.evaluate_routes(plan)['feasible']:menu.append(plan);seen.add(sig)
    # Multiobjective adaptation: random scalarization in normalized objectives;
    # NSGA-II survival still maintains diversity across successive offspring.
    w=float(rng.random());f=np.array([instance.objectives(instance.evaluate_routes(p)) for p in menu])
    idx=int(np.argmin(f@np.array([w,1-w])))
    return menu[idx]


class PartitionCrossover(Crossover):
    def __init__(self,work):super().__init__(2,2,prob=1.);self.work=work
    def _do(self,problem,x,**kwargs):
        out=x.copy()
        for i in range(x.shape[1]):
            a,_=self.work.read_plan(problem.instance,x[0,i]);b,_=self.work.read_plan(problem.instance,x[1,i])
            for side in range(2):out[side,i]=self.work.store_plan(problem.instance,crossover(problem.instance,a,b,np.random,self.work))
        return out


class PartitionEducation(Mutation):
    """Swap/2-opt plus reward-changing insert/delete/relocate MO adaptation."""
    def __init__(self,work):super().__init__(prob=1.);self.work=work
    def _do(self,problem,x,**kwargs):
        out=x.copy();ins=problem.instance
        for i,encoded in enumerate(x):
            self.work.check();base,_=self.work.read_plan(ins,encoded)
            base=bounded_two_opt(ins,base,self.work,passes=2)
            w=float(np.random.random());best=float(np.dot(ins.objectives(ins.evaluate_routes(base)),[w,1-w]))
            for op in ('swap','insert','delete','relocate'):
                candidate,_=route_move(ins,base,np.random,operator=op)
                result=ins.evaluate_routes(candidate)
                if result['feasible']:
                    value=float(np.dot(ins.objectives(result),[w,1-w]))
                    if value<best:base,best=candidate,value
            out[i]=self.work.store_plan(ins,base)
        return out
