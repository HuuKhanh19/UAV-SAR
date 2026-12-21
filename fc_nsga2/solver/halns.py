import math
import time
import warnings
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from .decision_variation import edge, bounded_two_opt
from .route_operators import integer


def distance(ins,k,r):
    return sum(edge(ins,k,a,b) for a,b in zip([-1,*r],[*r,-1]))


def utility(ins,plan,w):
    f=ins.objectives(ins.evaluate_routes(plan));return -float(np.dot(f,[w,1-w]))


def positions(ins,plan,j,work):
    result=[];base=ins.evaluate_routes(plan)
    for k,r in enumerate(plan):
        work.check()
        for pos in range(len(r)+1):
            a=r[pos-1] if pos else -1;b=r[pos] if pos<len(r) else -1
            legs=edge(ins,k,a,j)+edge(ins,k,j,b);delta=legs-edge(ins,k,a,b)
            dt=delta/ins.speed[k]+ins.tau;de=(delta/ins.speed[k]*ins.fly_w[k]+ins.tau*ins.obs_w[k])/3600
            if base['routes'][k]['return_time_s']+dt<=ins.deadline+1e-9 and base['routes'][k]['energy_wh']+de<=ins.budget[k]+1e-9:
                result.append((k,pos,delta,legs))
            work.counts['halns_position_checks']+=1
    return result


def roulette(rng,weights):
    w=np.maximum(np.asarray(weights,float),0)
    return int(rng.choice(len(w),p=w/w.sum() if w.sum() else None))


def destroy(ins,plan,rng,work,kind):
    child=[list(r) for r in plan];removed=[];total=sum(map(len,child))
    if not total:return child,removed
    count=1+integer(rng,max(1,int(.25*total)))
    if kind in (3,4):
        eligible=[k for k,r in enumerate(child) if r];k=eligible[integer(rng,len(eligible))]
        start=0 if kind==3 else integer(rng,len(child[k]));end=len(child[k]) if kind==3 else min(len(child[k]),start+count)
        removed=child[k][start:end];del child[k][start:end];return child,removed
    for _ in range(count):
        work.check();visits=[(k,p,j) for k,r in enumerate(child) for p,j in enumerate(r)];weights=[]
        for k,p,j in visits:
            if kind==0:weights.append(1.)
            elif kind==1:weights.append(1/max(float(ins.pi[j]*ins.q[k,j]),1e-12))
            else:
                r=child[k];a=r[p-1] if p else -1;b=r[p+1] if p+1<len(r) else -1
                weights.append(max(0,edge(ins,k,a,j)+edge(ins,k,j,b)-edge(ins,k,a,b)))
        k,p,j=visits[roulette(rng,weights)];child[k].pop(p);removed.append(j)
    return child,removed


def profit_order(ins, plan, ordered, work):
    """Rank cells by best feasible profit / resulting network length.

    Only the shortest insertion per UAV can maximize this score. Keep all
    positions for the actual insertion rule, which may choose a different one.
    """
    cells = np.asarray(ordered)
    network = sum(distance(ins,k,r) for k,r in enumerate(plan))
    scores = np.zeros(len(cells))
    base = ins.evaluate_routes(plan)
    for k, route in enumerate(plan):
        work.check()
        left = np.vstack([ins.base_distance[k], ins.distance[route]])
        right = np.vstack([ins.distance[route], getattr(ins, 'end_distance', ins.base_distance)[k]])
        old = np.array([edge(ins,k,a,b) for a,b in zip([-1,*route],[*route,-1])])
        delta = (left[:,cells] + right[:,cells] - old[:,None]).min(axis=0)
        dt = delta/ins.speed[k]+ins.tau
        de = (delta/ins.speed[k]*ins.fly_w[k]+ins.tau*ins.obs_w[k])/3600
        valid = ((base['routes'][k]['return_time_s']+dt <= ins.deadline+1e-9)
                 & (base['routes'][k]['energy_wh']+de <= ins.budget[k]+1e-9))
        values = ins.pi[cells]*ins.q[k,cells]/np.maximum(network+delta,1e-12)
        scores = np.maximum(scores, np.where(valid, values, 0.))
        work.counts['halns_position_checks'] += len(cells)*len(old)
    return cells[np.argsort(-scores,kind='stable')].tolist()


def repair(ins,plan,removed,rng,work,selection,insertion,w):
    child=[list(r) for r in plan];used={j for r in child for j in r};pending=set(range(ins.n))-used
    ranked = None
    profits = (ins.pi*ins.q.max(axis=0)) if selection==1 else None
    while pending:
        work.check()
        ordered=sorted(pending)
        if selection==0:
            if ranked is None:
                ranked = iter(profit_order(ins, child, ordered, work))
            j=next(ranked)
        elif selection==1:j=ordered[roulette(rng,profits[ordered])]
        elif selection==2:j=ordered[integer(rng,len(ordered))]
        else:j=next((j for j in reversed(removed) if j in pending),ordered[integer(rng,len(ordered))])
        pending.remove(j);choices=positions(ins,child,j,work)
        # MO adaptation: skip scalar-deteriorating insertions; w=1 recovers raw
        # reward insertion. All weights share the same global run clock.
        choices=[p for p in choices if w*ins.pi[j]*ins.q[p[0],j]/ins.probability_upper_bound-(1-w)*(p[2]/ins.speed[p[0]]*ins.fly_w[p[0]]+ins.tau*ins.obs_w[p[0]])/3600/ins.budget.sum()>0]
        if not choices:continue
        if insertion in (0,1):
            order=rng.permutation(ins.k);rank={int(k):i for i,k in enumerate(order)}
            choice=min(choices,key=lambda p:(rank[p[0]],p[1] if insertion==0 else -p[1]))
        elif insertion==2:choice=choices[integer(rng,len(choices))]
        else:choice=min(choices,key=lambda p:p[2] if insertion==3 else p[3])
        k,pos,_,_=choice;child[k].insert(pos,j)
        ranked = None
    return child


def local_search(ins,base,rng,work,w):
    # Descent 2-opt, followed by the three random neighborhoods in section 4.3.
    child=bounded_two_opt(ins,base,work,passes=10**9)
    used=[(k,j) for k,r in enumerate(child) for j in r];available=sorted(set(range(ins.n))-{j for _,j in used})
    best=utility(ins,child,w)
    candidates=[]
    if available:
        j=available[integer(rng,len(available))];opts=positions(ins,child,j,work)
        if opts:
            k,p,_,_=min(opts,key=lambda v:v[2]);p1=[list(r) for r in child];p1[k].insert(p,j);candidates.append(p1)
        if len(used)>=2:
            chosen=[used[int(t)] for t in rng.choice(len(used),2,replace=False)]
            p2=[[v for v in r if v not in {i for _,i in chosen}] for r in child]
            for node in [j,*[i for _,i in chosen]]:
                opts=positions(ins,p2,node,work)
                if opts:
                    k,p,_,_=min(opts,key=lambda v:v[2]);p2[k].insert(p,node)
            candidates.append(p2)
    if len({k for k,_ in used})>=2:
        a=used[integer(rng,len(used))];others=[v for v in used if v[0]!=a[0]];b=others[integer(rng,len(others))]
        p3=[list(r) for r in child];p3[a[0]][p3[a[0]].index(a[1])]=b[1];p3[b[0]][p3[b[0]].index(b[1])]=a[1];candidates.append(p3)
    for p in candidates:
        work.check()
        if ins.evaluate_routes(p)['feasible']:
            value=utility(ins,p,w)
            if value>best:child,best=p,value
    return child


class LinearModel:
    def __init__(self,n):self.n=n;self.rows=[];self.cols=[];self.data=[];self.lo=[];self.hi=[]
    def add(self,values,lo=-np.inf,hi=np.inf):
        row=len(self.lo)
        for col,val in values.items():self.rows.append(row);self.cols.append(col);self.data.append(val)
        self.lo.append(lo);self.hi.append(hi)
    def constraint(self):return LinearConstraint(coo_matrix((self.data,(self.rows,self.cols)),shape=(len(self.lo),self.n)).tocsc(),self.lo,self.hi)


def mip(c,integrality,upper,model,seconds):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        return milp(c,integrality=integrality,bounds=Bounds(np.zeros(len(c)),upper),constraints=model.constraint(),
                    options=dict(time_limit=max(.001,seconds),mip_rel_gap=0.,threads=1))


def remaining(work,cap):
    work.check();return cap if work.deadline is None else max(.001,min(cap,work.deadline-time.perf_counter()-.002))


def srop(ins,plan,rng,work,w,cap=.25):
    """MTZ optional-node path MILP, segment travel cap and full SAR resources."""
    eligible=[k for k,r in enumerate(plan) if len(r)>=2]
    if not eligible:return plan
    started=time.perf_counter();k=eligible[integer(rng,len(eligible))];r=plan[k]
    count=min(len(r),2+integer(rng,max(1,int(.15*len(r))-1)))
    lo=integer(rng,len(r)-count+1);hi=lo+count;a=r[lo-1] if lo else -1;b=r[hi] if hi<len(r) else -1
    used={j for route in plan for j in route};nodes=sorted((set(range(ins.n))-used)|set(r[lo:hi]));n=len(nodes)
    # Safely eliminate nodes that alone exceed the old segment travel cap.
    length=sum(edge(ins,k,u,v) for u,v in zip([a,*r[lo:hi]],[*r[lo:hi],b]))
    nodes=[j for j in nodes if edge(ins,k,a,j)+edge(ins,k,j,b)<=length+1e-9];n=len(nodes)
    arcs=[(i,j) for i in range(n+1) for j in range(1,n+2) if i!=j];index={v:i for i,v in enumerate(arcs)};m=len(arcs)
    model=LinearModel(m+2*n);c=np.zeros(m+2*n);upper=np.r_[np.ones(m+n),np.full(n,n+1.)];integer_flags=np.r_[np.ones(m+n),np.zeros(n)]
    lengths={}
    for e,(i,j) in enumerate(arcs):
        if e%256==0:work.check()
        d=edge(ins,k,a if i==0 else nodes[i-1],b if j==n+1 else nodes[j-1]);lengths[e]=d
        c[e]=(1-w)*d/ins.speed[k]*ins.fly_w[k]/3600/ins.budget.sum()
    model.add({index[0,j]:1 for j in range(1,n+2)},1,1);model.add({index[i,n+1]:1 for i in range(n+1)},1,1)
    for i in range(1,n+1):
        work.check();y=m+i-1;order=m+n+i-1
        c[y]=-w*ins.pi[nodes[i-1]]*ins.q[k,nodes[i-1]]/ins.probability_upper_bound+(1-w)*ins.tau*ins.obs_w[k]/3600/ins.budget.sum()
        model.add({**{index[j,i]:1 for j in range(n+1) if j!=i},y:-1},0,0)
        model.add({**{index[i,j]:1 for j in range(1,n+2) if j!=i},y:-1},0,0)
        for j in range(1,n+1):
            if j!=i:model.add({order:1,m+n+j-1:-1,index[i,j]:n+1},hi=n)
    model.add(lengths,hi=length+1e-9)
    baseline=ins.evaluate_routes(plan)['routes'][k];old_count=hi-lo
    t_remaining=ins.deadline-baseline['return_time_s']+length/ins.speed[k]+old_count*ins.tau
    e_remaining=ins.budget[k]-baseline['energy_wh']+(length/ins.speed[k]*ins.fly_w[k]+old_count*ins.tau*ins.obs_w[k])/3600
    model.add({**{e:d/ins.speed[k] for e,d in lengths.items()},**{m+i:ins.tau for i in range(n)}},hi=t_remaining+1e-9)
    model.add({**{e:d/ins.speed[k]*ins.fly_w[k]/3600 for e,d in lengths.items()},**{m+i:ins.tau*ins.obs_w[k]/3600 for i in range(n)}},hi=e_remaining+1e-9)
    work.check();result=mip(c,integer_flags,upper,model,remaining(work,max(.001,cap-(time.perf_counter()-started))))
    work.counts['halns_srop_calls']+=1;work.counts[f'halns_srop_status_{result.status}']+=1;work.check()
    if result.x is None:return plan
    successor={i:j for e,(i,j) in enumerate(arcs) if result.x[e]>.5};path=[];current=0;seen=set()
    while current!=n+1:
        if current not in successor or current in seen:return plan
        seen.add(current);current=successor[current]
        if current!=n+1:path.append(nodes[current-1])
    child=[list(route) for route in plan];child[k]=r[:lo]+path+r[hi:]
    return child if ins.evaluate_routes(child)['feasible'] and utility(ins,child,w)>utility(ins,plan,w) else plan


def set_packing(ins,pool,base,work,w,cap=.5):
    """Typed route-pool SPP. One route per UAV, globally disjoint visit sets."""
    for k,r in enumerate(base):pool.add((k,tuple(r)))
    for k in range(ins.k):pool.add((k,()))
    routes=sorted(pool);m=len(routes);model=LinearModel(m);c=np.zeros(m)
    vehicles=[{} for _ in range(ins.k)];visits=[{} for _ in range(ins.n)]
    for t,(k,r) in enumerate(routes):
        work.check();vehicles[k][t]=1
        for j in r:visits[j][t]=1
        cost=(distance(ins,k,r)/ins.speed[k]*ins.fly_w[k]+len(r)*ins.tau*ins.obs_w[k])/3600
        c[t]=(1-w)*cost/ins.budget.sum()-w*sum(ins.pi[j]*ins.q[k,j] for j in r)/ins.probability_upper_bound
    for row in vehicles:model.add(row,1,1)
    for row in visits:
        if row:model.add(row,hi=1)
    result=mip(c,np.ones(m),np.ones(m),model,remaining(work,cap));work.check()
    work.counts['halns_spp_calls']+=1;work.counts[f'halns_spp_status_{result.status}']+=1
    if result.x is None:return base
    child=[[] for _ in range(ins.k)]
    for t,(k,r) in enumerate(routes):
        if result.x[t]>.5:child[k]=list(r)
    return child if ins.evaluate_routes(child)['feasible'] and utility(ins,child,w)>utility(ins,base,w) else base


def run(ins,rng,settings,work,ledger):
    # Feasible nearest-neighbor initialization (section 4.1), one shared clock.
    base=[[] for _ in range(ins.k)];pending=set(range(ins.n))
    for k in range(ins.k):
        while pending:
            work.check();last=base[k][-1] if base[k] else -1
            order=sorted(pending,key=lambda j:(edge(ins,k,last,j),j));chosen=None
            for j in order:
                trial=[list(r) for r in base];trial[k].append(j)
                if ins.evaluate_routes(trial)['feasible']:chosen=j;break
            if chosen is None:break
            base[k].append(chosen);pending.remove(chosen)
    ledger.evaluate(base);weights=np.linspace(0,1,21);chains=[[list(r) for r in base] for _ in weights]
    best=[utility(ins,base,w) for w in weights];temperatures=np.full(len(weights),95/ins.probability_upper_bound)
    pools=set((k,tuple(r)) for k,r in enumerate(base));adaptive=[np.ones(n) for n in (4,5,5)];scores=[np.zeros(n) for n in (4,5,5)];uses=[np.zeros(n) for n in (4,5,5)];iteration=0;last_spp=0.
    while ledger.committed_evaluations<settings['max_evaluations']:
        work.check();work.batch+=1;idx=iteration%len(weights);w=weights[idx];old=chains[idx];before=utility(ins,old,w)
        ops=[roulette(rng,v) for v in adaptive]
        child,removed=destroy(ins,old,rng,work,ops[1]);child=repair(ins,child,removed,rng,work,ops[0],ops[2],w)
        value=utility(ins,child,w)
        if value>before:child=local_search(ins,child,rng,work,w);value=utility(ins,child,w)
        if value>best[idx]:child=srop(ins,child,rng,work,w);value=utility(ins,child,w)
        for k,r in enumerate(child):pools.add((k,tuple(r)))
        elapsed=time.perf_counter()-work.start
        # Paper triggers SPP on reheating; a wall-budget run also triggers every
        # 10% of its horizon, preventing an iteration-based schedule starving it.
        if temperatures[idx]<1e-4/ins.probability_upper_bound or elapsed-last_spp>=max(.1,settings['seconds']*.1):
            child=set_packing(ins,pools,child,work,w);value=utility(ins,child,w);last_spp=elapsed;temperatures[idx]=95/ins.probability_upper_bound
        ledger.evaluate(child)
        score=20 if value>best[idx] else 5 if value>before else 1
        if value>=before or rng.random()<math.exp(max(-745,(value-before)/max(temperatures[idx],1e-12))):chains[idx]=child
        best[idx]=max(best[idx],value);temperatures[idx]*=.9999
        for t,op in enumerate(ops):scores[t][op]+=score;uses[t][op]+=1;work.counts[f'halns_operator_{t}_{op}']+=1
        iteration+=1
        if iteration%100==0:
            for t in range(3):
                active=uses[t]>0;adaptive[t][active]=.15*adaptive[t][active]+.85*scores[t][active]/uses[t][active];scores[t][:]=0;uses[t][:]=0
