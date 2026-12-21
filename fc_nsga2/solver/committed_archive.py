import time
import numpy as np
from .decision_study import BudgetProblem, DirectBudgetLedger
from .decision_variation import BudgetExhausted
from .problem import nondominated_indices


def commit(target,f,routes):
    payload=(tuple(float(v) for v in f),tuple(tuple(int(j) for j in r) for r in routes))
    target.events.append([None,*payload])
    now=time.perf_counter()
    if target.work.deadline is not None and now>=target.work.deadline:
        target.events.pop();raise BudgetExhausted
    elapsed=now-target.work.start;target.events[-1][0]=elapsed
    return elapsed


class EventProblem(BudgetProblem):
    def __init__(self,instance,work):super().__init__(instance,work);self.events=[]
    def _evaluate(self,x,out,*args,**kwargs):
        values=[];retained=[]
        try:
            for chromosome in x:
                self.work.check();self.work.counts['full_evaluations']+=1;self.evaluations+=1
                routes,rejected=self.work.read_plan(self.instance,chromosome);result=self.instance.evaluate_routes(routes)
                if not result['feasible']:raise AssertionError('Infeasible decoded plan')
                f=self.instance.objectives(result);elapsed=commit(self,f,routes)
                values.append(f);retained.append(chromosome);self.repaired+=int(rejected>0)
                self.committed_evaluations+=1;self.work.committed[self.work.batch]+=1;self.last_commit_s=elapsed
        finally:
            if values:
                all_f=np.vstack([self.archive_f,values]);all_x=np.vstack([self.archive_x,retained]);keep=nondominated_indices(all_f)
                self.archive_f,self.archive_x=all_f[keep],all_x[keep]
        out['F']=np.asarray(values)


class EventLedger(DirectBudgetLedger):
    def __init__(self,instance,work):super().__init__(instance,work);self.events=[]
    def evaluate(self,routes,meta=None):
        self.work.check();self.work.counts['full_evaluations']+=1;self.evaluations+=1
        result=self.instance.evaluate_routes(routes)
        if meta:
            self.position_checks+=meta['position_checks'];self.moves[meta['operator']]+=1
            self.work.counts['insertion_position_checks']+=meta['position_checks']
        if not result['feasible']:return None
        f=np.asarray(self.instance.objectives(result));new_f=self.archive_f;new_plans=self.plans
        if not len(new_f) or not np.any(np.all(new_f<=f,axis=1)):
            keep=~np.all(f<=new_f,axis=1);new_plans=[p for p,v in zip(new_plans,keep) if v]+[[list(r) for r in routes]]
            new_f=np.vstack([new_f[keep],f])
        elapsed=commit(self,f,routes)
        self.archive_f,self.plans=new_f,new_plans;self.feasible+=1;self.committed_evaluations+=1
        self.work.committed[self.work.batch]+=1;self.last_commit_s=elapsed
        return f
