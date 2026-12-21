import hashlib
import numpy as np
from .decision_study import BudgetProblem


def array_digest(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.shape,a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


class FingerprintProblem(BudgetProblem):
    def __init__(self,instance,work):
        super().__init__(instance,work)
        self.evaluation_fingerprints = []

    def _evaluate(self,x,out,*args,**kwargs):
        super()._evaluate(x,out,*args,**kwargs)
        self.evaluation_fingerprints.append(dict(batch=self.work.batch, evaluations=self.committed_evaluations,
                                                digest=array_digest(x,out['F'])))
