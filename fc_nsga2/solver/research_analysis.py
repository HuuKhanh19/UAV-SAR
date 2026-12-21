import numpy as np


def holm(values):
    v=np.asarray(values,float);order=np.argsort(v);out=np.empty(len(v));running=0.
    for rank,j in enumerate(order):running=max(running,min(1.,v[j]*(len(v)-rank)));out[j]=running
    return out
