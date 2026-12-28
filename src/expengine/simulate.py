import numpy as np 
from expengine.abtest import two_prop_test


def run_aa(y, n_runs=1000, seed=0):
    """Run AA test simulations to estimate the false positive rate of the two-proportion z-test."""
    rng=np.random.default_rng(seed)
    p_values=[]
    for _ in range(n_runs):
        in_a=rng.random(len(y))<0.5 #random split
        result=two_prop_test(y[in_a],y[~in_a])
        p_values.append(result["p_value"])
    return np.array(p_values)
