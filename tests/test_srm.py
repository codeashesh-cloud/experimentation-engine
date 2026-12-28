
import numpy as np 
from scipy.stats import chisquare
from expengine.srm import srm_check

def test_matches_scipy():
    n_t=8600
    n_c=1400
    total=n_t+n_c
    ref=chisquare([n_t,n_c],f_exp=[0.85*(total),0.15*(total)])
    our_result=srm_check(n_t,n_c)
    

    assert np.isclose(our_result["chi_sq"],ref.statistic)
    assert np.isclose(our_result["p_value"],ref.pvalue)
    

def test_flags_broken_split():
     # Perfect 85/15 split should not flag SRM
    assert not srm_check(8500,1500)["srm"]
    # Incorrect 88/12 split should flag SRM
    assert srm_check(8800,1200)["srm"]