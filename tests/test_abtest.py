import numpy as np
from statsmodels.stats.proportion import test_proportions_2indep as sm_test_2indep, confint_proportions_2indep
from expengine.abtest import two_prop_test

def test_matches_statsmodels():
    rng=np.random.default_rng(0)
    y_t=rng.binomial(1,0.05,size=20000) # treatment group with 5% conversion rate
    y_c=rng.binomial(1,0.04,size=5000) # control group with 4% conversion rate
    our_result=two_prop_test(y_t,y_c)
    count_t=y_t.sum()
    n_t=len(y_t)
    count_c=y_c.sum()
    n_c=len(y_c)
    ref=sm_test_2indep(count_t,n_t,count_c,n_c,method='wald',compare='diff')
    ref_lower,ref_upper=confint_proportions_2indep(count_t,n_t,count_c,n_c,method='wald',compare='diff')
    assert np.isclose(our_result["z_score"],ref.statistic)
    assert np.isclose(our_result["p_value"],ref.pvalue)
    assert np.isclose(our_result["ci_lower"],ref_lower)
    assert np.isclose(our_result["ci_upper"],ref_upper)
