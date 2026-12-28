import numpy as np
from scipy.stats import norm

def two_prop_test(y_t,y_c,alpha=0.05):
    """Calcualte difference in proportions , standard error, z-score , confidence inteval and p-value for two-proportion z-test."""

    n_T=len(y_t)
    n_C=len(y_c)

    p_T=np.mean(y_t)
    p_C=np.mean(y_c)

    diff=p_T-p_C
    se=np.sqrt(p_T*(1-p_T)/n_T + p_C*(1-p_C)/n_C)
    z_score=diff/se
    
    p_value=2*(1-norm.cdf(np.abs(z_score)))
    z_crit=norm.ppf(1-alpha/2)
    ci_lower=diff-z_crit*se
    ci_upper=diff+z_crit*se
    return{
        "diff": diff,
        "se": se,
        "z_score": z_score,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value
    }
    