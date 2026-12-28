
from scipy.stats import chi2

def srm_check(n_t, n_c, expected_t=0.85, threshold=0.0005):
    """Perform a chi-squared test to check for Sample Ratio Mismatch (SRM) between treatment and control groups."""

    total_users = n_t + n_c
    exp_t=expected_t * total_users
    exp_c=total_users*(1-expected_t)
    chi_sq=((n_t-exp_t)**2/exp_t)+((n_c-exp_c)**2/exp_c)
    p_value=chi2.sf(chi_sq, df=1)

    return { 
        "chi_sq": chi_sq,
        "p_value": p_value,
        "srm": p_value < threshold
    }
