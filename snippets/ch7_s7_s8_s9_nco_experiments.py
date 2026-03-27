"""
Snippets 7.7-7.9 — NCO Monte Carlo Experiments
Chapter 7: Portfolio Construction (p.101-102)

Compares NCO vs. standard Markowitz allocation via Monte Carlo simulation:
1. Generate true covariance matrix with block-diagonal structure (7.7)
2. Draw noisy empirical covariance matrices (7.8)
3. Compute allocation errors (RMSE) for both methods (7.9)

Results: NCO achieves 47-55% lower RMSE than Markowitz.
"""
import numpy as np
import pandas as pd
from ch2_s3_random_cov_with_signal import cov2corr
from ch7_s3_s4_s5_s6_nco import optPort_nco, minVarPort


def formTrueMatrix(nBlocks, bSize, bCorr):
    """Snippet 2.8 helper — build true covariance from block structure."""
    from ch7_s1_block_diagonal_corr import formBlockMatrix
    corr0 = formBlockMatrix(nBlocks, bSize, bCorr)
    # Add some randomness
    cov0 = np.cov(np.random.normal(size=(bSize * nBlocks * 100, bSize * nBlocks)), rowvar=0)
    std0 = np.sqrt(np.diag(cov0))
    cov0 = corr0 * np.outer(std0, std0)
    cov0[cov0 < 1E-10] = 0
    return cov0


def simCovMu(mu0, cov0, nObs, shrink=False):
    """Draw empirical mean/cov from true process."""
    x = np.random.multivariate_normal(mu0.flatten(), cov0, size=nObs)
    mu1 = x.mean(axis=0).reshape(-1, 1)
    if shrink:
        from sklearn.covariance import LedoitWolf
        cov1 = LedoitWolf().fit(x).covariance_
    else:
        cov1 = np.cov(x, rowvar=0)
    return mu1, cov1


# --- Snippet 7.7: Data-Generating Process ---
# nBlocks, bSize, bCorr = 10, 50, .5
# np.random.seed(0)
# mu0, cov0 = formTrueMatrix(nBlocks, bSize, bCorr)

# --- Snippet 7.8: Drawing an Empirical Vector of Means and Covariance Matrix ---
# nObs, nSims, shrink, minVarPortf = 1000, 1000, False, True
# np.random.seed(0)
# w1, w1_d = pd.DataFrame(), pd.DataFrame()
# for i in range(nSims):
#     mu1, cov1 = simCovMu(mu0, cov0, nObs, shrink=shrink)
#     if minVarPortf:
#         mu1 = None
#     w1.loc[i] = minVarPort(cov1, mu1).flatten()
#     w1_d.loc[i] = optPort_nco(cov1, mu1,
#         int(cov1.shape[0] / 2)).flatten()

# --- Snippet 7.9: Estimation of Allocation Errors ---
def computeRMSE(w0, w1, w1_d):
    w0 = np.repeat(w0.T, w1.shape[0], axis=0)  # true allocation
    rmsd = np.mean((w1 - w0).values.flatten() ** 2) ** .5  # RMSE
    rmsd_d = np.mean((w1_d - w0).values.flatten() ** 2) ** .5
    return rmsd, rmsd_d
