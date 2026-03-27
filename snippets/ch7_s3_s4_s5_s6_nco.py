"""
Snippets 7.3-7.6 — Nested Clustered Optimization (NCO)
Chapter 7: Portfolio Construction (p.98-100)

NCO solves Markowitz's curse by:
1. Clustering the denoised correlation matrix (Snippet 7.3)
2. Computing optimal intracluster allocations (Snippet 7.4)
3. Computing optimal intercluster allocations (Snippet 7.5)
4. Final allocation = product of intra and inter weights (Snippet 7.6)

This reduces the condition number problem by solving many small,
well-conditioned optimization problems instead of one large ill-conditioned one.
"""
import numpy as np
import pandas as pd
from ch2_s3_random_cov_with_signal import cov2corr
from ch4_s1_base_clustering import clusterKMeansBase


def minVarPort(cov, mu=None):
    """Compute minimum variance (or max Sharpe) portfolio weights."""
    inv = np.linalg.inv(cov)
    ones = np.ones(shape=(inv.shape[0], 1))
    if mu is None:
        w = np.dot(inv, ones)
        w /= np.dot(ones.T, w)
    else:
        w = np.dot(inv, mu)
        w /= np.dot(ones.T, w)
    return w.flatten()


# --- Snippet 7.3: The Correlation Clustering Step ---
def corrClusteringStep(cov0, q, bWidth=.01):
    """Denoise and cluster the correlation matrix."""
    from ch2_s4_fit_marcenko_pastur import findMaxEval
    from ch2_s5_denoise_constant_residual import denoisedCorr
    from ch2_s2_test_marcenko_pastur import getPCA

    cols = cov0.columns
    cov1 = pd.DataFrame(cov0)  # de-noise cov (pass bWidth=0 to skip)
    if bWidth > 0:
        corr1 = cov2corr(cov1.values)
        corr1 = pd.DataFrame(corr1, index=cols, columns=cols)
    else:
        corr1 = cov2corr(cov1.values)
        corr1 = pd.DataFrame(corr1, index=cols, columns=cols)
    corr1, clstrs, silh = clusterKMeansBase(corr1,
                                             maxNumClusters=corr0.shape[0] // 2, n_init=10)
    return corr1, clstrs, silh


# --- Snippet 7.4: Intracluster Optimal Allocations ---
# wIntra = pd.DataFrame(0, index=cov1.index, columns=clstrs.keys())
# for i in clstrs:
#     wIntra.loc[clstrs[i], i] = minVarPort(cov1.loc[clstrs[i],
#         clstrs[i]]).flatten()

# --- Snippet 7.5: Intercluster Optimal Allocations ---
# cov2 = wIntra.T.dot(np.dot(cov, wIntra))  # reduced covariance matrix
# wInter = pd.Series(minVarPort(cov2).flatten(), index=cov2.index)
# wAll0 = wIntra.mul(wInter, axis=1).sum(axis=1).sort_index()


# --- Snippet 7.6: Full NCO Algorithm ---
def optPort_nco(cov, mu=None, maxNumClusters=None):
    cov = pd.DataFrame(cov)
    if mu is not None:
        mu = pd.Series(mu[:, 0])
    corr1 = cov2corr(cov)
    corr1, clstrs, _ = clusterKMeansBase(corr1, maxNumClusters,
                                          n_init=10)
    wIntra = pd.DataFrame(0, index=cov.index, columns=clstrs.keys())
    for i in clstrs:
        cov_ = cov.loc[clstrs[i], clstrs[i]].values
        if mu is None:
            mu_ = None
        else:
            mu_ = mu.loc[clstrs[i]].values.reshape(-1, 1)
        wIntra.loc[clstrs[i], i] = minVarPort(cov_, mu_).flatten()
    cov_ = wIntra.T.dot(np.dot(cov, wIntra))  # reduce covariance matrix
    mu_ = (None if mu is None else wIntra.T.dot(mu))
    wInter = pd.Series(minVarPort(cov_, mu_).flatten(), index=cov_.index)
    nco = wIntra.mul(wInter, axis=1).sum(axis=1).values.reshape(-1, 1)
    return nco
