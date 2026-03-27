"""
Snippet 2.3 — Add Signal to a Random Covariance Matrix
Chapter 2: Denoising and Detoning (p.27)

Generates a random covariance matrix with embedded signal factors,
then converts it to a correlation matrix. Used to test denoising methods.

Parameters:
    nCols: number of columns (features) N
    nFacts: number of signal factors embedded
    alpha: weight of signal vs. noise (0=pure noise, 1=pure signal)
"""
import numpy as np
from ch2_s2_test_marcenko_pastur import getPCA


def getRndCov(nCols, nFacts):
    w = np.random.normal(size=(nCols, nFacts))
    cov = np.dot(w, w.T)  # random cov matrix, however not full rank
    cov += np.diag(np.random.uniform(size=nCols))  # full rank cov
    return cov


def cov2corr(cov):
    # Derive the correlation matrix from a covariance matrix
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr[corr < -1], corr[corr > 1] = -1, 1  # numerical error
    return corr


# --- Example usage ---
if __name__ == '__main__':
    alpha, nCols, nFact, q = .995, 1000, 100, 10
    cov = np.cov(np.random.normal(size=(nCols * q, nCols)), rowvar=0)
    cov = alpha * cov + (1 - alpha) * getRndCov(nCols, nFact)  # noise+signal
    corr0 = cov2corr(cov)
    eVal0, eVec0 = getPCA(corr0)
