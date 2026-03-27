"""
Snippet 2.5 — Denoising by Constant Residual Eigenvalue
Chapter 2: Denoising and Detoning (p.29)

Removes noise from a correlation matrix by replacing random eigenvalues
(those below λ+) with their average, preserving the trace.

Parameters:
    eVal: diagonal matrix of eigenvalues
    eVec: matrix of eigenvectors
    nFacts: number of signal factors (eigenvalues above λ+)
"""
import numpy as np
from ch2_s3_random_cov_with_signal import cov2corr


def denoisedCorr(eVal, eVec, nFacts):
    # Remove noise from corr by fixing random eigenvalues
    eVal_ = np.diag(eVal).copy()
    eVal_[nFacts:] = eVal_[nFacts:].sum() / float(eVal_.shape[0] - nFacts)
    eVal_ = np.diag(eVal_)
    corr1 = np.dot(eVec, eVal_).dot(eVec.T)
    corr1 = cov2corr(corr1)
    return corr1


# --- Example usage ---
if __name__ == '__main__':
    from ch2_s3_random_cov_with_signal import getRndCov, cov2corr
    from ch2_s2_test_marcenko_pastur import getPCA
    from ch2_s4_fit_marcenko_pastur import findMaxEval

    alpha, nCols, nFact, q = .995, 1000, 100, 10
    cov = np.cov(np.random.normal(size=(nCols * q, nCols)), rowvar=0)
    cov = alpha * cov + (1 - alpha) * getRndCov(nCols, nFact)
    corr0 = cov2corr(cov)
    eVal0, eVec0 = getPCA(corr0)
    eMax0, var0 = findMaxEval(np.diag(eVal0), q, bWidth=.01)
    nFacts0 = eVal0.shape[0] - np.diag(eVal0)[::-1].searchsorted(eMax0)

    corr1 = denoisedCorr(eVal0, eVec0, nFacts0)
    eVal1, eVec1 = getPCA(corr1)
