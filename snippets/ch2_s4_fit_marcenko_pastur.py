"""
Snippet 2.4 — Fitting the Marcenko-Pastur Distribution
Chapter 2: Denoising and Detoning (p.27)

Fits the Marcenko-Pastur PDF to a noisy covariance matrix that contains
signal. Finds σ² (noise variance) and λ+ (max random eigenvalue),
which separates noise eigenvalues from signal eigenvalues.

Returns:
    eMax: the cutoff eigenvalue λ+ (eigenvalues above this are signal)
    var: the fitted σ² (noise variance)
    nFacts: number of signal factors detected
"""
import numpy as np
from scipy.optimize import minimize
from ch2_s1_marcenko_pastur_pdf import mpPDF
from ch2_s2_test_marcenko_pastur import fitKDE


def errPDFs(var, eVal, q, bWidth, pts=1000):
    # Fit error
    pdf0 = mpPDF(var, q, pts)  # theoretical pdf
    pdf1 = fitKDE(eVal, bWidth, x=pdf0.index.values)  # empirical pdf
    sse = np.sum((pdf1 - pdf0) ** 2)
    return sse


def findMaxEval(eVal, q, bWidth):
    # Find max random eVal by fitting Marcenko's dist
    out = minimize(lambda *x: errPDFs(*x), .5, args=(eVal, q, bWidth),
                   bounds=((1E-5, 1 - 1E-5),))
    if out['success']:
        var = out['x'][0]
    else:
        var = 1
    eMax = var * (1 + (1. / q) ** .5) ** 2
    return eMax, var


# --- Example usage ---
if __name__ == '__main__':
    from ch2_s3_random_cov_with_signal import getRndCov, cov2corr
    from ch2_s2_test_marcenko_pastur import getPCA

    alpha, nCols, nFact, q = .995, 1000, 100, 10
    cov = np.cov(np.random.normal(size=(nCols * q, nCols)), rowvar=0)
    cov = alpha * cov + (1 - alpha) * getRndCov(nCols, nFact)
    corr0 = cov2corr(cov)
    eVal0, eVec0 = getPCA(corr0)
    eMax0, var0 = findMaxEval(np.diag(eVal0), q, bWidth=.01)
    nFacts0 = eVal0.shape[0] - np.diag(eVal0)[::-1].searchsorted(eMax0)
