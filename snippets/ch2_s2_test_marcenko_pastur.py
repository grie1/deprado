"""
Snippet 2.2 — Testing the Marcenko-Pastur Theorem
Chapter 2: Denoising and Detoning (p.25)

Provides helper functions getPCA (eigendecomposition) and fitKDE
(kernel density estimation), then demonstrates that the eigenvalues
of a random matrix follow the Marcenko-Pastur distribution.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors.kde import KernelDensity
from ch2_s1_marcenko_pastur_pdf import mpPDF


def getPCA(matrix):
    # Get eVal, eVec from a Hermitian matrix
    eVal, eVec = np.linalg.eigh(matrix)
    indices = eVal.argsort()[::-1]  # arguments for sorting eVal desc
    eVal, eVec = eVal[indices], eVec[:, indices]
    eVal = np.diagflat(eVal)
    return eVal, eVec


def fitKDE(obs, bWidth=.25, kernel='gaussian', x=None):
    # Fit kernel to a series of obs, and derive the prob of obs
    # x is the array of values on which the fit KDE will be evaluated
    if len(obs.shape) == 1:
        obs = obs.reshape(-1, 1)
    kde = KernelDensity(kernel=kernel, bandwidth=bWidth).fit(obs)
    if x is None:
        x = np.unique(obs).reshape(-1, 1)
    if len(x.shape) == 1:
        x = x.reshape(-1, 1)
    logProb = kde.score_samples(x)  # log(density)
    pdf = pd.Series(np.exp(logProb), index=x.flatten())
    return pdf


# --- Example usage ---
if __name__ == '__main__':
    x = np.random.normal(size=(10000, 1000))
    eVal0, eVec0 = getPCA(np.corrcoef(x, rowvar=0))
    pdf0 = mpPDF(1., q=x.shape[0] / float(x.shape[1]), pts=1000)
    pdf1 = fitKDE(np.diag(eVal0), bWidth=.01)  # empirical pdf
