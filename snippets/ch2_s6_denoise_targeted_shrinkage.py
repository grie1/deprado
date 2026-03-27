"""
Snippet 2.6 — Denoising by Targeted Shrinkage
Chapter 2: Denoising and Detoning (p.30)

Alternative denoising method that shrinks only the random eigenvectors
while preserving signal eigenvectors exactly. Preferred over constant
residual eigenvalue method because it preserves signal.

C1 = W_L * Λ_L * W_L' + α * W_R * Λ_R * W_R' + (1-α) * diag[W_R * Λ_R * W_R']

Parameters:
    eVal: diagonal matrix of eigenvalues
    eVec: matrix of eigenvectors
    nFacts: number of signal factors
    alpha: shrinkage intensity (0 = total shrinkage of noise)
"""
import numpy as np
from ch2_s3_random_cov_with_signal import cov2corr


def denoisedCorr2(eVal, eVec, nFacts, alpha=0):
    # Remove noise from corr through targeted shrinkage
    eValL, eVecL = eVal[:nFacts, :nFacts], eVec[:, :nFacts]
    eValR, eVecR = eVal[nFacts:, nFacts:], eVec[:, nFacts:]
    corr0 = np.dot(eVecL, eValL).dot(eVecL.T)
    corr1 = np.dot(eVecR, eValR).dot(eVecR.T)
    corr2 = corr0 + alpha * corr1 + (1 - alpha) * np.diag(np.diag(corr1))
    return corr2
