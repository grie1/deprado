"""
Snippet 3.1 — Marginal/Joint Entropy, Conditional Entropy, and Mutual Information
Chapter 3: Distance Metrics (p.43-44)

Computes information-theoretic quantities for two discrete random variables:
- H[X]: marginal entropy
- H[X,Y]: joint entropy
- H[X|Y]: conditional entropy
- I[X,Y]: mutual information

Uses optimal bin count from Hacine-Gharbi et al. formula.
"""
import numpy as np
import scipy.stats as ss


def numBins(nObs, corr=None):
    # Optimal number of bins for discretization (Hacine-Gharbi et al.)
    if corr is None:  # univariate case
        z = (8 + 324 * nObs + 12 * (36 * nObs + 729 * nObs ** 2) ** .5) ** (1 / 3.)
        b = round(z / 6. + 2. / (3 * z) + 1. / 3)
    else:  # bivariate case
        b = round(2 ** -.5 * (1 + (1 + 24 * nObs / (1. - corr ** 2)) ** .5) ** .5)
    return int(b)


def varInfo(x, y, norm=False):
    # Variation of information
    bXY = numBins(x.shape[0], corr=np.corrcoef(x, y)[0, 1])
    cXY = np.histogram2d(x, y, bXY)[0]
    iXY = ss.mutual_info_score(None, None, contingency=cXY)
    hX = ss.entropy(np.histogram(x, bXY)[0])  # marginal
    hY = ss.entropy(np.histogram(y, bXY)[0])  # marginal
    vXY = hX + hY - 2 * iXY  # variation of information
    if norm:
        hXY = hX + hY - iXY  # joint entropy
        vXY /= hXY  # normalized variation of information
    return vXY


# --- Example: compute all information-theoretic quantities ---
if __name__ == '__main__':
    nObs = 1000
    x = np.random.normal(size=nObs)
    y = x + np.random.normal(size=nObs) * .5  # correlated

    bXY = numBins(nObs, corr=np.corrcoef(x, y)[0, 1])
    cXY = np.histogram2d(x, y, bXY)[0]

    hX = ss.entropy(np.histogram(x, bXY)[0])
    hY = ss.entropy(np.histogram(y, bXY)[0])
    iXY = ss.mutual_info_score(None, None, contingency=cXY)
    hXY = hX + hY - iXY  # joint
    hX_Y = hXY - hY  # conditional H[X|Y]
    viXY = hX + hY - 2 * iXY  # variation of information
    nviXY = 1 - iXY / max(hX, hY)  # normalized VI (bounded [0,1])

    print(f"H[X]={hX:.3f}, H[Y]={hY:.3f}, H[X,Y]={hXY:.3f}")
    print(f"H[X|Y]={hX_Y:.3f}, I[X,Y]={iXY:.3f}")
    print(f"VI[X,Y]={viXY:.3f}, NVI[X,Y]={nviXY:.3f}")
