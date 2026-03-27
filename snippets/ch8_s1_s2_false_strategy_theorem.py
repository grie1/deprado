"""
Snippets 8.1 & 8.2 — False Strategy Theorem Validation
Chapter 8: Testing Set Overfitting (p.110-112)

The False Strategy theorem shows that the expected maximum Sharpe ratio
from K independent trials grows with K, even when all strategies have
true SR=0. This is the core of Selection Bias under Multiple Testing (SBuMT).

E[max{SR_k}] * V[{SR_k}]^(-1/2) ≈ (1-γ)Z^(-1)[1 - 1/K] + γZ^(-1)[1 - 1/(Ke)]

Key result: With K=1000 trials and V[SR]=1, E[max{SR}] ≈ 3.26,
meaning a researcher must beat SR=3.26 to claim statistical significance.

Snippet 8.1: Monte Carlo validation of the theorem
Snippet 8.2: Estimation error analysis
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, percentileofscore


def getExpectedMaxSR(nTrials, meanSR, stdSR):
    # Expected max SR, controlling for SBuMT
    emc = 0.5772156649015328606065120900824024310421593359
    sr0 = (1 - emc) * norm.ppf(1 - 1. / nTrials) + \
          emc * norm.ppf(1 - (nTrials * np.e) ** -1)
    sr0 = meanSR + stdSR * sr0
    return sr0


def getDistMaxSR(nSims, nTrials, stdSR, meanSR):
    # Monte Carlo of max{SR} on nTrials, from nSims simulations
    rng = np.random.RandomState()
    out = pd.DataFrame()
    for nTrials_ in nTrials:
        # 1) Simulated Sharpe ratios
        sr = pd.DataFrame(rng.randn(nSims, nTrials_))
        sr = sr.sub(sr.mean(axis=1), axis=0)  # center
        sr = sr.div(sr.std(axis=1), axis=0)  # scale
        sr = meanSR + sr * stdSR  # shift to match desired moments
        # 2) Store output
        out_ = sr.max(axis=1).to_frame('max{SR}')
        out_['nTrials'] = nTrials_
        out = out.append(out_, ignore_index=True)
    return out


def getMeanStdError(nSims0, nSims1, nTrials, stdSR=1, meanSR=0):
    # Compute standard deviation of errors per nTrial
    # nTrials: [number of SR used to derive max{SR}]
    # nSims0: number of max{SR} used to estimate E[max{SR}]
    # nSims1: number of errors on which std is computed
    sr0 = pd.Series({i: getExpectedMaxSR(i, meanSR, stdSR)
                     for i in nTrials})
    sr0 = sr0.to_frame('E[max{SR}]')
    sr0.index.name = 'nTrials'
    err = pd.DataFrame()
    for i in range(int(nSims1)):
        sr1 = getDistMaxSR(nSims=int(nSims0), nTrials=nTrials, meanSR=0,
                            stdSR=1)
        sr1 = sr1.groupby('nTrials').mean()
        err_ = sr0.join(sr1).reset_index()
        err_['err'] = err_['max{SR}'] / err_['E[max{SR}]'] - 1.
        err = err.append(err_)
    out = {'meanErr': err.groupby('nTrials')['err'].mean()}
    out['stdErr'] = err.groupby('nTrials')['err'].std()
    out = pd.DataFrame.from_dict(out, orient='columns')
    return out


# --- Example usage ---
if __name__ == '__main__':
    nTrials = list(set(np.logspace(1, 6, 1000).astype(int)))
    nTrials.sort()

    # Theoretical expected max SR for each number of trials
    sr0 = pd.Series({i: getExpectedMaxSR(i, meanSR=0, stdSR=1)
                     for i in nTrials})
    print("Expected max SR with K=100 trials:", sr0[100])
    print("Expected max SR with K=1000 trials:", sr0[1000])

    # Monte Carlo validation
    sr1 = getDistMaxSR(nSims=1E3, nTrials=nTrials, meanSR=0, stdSR=1)
