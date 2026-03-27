"""
Snippet 6.1 — Generating a Set of Informed, Redundant, and Noise Variables
Chapter 6: Feature Importance Analysis (p.77)

Creates a synthetic classification dataset with three types of features:
- Informative (I_ prefix): used to generate labels
- Redundant (R_ prefix): noisy copies of informative features
- Noise (N_ prefix): pure noise, uncorrelated with labels

Used to test whether feature importance methods correctly identify
informative vs. noise features.
"""
import numpy as np
import pandas as pd


def getTestData(n_features=100, n_informative=25, n_redundant=25,
                n_samples=10000, random_state=0, sigmaStd=.0):
    # generate a random dataset for a classification problem
    from sklearn.datasets import make_classification
    np.random.seed(random_state)
    X, y = make_classification(n_samples=n_samples,
                               n_features=n_features - n_redundant,
                               n_informative=n_informative,
                               n_redundant=0, shuffle=False,
                               random_state=random_state)
    cols = ['I_' + str(i) for i in range(n_informative)]
    cols += ['N_' + str(i) for i in range(n_features - n_informative -
                                           n_redundant)]
    X, y = pd.DataFrame(X, columns=cols), pd.Series(y)
    i = np.random.choice(range(n_informative), size=n_redundant)
    for k, j in enumerate(i):
        X['R_' + str(k)] = X['I_' + str(j)] + np.random.normal(size=
                                                                 X.shape[0]) * sigmaStd
    return X, y


# --- Example usage ---
if __name__ == '__main__':
    import statsmodels.discrete.discrete_model as sm

    X, y = getTestData(40, 5, 30, 10000, sigmaStd=.1)
    ols = sm.Logit(y, X).fit()
