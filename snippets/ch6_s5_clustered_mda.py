"""
Snippet 6.5 — Clustered MDA
Chapter 6: Feature Importance Analysis (p.87)

MDA computed at the cluster level: instead of shuffling one feature
at a time, shuffle all features in a cluster simultaneously.

If there is one feature per cluster, clustered MDA = standard MDA.
When clusters contain multiple correlated features, this prevents
the substitution effect where shuffling one feature is compensated
by its correlated partner.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection._split import KFold


def featImpMDA_Clustered(clf, X, y, clstrs, n_splits=10):
    from sklearn.metrics import log_loss
    from sklearn.model_selection._split import KFold
    cvGen = KFold(n_splits=n_splits)
    scr0, scr1 = pd.Series(), pd.DataFrame(columns=clstrs.keys())
    for i, (train, test) in enumerate(cvGen.split(X=X)):
        X0, y0 = X.iloc[train, :], y.iloc[train]
        X1, y1 = X.iloc[test, :], y.iloc[test]
        fit = clf.fit(X=X0, y=y0)
        prob = fit.predict_proba(X1)
        scr0.loc[i] = -log_loss(y1, prob, labels=clf.classes_)
        for j in scr1.columns:
            X1_ = X1.copy(deep=True)
            for k in clstrs[j]:
                np.random.shuffle(X1_[k].values)  # shuffle cluster
            prob = fit.predict_proba(X1_)
            scr1.loc[i, j] = -log_loss(y1, prob, labels=clf.classes_)
    imp = (-1 * scr1).add(scr0, axis=0)
    imp = imp / (-1 * scr1)
    imp = pd.concat({'mean': imp.mean(),
                     'std': imp.std() * imp.shape[0] ** -.5}, axis=1)
    imp.index = ['C_' + str(i) for i in imp.index]
    return imp
