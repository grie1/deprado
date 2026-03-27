"""
Snippet 6.2 — Implementation of an Ensemble MDI Method
Chapter 6: Feature Importance Analysis (p.79)

Mean Decrease Impurity (MDI) computes feature importance as the
weighted information gain across all nodes where that feature was
selected, averaged across all trees in the ensemble.

Advantages over p-values:
1. No distributional assumptions (computational, not parametric)
2. Bootstrap-based variance reduction
3. Specification-agnostic (finds important features regardless of model)

Limitation: MDI is computed in-sample (caveat #4 of p-values).
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier


def featImpMDI(fit, featNames):
    # feat importance based on IS mean impurity reduction
    df0 = {i: tree.feature_importances_ for i, tree in
           enumerate(fit.estimators_)}
    df0 = pd.DataFrame.from_dict(df0, orient='index')
    df0.columns = featNames
    df0 = df0.replace(0, np.nan)  # because max_features=1
    imp = pd.concat({'mean': df0.mean(),
                     'std': df0.std() * df0.shape[0] ** -.5}, axis=1)  # CLT
    imp /= imp['mean'].sum()
    return imp


# --- Example usage ---
if __name__ == '__main__':
    from ch6_s1_test_data_generator import getTestData

    X, y = getTestData(40, 5, 30, 10000, sigmaStd=.1)
    clf = DecisionTreeClassifier(criterion='entropy', max_features=1,
                                 class_weight='balanced', min_weight_fraction_leaf=0)
    clf = BaggingClassifier(base_estimator=clf, n_estimators=1000,
                            max_features=1., max_samples=1., oob_score=False)
    fit = clf.fit(X, y)
    imp = featImpMDI(fit, featNames=X.columns)
