"""
Snippet 6.4 — Clustered MDI
Chapter 6: Feature Importance Analysis (p.86)

Computes MDI at the cluster level rather than individual feature level,
solving the substitution effect problem where correlated features
split importance randomly between them.

Steps:
1. Cluster features using ONC (Chapter 4)
2. Sum MDI values within each cluster
3. Report mean and std of clustered MDI across all trees
"""
import numpy as np
import pandas as pd


def groupMeanStd(df0, clstrs):
    out = pd.DataFrame(columns=['mean', 'std'])
    for i, j in clstrs.items():
        df1 = df0[j].sum(axis=1)
        out.loc['C_' + str(i), 'mean'] = df1.mean()
        out.loc['C_' + str(i), 'std'] = df1.std() * df1.shape[0] ** -.5
    return out


def featImpMDI_Clustered(fit, featNames, clstrs):
    df0 = {i: tree.feature_importances_ for i, tree in
           enumerate(fit.estimators_)}
    df0 = pd.DataFrame.from_dict(df0, orient='index')
    df0.columns = featNames
    df0 = df0.replace(0, np.nan)  # because max_features=1
    imp = groupMeanStd(df0, clstrs)
    imp /= imp['mean'].sum()
    return imp
