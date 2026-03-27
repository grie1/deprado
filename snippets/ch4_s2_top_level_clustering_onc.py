"""
Snippet 4.2 — Top-Level ONC (Optimal Number of Clusters) Clustering
Chapter 4: Optimal Clustering (p.59-62)

Two-level clustering algorithm:
1. Run base clustering (Snippet 4.1)
2. For clusters with below-average silhouette quality, re-cluster
   at a higher level to find better partitions

Also includes helper functions for generating test block-diagonal
correlation matrices.
"""
import numpy as np
import pandas as pd
from ch4_s1_base_clustering import clusterKMeansBase
from ch2_s3_random_cov_with_signal import cov2corr


def makeNewOutputs(corr0, clstrs, clstrs2):
    clstrsNew = {}
    for i in clstrs.keys():
        clstrsNew[len(clstrsNew.keys())] = list(clstrs[i])
    for i in clstrs2.keys():
        clstrsNew[len(clstrsNew.keys())] = list(clstrs2[i])
    newIdx = [j for i in clstrsNew for j in clstrsNew[i]]
    corrNew = corr0.loc[newIdx, newIdx]
    x = ((1 - corr0.fillna(0)) / 2.) ** .5
    from sklearn.metrics import silhouette_samples
    kmeans_labels = np.zeros(len(x.columns))
    for i in clstrsNew:
        idxs = [x.columns.get_loc(k) for k in clstrsNew[i]]
        kmeans_labels[idxs] = i
    silhNew = pd.Series(silhouette_samples(x, kmeans_labels), index=x.index)
    return corrNew, clstrsNew, silhNew


def clusterKMeansTop(corr0, maxNumClusters=None, n_init=10):
    if maxNumClusters is None:
        maxNumClusters = corr0.shape[1] - 1
    corr1, clstrs, silh = clusterKMeansBase(corr0,
                                             maxNumClusters=min(maxNumClusters, corr0.shape[1] - 1),
                                             n_init=n_init)
    clusterTstats = {i: np.mean(silh[clstrs[i]]) / np.std(silh[clstrs[i]])
                     for i in clstrs.keys()}
    tStatMean = sum(clusterTstats.values()) / len(clusterTstats)
    redoClusters = [i for i in clusterTstats.keys() if clusterTstats[i] < tStatMean]
    if len(redoClusters) <= 1:
        return corr1, clstrs, silh
    else:
        keysRedo = [j for i in redoClusters for j in clstrs[i]]
        corrTmp = corr0.loc[keysRedo, keysRedo]
        tStatMean = np.mean([clusterTstats[i] for i in redoClusters])
        _, clstrs2, _ = clusterKMeansBase(corrTmp,
                                           maxNumClusters=min(maxNumClusters, corrTmp.shape[1] - 1),
                                           n_init=n_init)
        # Make new outputs, if necessary
        corrNew, clstrsNew, silhNew = makeNewOutputs(corr0,
                                                       {i: clstrs[i] for i in clstrs.keys() if i not in redoClusters},
                                                       clstrs2)
        newTstatMean = np.mean([np.mean(silhNew[clstrsNew[i]]) / np.std(silhNew[clstrsNew[i]])
                                for i in clstrsNew.keys()])
        if newTstatMean <= tStatMean:
            return corr1, clstrs, silh
        else:
            return corrNew, clstrsNew, silhNew


# --- Helper: generate block-diagonal correlation matrices for testing ---
def formBlockMatrix(nBlocks, bSize, bCorr):
    block = np.ones((bSize, bSize)) * bCorr
    np.fill_diagonal(block, 1)
    corr = np.zeros((nBlocks * bSize, nBlocks * bSize))
    for i in range(nBlocks):
        corr[i * bSize:(i + 1) * bSize, i * bSize:(i + 1) * bSize] = block
    return corr


def randomBlockCorr(nBlocks, bSize, bCorr, minBlockSize=2):
    # Generate random block-diagonal corr matrix, then shuffle
    corr0 = formBlockMatrix(nBlocks, bSize, bCorr)
    # Shuffle rows and columns
    idx = np.random.permutation(corr0.shape[0])
    corr0 = corr0[idx][:, idx]
    # Add noise to make it realistic
    cols = range(corr0.shape[0])
    cov0 = np.cov(np.random.normal(size=(corr0.shape[0] * 100, corr0.shape[0])), rowvar=0)
    cov0 += corr0  # blend noise with signal
    corr0 = cov2corr(cov0)
    corr0 = pd.DataFrame(corr0)
    return corr0
