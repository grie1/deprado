"""
Snippet 7.1 — Composition of Block-Diagonal Correlation Matrices
Chapter 7: Portfolio Construction (p.96)

Generates block-diagonal correlation matrices for testing NCO.
Demonstrates how intrablock correlation creates high condition numbers.
"""
import numpy as np
import matplotlib.pyplot as mpl
import seaborn as sns


def formBlockMatrix(nBlocks, bSize, bCorr):
    block = np.ones((bSize, bSize)) * bCorr
    np.fill_diagonal(block, 1)
    corr = np.zeros((nBlocks * bSize, nBlocks * bSize))
    for i in range(nBlocks):
        corr[i * bSize:(i + 1) * bSize, i * bSize:(i + 1) * bSize] = block
    return corr


# --- Example usage ---
if __name__ == '__main__':
    from scipy.linalg import block_diag

    corr0 = formBlockMatrix(2, 2, .5)
    eVal, eVec = np.linalg.eigh(corr0)
    print('Condition number:', max(eVal) / min(eVal))
    sns.heatmap(corr0, cmap='viridis')

    # --- Snippet 7.2: Block-Diagonal with a Dominant Block ---
    corr0 = block_diag(formBlockMatrix(1, 2, .5))
    corr1 = formBlockMatrix(1, 2, .0)
    corr0 = block_diag(corr0, corr1)
    eVal, eVec = np.linalg.eigh(corr0)
    print('Condition number:', max(eVal) / min(eVal))
