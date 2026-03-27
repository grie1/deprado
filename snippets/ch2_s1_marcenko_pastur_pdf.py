"""
Snippet 2.1 — The Marcenko-Pastur PDF
Chapter 2: Denoising and Detoning (p.25)

Computes the Marcenko-Pastur probability density function for the
eigenvalues of a random correlation matrix. Used to identify which
eigenvalues are noise vs. signal.

Parameters:
    var: variance σ² of the random matrix
    q: ratio T/N (observations / features)
    pts: number of points for the PDF
"""
import numpy as np
import pandas as pd


def mpPDF(var, q, pts=1000):
    # Marcenko-Pastur pdf
    # q=T/N
    eMin, eMax = var * (1 - (1. / q) ** .5) ** 2, var * (1 + (1. / q) ** .5) ** 2
    eVal = np.linspace(eMin, eMax, pts)
    pdf = q / (2 * np.pi * var * eVal) * ((eMax - eVal) * (eVal - eMin)) ** .5
    pdf = pd.Series(pdf, index=eVal)
    return pdf
