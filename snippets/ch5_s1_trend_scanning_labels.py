"""
Snippets 5.1 & 5.2 — Trend-Scanning Labels
Chapter 5: Financial Labels (p.69-71)

Trend-scanning determines the strongest linear trend over multiple
forward horizons. For each observation, it:
1. Fits OLS regression y = a + b*t for each horizon L in {L_1, ..., L_n}
2. Computes t-value of the slope coefficient b
3. Selects the horizon with the highest |t-value|
4. Labels = sign(t-value), with |t-value| usable as sample weight

This is superior to fixed-horizon labeling because:
- Labels are based on statistical significance, not arbitrary horizons
- t-values provide confidence (usable as sample weights)
- Adapts to the data rather than imposing a fixed window
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def tValLinR(close):
    # Compute t-value of linear regression slope
    x = np.ones((close.shape[0], 2))
    x[:, 1] = np.arange(close.shape[0])
    ols = LinearRegression().fit(x, close)
    # Compute t-stat manually: t = b / SE(b)
    # SE(b) = sqrt(MSE / sum((x - x_mean)^2))
    pred = ols.predict(x)
    residuals = close - pred
    mse = np.sum(residuals ** 2) / (close.shape[0] - 2)
    x_var = np.sum((x[:, 1] - x[:, 1].mean()) ** 2)
    se = np.sqrt(mse / x_var)
    tVal = ols.coef_[1] / se
    return tVal


def getBinsFromTrend(molecule, close, span):
    """
    Derive labels from the sign of the t-value of the most
    significant trend over look-forward periods in span.

    Parameters:
        molecule: index of observations
        close: series of prices
        span: list of look-forward periods [L_1, L_2, ..., L_n]

    Returns:
        DataFrame with columns:
            t1: end time of the best trend
            tVal: t-value of the best trend
            bin: sign of t-value (-1 or 1)
    """
    out = pd.DataFrame(index=molecule, columns=['t1', 'tVal', 'bin'])
    hrzns = range(*span)
    for dt0 in molecule:
        df0 = pd.Series()
        iloc0 = close.index.get_loc(dt0)
        if iloc0 + max(hrzns) > close.shape[0]:
            continue
        for hrzn in hrzns:
            dt1 = close.index[iloc0 + hrzn - 1]
            df1 = close.loc[dt0:dt1]
            df0.loc[dt1] = tValLinR(df1.values)
        dt1 = df0.replace([-np.inf, np.inf, np.nan], 0).abs().idxmax()
        out.loc[dt0] = df0.index[-1], df0[dt1], np.sign(df0[dt1])  # t1, tVal, bin
    out['t1'] = pd.to_datetime(out['t1'])
    out['bin'] = pd.to_numeric(out['bin'], downcast='signed')
    return out.dropna(subset=['bin'])


# --- Snippet 5.3: Testing the Trend-Scanning Labeling Algorithm ---
if __name__ == '__main__':
    import matplotlib.pyplot as mpl

    df0 = pd.Series(np.random.normal(0, .1, 100)).cumsum()
    df0 += np.sin(np.linspace(0, 10, df0.shape[0]))
    df1 = getBinsFromTrend(df0.index, df0, [3, 10, 1])
    # Plot with binary labels
    mpl.scatter(df1.index, df0.loc[df1.index].values,
                c=df1['bin'].values, cmap='viridis')
    mpl.savefig('fig5.1.png')
    mpl.clf()
    mpl.close()
    # Plot with t-values (continuous colors)
    c = df1['tVal'].values
    mpl.scatter(df1.index, df0.loc[df1.index].values, c=c, cmap='viridis')
    mpl.savefig('fig5.2.png')
