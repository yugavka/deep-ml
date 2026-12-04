
import numpy as np

def posterior(X, y, m0, S0, sigma2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    m0 = np.asarray(m0, dtype=float).reshape(-1)
    S0 = np.asarray(S0, dtype=float)

    S0_inv = np.linalg.inv(S0)
    SN = np.linalg.inv(S0_inv + X.T @ X / sigma2)
    mN = SN @ (S0_inv @ m0 + X.T @ y / sigma2)

    return mN, SN


def sequential_posterior(X, y, m0, S0, sigma2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    m = np.asarray(m0, dtype=float).reshape(-1).copy()
    S = np.asarray(S0, dtype=float).copy()
    means = []

    for i in range(len(y)):
        Xi = X[i:i+1, :]
        yi = y[i:i+1]

        m, S = posterior(Xi, yi, m, S, sigma2)
        means.append(m.tolist())

    return m, S, np.array(means)


def predictive(X_test, mN, SN, sigma2):
    X_test = np.asarray(X_test, dtype=float)
    mN = np.asarray(mN, dtype=float).reshape(-1)
    SN = np.asarray(SN, dtype=float)

    mean = X_test @ mN
    var = sigma2 + np.sum((X_test @ SN) * X_test, axis=1)

    return mean, var
