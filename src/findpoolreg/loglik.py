from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


PENALTY = 1e10


def nll_scalegev(
    params: ArrayLike,
    data: ArrayLike,
    temp_cov: ArrayLike,
) -> float:
    """
    Negative log-likelihood of the univariate scale-GEV model.

    Parameters
    ----------
    params
        Length-4 vector: [mu, sigma, gamma, alpha].
    data
        One-dimensional observations.
    temp_cov
        One-dimensional temporal covariate, same length as data.
    """
    
    params_arr = np.asarray(params, dtype=float).reshape(-1)
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float).reshape(-1)
    if data_arr.ndim == 2:
        data_arr = data_arr.reshape(-1, order="F")
    else:
        data_arr = data_arr.reshape(-1)

    if params_arr.shape != (4,):
        raise ValueError("`params` must be a length-4 vector.")
    if data_arr.ndim != 1:
        raise ValueError("`data` must be one-dimensional.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")
    if data_arr.shape[0] != temp_cov_arr.shape[0]:
        raise ValueError("'data' and 'temp_cov' must have the same length.")

    mu0 = float(params_arr[0])
    sigma0 = float(params_arr[1])
    gamma0 = float(params_arr[2])
    alpha0 = float(params_arr[3])

    if sigma0 <= 0:
        return PENALTY

    mut = mu0 * np.exp(alpha0 * temp_cov_arr / mu0)
    sigmat = sigma0 * np.exp(alpha0 * temp_cov_arr / mu0)

    if abs(gamma0) < 1e-8:
        zt = np.exp(-(data_arr - mut) / sigmat)
        loglik = np.nanmean(np.log(sigmat) + np.log(zt) + zt)
    else:
        zt = 1.0 + gamma0 * (data_arr - mut) / sigmat
        if np.any(zt[~np.isnan(zt)] < 0):
            loglik = PENALTY
        else:
            loglik = np.nanmean(
                np.log(sigmat) + (1.0 / gamma0 + 1.0) * np.log(zt) + zt ** (-1.0 / gamma0)
            )

    return float(loglik)


def nll_scalegev_hom(
    params: ArrayLike,
    data: ArrayLike,
    temp_cov: ArrayLike,
) -> float:
    """
    Negative log-likelihood of the spatial scale-GEV model under homogeneity.

    Parameters
    ----------
    params
        Length d+3 vector ordered as:
        [mu_1, ..., mu_d, delta, gamma, eta].
    data
        Two-dimensional array with one column per site.
    temp_cov
        One-dimensional temporal covariate, same length as number of rows in data.
    """
    params_arr = np.asarray(params, dtype=float)
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("`data` must be a 2D array.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")

    n_rec, d = data_arr.shape
    if temp_cov_arr.shape[0] != n_rec:
        raise ValueError("Temporal covariate must have same length as record length.")
    if params_arr.shape != (d + 3,):
        raise ValueError(f"`params` must have length {d + 3}.")

    n_dat = n_rec - np.sum(np.isnan(data_arr), axis=0)

    mu0s = params_arr[:d]
    delta = float(params_arr[d])
    gamma0 = float(params_arr[d + 1])
    eta0 = float(params_arr[d + 2])

    if np.any(delta / mu0s <= 0):
        return PENALTY

    loglik = np.zeros(d, dtype=float)

    for j in range(d):
        mut = mu0s[j] * np.exp(eta0 * temp_cov_arr)
        sigmat = mut / delta

        if abs(gamma0) < 1e-8:
            zt = np.exp(-(data_arr[:, j] - mut) / sigmat)
            vals = np.log(sigmat) + np.log(zt) + zt
            loglik[j] = np.nansum(vals) / n_dat[j]
        else:
            zt = 1.0 + gamma0 * (data_arr[:, j] - mut) / sigmat
            if np.any(zt[~np.isnan(zt)] < 0):
                loglik[j] = PENALTY
            else:
                vals = np.log(sigmat) + (1.0 / gamma0 + 1.0) * np.log(zt) + zt ** (-1.0 / gamma0)
                loglik[j] = np.nansum(vals) / n_dat[j]

    return float(np.sum(loglik) / d)


def grad_ll_scalegev(
    data: ArrayLike,
    params: ArrayLike,
    temp_cov: ArrayLike,
) -> NDArray[np.float64]:
    """
    Gradient of log-density in the scale-GEV model.

    Returns
    -------
    ndarray
        Array of shape (4, len(data)).
    """
    data_arr = np.asarray(data, dtype=float)
    params_arr = np.asarray(params, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 1:
        raise ValueError("`data` must be one-dimensional.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")
    if data_arr.shape[0] != temp_cov_arr.shape[0]:
        raise ValueError("`data` and `temp_cov` must have the same length.")
    if params_arr.shape != (4,):
        raise ValueError("`params` must be a length-4 vector.")

    mu0 = float(params_arr[0])
    sigma0 = float(params_arr[1])
    xi = float(params_arr[2])
    alpha0 = float(params_arr[3])

    mut = mu0 * np.exp(alpha0 * temp_cov_arr / mu0)
    sigmat = sigma0 * np.exp(alpha0 * temp_cov_arr / mu0)

    zt = (data_arr - mut) / sigmat
    support = (1.0 + xi * zt) > 0
    zt = zt.astype(float)
    zt[~support] = np.nan

    if abs(xi) < 1e-8:
        ut = np.exp(-zt)
    else:
        ut = (1.0 + xi * zt) ** (-1.0 / xi)

    dmu0ut = -ut ** (xi + 1.0) * (alpha0 * temp_cov_arr * data_arr / (mu0**2 * sigmat) - 1.0 / sigma0)
    dsigma0ut = -ut ** (xi + 1.0) / sigma0 * (-data_arr / sigmat + mu0 / sigma0)
    dalpha0ut = ut ** (xi + 1.0) / sigmat * data_arr * temp_cov_arr / mu0

    scoreloc0 = alpha0 * temp_cov_arr / mu0**2 + dmu0ut * ((xi + 1.0) / ut - 1.0)
    scorescale = -1.0 / sigma0 + dsigma0ut * ((xi + 1.0) / ut - 1.0)
    scorealpha = -temp_cov_arr / mu0 + dalpha0ut * ((xi + 1.0) / ut - 1.0)

    if abs(xi) < 1e-8:
        scoreshape = (1.0 - ut) * zt**2 / 2.0 - zt
    else:
        scoreshape = (
            (1.0 - ut) * (1.0 / xi) * ((1.0 / xi) * np.log(1.0 + xi * zt) - zt / (1.0 + xi * zt))
            - zt / (1.0 + xi * zt)
        )

    return np.vstack([scoreloc0, scorescale, scoreshape, scorealpha]).astype(float)


def score_standard_univ(
    x: ArrayLike,
    theta: ArrayLike,
    temp_cov: ArrayLike | None = None,
    rel_par: bool = False,
) -> NDArray[np.float64]:
    """
    Compute the 3-dimensional score function of data transformed to standard GEV margins.

    Parameters
    ----------
    x
        One-dimensional observations from the scale-GEV model.
    theta
        Parameter vector.
        If rel_par is False: [mu, sigma, gamma, alpha]
        If rel_par is True: [mu, mu/sigma, gamma, alpha/mu]
    temp_cov
        Temporal covariate vector, same length as x.
    rel_par
        Whether theta contains relative parameters.

    Returns
    -------
    ndarray
        Array of shape (3, len(x)).
    """
    x_arr = np.asarray(x, dtype=float)
    if temp_cov is None:
        raise ValueError("Temporal covariate must be provided.")
    temp_cov_arr = np.asarray(temp_cov, dtype=float)
    theta_arr = np.asarray(theta, dtype=float)

    if x_arr.ndim != 1:
        raise ValueError("`x` must be one-dimensional.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")
    if x_arr.shape[0] != temp_cov_arr.shape[0]:
        raise ValueError("`x` and `temp_cov` must have the same length.")
    if theta_arr.shape != (4,):
        raise ValueError("`theta` must be a length-4 vector.")

    if rel_par:
        mu0 = theta_arr[0]
        sigma0 = theta_arr[0] / theta_arr[1]
        xi = theta_arr[2]
        alpha0 = theta_arr[3] * theta_arr[0]
    else:
        mu0 = theta_arr[0]
        sigma0 = theta_arr[1]
        xi = theta_arr[2]
        alpha0 = theta_arr[3]

    mut = mu0 * np.exp(alpha0 * temp_cov_arr / mu0)
    sigmat = sigma0 * np.exp(alpha0 * temp_cov_arr / mu0)

    zt = (x_arr - mut) / sigmat
    support = (1.0 + xi * zt) > 0
    zt = zt.astype(float)
    zt[~support] = np.nan

    if abs(xi) < 1e-8:
        ut = np.exp(-zt)
    else:
        ut = (1.0 + xi * zt) ** (-1.0 / xi)

    scoreloc = (xi + 1.0 - ut) / (1.0 + xi * zt)
    scorescale = ((1.0 - ut) * zt - 1.0) / (1.0 + xi * zt)

    if abs(xi) < 1e-8:
        scoreshape = (1.0 - ut) * zt**2 / 2.0 - zt
    else:
        scoreshape = (
            (1.0 - ut)
            * (1.0 / xi)
            * ((1.0 / xi) * np.log(1.0 + xi * zt) - zt / (1.0 + xi * zt))
            - zt / (1.0 + xi * zt)
        )

    return np.vstack([scoreloc, scorescale, scoreshape]).astype(float)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
