from __future__ import annotations

from typing import List

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .loglik import score_standard_univ


def estimate_gammas(
    data: ArrayLike,
    parmat: ArrayLike,
    temp_cov: ArrayLike | None = None,
    rel_par: bool = False,
) -> NDArray[np.float64]:
    """
    Compute the cross-covariance matrix of score functions applied to columns of data
    transformed to standard GEV distribution.

    Parameters
    ----------
    data
        Matrix of observations with shape (n, d).
    parmat
        Matrix of parameters with shape (4, d), one column per station.
    temp_cov
        Temporal covariate of length n.
    rel_par
        Whether columns of parmat are relative parameters
        [mu, mu/sigma, gamma, alpha/mu] instead of [mu, sigma, gamma, alpha].

    Returns
    -------
    ndarray
        Array of shape (3*d, 3*d).
    """
    data_arr = np.asarray(data, dtype=float)
    parmat_arr = np.asarray(parmat, dtype=float)

    if temp_cov is None:
        raise ValueError("Temporal covariate must be provided.")
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("`data` must be a 2D array.")
    if parmat_arr.ndim != 2:
        raise ValueError("`parmat` must be a 2D array.")
    if parmat_arr.shape[0] != 4:
        raise ValueError("`parmat` must have shape (4, d).")

    n, d = data_arr.shape
    if temp_cov_arr.shape != (n,):
        raise ValueError("`temp_cov` must have length equal to nrow(data).")
    if parmat_arr.shape[1] != d:
        raise ValueError("`parmat` must have one column per data column.")

    scores = np.empty((3, n, d), dtype=float)
    gammas = np.empty((3 * d, 3 * d), dtype=float)

    for j in range(d):
        scores[:, :, j] = score_standard_univ(
            data_arr[:, j],
            theta=parmat_arr[:, j],
            temp_cov=temp_cov_arr,
            rel_par=rel_par,
        )

    for j in range(d):
        for k in range(j, d):
            sj = scores[:, :, j].T
            sk = scores[:, :, k].T
            block = _pairwise_cov(sj, sk)

            gammas[(3 * j):(3 * (j + 1)), (3 * k):(3 * (k + 1))] = block
            gammas[(3 * k):(3 * (k + 1)), (3 * j):(3 * (j + 1))] = block.T

    return gammas


def compute_sigmajk(
    par_j: ArrayLike,
    par_k: ArrayLike,
    Gammajk: ArrayLike,
    temp_cov: ArrayLike,
    Jinv_j: ArrayLike,
    Jinv_k: ArrayLike,
) -> NDArray[np.float64]:
    """
    Estimate Cov(theta_j, theta_k).

    Parameters
    ----------
    par_j, par_k
        Length-4 parameter vectors [mu, sigma, gamma, alpha].
    Gammajk
        3x3 covariance block from estimate_gammas.
    temp_cov
        Temporal covariate vector.
    Jinv_j, Jinv_k
        4x4 inverse Hessian matrices.

    Returns
    -------
    ndarray
        4x4 covariance block.
    """
    par_j = np.asarray(par_j, dtype=float)
    par_k = np.asarray(par_k, dtype=float)
    gamma_jk = np.asarray(Gammajk, dtype=float)
    temp_cov = np.asarray(temp_cov, dtype=float)
    jinv_j = np.asarray(Jinv_j, dtype=float)
    jinv_k = np.asarray(Jinv_k, dtype=float)

    if par_j.shape != (4,):
        raise ValueError("`par_j` must be a length-4 vector.")
    if par_k.shape != (4,):
        raise ValueError("`par_k` must be a length-4 vector.")
    if gamma_jk.shape != (3, 3):
        raise ValueError("`Gammajk` must be a 3x3 matrix.")
    if temp_cov.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")
    if jinv_j.shape != (4, 4):
        raise ValueError("`Jinv_j` must be a 4x4 matrix.")
    if jinv_k.shape != (4, 4):
        raise ValueError("`Jinv_k` must be a 4x4 matrix.")

    s11 = gamma_jk[0, 0]
    s12 = gamma_jk[0, 1]
    s13 = gamma_jk[0, 2]
    s21 = gamma_jk[1, 0]
    s22 = gamma_jk[1, 1]
    s23 = gamma_jk[1, 2]
    s31 = gamma_jk[2, 0]
    s32 = gamma_jk[2, 1]
    s33 = gamma_jk[2, 2]

    muj, sigmaj, gammaj, alphaj = par_j
    muk, sigmak, gammak, alphak = par_k

    fj = (1.0 - alphaj * temp_cov / muj) / sigmaj
    fk = (1.0 - alphak * temp_cov / muk) / sigmak

    gj = alphaj * temp_cov / muj**2
    gk = alphak * temp_cov / muk**2

    sig11 = np.nanmean(fk * (fj * s11 - gj * s12) - gk * (fj * s12 - gj * s22))
    sig12 = np.nanmean((fj * s12 - gj * s22) / sigmak)
    sig13 = np.nanmean(fj * s13 - gj * s23)
    sig14 = np.nanmean(
        temp_cov * (((fj * s11 - gj * s12) / sigmak) + ((fj * s12 - gj * s22) / muk))
    )

    sig21 = np.nanmean((s21 * fk - s22 * gk) / sigmaj)
    sig22 = np.nanmean(s22 / (sigmaj * sigmak))
    sig23 = np.nanmean(s23 / sigmaj)
    sig24 = np.nanmean(temp_cov * (s21 / (sigmaj * sigmak) + s22 / (sigmaj * muk)))

    sig31 = np.nanmean(s31 * fk - gk * s32)
    sig32 = np.nanmean(s32 / sigmak)
    sig33 = np.nanmean(s33)
    sig34 = np.nanmean(temp_cov * (s31 / sigmak + s32 / muk))

    sig41 = np.nanmean(
        temp_cov * (((s11 / sigmaj + s21 / muj) * fk) - gk * (s12 / sigmaj + s22 / muj))
    )
    sig42 = np.nanmean(temp_cov / sigmak * (s12 / sigmaj + s22 / muj))
    sig43 = np.nanmean(temp_cov * (s13 / sigmaj + s23 / muj))
    sig44 = np.nanmean(
        temp_cov**2
        * (((s11 / sigmaj + s21 / muj) / sigmak) + ((s12 / sigmaj + s22 / muj) / muk))
    )

    summands = np.array(
        [
            [sig11, sig12, sig13, sig14],
            [sig21, sig22, sig23, sig24],
            [sig31, sig32, sig33, sig34],
            [sig41, sig42, sig43, sig44],
        ],
        dtype=float,
    )

    return jinv_j @ summands @ jinv_k


def compute_cov_pooled(
    dat: ArrayLike,
    par: ArrayLike,
    temp_cov: ArrayLike,
    hessmat: ArrayLike,
) -> NDArray[np.float64]:
    """
    Compute covariance matrix of pooled ML estimation.
    """
    dat_arr = np.asarray(dat, dtype=float)
    par_arr = np.asarray(par, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)
    hessmat_arr = np.asarray(hessmat, dtype=float)

    if dat_arr.ndim != 2:
        raise ValueError("`dat` must be a 2D array.")
    if par_arr.shape != (4,):
        raise ValueError("`par` must be a length-4 vector.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")
    if hessmat_arr.shape != (4, 4):
        raise ValueError("`hessmat` must be a 4x4 matrix.")

    n_dat, d = dat_arr.shape

    hessmatinv = np.linalg.inv(d * hessmat_arr)

    scores = np.empty((3, n_dat, d), dtype=float)
    for j in range(d):
        scores[:, :, j] = score_standard_univ(
            dat_arr[:, j],
            theta=par_arr,
            temp_cov=temp_cov_arr,
            rel_par=False,
        )

    score_sums = np.sum(scores, axis=2)
    cov_score_sums = _var_pairwise(score_sums.T)

    bs = bmat(par_arr, temp_cov=temp_cov_arr)
    ts = tsigma_inv(par_arr, temp_cov=temp_cov_arr)

    summands = []
    for b, t in zip(bs, ts):
        aa = b @ t
        summands.append(aa @ cov_score_sums @ aa.T)

    summed = np.sum(summands, axis=0) / n_dat
    return (hessmatinv @ summed @ hessmatinv) / n_dat


def compute_ci_rl(
    rlhat: float,
    rl_var: float,
    level: float = 0.05,
) -> NDArray[np.float64]:
    """
    Compute a normal-approximation confidence interval for a return level.
    """
    from scipy.stats import norm

    quant_norm = norm.ppf(1.0 - level / 2.0)
    return np.array(
        [
            rlhat - quant_norm * np.sqrt(rl_var),
            rlhat + quant_norm * np.sqrt(rl_var),
        ],
        dtype=float,
    )


def bmat(par: ArrayLike, temp_cov: ArrayLike) -> List[NDArray[np.float64]]:
    """
    Compute the sequence of B_c(mu, sigma, alpha) matrices.
    """
    par_arr = np.asarray(par, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if par_arr.shape != (4,):
        raise ValueError("`par` must be a length-4 vector.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")

    mu = par_arr[0]
    sigma = par_arr[1]
    alpha = par_arr[3]

    expo = np.exp(alpha / mu * temp_cov_arr)

    b11 = (1.0 - alpha * temp_cov_arr / mu) * expo
    b12 = -sigma * alpha * temp_cov_arr / mu**2 * expo
    b13 = np.zeros_like(temp_cov_arr)

    b21 = np.zeros_like(temp_cov_arr)
    b22 = expo
    b23 = np.zeros_like(temp_cov_arr)

    b31 = np.zeros_like(temp_cov_arr)
    b32 = np.zeros_like(temp_cov_arr)
    b33 = np.ones_like(temp_cov_arr)

    b41 = temp_cov_arr * expo
    b42 = sigma * temp_cov_arr / mu * expo
    b43 = np.zeros_like(temp_cov_arr)

    return assemble_mat(
        b11, b12, b13,
        b21, b22, b23,
        b31, b32, b33,
        b41, b42, b43,
    )


def assemble_mat(
    b11: ArrayLike, b12: ArrayLike, b13: ArrayLike,
    b21: ArrayLike, b22: ArrayLike, b23: ArrayLike,
    b31: ArrayLike, b32: ArrayLike, b33: ArrayLike,
    b41: ArrayLike, b42: ArrayLike, b43: ArrayLike,
) -> List[NDArray[np.float64]]:
    """
    Assemble one 4x3 matrix per time point.
    """
    b11 = np.asarray(b11, dtype=float)
    b12 = np.asarray(b12, dtype=float)
    b13 = np.asarray(b13, dtype=float)
    b21 = np.asarray(b21, dtype=float)
    b22 = np.asarray(b22, dtype=float)
    b23 = np.asarray(b23, dtype=float)
    b31 = np.asarray(b31, dtype=float)
    b32 = np.asarray(b32, dtype=float)
    b33 = np.asarray(b33, dtype=float)
    b41 = np.asarray(b41, dtype=float)
    b42 = np.asarray(b42, dtype=float)
    b43 = np.asarray(b43, dtype=float)

    n = len(b11)
    mats: List[NDArray[np.float64]] = []

    for j in range(n):
        mats.append(
            np.array(
                [
                    [b11[j], b12[j], b13[j]],
                    [b21[j], b22[j], b23[j]],
                    [b31[j], b32[j], b33[j]],
                    [b41[j], b42[j], b43[j]],
                ],
                dtype=float,
            )
        )

    return mats


def tsigma_inv(par: ArrayLike, temp_cov: ArrayLike) -> List[NDArray[np.float64]]:
    """
    Compute T_sigma(c)^(-1) for each time point.
    """
    par_arr = np.asarray(par, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if par_arr.shape != (4,):
        raise ValueError("`par` must be a length-4 vector.")
    if temp_cov_arr.ndim != 1:
        raise ValueError("`temp_cov` must be one-dimensional.")

    mu = par_arr[0]
    sigma = par_arr[1]
    alpha = par_arr[3]

    sigmat = sigma * np.exp(alpha / mu * temp_cov_arr)
    return [np.diag([1.0 / s, 1.0 / s, 1.0]) for s in sigmat]


def _pairwise_cov(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Pairwise-complete covariance between columns of x and y.
    x: (n, p), y: (n, q)
    returns: (p, q)
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Inputs must be 2D.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("Inputs must have the same number of rows.")

    n, p = x.shape
    _, q = y.shape
    out = np.empty((p, q), dtype=float)

    for i in range(p):
        for j in range(q):
            xi = x[:, i]
            yj = y[:, j]
            mask = ~np.isnan(xi) & ~np.isnan(yj)

            if mask.sum() <= 1:
                out[i, j] = np.nan
            else:
                xi_m = xi[mask]
                yj_m = yj[mask]
                out[i, j] = np.cov(xi_m, yj_m, ddof=1)[0, 1]

    return out


def _var_pairwise(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Pairwise-complete covariance matrix of columns of x.
    x: (n, p)
    returns: (p, p)
    """
    return _pairwise_cov(x, x)
