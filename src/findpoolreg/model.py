from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.stats import genextreme

from .loglik import grad_ll_scalegev, nll_scalegev, nll_scalegev_hom


def _fgev_start_values(data: np.ndarray) -> np.ndarray:
    clean = np.asarray(data, dtype=float).reshape(-1)
    clean = clean[~np.isnan(clean)]
    if clean.size == 0:
        raise ValueError("Cannot estimate start values from all-NaN data.")

    c, loc, scale = genextreme.fit(clean)
    xi = -float(c)
    return np.array([loc, scale, xi], dtype=float)


def fit_scalegev(
    data: ArrayLike,
    temp_cov: ArrayLike,
    method: str = "BFGS",
    maxiter: int = 300,
    hessian: bool = True,
    printStartVals: bool = False,
    start_val: Optional[ArrayLike] = None,
) -> dict[str, Any]:
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float).reshape(-1)

    if data_arr.ndim == 1:
        data_vec = data_arr.reshape(-1)
        if data_vec.shape[0] != temp_cov_arr.shape[0]:
            raise ValueError("`data` and `temp_cov` must have the same length.")
    elif data_arr.ndim == 2:
        n_dat, d_dat = data_arr.shape
        if temp_cov_arr.shape[0] != n_dat:
            raise ValueError(
                "For matrix input, `temp_cov` must have length equal to number of rows of `data`."
            )
        data_vec = np.asarray(data_arr, dtype=float).reshape(-1, order="F")
        temp_cov_arr = np.tile(temp_cov_arr, d_dat)
    else:
        raise ValueError("`data` must be a vector or a 2D matrix.")

    data_vec = np.asarray(data_vec, dtype=float).reshape(-1)

    if start_val is None:
        start_st = _fgev_start_values(data_vec)
        start_val_arr = np.array([start_st[0], start_st[1], start_st[2], 0.0], dtype=float)
    else:
        start_val_arr = np.asarray(start_val, dtype=float).reshape(-1)

    if start_val_arr.shape != (4,):
        raise ValueError("`start_val` must be a length-4 vector.")

    if printStartVals:
        print(start_val_arr)

    result = minimize(
        fun=nll_scalegev,
        x0=start_val_arr,
        args=(data_vec, temp_cov_arr),
        method=method,
        options={"maxiter": maxiter},
    )

    if not result.success:
        print("Optimization (GEV) might not have succeeded.")

    out = {
        "mle": np.asarray(result.x, dtype=float),
        "nll": float(result.fun),
        "conv": 0 if result.success else 1,
    }

    if hessian:
        hess = getattr(result, "hess_inv", None)
        if hess is None:
            out["hessian"] = None
        elif hasattr(hess, "todense"):
            out["hessian"] = np.asarray(hess.todense(), dtype=float)
        else:
            out["hessian"] = np.asarray(hess, dtype=float)

    return out


def fit_spat_scalegev(
    data: ArrayLike,
    temp_cov: ArrayLike,
    method: str = "BFGS",
    maxiter: int = 300,
    varmeth: str = "chain",
    start_vals: Optional[ArrayLike] = None,
) -> dict[str, Any]:
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("`data` must be a 2D array.")

    n_dat, d = data_arr.shape

    if varmeth == "basic":
        ml_est = np.empty((4, d), dtype=float)
        yfish = np.empty((4 * d, n_dat), dtype=float)

        for m in range(d):
            estim = fit_scalegev(
                data_arr[:, m],
                temp_cov=temp_cov_arr,
                method=method,
                maxiter=maxiter,
                hessian=True,
            )
            ml_est[:, m] = estim["mle"]

            score_m = grad_ll_scalegev(
                data_arr[:, m],
                params=ml_est[:, m],
                temp_cov=temp_cov_arr,
            ).T

            fishest = estim["hessian"]
            if fishest is None:
                raise ValueError("Hessian is required for varmeth='basic'.")

            fishestinv = np.linalg.inv(fishest)
            yfish[(4 * m):(4 * m + 4), :] = fishestinv @ score_m.T

        cov_mat = np.cov(yfish.T, rowvar=False) / n_dat
        return {"mle": ml_est, "cov.mat": cov_mat}

    if varmeth == "chain":
        from .covariance import compute_sigmajk, estimate_gammas

        ml_est = np.empty((4, d), dtype=float)
        jinvs: list[np.ndarray] = []

        start_vals_arr = None if start_vals is None else np.asarray(start_vals, dtype=float)

        for m in range(d):
            estim = fit_scalegev(
                data_arr[:, m],
                temp_cov=temp_cov_arr,
                method=method,
                maxiter=maxiter,
                hessian=True,
                start_val=None if start_vals_arr is None else start_vals_arr[:, m],
            )

            hess = estim["hessian"]
            if hess is None:
                raise ValueError("Hessian is required for varmeth='chain'.")

            jinvs.append(np.linalg.inv(hess))
            ml_est[:, m] = estim["mle"]

        gammas = estimate_gammas(
            data=data_arr,
            parmat=ml_est,
            temp_cov=temp_cov_arr,
            rel_par=False,
        )

        sigma = np.empty((4 * d, 4 * d), dtype=float)

        for j in range(d):
            for k in range(j, d):
                block = compute_sigmajk(
                    par_j=ml_est[:, j],
                    par_k=ml_est[:, k],
                    Gammajk=gammas[(3 * j):(3 * (j + 1)), (3 * k):(3 * (k + 1))],
                    temp_cov=temp_cov_arr,
                    Jinv_j=jinvs[j],
                    Jinv_k=jinvs[k],
                )
                sigma[(4 * j):(4 * (j + 1)), (4 * k):(4 * (k + 1))] = block
                sigma[(4 * k):(4 * (k + 1)), (4 * j):(4 * (j + 1))] = block.T

        sigma = sigma / n_dat
        return {"mle": ml_est, "cov.mat": sigma}

    raise ValueError("`varmeth` must be either 'basic' or 'chain'.")


def fit_local_scaling_gev(
    data: ArrayLike,
    temp_cov: ArrayLike,
    method: str = "BFGS",
    maxiter: int = 300,
    returnRatios: bool = True,
    start_vals: Optional[ArrayLike] = None,
) -> dict[str, Any]:
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("`data` must be a 2D array.")

    _, d = data_arr.shape

    start_st = fit_scalegev(data_arr, temp_cov=temp_cov_arr, hessian=False)["mle"]
    start_vals_arr = np.concatenate(
        [
            np.repeat(start_st[0], d),
            np.array([start_st[0] / start_st[1], start_st[2], start_st[3] / start_st[0]], dtype=float),
        ]
    )

    result = minimize(
        fun=nll_scalegev_hom,
        x0=start_vals_arr,
        args=(data_arr, temp_cov_arr),
        method=method,
        options={"maxiter": maxiter},
    )

    if not result.success:
        print("Optimization didn't succeed.")

    mlpar = np.asarray(result.x, dtype=float)

    if returnRatios:
        mle = np.vstack(
            [
                mlpar[:d],
                np.repeat(mlpar[d], d),
                np.repeat(mlpar[d + 1], d),
                np.repeat(mlpar[d + 2], d),
            ]
        )
    else:
        mle = np.vstack(
            [
                mlpar[:d],
                mlpar[:d] / np.repeat(mlpar[d], d),
                np.repeat(mlpar[d + 1], d),
                np.repeat(mlpar[d + 2], d) * mlpar[:d],
            ]
        )

    return {
        "mle": mle,
        "nll": float(result.fun),
        "conv": 0 if result.success else 1,
    }
