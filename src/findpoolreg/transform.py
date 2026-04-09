from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import fit_scalegev
from .helpers import gev2frech


def scalegev2frech(
    data: ArrayLike,
    temp_cov: ArrayLike,
    par: Optional[ArrayLike] = None,
    maxiter: int = 300,
) -> NDArray[np.float64]:
    """
    Transform univariate scale-GEV margins to unit Frechet margins.

    Parameters
    ----------
    data
        One-dimensional array of observations.
    temp_cov
        One-dimensional temporal covariate array with the same length as `data`.
    par
        Either None or a length-4 parameter vector containing
        [location, scale, shape, trend].
        If None, parameters are estimated by maximum likelihood.
    maxiter
        Maximum number of iterations for optimization when `par` is None.

    Returns
    -------
    numpy.ndarray
        Transformed data with unit Frechet margins.
    """
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 1:
        raise ValueError("Data must be univariate. Use spat_scalegev2frech() instead.")

    if data_arr.shape[0] != temp_cov_arr.shape[0]:
        raise ValueError("Data and temporal covariate must have same length.")

    if par is None:
        fit_result = fit_scalegev(
            data_arr,
            temp_cov=temp_cov_arr,
            hessian=False,
            maxiter=maxiter,
        )
        par_arr = np.asarray(fit_result["mle"], dtype=float)
    else:
        par_arr = np.asarray(par, dtype=float)

    if par_arr.shape != (4,):
        raise ValueError("`par` must be a length-4 vector: [location, scale, shape, trend].")

    loc = par_arr[0] * np.exp(par_arr[3] * temp_cov_arr / par_arr[0])
    scale = par_arr[1] * np.exp(par_arr[3] * temp_cov_arr / par_arr[0])

    unitfrech = gev2frech(
        data_arr,
        loc=loc,
        scale=scale,
        shape=par_arr[2],
    )
    return np.asarray(unitfrech, dtype=float)


def spat_scalegev2frech(
    data: ArrayLike,
    temp_cov: ArrayLike,
    par: Optional[ArrayLike] = None,
    maxiter: int = 300,
) -> NDArray[np.float64]:
    """
    Transform multivariate scale-GEV margins to unit Frechet margins columnwise.

    Parameters
    ----------
    data
        Two-dimensional array of observations. Each column corresponds to one station.
    temp_cov
        One-dimensional temporal covariate array with the same length as the number
        of rows of `data`.
    par
        Either None or a (4, n_stations) parameter matrix. Column i contains
        [location, scale, shape, trend] for station i.
        If None, parameters are estimated separately for each column.
    maxiter
        Maximum number of iterations for optimization when `par` is None.

    Returns
    -------
    numpy.ndarray
        Transformed matrix with the same shape as `data`.
    """
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError(
            "Dimension of data must be at least 2. Use scalegev2frech() instead."
        )

    if data_arr.shape[0] != temp_cov_arr.shape[0]:
        raise ValueError("Data and temporal covariate must have same length.")

    n_stations = data_arr.shape[1]
    out = data_arr.copy()

    if par is not None:
        par_arr = np.asarray(par, dtype=float)
        if par_arr.shape != (4, n_stations):
            raise ValueError(
                "`par` must have shape (4, n_stations), one parameter vector per column."
            )
    else:
        par_arr = None

    for i in range(n_stations):
        out[:, i] = scalegev2frech(
            data=out[:, i],
            temp_cov=temp_cov_arr,
            par=None if par_arr is None else par_arr[:, i],
            maxiter=maxiter,
        )

    return out
