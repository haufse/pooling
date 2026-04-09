from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def gev2frech(
    x: ArrayLike,
    loc: ArrayLike,
    scale: ArrayLike,
    shape: float,
) -> NDArray[np.float64]:
    """
    Transform GEV-distributed values to unit Frechet scale.

    Parameters
    ----------
    x
        Observations.
    loc
        Location parameter(s).
    scale
        Scale parameter(s).
    shape
        GEV shape parameter.

    Returns
    -------
    numpy.ndarray
        Values on unit Frechet scale.
    """
    x_arr = np.asarray(x, dtype=float)
    loc_arr = np.asarray(loc, dtype=float)
    scale_arr = np.asarray(scale, dtype=float)

    if shape == 0:
        return np.exp((x_arr - loc_arr) / scale_arr)

    return np.maximum(1 + shape * (x_arr - loc_arr) / scale_arr, 0.0) ** (1 / shape)


def frech2gev(
    x: ArrayLike,
    loc: ArrayLike,
    scale: ArrayLike,
    shape: float,
) -> NDArray[np.float64]:
    """
    Transform unit Frechet values back to GEV scale.

    Parameters
    ----------
    x
        Unit Frechet values.
    loc
        Location parameter(s).
    scale
        Scale parameter(s).
    shape
        GEV shape parameter.

    Returns
    -------
    numpy.ndarray
        Values on GEV scale.
    """
    x_arr = np.asarray(x, dtype=float)
    loc_arr = np.asarray(loc, dtype=float)
    scale_arr = np.asarray(scale, dtype=float)

    if shape == 0:
        return scale_arr * np.log(np.maximum(x_arr, 0.0)) + loc_arr

    return loc_arr + scale_arr * (np.maximum(x_arr, 0.0) ** shape - 1) / shape
    
    
from numpy.typing import ArrayLike, NDArray




def as_1d_float(x: ArrayLike, name: str = "input") -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return arr


def as_2d_float(x: ArrayLike, name: str = "input") -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")
    return arr    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
