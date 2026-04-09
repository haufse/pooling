from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

from .model import fit_spat_scalegev


def htheta(
    par_mat: ArrayLike,
    equal_distr: bool = True,
) -> NDArray[np.float64]:
    """
    Functionals h(theta) used to express homogeneity hypotheses.

    Parameters
    ----------
    par_mat
        Array of shape (4, d), one parameter vector per station.
    equal_distr
        If True, test equal distributions across stations.
        If False, test the local scaling hypothesis.

    Returns
    -------
    ndarray
        Vector of length 4*(d-1) for equal distribution,
        or 3*(d-1) for local scaling.
    """
    par_mat_arr = np.asarray(par_mat, dtype=float)

    if par_mat_arr.ndim != 2 or par_mat_arr.shape[0] != 4:
        raise ValueError("`par_mat` must have shape (4, d).")

    d = par_mat_arr.shape[1]
    if d < 2:
        raise ValueError("Dimension of parameter matrix must be at least 2.")

    if not equal_distr:
        par_mat_arr = np.vstack([
            par_mat_arr[0, :] / par_mat_arr[1, :],  # mu / sigma = delta
            par_mat_arr[2, :],                      # gamma
            par_mat_arr[3, :] / par_mat_arr[0, :],  # alpha / mu = eta
        ])

    return (
        par_mat_arr[:, : (d - 1)].T.reshape(-1)
        - par_mat_arr[:, 1:d].T.reshape(-1)
    ).astype(float)


def _grad_h_delta(par_vec: ArrayLike) -> NDArray[np.float64]:
    par_vec_arr = np.asarray(par_vec, dtype=float)
    return np.array(
        [1.0 / par_vec_arr[1], -par_vec_arr[0] / par_vec_arr[1] ** 2, 0.0, 0.0],
        dtype=float,
    )


def _grad_h_eta(par_vec: ArrayLike) -> NDArray[np.float64]:
    par_vec_arr = np.asarray(par_vec, dtype=float)
    return np.array(
        [-par_vec_arr[3] / par_vec_arr[0] ** 2, 0.0, 0.0, 1.0 / par_vec_arr[0]],
        dtype=float,
    )


def grad_h(
    par_mat: ArrayLike,
    equal_distr: bool = True,
) -> NDArray[np.float64]:
    """
    Gradient of h(theta) with respect to the stacked parameter vector.
    """
    par_mat_arr = np.asarray(par_mat, dtype=float)

    if par_mat_arr.ndim != 2 or par_mat_arr.shape[0] != 4:
        raise ValueError("`par_mat` must have shape (4, d).")

    d = par_mat_arr.shape[1]
    if d < 2:
        raise ValueError("Dimension of parameter matrix must be at least 2.")

    rows: list[np.ndarray] = []

    if not equal_distr:
        abl_delta = np.column_stack([_grad_h_delta(par_mat_arr[:, i]) for i in range(d)])
        abl_eta = np.column_stack([_grad_h_eta(par_mat_arr[:, i]) for i in range(d)])

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 4)] = abl_delta[:, i]
            row[(4 * (i + 1)):(4 * (i + 1) + 4)] = -abl_delta[:, i + 1]
            rows.append(row)

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 8)] = np.array([0, 0, 1, 0, 0, 0, -1, 0], dtype=float)
            rows.append(row)

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 4)] = abl_eta[:, i]
            row[(4 * (i + 1)):(4 * (i + 1) + 4)] = -abl_eta[:, i + 1]
            rows.append(row)

    else:
        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 8)] = np.array([1, 0, 0, 0, -1, 0, 0, 0], dtype=float)
            rows.append(row)

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 8)] = np.array([0, 1, 0, 0, 0, -1, 0, 0], dtype=float)
            rows.append(row)

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 8)] = np.array([0, 0, 1, 0, 0, 0, -1, 0], dtype=float)
            rows.append(row)

        for i in range(d - 1):
            row = np.zeros(4 * d, dtype=float)
            row[(4 * i):(4 * i + 8)] = np.array([0, 0, 0, 1, 0, 0, 0, -1], dtype=float)
            rows.append(row)

    return np.vstack(rows).astype(float)


def teststat(
    theta: ArrayLike,
    covmat: ArrayLike,
    H0: str = "ED",
    covmat_scaled: bool = True,
    n: Optional[int] = None,
) -> float:
    """
    Compute the Wald-type test statistic.

    Parameters
    ----------
    theta
        Parameter matrix of shape (4, d).
    covmat
        Estimated covariance matrix of the stacked parameter vector.
    H0
        "ED" for equal distribution, "LS" for local scaling.
    covmat_scaled
        Whether covmat is already scaled by record length.
    n
        Record length, required if covmat_scaled is False.

    Returns
    -------
    float
        Test statistic value, or np.nan if singular.
    """
    theta_arr = np.asarray(theta, dtype=float)

    if np.isnan(theta_arr).any():
        return float(np.nan)

    if (not covmat_scaled) and (n is None):
        raise ValueError("Please provide the record length.")

    equal_distr = H0 == "ED"

    hth = htheta(theta_arr, equal_distr=equal_distr)
    grh = grad_h(theta_arr, equal_distr=equal_distr)
    covmat_arr = np.asarray(covmat, dtype=float)

    scale_factor = 1.0 if covmat_scaled else float(n)

    try:
        middle = grh @ covmat_arr @ grh.T
        tn = scale_factor * float(hth @ np.linalg.solve(middle, hth))
    except np.linalg.LinAlgError:
        import warnings
        warnings.warn("Covariance matrix of h(theta) is singular.")
        return float(np.nan)

    return tn


def compute_teststat(
    data: ArrayLike,
    temp_cov: ArrayLike,
    H0: str = "ED",
    varmeth: str = "chain",
    start_vals: ArrayLike | None = None,
    maxiter: int = 300,
) -> dict[str, float]:
    """
    Compute observed test statistic and asymptotic chi-square p-value.

    Returns
    -------
    dict
        {"teststat": ..., "p": ...}
    """
    data_arr = np.asarray(data, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("Data must have dimension at least 2.")

    d = data_arr.shape[1]
    equal_distr = H0 == "ED"

    try:
        mlest = fit_spat_scalegev(
            data_arr,
            temp_cov,
            varmeth=varmeth,
            start_vals=start_vals,
            maxiter=maxiter,
        )
    except Exception:
        mlest = {"mle": np.nan, "cov.mat": np.nan}

    val = teststat(
        theta=mlest["mle"],
        covmat=mlest["cov.mat"],
        n=data_arr.shape[0],
        H0=H0,
        covmat_scaled=True,
    )

    dftest = 4 * (d - 1) if equal_distr else 3 * (d - 1)
    p = float(chi2.sf(val, df=dftest)) if not np.isnan(val) else float(np.nan)

    return {"teststat": float(val), "p": p}

def get_adj_pvals(
    tibres: ArrayLike | "pd.DataFrame",
    methods: list[str] | tuple[str, ...] | str = ("holm", "BY", "BH"),
    rejection: bool = False,
    level: float = 0.1,
):
    """
    Compute adjusted p-values from a bootstrap-result table or from a numeric vector.

    Parameters
    ----------
    tibres
        Either a DataFrame containing a `p_boot` column, or a numeric vector of p-values.
    methods
        Subset of {"holm", "BY", "BH"}.
    rejection
        Whether to append boolean rejection columns at the given level.
    level
        Rejection level used when `rejection=True`.

    Returns
    -------
    pandas.DataFrame
        Original table extended with adjusted p-value columns.
    """
    import pandas as pd

    if isinstance(methods, str):
        methods = [methods]

    if isinstance(tibres, pd.DataFrame):
        res = tibres.copy()
    else:
        p_boot = np.asarray(tibres, dtype=float)
        res = pd.DataFrame({"p_boot": p_boot})

    if "p_boot" not in res.columns:
        raise ValueError("Input DataFrame must contain a `p_boot` column.")

    pvals = np.asarray(res["p_boot"], dtype=float)

    if "holm" in methods:
        res["p_holm"] = _adjust_pvalues(pvals, method="holm")

    if "BY" in methods:
        res["p_by"] = _adjust_pvalues(pvals, method="BY")

    if "BH" in methods:
        res["p_bh"] = _adjust_pvalues(pvals, method="BH")

    if rejection:
        for col in [c for c in res.columns if c.startswith("p_")]:
            res[f"{col}_rej"] = res[col] <= level

    return res


def _adjust_pvalues(pvals: np.ndarray, method: str) -> np.ndarray:
    """
    R-like p.adjust implementations for holm, BH, BY.
    """
    p = np.asarray(pvals, dtype=float)
    n = p.size
    out = np.full(n, np.nan, dtype=float)

    valid = ~np.isnan(p)
    pv = p[valid]
    m = pv.size

    if m == 0:
        return out

    order = np.argsort(pv)
    ranked = pv[order]

    method_l = method.lower()

    if method_l == "holm":
        adj = np.empty(m, dtype=float)
        for i in range(m):
            adj[i] = min((m - i) * ranked[i], 1.0)
        adj = np.maximum.accumulate(adj)

    elif method_l == "bh":
        adj = np.empty(m, dtype=float)
        for i in range(m - 1, -1, -1):
            adj[i] = ranked[i] * m / (i + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        adj = np.minimum(adj, 1.0)

    elif method_l == "by":
        c_m = np.sum(1.0 / np.arange(1, m + 1))
        adj = np.empty(m, dtype=float)
        for i in range(m - 1, -1, -1):
            adj[i] = ranked[i] * m * c_m / (i + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        adj = np.minimum(adj, 1.0)

    else:
        raise ValueError("Unsupported method. Use 'holm', 'BH', or 'BY'.")

    tmp = np.empty(m, dtype=float)
    tmp[order] = adj
    out[valid] = tmp
    return out
