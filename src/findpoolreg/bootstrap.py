from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .helpers import frech2gev
from .model import fit_local_scaling_gev, fit_scalegev
from .teststat import compute_teststat
from .transform import spat_scalegev2frech


_ALLOWED_MS_MODELS = {"gauss", "brown", "powexp", "cauchy", "whitmat", "bessel"}


import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .helpers import frech2gev
from .model import fit_local_scaling_gev, fit_scalegev
from .teststat import compute_teststat, _adjust_pvalues
from .transform import spat_scalegev2frech


_ALLOWED_MS_MODELS = {"gauss", "brown", "powexp", "cauchy", "whitmat", "bessel"}


def generate_bootsamp_unitfrech(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    B: int = 500,
    sel_crit: str = "TIC",
    warn_msfit: bool = True,
    maxiter: int = 300,
    rscript_bin: str = "Rscript",
    bridge_script: str | Path | None = None,
) -> dict[str, Any]:
    """
    Generate bootstrap samples with dependence structure estimated via
    SpatialExtremes in R and unit Frechet margins computed in Python.
    """
    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)
    locations_arr = np.asarray(locations, dtype=float)

    if data_arr.ndim != 2:
        raise ValueError("`data` must be a 2D array.")
    if locations_arr.ndim != 2:
        raise ValueError("`locations` must be a 2D array.")
    if data_arr.shape[1] != locations_arr.shape[0]:
        raise ValueError("The dimensions of data and locations don't match.")
    if not set(ms_models).issubset(_ALLOWED_MS_MODELS):
        raise ValueError(
            "Only implemented for max-stable models in "
            "'gauss', 'brown', 'powexp', 'cauchy', 'whitmat', 'bessel'."
        )
    if sel_crit not in {"TIC", "AIC"}:
        raise ValueError("Selection criterion must be one of 'TIC', 'AIC'.")
    if shutil.which(rscript_bin) is None:
        raise RuntimeError(f"Could not find Rscript executable: {rscript_bin}")

    if bridge_script is None:
        bridge_script = Path(__file__).resolve().parents[2] / "r" / "fitmaxstab_bridge.R"
    bridge_script = Path(bridge_script)

    if not bridge_script.exists():
        raise RuntimeError(f"Bridge script not found: {bridge_script}")

    unitfrech = spat_scalegev2frech(
        data=data_arr,
        temp_cov=temp_cov_arr,
        maxiter=maxiter,
    )

    payload = {
        "data": unitfrech.tolist(),
        "locations": locations_arr.tolist(),
        "ms_models": list(ms_models),
        "B": int(B),
        "sel_crit": sel_crit,
        "warn_msfit": bool(warn_msfit),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / "input.json"
        output_path = tmpdir_path / "output.json"

        with input_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

        cmd = [rscript_bin, str(bridge_script), str(input_path), str(output_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)

        if proc.returncode != 0:
            raise RuntimeError(
                "R bridge failed.\n"
                f"stdout:\n{proc.stdout}\n\n"
                f"stderr:\n{proc.stderr}"
            )

        with output_path.open("r", encoding="utf-8") as f:
            out = json.load(f)

    x_star = [np.asarray(x, dtype=float) for x in out["X_star"]]
    return {
        "X_star": x_star,
        "covmod": out["covmod"],
        "parhat": out["parhat"],
    }


def bootstrap_scalegev(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    B: int = 300,
    H0: str = "ED",
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    sel_crit: str = "TIC",
    varmeth: str = "chain",
    maxiter: int = 300,
    rscript_bin: str = "Rscript",
    bridge_script: str | Path | None = None,
) -> pd.DataFrame:
    if H0 not in {"ED", "LS", "both"}:
        raise ValueError("H0 must be one of 'ED', 'LS' or 'both'.")

    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)
    d = data_arr.shape[1]

    boots = generate_bootsamp_unitfrech(
        data=data_arr,
        temp_cov=temp_cov_arr,
        locations=locations,
        ms_models=ms_models,
        B=B,
        sel_crit=sel_crit,
        maxiter=maxiter,
        rscript_bin=rscript_bin,
        bridge_script=bridge_script,
    )
    covmod = boots["covmod"]
    parhat_ms = boots["parhat"]
    x_star = boots["X_star"]

    outputs: list[pd.DataFrame] = []

    if H0 in {"LS", "both"}:
        pars_h0_hom = fit_local_scaling_gev(
            data=data_arr,
            temp_cov=temp_cov_arr,
            method="BFGS",
            maxiter=maxiter,
            returnRatios=False,
            start_vals=None,
        )["mle"]

        x_star_if = []
        for x in x_star:
            xx = np.asarray(x, dtype=float).copy()
            for i in range(d):
                expo = np.exp(pars_h0_hom[3, i] / pars_h0_hom[0, i] * temp_cov_arr)
                loc = pars_h0_hom[0, i] * expo
                scale = pars_h0_hom[1, i] * expo
                xx[:, i] = frech2gev(xx[:, i], loc=loc, scale=scale, shape=pars_h0_hom[2, i])
            x_star_if.append(xx)

        results_sim_if = pd.DataFrame(
            [
                compute_teststat(x, temp_cov=temp_cov_arr, H0="LS", varmeth=varmeth, maxiter=maxiter)
                for x in x_star_if
            ]
        )

        results_if = compute_teststat(
            data=data_arr,
            temp_cov=temp_cov_arr,
            H0="LS",
            varmeth=varmeth,
            maxiter=maxiter,
        )

        tmp_if = pd.Series([results_if["p"], *results_sim_if["p"].tolist()]).rank(method="average")
        p_corr_if = float(tmp_if.iloc[0] / len(tmp_if))

        outputs.append(
            pd.DataFrame([results_if]).assign(
                p_boot=p_corr_if,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                boot_teststat=[results_sim_if],
                par_h0=[pars_h0_hom],
                H0="LS",
            )
        )

    if H0 in {"ED", "both"}:
        pars_h0_ed = fit_scalegev(
            data=data_arr,
            temp_cov=temp_cov_arr,
            hessian=False,
            maxiter=maxiter,
        )["mle"]

        expo = np.exp(pars_h0_ed[3] / pars_h0_ed[0] * temp_cov_arr)
        loc = pars_h0_ed[0] * expo
        scale = pars_h0_ed[1] * expo

        x_star_ed = []
        for x in x_star:
            xx = np.asarray(x, dtype=float).copy()
            for i in range(d):
                xx[:, i] = frech2gev(xx[:, i], loc=loc, scale=scale, shape=pars_h0_ed[2])
            x_star_ed.append(xx)

        results_sim_ed = pd.DataFrame(
            [
                compute_teststat(x, temp_cov=temp_cov_arr, H0="ED", varmeth=varmeth, maxiter=maxiter)
                for x in x_star_ed
            ]
        )

        results_ed = compute_teststat(
            data=data_arr,
            temp_cov=temp_cov_arr,
            H0="ED",
            varmeth=varmeth,
            maxiter=maxiter,
        )

        tmp_ed = pd.Series([results_ed["p"], *results_sim_ed["p"].tolist()]).rank(method="average")
        p_corr_ed = float(tmp_ed.iloc[0] / len(tmp_ed))

        outputs.append(
            pd.DataFrame([results_ed]).assign(
                p_boot=p_corr_ed,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                boot_teststat=[results_sim_ed],
                par_h0=[pars_h0_ed],
                H0="ED",
            )
        )

    return pd.concat(outputs, ignore_index=True)


def bootstrap_subsets_ms(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    B: int = 300,
    H0: str = "ED",
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    sel_crit: str = "TIC",
    varmeth: str = "chain",
    subsets: Sequence[Sequence[Any]] | None = None,
    return_boots: bool = False,
    adj_pvals: bool = False,
    adj_method: str = "BH",
    set_start_vals: bool = False,
    maxiter: int = 300,
    rscript_bin: str = "Rscript",
    bridge_script: str | Path | None = None,
) -> pd.DataFrame:
    if H0 not in {"ED", "LS", "both"}:
        raise ValueError("H0 must be one of 'ED', 'LS' or 'both'.")
    if subsets is None:
        raise ValueError("Please provide the subsets on which to perform the test.")

    data_df = pd.DataFrame(data).copy()
    temp_cov_arr = np.asarray(temp_cov, dtype=float)

    d = data_df.shape[1]
    if data_df.columns.isnull().any():
        data_df.columns = list(range(1, d + 1))
    
    if isinstance(data, pd.DataFrame):
        if data_df.columns.isnull().any():
            data_df.columns = list(range(1, d + 1))
    else:
        data_df.columns = list(range(1, d + 1))

    boots = generate_bootsamp_unitfrech(
        data=data_df.to_numpy(dtype=float),
        temp_cov=temp_cov_arr,
        locations=locations,
        ms_models=ms_models,
        B=B,
        sel_crit=sel_crit,
        maxiter=maxiter,
        rscript_bin=rscript_bin,
        bridge_script=bridge_script,
    )
    covmod = boots["covmod"]
    parhat_ms = boots["parhat"]
    x_star = boots["X_star"]

    rows: list[pd.DataFrame] = []

    if H0 == "ED":
        for sbst in subsets:
            j_cols = list(sbst)
            n_jcols = len(j_cols)
            cols_tmp = data_df.columns.isin(j_cols)
            data_j = data_df.loc[:, cols_tmp].to_numpy(dtype=float)

            pars_h0_ed = fit_scalegev(data=data_j, temp_cov=temp_cov_arr, maxiter=maxiter)["mle"]

            expo = np.exp(pars_h0_ed[3] / pars_h0_ed[0] * temp_cov_arr)
            loc = pars_h0_ed[0] * expo
            scale = pars_h0_ed[1] * expo

            x_star_ed = []
            for x in x_star:
                xx = np.asarray(x[:, cols_tmp], dtype=float).copy()
                for i in range(n_jcols):
                    xx[:, i] = frech2gev(xx[:, i], loc=loc, scale=scale, shape=pars_h0_ed[2])
                x_star_ed.append(xx)

            start_vals_ed = None
            if set_start_vals:
                start_vals_ed = np.column_stack([pars_h0_ed] * n_jcols)

            results_sim_ed = pd.DataFrame(
                [
                    compute_teststat(
                        x,
                        temp_cov=temp_cov_arr,
                        H0="ED",
                        varmeth=varmeth,
                        start_vals=start_vals_ed,
                        maxiter=maxiter,
                    )
                    for x in x_star_ed
                ]
            )

            results_ed = compute_teststat(
                data=data_j,
                temp_cov=temp_cov_arr,
                H0="ED",
                varmeth=varmeth,
                maxiter=maxiter,
            )

            tmp_ed = pd.Series([results_ed["p"], *results_sim_ed["p"].tolist()]).rank(method="average")
            p_corr_ed = float((tmp_ed.iloc[0] - 1) / len(tmp_ed))

            row = pd.DataFrame([results_ed]).assign(
                p_boot=p_corr_ed,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                par_h0=[pars_h0_ed],
                H0="ED",
                sbst=[pd.DataFrame([list(sbst)])],
            )
            if return_boots:
                row["boot_teststat"] = [results_sim_ed]
            rows.append(row)

    if H0 == "LS":
        for sbst in subsets:
            j_cols = list(sbst)
            n_jcols = len(j_cols)
            cols_tmp = data_df.columns.isin(j_cols)
            data_j = data_df.loc[:, cols_tmp].to_numpy(dtype=float)

            pars_h0_hom = fit_local_scaling_gev(
                data=data_j,
                temp_cov=temp_cov_arr,
                method="BFGS",
                maxiter=maxiter,
                returnRatios=False,
                start_vals=None,
            )["mle"]

            x_star_if = []
            for x in x_star:
                xx = np.asarray(x[:, cols_tmp], dtype=float).copy()
                for i in range(n_jcols):
                    expo = np.exp(pars_h0_hom[3, i] / pars_h0_hom[0, i] * temp_cov_arr)
                    loc = pars_h0_hom[0, i] * expo
                    scale = pars_h0_hom[1, i] * expo
                    xx[:, i] = frech2gev(
                        xx[:, i],
                        loc=loc,
                        scale=scale,
                        shape=pars_h0_hom[2, i],
                    )
                x_star_if.append(xx)

            results_sim_if = pd.DataFrame(
                [
                    compute_teststat(
                        x,
                        temp_cov=temp_cov_arr,
                        H0="LS",
                        varmeth=varmeth,
                        start_vals=None,
                        maxiter=maxiter,
                    )
                    for x in x_star_if
                ]
            )

            results_if = compute_teststat(
                data=data_j,
                temp_cov=temp_cov_arr,
                H0="LS",
                varmeth=varmeth,
                maxiter=maxiter,
            )

            tmp_if = pd.Series([results_if["p"], *results_sim_if["p"].tolist()]).rank(method="average")
            p_corr_if = float((tmp_if.iloc[0] - 1) / len(tmp_if))

            row = pd.DataFrame([results_if]).assign(
                p_boot=p_corr_if,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                par_h0=[pars_h0_hom],
                H0="LS",
                sbst=[pd.DataFrame([list(sbst)])],
            )
            if return_boots:
                row["boot_teststat"] = [results_sim_if]
            rows.append(row)

    res = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    if adj_pvals and not res.empty:
        res["adj_p"] = _adjust_pvalues(np.asarray(res["p_boot"], dtype=float), method=adj_method)

    if subsets and all(len(s) == 2 for s in subsets) and "sbst" in res.columns:
        pair_df = pd.DataFrame(
            [list(np.ravel(x.values)) for x in res["sbst"]],
            columns=["X1", "X2"],
        )
        res = pd.concat([res.drop(columns=["sbst"]), pair_df], axis=1)

    return res


def bootstrap_pairs_biv(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    B: int = 300,
    H0: str = "ED",
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    sel_crit: str = "TIC",
    varmeth: str = "chain",
    return_boots: bool = False,
    adj_pvals: bool = False,
    adj_method: str = "BH",
    set_start_vals: bool = False,
    maxiter: int = 300,
    rscript_bin: str = "Rscript",
    bridge_script: str | Path | None = None,
) -> pd.DataFrame:
    data_df = pd.DataFrame(data).copy()
    if isinstance(data, pd.DataFrame):
        if data_df.columns.isnull().any():
            data_df.columns = list(range(1, data_df.shape[1] + 1))
        else:
            data_df.columns = list(range(1, data_df.shape[1] + 1))

    cols = list(data_df.columns)
    
    subsets = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]

    return bootstrap_subsets_ms(
        data=data_df,
        temp_cov=temp_cov,
        locations=locations,
        B=B,
        H0=H0,
        ms_models=ms_models,
        sel_crit=sel_crit,
        varmeth=varmeth,
        subsets=subsets,
        return_boots=return_boots,
        adj_pvals=adj_pvals,
        adj_method=adj_method,
        set_start_vals=set_start_vals,
        maxiter=maxiter,
        rscript_bin=rscript_bin,
        bridge_script=bridge_script,
    )


def bootstrap_scalegev(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    B: int = 300,
    H0: str = "ED",
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    sel_crit: str = "TIC",
    varmeth: str = "chain",
    maxiter: int = 300,
) -> pd.DataFrame:
    """
    Bootstrap p-values for the test statistic.
    """
    if H0 not in {"ED", "LS", "both"}:
        raise ValueError("H0 must be one of 'ED', 'LS' or 'both'.")

    data_arr = np.asarray(data, dtype=float)
    temp_cov_arr = np.asarray(temp_cov, dtype=float)
    d = data_arr.shape[1]

    boots = generate_bootsamp_unitfrech(
        data=data_arr,
        temp_cov=temp_cov_arr,
        locations=locations,
        ms_models=ms_models,
        B=B,
        sel_crit=sel_crit,
        maxiter=maxiter,
    )
    covmod = boots["covmod"]
    parhat_ms = boots["parhat"]
    x_star = boots["X_star"]

    outputs: list[pd.DataFrame] = []

    if H0 in {"LS", "both"}:
        pars_h0_hom = fit_local_scaling_gev(
            data=data_arr,
            temp_cov=temp_cov_arr,
            method="BFGS",
            maxiter=maxiter,
            returnRatios=False,
            start_vals=None,
        )["mle"]

        x_star_if = []
        for x in x_star:
            xx = np.asarray(x, dtype=float).copy()
            for i in range(d):
                expo = np.exp(pars_h0_hom[3, i] / pars_h0_hom[0, i] * temp_cov_arr)
                loc = pars_h0_hom[0, i] * expo
                scale = pars_h0_hom[1, i] * expo
                xx[:, i] = frech2gev(
                    xx[:, i],
                    loc=loc,
                    scale=scale,
                    shape=pars_h0_hom[2, i],
                )
            x_star_if.append(xx)

        results_sim_if = pd.DataFrame(
            [
                compute_teststat(
                    x,
                    temp_cov=temp_cov_arr,
                    H0="LS",
                    varmeth=varmeth,
                    maxiter=maxiter,
                )
                for x in x_star_if
            ]
        )

        results_if = compute_teststat(
            data=data_arr,
            temp_cov=temp_cov_arr,
            H0="LS",
            varmeth=varmeth,
            maxiter=maxiter,
        )

        tmp_if = pd.Series([results_if["p"], *results_sim_if["p"].tolist()]).rank(method="average")
        p_corr_if = float(tmp_if.iloc[0] / len(tmp_if))

        outputs.append(
            pd.DataFrame([results_if]).assign(
                p_boot=p_corr_if,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                boot_teststat=[results_sim_if],
                par_h0=[pars_h0_hom],
                H0="LS",
            )
        )

    if H0 in {"ED", "both"}:
        pars_h0_ed = fit_scalegev(
            data=data_arr,
            temp_cov=temp_cov_arr,
            hessian=False,
            maxiter=maxiter,
        )["mle"]

        expo = np.exp(pars_h0_ed[3] / pars_h0_ed[0] * temp_cov_arr)
        loc = pars_h0_ed[0] * expo
        scale = pars_h0_ed[1] * expo

        x_star_ed = []
        for x in x_star:
            xx = np.asarray(x, dtype=float).copy()
            for i in range(d):
                xx[:, i] = frech2gev(
                    xx[:, i],
                    loc=loc,
                    scale=scale,
                    shape=pars_h0_ed[2],
                )
            x_star_ed.append(xx)

        results_sim_ed = pd.DataFrame(
            [
                compute_teststat(
                    x,
                    temp_cov=temp_cov_arr,
                    H0="ED",
                    varmeth=varmeth,
                    maxiter=maxiter,
                )
                for x in x_star_ed
            ]
        )

        results_ed = compute_teststat(
            data=data_arr,
            temp_cov=temp_cov_arr,
            H0="ED",
            varmeth=varmeth,
            maxiter=maxiter,
        )

        tmp_ed = pd.Series([results_ed["p"], *results_sim_ed["p"].tolist()]).rank(method="average")
        p_corr_ed = float(tmp_ed.iloc[0] / len(tmp_ed))

        outputs.append(
            pd.DataFrame([results_ed]).assign(
                p_boot=p_corr_ed,
                bootstrap_B=B,
                Model_Sel=covmod,
                ms_pars=[parhat_ms],
                boot_teststat=[results_sim_ed],
                par_h0=[pars_h0_ed],
                H0="ED",
            )
        )

    return pd.concat(outputs, ignore_index=True)




def bootstrap_pairs_biv(
    data: ArrayLike,
    temp_cov: ArrayLike,
    locations: ArrayLike,
    B: int = 300,
    H0: str = "ED",
    ms_models: Sequence[str] = ("powexp", "gauss", "brown"),
    sel_crit: str = "TIC",
    varmeth: str = "chain",
    return_boots: bool = False,
    adj_pvals: bool = False,
    adj_method: str = "BH",
    set_start_vals: bool = False,
    maxiter: int = 300,
) -> pd.DataFrame:
    """
    Convenience wrapper to test all pairs of columns.
    """
    data_df = pd.DataFrame(data)
    cols = list(data_df.columns if data_df.columns.notna().all() else range(1, data_df.shape[1] + 1))
    subsets = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]

    return bootstrap_subsets_ms(
        data=data_df,
        temp_cov=temp_cov,
        locations=locations,
        B=B,
        H0=H0,
        ms_models=ms_models,
        sel_crit=sel_crit,
        varmeth=varmeth,
        subsets=subsets,
        return_boots=return_boots,
        adj_pvals=adj_pvals,
        adj_method=adj_method,
        set_start_vals=set_start_vals,
        maxiter=maxiter,
    )
