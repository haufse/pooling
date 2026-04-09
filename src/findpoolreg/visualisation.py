from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import folium
from branca.colormap import LinearColormap

from .teststat import get_adj_pvals


def visualise_test_res(
    coord_grid: pd.DataFrame,
    testres: pd.DataFrame,
    method: str = "holm",
    plot_type: str = "pvals",
    level: float = 0.1,
    bins: Sequence[float] = (0.0, 0.05, 0.075, 0.1, 1.0),
    loi: Sequence[Any] | None = None,
    stationData: bool = False,
    **kwargs: Any,
) -> folium.Map:
    """
    Visualise bootstrap test results for pairwise testing.

    Parameters
    ----------
    coord_grid
        Grid/station coordinates and region/station labels.
    testres
        Result of bootstrap testing.
    method
        P-value adjustment method: 'holm', 'BY', 'BH', or 'IM'.
    plot_type
        Either 'rejection' or 'pvals'.
    level
        Test level for rejection plots.
    bins
        P-value bins for shading.
    loi
        Location(s) of interest.
    stationData
        Whether this is station data instead of gridded data.
    kwargs
        Extra options. Supported here:
        - position: legend position (accepted but only partly used)
        - width
        - height

    Returns
    -------
    folium.Map
    """
    add_args = dict(kwargs)
    position = add_args.get("position", "bottomleft")
    width = add_args.get("width", 800)
    height = add_args.get("height", 400)

    coord_grid = coord_grid.copy()
    testres = testres.copy()

    d_loi = 1 if loi is None else len(loi)

    if method == "IM":
        method = "boot"

    if not stationData:
        if "meanlon" not in coord_grid.columns:
            coord_grid["meanlon"] = (coord_grid["from_lon"] + coord_grid["to_lon"]) / 2.0
            coord_grid["meanlat"] = (coord_grid["from_lat"] + coord_grid["to_lat"]) / 2.0

        testres = get_adj_pvals(testres, methods=method, rejection=False)

        if "sbst" in testres.columns:
            testres = _unnest_subset_column(testres, "sbst")

        region_col = f"X{d_loi + 1}"
        if region_col in testres.columns:
            testres = testres.rename(columns={region_col: "Region"})

        if "Region" in testres.columns and testres["Region"].dtype == object:
            coord_grid["Region"] = coord_grid["Region"].astype(str)

        pcol = _find_adjusted_pval_column(testres, method)
        testres = testres.rename(columns={pcol: "padj"})
        testres["fillop"] = np.where(testres["padj"] <= 0.1, 0.7, 0.5)

        bb = coord_grid.merge(testres, on="Region", how="left")
        fmap = _make_base_map(bb, width=width, height=height)

        if plot_type == "rejection":
            bb["reject"] = bb["padj"] <= level
            bb["rejCol"] = np.where(bb["reject"], "red", "blue")
            _add_grid_rejection_layer(fmap, bb)
        elif plot_type == "pvals":
            _add_grid_pval_layer(fmap, bb, bins=bins, position=position)
        else:
            raise ValueError("`plot_type` must be either 'rejection' or 'pvals'.")

        _add_grid_labels(fmap, bb)

    else:
        testres = get_adj_pvals(testres, methods=method, rejection=False)

        if "sbst" in testres.columns:
            testres = _unnest_subset_column(testres, "sbst")

        station_col = f"X{d_loi + 1}"
        if station_col in testres.columns:
            testres = testres.rename(columns={station_col: "Station"})

        if "Station" in testres.columns and testres["Station"].dtype == object:
            coord_grid["Station"] = coord_grid["Station"].astype(str)

        pcol = _find_adjusted_pval_column(testres, method)
        testres = testres.rename(columns={pcol: "padj"})
        testres["fillop"] = 0.7

        bb = coord_grid.merge(testres, on="Station", how="left")
        fmap = _make_base_map(bb, width=width, height=height)

        if plot_type == "rejection":
            bb["reject"] = bb["padj"] <= level
            bb["rejCol"] = np.where(bb["reject"], "red", "blue")
            _add_station_rejection_layer(fmap, bb)
        elif plot_type == "pvals":
            _add_station_pval_layer(fmap, bb, bins=bins, position=position)
        else:
            raise ValueError("`plot_type` must be either 'rejection' or 'pvals'.")

        _add_station_labels(fmap, bb)

    return fmap


def _make_base_map(df: pd.DataFrame, width: int = 800, height: int = 400) -> folium.Map:
    if {"meanlat", "meanlon"}.issubset(df.columns):
        center_lat = float(df["meanlat"].dropna().mean())
        center_lon = float(df["meanlon"].dropna().mean())
    elif {"lat", "lon"}.issubset(df.columns):
        center_lat = float(df["lat"].dropna().mean())
        center_lon = float(df["lon"].dropna().mean())
    else:
        center_lat = 0.0
        center_lon = 0.0

    return folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        width=width,
        height=height,
        tiles="OpenStreetMap",
    )


def _add_grid_rejection_layer(fmap: folium.Map, df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        if pd.isna(row.get("from_lon")) or pd.isna(row.get("padj")):
            continue

        color = row["rejCol"]
        folium.Rectangle(
            bounds=[
                [row["from_lat"], row["from_lon"]],
                [row["to_lat"], row["to_lon"]],
            ],
            color="blue",
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
        ).add_to(fmap)

        folium.CircleMarker(
            location=[row["meanlat"], row["meanlon"]],
            radius=3,
            color="blue",
            fill=True,
            fill_color="blue",
            fill_opacity=1.0,
        ).add_to(fmap)


def _add_grid_pval_layer(
    fmap: folium.Map,
    df: pd.DataFrame,
    bins: Sequence[float],
    position: str = "bottomleft",
) -> None:
    colormap = _make_step_colormap(bins)

    for _, row in df.iterrows():
        if pd.isna(row.get("from_lon")):
            continue

        color = "transparent" if pd.isna(row.get("padj")) else colormap(row["padj"])
        fill_opacity = 0.0 if pd.isna(row.get("padj")) else float(row["fillop"])

        folium.Rectangle(
            bounds=[
                [row["from_lat"], row["from_lon"]],
                [row["to_lat"], row["to_lon"]],
            ],
            color="blue",
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=fill_opacity,
        ).add_to(fmap)

        folium.CircleMarker(
            location=[row["meanlat"], row["meanlon"]],
            radius=3,
            color="blue",
            fill=True,
            fill_color="blue",
            fill_opacity=1.0,
        ).add_to(fmap)

    colormap.caption = "(adjusted) p value"
    colormap.add_to(fmap)


def _add_station_rejection_layer(fmap: folium.Map, df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        if pd.isna(row.get("lon")) or pd.isna(row.get("padj")):
            continue

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=12,
            color=row["rejCol"],
            fill=True,
            fill_color=row["rejCol"],
            fill_opacity=1.0,
            opacity=0.5,
            weight=6,
        ).add_to(fmap)


def _add_station_pval_layer(
    fmap: folium.Map,
    df: pd.DataFrame,
    bins: Sequence[float],
    position: str = "bottomleft",
) -> None:
    colormap = _make_step_colormap(bins)

    for _, row in df.iterrows():
        if pd.isna(row.get("lon")):
            continue

        color = "transparent" if pd.isna(row.get("padj")) else colormap(row["padj"])
        opacity = 0.0 if pd.isna(row.get("padj")) else float(row["fillop"])

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=12,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=opacity,
            opacity=opacity,
            weight=6,
        ).add_to(fmap)

    colormap.caption = "(adjusted) p value"
    colormap.add_to(fmap)


def _add_grid_labels(fmap: folium.Map, df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        if pd.isna(row.get("meanlon")):
            continue
        folium.Marker(
            location=[row["meanlat"], row["meanlon"]],
            icon=folium.DivIcon(
                html=f"""
                <div style="color: blue; font-weight: bold; font-size: 16px;">
                    {row["Region"]}
                </div>
                """
            ),
        ).add_to(fmap)


def _add_station_labels(fmap: folium.Map, df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        if pd.isna(row.get("lon")):
            continue
        folium.Marker(
            location=[row["lat"], row["lon"]],
            icon=folium.DivIcon(
                html=f"""
                <div style="color: blue; font-weight: bold; font-size: 16px;">
                    {row["Station"]}
                </div>
                """
            ),
        ).add_to(fmap)


def _find_adjusted_pval_column(df: pd.DataFrame, method: str) -> str:
    target = f"p_{method}".lower()
    for col in df.columns:
        if col.lower().startswith(target):
            return col
    raise ValueError(f"Could not find adjusted p-value column for method '{method}'.")


def _unnest_subset_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Minimal pandas analogue of tidyr::unnest for a list-like column.
    """
    if col not in df.columns:
        return df

    expanded = df.explode(col).reset_index(drop=True)

    if expanded[col].apply(lambda x: isinstance(x, dict)).all():
        subset_df = pd.json_normalize(expanded[col])
        expanded = pd.concat([expanded.drop(columns=[col]), subset_df], axis=1)

    return expanded


def _make_step_colormap(bins: Sequence[float]) -> LinearColormap:
    colors = ["#fee5d9", "#fcae91", "#fb6a4a", "#cb181d"]
    cmap = LinearColormap(colors=colors, vmin=min(bins), vmax=max(bins))
    return cmap.to_step(index=list(bins))
