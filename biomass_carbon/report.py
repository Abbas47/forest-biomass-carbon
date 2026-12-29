"""Reproducible scientific figures and a short results report."""

import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "biomass-carbon-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .carbon import carbon_density, co2_stock_equivalent

LABELS = {"mean_baseline": "Training-mean baseline", "ridge_fusion": "Ridge · optical + radar + terrain", "random_forest_fusion": "Random forest · optical + radar + terrain", "boosting_fusion": "Boosting · optical + radar + terrain", "boosting_optical_terrain": "Boosting · optical + terrain"}
COLORS = ["#acb5bf", "#5e75b7", "#097f8c", "#24545b", "#b87046"]


def render(feature_path, result_dir, figure_dir):
    results, figures = Path(result_dir), Path(figure_dir)
    figures.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(results / "model_scores.csv")
    predictions = pd.read_csv(results / "holdout_predictions.csv.gz")
    regions = pd.read_csv(results / "region_scores.csv")
    bins = pd.read_csv(results / "biomass_bin_scores.csv")
    df = pd.read_csv(feature_path)
    summary = json.loads((results / "summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "#fafbf9", "axes.facecolor": "#fafbf9", "savefig.facecolor": "#fafbf9", "axes.labelcolor": "#263b44", "text.color": "#263b44", "xtick.color": "#263b44", "ytick.color": "#263b44"})

    def save(fig, name):
        fig.savefig(figures / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(figures / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    # Match model ordering to the tuning-set ranking, never to the test scores.
    names = scores.loc[scores.split == "tune"].sort_values("rmse_mg_ha").model.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    colors = dict(zip(LABELS, COLORS))
    for ax, subset, title in zip(axes, ["test_spatial", "test_external"], ["Spatial holdout · familiar study regions", "Nepal study area · unseen region"]):
        ss = scores[scores.split == subset].set_index("model").loc[names]
        bars = ax.barh(np.arange(len(names)), ss.rmse_mg_ha, color=[colors[n] for n in names], height=.67)
        ax.set_yticks(np.arange(len(names)), [LABELS[n] for n in names], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{title}\nn = {ss.n.iloc[0]:,}", loc="left", fontsize=12, pad=14)
        ax.set_xlabel("RMSE against GEDI biomass estimate (Mg/ha) ↓")
        ax.set_xlim(0, max(scores.rmse_mg_ha) * 1.18)
        ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Can satellite features predict forest biomass away from training locations?", fontsize=17, x=.01, ha="left", y=1.04)
    fig.text(.01, -.035, f"Model selection: tuning-set RMSE only. Selected: {summary['selected_model']}.\nSecondary AGBD-Lite pilot; GEDI model-derived labels; not field validation or the official benchmark.", fontsize=9)
    fig.tight_layout(w_pad=3)
    save(fig, "model_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, subset, title in zip(axes, ["test_spatial", "test_external"], ["Spatial holdout", "Nepal external holdout"]):
        g = predictions[predictions.split == subset]
        hb = ax.hexbin(g.agb_mg_ha, g.predicted_agb_mg_ha, gridsize=38, mincnt=1, cmap="viridis", bins="log", extent=(0, 500, 0, 500))
        ax.plot([0, 500], [0, 500], "--", color="#b87046", lw=1.4)
        ax.set(xlim=(0, 500), ylim=(0, 500), xlabel="GEDI reference estimate (Mg/ha)", ylabel="Predicted aboveground biomass (Mg/ha)", title=title)
        ax.set_aspect("equal")
        fig.colorbar(hb, ax=ax, label="Footprints (log colour scale)", shrink=.8)
    fig.suptitle("Prediction agreement and biomass saturation", fontsize=16, x=.06, ha="left", y=1.02)
    fig.tight_layout()
    save(fig, "prediction_agreement")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    rr = regions.sort_values("coverage")
    col = ["#b87046" if x == "test_external" else "#097f8c" for x in rr.split]
    bars = axes[0].barh(np.arange(len(rr)), 100 * rr.coverage, color=col, height=.68)
    axes[0].set_yticks(np.arange(len(rr)), [f"{r.region} (n={r.n:,})" for r in rr.itertuples()], fontsize=8)
    axes[0].axvline(90, color="#263b44", ls="--", lw=1, label="90% nominal")
    axes[0].set(xlim=(0, 106), xlabel="Empirical interval coverage (%)", title="Coverage varies across study regions")
    axes[0].bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    for subset, color, label in [("test_spatial", "#097f8c", "Spatial holdout"), ("test_external", "#b87046", "Nepal holdout")]:
        g = bins[bins.split == subset]
        axes[1].plot(np.arange(len(g)), g.bias_mg_ha, marker="o", color=color, label=label)
    axes[1].axhline(0, color="#263b44", ls="--", lw=1)
    axes[1].set_xticks(range(5), ["0–50", "50–100", "100–200", "200–400", "400+"])
    axes[1].set(xlabel="GEDI reference biomass bin (Mg/ha)", ylabel="Mean prediction − reference (Mg/ha)", title="Check high-biomass underprediction")
    axes[1].legend(frameon=False)
    fig.suptitle("A nominal 90% interval is a hypothesis to test under geographic shift", fontsize=16, x=.01, ha="left", y=1.02)
    fig.text(.01, -.045, "Intervals use separate calibration blocks. They describe prediction error against GEDI estimates,\nconditional on this sample; field uncertainty, carbon-fraction uncertainty and geographic shift are not guaranteed to be covered.", fontsize=9)
    fig.tight_layout(w_pad=3)
    save(fig, "uncertainty_audit")

    nepal = predictions[predictions.split == "test_external"]
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.5), sharex=True, sharey=True)
    for ax, column, title in zip(axes, ["agb_mg_ha", "predicted_agb_mg_ha", "residual"], ["GEDI reference estimate", "Predicted biomass", "Prediction − reference"]):
        values = nepal.predicted_agb_mg_ha - nepal.agb_mg_ha if column == "residual" else nepal[column]
        signed = column == "residual"
        scatter = ax.scatter(nepal.lon, nepal.lat, c=values, s=7, cmap="RdBu_r" if signed else "viridis", vmin=-200 if signed else 0, vmax=200 if signed else 400, linewidths=0, rasterized=True)
        ax.set(title=title, xlabel="Longitude (degrees)")
        ax.set_aspect(1 / np.cos(np.radians(nepal.lat.mean())))
        fig.colorbar(scatter, ax=ax, label="Mg/ha", shrink=.75, pad=.025)
    axes[0].set_ylabel("Latitude (degrees)")
    fig.suptitle(f"Nepal study area · {len(nepal):,} footprints in the held-out region", fontsize=16, x=.02, ha="left", y=1.01)
    fig.text(.02, -.02, "Footprint observations only; no interpolation, wall-to-wall inventory, or administrative-boundary claim.", fontsize=9)
    fig.tight_layout(w_pad=1)
    save(fig, "nepal_footprints")

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    for subset, color, label in [("train", "#b5c7cd", "Train"), ("tune", "#ddba72", "Tune"), ("calibrate", "#8f74b1", "Calibrate"), ("test_spatial", "#097f8c", "Spatial test"), ("test_external", "#c06045", "Nepal test")]:
        g = df[df.split == subset]
        ax.scatter(g.lon, g.lat, s=2 if subset != "test_external" else 7, color=color, label=f"{label} · {len(g):,}", rasterized=True)
    ax.set(xlabel="Longitude (degrees)", ylabel="Latitude (degrees)", title="Geographic partition audit · study-area footprints")
    ax.legend(loc="lower left", ncols=3, markerscale=3, frameon=False, fontsize=9)
    ax.grid(alpha=.12)
    fig.text(.07, -.025, "0.25° cells, 1 km interior-edge buffers; Nepal study area excluded from fitting, model selection and calibration.", fontsize=9)
    fig.tight_layout()
    save(fig, "spatial_partitions")

    selected = summary["selected_model"]
    selected_scores = scores[(scores.model == selected) & (scores.split != "tune")]
    table = "| Test | n | RMSE (Mg/ha) | MAE (Mg/ha) | R² | Bias (Mg/ha) |\n|---|---:|---:|---:|---:|---:|\n"
    for r in selected_scores.itertuples():
        table += f"| {r.split} | {r.n:,} | {r.rmse_mg_ha:.2f} | {r.mae_mg_ha:.2f} | {r.r2:.3f} | {r.bias_mg_ha:+.2f} |\n"
    coverage = "\n".join(f"- **{r['split']}**: {100*r['coverage']:.1f}% empirical coverage, mean interval width {r['mean_width_mg_ha']:.1f} Mg/ha." for r in summary["interval_metrics"])
    radar_lines = []
    for subset in ["test_spatial", "test_external"]:
        s = scores[scores.split == subset].set_index("model")
        delta = s.loc["boosting_optical_terrain", "rmse_mg_ha"] - s.loc["boosting_fusion", "rmse_mg_ha"]
        ci = summary["radar_ablation_bootstrap"][subset]["optical_minus_fusion_rmse_95_interval_mg_ha"]
        radar_lines.append(f"- **{subset}**: radar reduces RMSE by {delta:.2f} Mg/ha; paired block-bootstrap 95% interval [{ci[0]:.2f}, {ci[1]:.2f}].")
    radar_text = "\n".join(radar_lines)
    example = nepal.sort_values("source_row").iloc[0]
    sensitivity = "\n".join(f"| {f:.2f} | {carbon_density(example.predicted_agb_mg_ha, f):.2f} | {co2_stock_equivalent(example.predicted_agb_mg_ha, f):.2f} |" for f in [.44, .47, .50])
    text = f"""# Results: biomass prediction and geographic transfer

This is a secondary pilot on **{len(df):,} forest observations** extracted from the published AGBD-Lite validation file. We created new spatial partitions inside that file. These results must not be compared directly with the published AGBD official train/test benchmark.

## What was trained

We fitted Ridge, random forest and gradient boosting regressors from scratch, plus a training-mean baseline. The optical/terrain-only boosting model is a matched radar ablation. No pretrained biomass predictor or GEDI height was used. Model selection used tuning blocks only: **{selected}** won. Models were not refitted on tuning or calibration observations.

![Model comparison](../assets/model_comparison.png)

{table}
RMSE is sample-weighted and evaluated against GEDI model-derived reference estimates, not direct field measurements. See [all model scores](model_scores.csv), [per-region scores](region_scores.csv), and [block-bootstrap intervals](summary.json). Small or imbalanced regional samples limit generalization.

## Radar comparison

The two boosting models use the same hyperparameters, with and without five radar features. Positive differences favour radar fusion.

{radar_text}

The observed gain is small. Bootstrap intervals resample entire test blocks and remain conditional on the fitted models and this geographic sample; they do not establish improvement in all regions.

## Uncertainty

The selected model's absolute residuals on {summary['calibration_rows']:,} separate calibration observations give a nominal 90% split-conformal radius of **{summary['calibration_radius_mg_ha']:.2f} Mg/ha**. Bounds are clipped at zero.

{coverage}

Spatial and regional shifts violate ordinary exchangeability assumptions, so nominal coverage is not guaranteed. This audit measures agreement with the reference product. The source file lacks per-shot AGB standard errors and detailed quality/cloud flags; intervals do not establish uncertainty against true field biomass.

![Uncertainty audit](../assets/uncertainty_audit.png)

## Carbon stock density example

The example is the first external-test row by source index ({int(example.source_row)}), chosen without ranking its error. Predicted aboveground biomass is **{example.predicted_agb_mg_ha:.2f} Mg/ha**, with a nominal 90% interval **[{example.lower90_agb_mg_ha:.2f}, {example.upper90_agb_mg_ha:.2f}]**. At carbon fraction 0.47, that becomes **{example.carbon_mg_c_ha_cf047:.2f} Mg C/ha**, with conditional bounds **[{example.carbon_lower90_mg_c_ha_cf047:.2f}, {example.carbon_upper90_mg_c_ha_cf047:.2f}]**.

| Assumed carbon fraction | Aboveground C (Mg C/ha) | Stored CO₂ mass equivalent (Mg CO₂/ha) |
|---:|---:|---:|
{sensitivity}

The 0.44 and 0.50 values are illustrative sensitivity scenarios, not a probability interval. The default 0.47 follows [IPCC 2006, Volume 4, Chapter 4, Table 4.3](https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/4_Volume4/V4_04_Ch4_Forest_Land.pdf#page=48); locally appropriate fractions may differ. This is **aboveground stock density**, not sequestration, avoided emissions, or saleable credits. No regional total is estimated from these spatially biased footprints. Belowground biomass, deadwood, litter, soil, additionality, permanence, leakage and verification are outside this pilot.

## Geographic checks

No spatial cell or source row crosses subsets. Every point lies at least 1 km inside its grid cell. The measured minimum geodesic separation between any two subsets is **{min(a['minimum_distance_m'] for a in summary['spatial_separation']):,.0f} m**. A separate [partition audit](summary.json) records every pair. Regional labels use study-area coordinate boxes; they are not administrative boundary masks.

![Nepal footprint predictions](../assets/nepal_footprints.png)

## How to interpret this pilot

This demonstrates an auditable workflow: original regression training, optical/radar comparison, spatial testing, regional transfer, and uncertainty checks. It does not establish a new state of the art or create an operational monitoring system. Improve it next with the official training/test split, multiple held-out regions, nested spatial tuning, field validation, and multi-date measurements before any change or credit claims.

The data and its derivatives are **CC BY-NC 4.0** (AGBD / AGBD-Lite, Sialelli et al.). Original code is MIT. See [provenance](../data/provenance.json) for the exact source revision and checksums.
"""
    (results / "RESULTS.md").write_text(text)
    print(f"Saved five figure sets and {results / 'RESULTS.md'}", flush=True)
