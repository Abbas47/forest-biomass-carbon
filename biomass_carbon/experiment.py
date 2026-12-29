"""Train on one subset, select on another, calibrate separately, then test."""

import importlib.metadata
import itertools
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import protocol as p
from .carbon import carbon_density, co2_stock_equivalent
from .data import sha256
from .spatial import assert_disjoint
from .uncertainty import conformal_radius, intervals, interval_metrics


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {"rmse_mg_ha": float(np.sqrt(mean_squared_error(y, pred))), "mae_mg_ha": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)), "bias_mg_ha": float(np.mean(pred - y))}


def models():
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)
    boosted = lambda: HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=15, learning_rate=.06, min_samples_leaf=30, l2_regularization=10., early_stopping=False, random_state=p.SEED)
    return {
        "mean_baseline": (p.FEATURES, make_pipeline(impute(), DummyRegressor(strategy="mean"))),
        "ridge_fusion": (p.FEATURES, make_pipeline(impute(), StandardScaler(), Ridge(alpha=10.))),
        "random_forest_fusion": (p.FEATURES, make_pipeline(impute(), RandomForestRegressor(n_estimators=250, min_samples_leaf=5, max_features=.8, n_jobs=4, random_state=p.SEED))),
        "boosting_fusion": (p.FEATURES, make_pipeline(impute(), boosted())),
        "boosting_optical_terrain": (p.OPTICAL + p.TERRAIN, make_pipeline(impute(), boosted())),
    }


def select_model(scores):
    candidates = [s for s in scores if s["split"] == "tune" and s["model"] != "mean_baseline"]
    if not candidates:
        raise ValueError("No tuning scores for trained models")
    return min(candidates, key=lambda s: s["rmse_mg_ha"])["model"]


def block_bootstrap(y, pred, baseline, blocks, repetitions=500, seed=p.SEED):
    """Paired RMSE intervals with entire spatial blocks resampled, not footprints."""
    table = pd.DataFrame({"block": np.asarray(blocks), "se": (np.asarray(pred) - y)**2, "baseline_se": (np.asarray(baseline) - y)**2})
    g = table.groupby("block").agg(se=("se", "sum"), baseline_se=("baseline_se", "sum"), n=("se", "size"))
    if len(g) < 2:
        return {"blocks": len(g), "note": "Too few blocks for a bootstrap interval"}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(g), size=(repetitions, len(g)))
    n = g.n.to_numpy()[picks].sum(axis=1)
    rmse = np.sqrt(g.se.to_numpy()[picks].sum(axis=1) / n)
    base = np.sqrt(g.baseline_se.to_numpy()[picks].sum(axis=1) / n)
    return {"blocks": len(g), "repetitions": repetitions, "rmse_95_interval_mg_ha": np.quantile(rmse, [.025, .975]).tolist(), "baseline_minus_selected_rmse_95_interval_mg_ha": np.quantile(base - rmse, [.025, .975]).tolist()}


def separation_audit(df):
    audit = []
    splits = sorted(df.split.unique())
    for a, b in itertools.combinations(splits, 2):
        aa = np.radians(df.loc[df.split == a, ["lat", "lon"]].to_numpy())
        bb = np.radians(df.loc[df.split == b, ["lat", "lon"]].to_numpy())
        nearest, _ = BallTree(bb, metric="haversine").query(aa, k=1)
        audit.append({"split_a": a, "split_b": b, "minimum_distance_m": float(nearest.min() * 6_371_000)})
    return audit


def run(feature_path, result_dir, figure_dir=None):
    output = Path(result_dir)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(feature_path)
    assert_disjoint(df)
    if not np.all(np.isfinite(df.agb_mg_ha)) or (df.agb_mg_ha < 0).any():
        raise ValueError("Invalid target values")
    train, tune, calibration = [df.loc[df.split == s] for s in ("train", "tune", "calibrate")]
    fitted, scores = {}, []
    with threadpool_limits(limits=4):
        for name, (features, estimator) in models().items():
            start = time.monotonic()
            estimator.fit(train[features], train.agb_mg_ha)
            pred = np.maximum(0, estimator.predict(tune[features]))
            scores.append({"model": name, "split": "tune", "n": len(tune), **metrics(tune.agb_mg_ha, pred)})
            fitted[name] = (features, estimator)
            print(f"{name}: tune RMSE {scores[-1]['rmse_mg_ha']:.3f} Mg/ha ({time.monotonic()-start:.1f}s)", flush=True)
        selected = select_model(scores)
        features, model = fitted[selected]
        calibration_pred = np.maximum(0, model.predict(calibration[features]))
        radius = conformal_radius(calibration.agb_mg_ha, calibration_pred, p.ALPHA)
        calibration_output = calibration[["source_row", "block", "agb_mg_ha"]].copy()
        calibration_output["predicted_agb_mg_ha"] = calibration_pred
        calibration_output.to_csv(output / "calibration_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        predictions, uncertainty, bootstrap, bins = [], [], {}, []
        for subset in ("test_spatial", "test_external"):
            test = df.loc[df.split == subset].copy()
            held = test[["source_row", "lat", "lon", "region", "block", "split", "agb_mg_ha"]].copy()
            for name, (columns, estimator) in fitted.items():
                pred = np.maximum(0, estimator.predict(test[columns]))
                held[name] = pred
                scores.append({"model": name, "split": subset, "n": len(test), **metrics(test.agb_mg_ha, pred)})
            pred = held[selected].to_numpy()
            lower, upper = intervals(pred, radius)
            held["predicted_agb_mg_ha"], held["lower90_agb_mg_ha"], held["upper90_agb_mg_ha"] = pred, lower, upper
            held["carbon_mg_c_ha_cf047"] = carbon_density(pred)
            held["carbon_lower90_mg_c_ha_cf047"], held["carbon_upper90_mg_c_ha_cf047"] = carbon_density(lower), carbon_density(upper)
            held["co2_stock_equiv_mg_ha_cf047"] = co2_stock_equivalent(pred)
            predictions.append(held)
            uncertainty.append({"split": subset, "n": len(test), **interval_metrics(test.agb_mg_ha, lower, upper)})
            bootstrap[subset] = block_bootstrap(test.agb_mg_ha.to_numpy(), pred, held.mean_baseline.to_numpy(), test.block)
            for low, high in [(0, 50), (50, 100), (100, 200), (200, 400), (400, float("inf"))]:
                mask = (test.agb_mg_ha >= low) & (test.agb_mg_ha < high)
                if mask.sum():
                    bins.append({"split": subset, "agb_bin": f"{low}-{high}", "n": int(mask.sum()), **metrics(test.agb_mg_ha[mask], pred[mask]), **interval_metrics(test.agb_mg_ha[mask], lower[mask], upper[mask])})
    scores = pd.DataFrame(scores)
    holdouts = pd.concat(predictions, ignore_index=True)
    radar_ablation = {}
    for subset, group in holdouts.groupby("split"):
        b = block_bootstrap(group.agb_mg_ha.to_numpy(), group.boosting_fusion.to_numpy(), group.boosting_optical_terrain.to_numpy(), group.block)
        b["optical_minus_fusion_rmse_95_interval_mg_ha"] = b.pop("baseline_minus_selected_rmse_95_interval_mg_ha")
        radar_ablation[subset] = b
    region_metrics = []
    for (subset, region), group in holdouts.groupby(["split", "region"]):
        region_metrics.append({"split": subset, "region": region, "n": len(group), **metrics(group.agb_mg_ha, group.predicted_agb_mg_ha), **interval_metrics(group.agb_mg_ha, group.lower90_agb_mg_ha, group.upper90_agb_mg_ha)})
    audit = separation_audit(df)
    if min(a["minimum_distance_m"] for a in audit) < 1800:
        raise ValueError("Spatial separation audit failed (minimum distance below 1.8 km)")
    summary = {
        "selected_model": selected, "selection_rule": "lowest tuning-set RMSE among four trained models; no test-set selection or refitting",
        "calibration_radius_mg_ha": radius, "nominal_coverage": 1 - p.ALPHA,
        "coverage_note": "Empirical prediction-interval coverage against noisy GEDI estimates. Exchangeability is not assured under spatial or regional shift; no nominal coverage guarantee is claimed.",
        "calibration_rows": len(calibration), "train_rows": len(train), "tuning_rows": len(tune),
        "features_sha256": sha256(feature_path), "seed": p.SEED,
        "protocol": "Secondary pilot using only the published AGBD-Lite validation file with new spatial partitions; not the official AGBD benchmark protocol.",
        "bootstrap": bootstrap, "radar_ablation_bootstrap": radar_ablation, "interval_metrics": uncertainty, "spatial_separation": audit,
        "split_block_counts": df.groupby("split").block.nunique().astype(int).to_dict(),
        "versions": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "scipy", "h5py", "matplotlib", "threadpoolctl"]},
        "python": platform.python_version(),
        "model_parameters": {name: {key: val for key, val in estimator.steps[-1][1].get_params().items() if isinstance(val, (str, int, float, bool, type(None)))} for name, (_, estimator) in fitted.items()},
        "model_features": {name: cols for name, (cols, _) in fitted.items()},
        "carbon_assumption": {"fraction": .47, "unit": "Mg C/ha", "scenario_fractions": [.44, .47, .50], "scope": "aboveground stock density only; not an inventory, change estimate or offset credits"},
    }
    scores.to_csv(output / "model_scores.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(output / "interval_scores.csv", index=False)
    pd.DataFrame(region_metrics).to_csv(output / "region_scores.csv", index=False)
    pd.DataFrame(bins).to_csv(output / "biomass_bin_scores.csv", index=False)
    holdouts.to_csv(output / "holdout_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Selected {selected}; 90% conformal radius {radius:.2f} Mg/ha", flush=True)
    print(scores.to_string(index=False), flush=True)
    if figure_dir:
        from .report import render
        render(feature_path, output, figure_dir)
    return summary
