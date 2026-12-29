"""Verify scientific claims against the actual shipped observations/predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biomass_carbon import protocol as p
from biomass_carbon.data import sha256
from biomass_carbon.experiment import metrics, select_model
from biomass_carbon.spatial import assert_disjoint
from biomass_carbon.uncertainty import conformal_radius, interval_metrics

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def artifacts():
    return (pd.read_csv(ROOT / 'data/biomass_features.csv.gz'), pd.read_csv(ROOT / 'results/holdout_predictions.csv.gz'), json.loads((ROOT / 'results/summary.json').read_text()))


def test_data_provenance_and_partition_integrity(artifacts):
    data, _, summary = artifacts
    provenance = json.loads((ROOT / 'data/provenance.json').read_text())
    assert sha256(ROOT / 'data/biomass_features.csv.gz') == provenance['features_sha256'] == summary['features_sha256']
    assert len(data) == provenance['retained_rows']
    assert len(p.FEATURES) == 35
    assert_disjoint(data)
    assert min(x['minimum_distance_m'] for x in summary['spatial_separation']) >= 1800


def test_reported_metrics_reproduce_from_held_out_predictions(artifacts):
    _, pred, _ = artifacts
    scores = pd.read_csv(ROOT / 'results/model_scores.csv')
    for r in scores[scores.split != 'tune'].itertuples():
        g = pred[pred.split == r.split]
        actual = metrics(g.agb_mg_ha, g[r.model])
        assert actual['rmse_mg_ha'] == pytest.approx(r.rmse_mg_ha)
        assert actual['r2'] == pytest.approx(r.r2)


def test_calibration_is_separate_and_reproduces_radius(artifacts):
    data, pred, summary = artifacts
    cal = pd.read_csv(ROOT / 'results/calibration_predictions.csv.gz')
    assert set(cal.source_row) == set(data.loc[data.split == 'calibrate', 'source_row'])
    assert set(cal.source_row).isdisjoint(pred.source_row)
    assert conformal_radius(cal.agb_mg_ha, cal.predicted_agb_mg_ha, p.ALPHA) == pytest.approx(summary['calibration_radius_mg_ha'])
    for result in summary['interval_metrics']:
        g = pred[pred.split == result['split']]
        actual = interval_metrics(g.agb_mg_ha, g.lower90_agb_mg_ha, g.upper90_agb_mg_ha)
        assert actual['coverage'] == pytest.approx(result['coverage'])


def test_selection_and_carbon_outputs_are_auditable(artifacts):
    _, pred, summary = artifacts
    scores = pd.read_csv(ROOT / 'results/model_scores.csv')
    assert select_model(scores.to_dict('records')) == summary['selected_model']
    np.testing.assert_allclose(pred.carbon_mg_c_ha_cf047, pred.predicted_agb_mg_ha * .47)
    assert (pred.lower90_agb_mg_ha >= 0).all()
    assert (pred.upper90_agb_mg_ha >= pred.lower90_agb_mg_ha).all()
