import numpy as np
import pandas as pd
import pytest

from biomass_carbon import protocol as p
from biomass_carbon.carbon import carbon_density, co2_stock_equivalent
from biomass_carbon.data import decode_coordinates, reflectance, radar_db, feature_frame, study_regions
from biomass_carbon.experiment import select_model, models, block_bootstrap
from biomass_carbon.spatial import partition, assert_disjoint
from biomass_carbon.uncertainty import conformal_radius, intervals, interval_metrics


def test_signed_coordinates():
    np.testing.assert_allclose(decode_coordinates([-.25, .75, -.125], [122, 28, 44]), [-122.25, 28.75, -44.125])


def test_reflectance_offset_is_applied_before_scaling():
    a = reflectance(np.array([[[[2000, 0, 500]]], [[[2000, 0, 500]]]]), [0, 1])
    np.testing.assert_allclose(a[:, 0, 0, 0], [.2, .1])
    assert np.isnan(a[:, 0, 0, 1]).all()
    assert a[1, 0, 0, 2] == 0


def test_radar_calibration_and_nodata():
    np.testing.assert_allclose(radar_db([100, 1000]), [-43, -23])
    assert np.isnan(radar_db([0, 55537, 65535])).all()


def test_flat_uniform_patch_has_correct_units_and_indices():
    s2 = np.full((2, 3, 3, 12), 2000)
    s2[..., p.BANDS.index('B08')] = 6000
    features, quality = feature_frame(s2, [0, 0], np.full((2, 3, 3, 2), 1000), np.full((2, 3, 3), 123))
    np.testing.assert_allclose(features.ndvi, .5)
    np.testing.assert_allclose(features.elevation_m, 123)
    np.testing.assert_allclose(features.slope_deg, 0)
    np.testing.assert_allclose(features.alos_hv_mean_db, -23)
    np.testing.assert_allclose(features[[f's2_{b}_std' for b in p.BANDS]], 0, atol=1e-14)
    np.testing.assert_allclose(quality, 1)


def test_dem_slope_has_spatial_units():
    dem = np.broadcast_to(np.arange(3)[None, None, :] * 10, (1, 3, 3))
    f, _ = feature_frame(np.full((1, 3, 3, 12), 2000), [0], np.full((1, 3, 3, 2), 1000), dem)
    np.testing.assert_allclose(f.slope_deg, 45)


def test_spatial_cell_assignment_is_stable_and_buffered():
    lat = np.array([28.10, 28.11, 28.00001, -20.12])
    lon = np.array([84.10, 84.11, 84.10, -58.12])
    a = partition(lat, lon, ['Nepal', 'Nepal', 'Nepal', 'Paraguay'])
    assert a.split.iloc[0] == a.split.iloc[1] == 'test_external'
    assert not a.in_block_core.iloc[2]
    pd.testing.assert_frame_equal(a, partition(lat, lon, ['Nepal', 'Nepal', 'Nepal', 'Paraguay']))


def valid_partition_fixture():
    return pd.DataFrame({'source_row': range(5), 'block': list('abcde'), 'split': ['train', 'tune', 'calibrate', 'test_spatial', 'test_external'], 'region': ['Greece'] * 4 + ['Nepal']})


@pytest.mark.parametrize('problem', ['row', 'block', 'external'])
def test_leakage_is_rejected(problem):
    df = valid_partition_fixture()
    assert_disjoint(df)
    if problem == 'row':
        df.loc[1, 'source_row'] = 0
    elif problem == 'block':
        df.loc[1, 'block'] = 'a'
    else:
        df.loc[0, 'region'] = 'Nepal'
    with pytest.raises(ValueError):
        assert_disjoint(df)


def test_model_selection_ignores_test_scores():
    scores = [{'model': 'a', 'split': 'tune', 'rmse_mg_ha': 5}, {'model': 'b', 'split': 'tune', 'rmse_mg_ha': 7}, {'model': 'mean_baseline', 'split': 'tune', 'rmse_mg_ha': 1}, {'model': 'b', 'split': 'test_external', 'rmse_mg_ha': 0}]
    assert select_model(scores) == 'a'


def test_predictor_contract_excludes_reference_and_geography():
    forbidden = {'rh98', 'agbd', 'agb_mg_ha', 'lat', 'lon', 'region', 'forest_class', 'source_row'}
    for columns, _ in models().values():
        assert not forbidden.intersection(columns)
    assert not set(p.RADAR).intersection(models()['boosting_optical_terrain'][0])


def test_imputer_fits_training_statistics_only():
    _, model = models()['ridge_fusion']
    train = np.array([[1., 2.], [3., np.nan], [5., 4.]])
    model.fit(train, [2., 3., 4.])
    model.predict([[999999., np.nan]])
    np.testing.assert_allclose(model.steps[0][1].statistics_, [3, 3])


def test_conformal_uses_finite_sample_rank():
    assert conformal_radius(np.arange(1, 10), np.zeros(9), .2) == 8
    assert np.isinf(conformal_radius([1, 2], [0, 0], .1))


def test_physical_lower_bound_and_empirical_coverage():
    lo, hi = intervals([3., 8.], 5.)
    np.testing.assert_allclose(lo, [0, 3])
    np.testing.assert_allclose(hi, [8, 13])
    assert interval_metrics([2., 14.], lo, hi)['coverage'] == .5
    with pytest.raises(ValueError):
        intervals([1.], np.nan)


def test_carbon_and_co2_stock_units():
    assert carbon_density(100) == pytest.approx(47.)
    assert co2_stock_equivalent(100) == pytest.approx(47 * 44 / 12)
    lo, hi = carbon_density([0, 200])
    assert lo == 0 and hi == 94


@pytest.mark.parametrize('agb,fraction', [(-1, .47), (100, 0), (100, 1.1), (np.nan, .47)])
def test_invalid_stock_conversion_rejected(agb, fraction):
    with pytest.raises(ValueError):
        carbon_density(agb, fraction)


def test_paired_block_bootstrap_detects_known_improvement():
    result = block_bootstrap(np.ones(12), np.ones(12), np.zeros(12), np.repeat(['a', 'b', 'c'], 4), repetitions=50)
    np.testing.assert_allclose(result['rmse_95_interval_mg_ha'], [0, 0])
    np.testing.assert_allclose(result['baseline_minus_selected_rmse_95_interval_mg_ha'], [1, 1])


def test_region_box_is_an_explicit_study_area():
    assert study_regions(np.array([28, 48, 0]), np.array([84, 13, 0])).tolist() == ['Nepal', 'Austria', 'unknown']
