import numpy as np
import pandas as pd
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('catboost')
from biomass_carbon.research_model import soft_frequency_weights,cell_holdout,PatchFusion,image_statistics
from biomass_carbon.research_run import assign_roles,feature_sets
from biomass_carbon import protocol as p

def test_roles_are_stable_and_geographic():
    frame=pd.DataFrame({'source_id':['a','b','c'],'block':['same','same','other'],'research_role':['development','development','reserved_assessment']})
    roles=assign_roles(frame)
    assert roles.role.iloc[0]==roles.role.iloc[1]
    assert roles.role.iloc[2]=='assessment'
    np.testing.assert_array_equal(cell_holdout(['x','x','y']),cell_holdout(['x','x','y']))

def test_frequency_weights_are_positive_training_weights():
    y=np.array([10]*100+[120]*10+[420]*2)
    weights=soft_frequency_weights(y)
    assert np.isfinite(weights).all() and weights.min()>0
    assert weights.mean()==pytest.approx(1)
    assert weights[-1]>weights[0]

def test_image_statistics_use_only_requested_training_rows():
    images=np.zeros((3,2,25,25),dtype='float32')
    images[0]=1;images[1]=3;images[2]=10000
    mean,sd=image_statistics(images,[0,1])
    np.testing.assert_allclose(mean,2);np.testing.assert_allclose(sd,1)

def test_cnn_output_is_scalar_and_gradients_are_finite():
    torch.set_num_threads(2)
    model=PatchFusion(16,8)
    pred=model(torch.randn(3,16,25,25),torch.randn(3,8))
    assert pred.shape==(3,)
    pred.square().mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None)

def test_covariates_never_include_reference_or_identifier():
    cols=p.FEATURES+['context9_ndvi','forest_class_112','geo_lat_sin','s2_annual_cos','source_lc_confidence','source_id','agb_mg_ha','rh98','cache_index','region']
    features=feature_sets(pd.DataFrame(columns=cols))
    assert not {'source_id','agb_mg_ha','rh98','cache_index','region'}.intersection(features['geo'])
    assert 'geo_lat_sin' in features['geo'] and 'geo_lat_sin' not in features['context']

def test_research_assessment_is_separate_and_metrics_reproduce():
    from pathlib import Path
    import json
    from biomass_carbon.experiment import metrics
    from biomass_carbon.uncertainty import interval_metrics
    root=Path(__file__).resolve().parents[1]/'europe/research/results'
    if not (root/'assessment.json').exists():pytest.skip('Research assessment not generated')
    roles=pd.read_csv(root/'roles.csv.gz')
    result=json.loads((root/'assessment.json').read_text())
    reserved=pd.read_csv(root/'reserved_predictions.csv.gz')
    calibration=pd.read_csv(root/'interval_calibration.csv.gz')
    oof=pd.read_csv(root/'development_oof.csv.gz')
    assert roles.groupby('block').role.nunique().max()==1
    assert set(reserved.source_id)==set(roles.loc[roles.role=='assessment','source_id'])
    assert set(calibration.source_id)==set(roles.loc[roles.role=='interval_calibration','source_id'])
    assert set(oof.source_id)==set(roles.loc[roles.role=='development','source_id'])
    assert set(reserved.source_id).isdisjoint(oof.source_id)
    assert set(reserved.source_id).isdisjoint(calibration.source_id)
    for row in result['scores']:
        g=reserved if row['region']=='all' else reserved[reserved.region==row['region']]
        actual=metrics(g.agb_mg_ha,g[row['model']])
        assert actual['rmse_mg_ha']==pytest.approx(row['rmse_mg_ha'])
    actual=interval_metrics(reserved.agb_mg_ha,reserved.lower90,reserved.upper90)
    assert actual['coverage']==pytest.approx(result['adaptive_interval']['coverage'])
    for _,g in oof.groupby('block'):
        assert g.fold.nunique()==1

def test_research_selection_frozen_before_assessment():
    from pathlib import Path
    import json
    from biomass_carbon.data import sha256
    root=Path(__file__).resolve().parents[1]/'europe/research/results'
    if not (root/'assessment.json').exists():pytest.skip('Research assessment not generated')
    selected=json.loads((root/'frozen_selection.json').read_text())
    assessed=json.loads((root/'assessment.json').read_text())
    assert selected['plan_sha256']==sha256(root/'plan.json')==assessed['plan_sha256']
    assert sha256(root/'frozen_selection.json')==assessed['frozen_selection_sha256']
    assert selected['assessment_opened_for_metrics'] is False
    scores=pd.read_csv(root/'development_summary.csv')
    assert scores.iloc[0].model==selected['selected']==assessed['selected_model']

def test_saved_research_bundle_reproduces_example_predictions():
    from pathlib import Path
    import json
    from biomass_carbon.research_predict import apply_bundle
    from biomass_carbon.data import sha256
    root=Path(__file__).resolve().parents[1]/'europe/research'
    if not (root/'example_expected_predictions.csv').exists():pytest.skip('Saved bundle example not generated')
    expected=pd.read_csv(root/'example_expected_predictions.csv')
    features=pd.read_csv(root/'example_features.csv')
    assert 'agb_mg_ha' not in features
    image=np.load(root/'example_patches.npy',allow_pickle=False)
    actual=apply_bundle(root/'results',features,image)
    for col in ['predicted_agb_mg_ha','lower90_agb_mg_ha','upper90_agb_mg_ha','carbon_mg_c_ha_cf047']:
        np.testing.assert_allclose(actual[col],expected[col],rtol=1e-5,atol=1e-3)
    manifest=json.loads((root/'results/model_checksums.json').read_text())
    for name,digest in manifest.items():assert sha256(root/'results'/name)==digest
