import numpy as np
import pandas as pd
import pytest
from biomass_carbon.context import context_features,configs,run
from biomass_carbon import protocol as p

def test_multiscale_units_and_independent_cover():
    s2=np.full((2,25,25,12),2000,dtype=np.uint16)
    radar=np.full((2,25,25,2),1000,dtype=np.uint16)
    dem=np.full((2,25,25),100.)
    lc=np.full((2,25,25,2),112,dtype=np.uint8)
    features=context_features(s2,[0,0],radar,dem,lc)
    for window in [9,25]:
        np.testing.assert_allclose(features[f'context{window}_s2_B08_mean'],.2)
        np.testing.assert_allclose(features[f'context{window}_alos_hh_mean_db'],-23)
        np.testing.assert_allclose(features[f'context{window}_slope_deg'],0)
        np.testing.assert_allclose(features[f'forest_fraction{window}'],1)
    np.testing.assert_allclose(features.forest_class_112,1)

def test_matched_feature_ablation_uses_same_tree_budget():
    df=pd.DataFrame(columns=p.FEATURES+['context9_ndvi','forest_fraction9','forest_class_112'])
    sets=configs(df)
    assert sets['centre_extra_trees'][0]==p.FEATURES
    assert 'forest_class_112' not in sets['context_extra_trees'][0]
    assert 'forest_class_112' in sets['context_forest_type_extra_trees'][0]
    assert len({model.steps[-1][1].n_estimators for name,(_,model) in sets.items() if 'extra_trees' in name})==1
    assert not {'lat','lon','agb_mg_ha','region','rh98'}.intersection(sets['context_forest_type_extra_trees'][0])

def test_context_excludes_assessment_observations(tmp_path):
    path=tmp_path/'bad.csv'
    pd.DataFrame({'split':['test'],'source_file':['test']}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='contamination'):run(path,tmp_path/'results')

def test_context_saved_predictions_cover_development_only():
    from pathlib import Path
    import json
    root=Path(__file__).resolve().parents[1]
    output=root/'europe/context/results'
    if not (output/'protocol.json').exists():pytest.skip('Full development experiment not generated yet')
    data=pd.read_csv(root/'europe/context/development.csv.gz')
    oof=pd.read_csv(output/'oof_predictions.csv.gz')
    base=pd.read_csv(root/'europe/data.csv.gz')
    forbidden=set(base.loc[base.split.isin(['test','calibrate']),'source_id'])
    assert set(data.source_id).isdisjoint(forbidden)
    for _,group in oof.groupby('model'):
        assert not group.source_id.duplicated().any()
        assert set(group.source_id)==set(data.source_id)
    protocol=json.loads((output/'protocol.json').read_text())
    assert min(a['minimum_m'] for a in protocol['folds'])>=1800
