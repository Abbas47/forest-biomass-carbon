import numpy as np
import pandas as pd
from biomass_carbon.europe import make_splits,cqr_radius,quantile_pair
def test_europe_test_cells_excluded_from_development():
    dev=pd.DataFrame({'lat':[48.1,48.11,47.1,46.1], 'lon':[13.1,13.11,14.1,15.1], 'block':['shared','near','far1','far2']})
    test=pd.DataFrame({'lat':[48.1],'lon':[13.1],'block':['shared']})
    result=make_splits(dev,test)
    assert 'shared' not in set(result.loc[result.split!='test','block'])
    assert 'near' not in set(result.loc[result.split!='test','block'])
    assert result.groupby('block').split.nunique().max()==1
def test_cqr_correction_and_small_sample():
    assert cqr_radius(np.arange(1.,10.),np.zeros(9),np.zeros(9))==9
    assert np.isinf(cqr_radius(np.ones(2),np.zeros(2),np.zeros(2)))
    assert cqr_radius(np.ones(10),np.zeros(10),np.full(10,3))==0
def test_quantile_crossing_and_physical_bounds():
    class Predictor:
        def __init__(self,x):self.x=x
        def predict(self,frame):return np.full(len(frame),self.x)
    from biomass_carbon.protocol import FEATURES
    low,high=quantile_pair(pd.DataFrame(np.zeros((3,len(FEATURES))),columns=FEATURES),[Predictor(10),Predictor(-3)])
    np.testing.assert_allclose(low,0);np.testing.assert_allclose(high,10)

def test_europe_results_match_saved_data():
    from pathlib import Path
    import json
    import pytest
    from biomass_carbon.experiment import metrics
    root=Path(__file__).resolve().parents[1]/'europe'
    if not (root/'results/summary.json').exists():pytest.skip('European full experiment not generated yet')
    data=pd.read_csv(root/'data.csv.gz')
    pred=pd.read_csv(root/'results/predictions.csv.gz')
    summary=json.loads((root/'results/summary.json').read_text())
    assert data.groupby('block').split.nunique().max()==1
    assert set(data.loc[data.split=='test','source_file'])=={'test'}
    assert 'test' not in set(data.loc[data.split!='test','source_file'])
    scores=pd.read_csv(root/'results/scores.csv')
    for r in scores[scores.model.isin(['europe_model','original_global'])].itertuples():
        g=pred if r.region=='all' else pred[pred.region==r.region]
        assert metrics(g.agb_mg_ha,g[r.model])['rmse_mg_ha']==pytest.approx(r.rmse_mg_ha)
    tuning=pd.read_csv(root/'results/tuning.csv')
    assert tuning.sort_values('country_macro_rmse').model.iloc[0]==summary['selected_model']
    assert min(a['minimum_m'] for a in summary['separation'])>=1800
    assert summary['original_training_test_minimum_m']>=2000
