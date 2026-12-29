import numpy as np
import pytest
from biomass_carbon.inventory import difference_estimate
from biomass_carbon.footprint import circle_weights,footprint_features

def test_complete_census_matches_reference():
    p=np.array([2.,8.,4.,6.]);y=np.array([1.,3.,7.,9.])
    r=difference_estimate(p,np.arange(4),y,strata=['a','a','b','b'])
    assert r['mean']==pytest.approx(y.mean());assert r['sampling_se']==0

def test_constant_residual_corrects_map_bias_exactly():
    p=np.arange(12,dtype=float);idx=np.array([0,2,7,9])
    r=difference_estimate(p,idx,p[idx]+10,strata=np.repeat(['a','b'],6))
    assert r['mean']==pytest.approx(p.mean()+10);assert r['sampling_se']==0

def test_reject_duplicate_or_missing_stratum():
    with pytest.raises(ValueError):difference_estimate(np.arange(6),np.array([1,1]),[2,2])
    with pytest.raises(ValueError):difference_estimate(np.arange(6),np.array([0,1]),[2,2],strata=[0,0,0,1,1,1])

def test_geometry_conserves_area_symmetry_and_constant_fields():
    w=circle_weights();assert w.sum()==pytest.approx(1)
    assert np.allclose(w,w[::-1]);assert np.allclose(w,w[:,::-1])
    assert w[2,2]>w[1,1]>w[0,0]
    im=np.ones((2,16,25,25),dtype=np.float32)*3
    f=footprint_features(im,w)
    assert np.allclose(f['footprint_ch0_mean'],3);assert np.allclose(f['footprint_ch0_std'],0)

def test_unknown_phenology_is_not_counted_as_leaf_off():
    from biomass_carbon.quality import decode_leaf_off
    x=decode_leaf_off([0,1,255,np.nan])
    assert np.array_equal(x[:2],[0,1]);assert np.isnan(x[2:]).all()

def test_quality_weights_do_not_use_reference_targets():
    import pandas as pd
    from biomass_carbon.quality import training_weights
    frame=pd.DataFrame({'region':['a','a','b','b'],'s2_gedi_lag_days':[0,150,np.nan,30], 'agbd_se':[10,20,np.nan,10], 'agb_mg_ha':[10,100,300,500]})
    weights=training_weights(frame,'quality_weight')
    frame['agb_mg_ha']=frame.agb_mg_ha*10
    assert np.array_equal(weights,training_weights(frame,'quality_weight'))
    for region in ['a','b']:assert weights[frame.region==region].sum()==pytest.approx(2)
