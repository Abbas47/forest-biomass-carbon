"""Conservative metadata decoding and development-only weighting experiments."""
import numpy as np
import pandas as pd

def decode_leaf_off(values):
    """GEDI 0=leaf-on, 1=leaf-off; other source values remain unknown.

In the recovered AGBD data, uint8 value 255 is outside the documented binary
flag domain. It must not be counted as leaf-off merely because it is nonzero.
"""
    x=np.asarray(values,dtype=float)
    return np.where(np.isin(x,[0.,1.]),x,np.nan)

def training_weights(frame,kind):
    """Call on the training fold only, never on held-out reference values.

These are ablation weights, not a validated sensor-noise likelihood. Country
normalization preserves the original country's total training weight. Missing
quality metadata receives neutral initial weight.
"""
    if kind=='quality_weight':
        lag=np.asarray(frame.s2_gedi_lag_days,dtype=float)
        se=np.asarray(frame.agbd_se,dtype=float)
        lag=np.where(np.isfinite(lag)&(lag>=0),lag,0.)
        se=np.where(np.isfinite(se)&(se>=0),se,0.)
        weights=np.clip(np.exp(-lag/180)/(1+(se/30)**2),.25,1.)
    elif kind=='reference_duplicate_weight':
        key=frame[['lat','lon','agb_mg_ha','gedi_num_days']].copy()
        key['lat']=key.lat.round(4);key['lon']=key.lon.round(4)
        key['agb_mg_ha']=key.agb_mg_ha.round(3)
        keys=key.astype(str).fillna('missing').agg('|'.join,axis=1)
        keys=keys.where(frame.metadata_status=='matched',frame.source_id)
        weights=1/keys.map(keys.value_counts()).to_numpy()
    else:raise ValueError('Unknown weight variant')
    for region in frame.region.unique():
        mask=frame.region.to_numpy()==region
        weights[mask]/=weights[mask].mean()
    return weights
