"""Label-independent footprint-support summaries on the cached 10 m grid."""
import numpy as np
import pandas as pd

def circle_weights(size=5,pixel_m=10.,radius_m=12.5,offsets=((0.,0.),),subpixels=80):
    if size%2!=1 or size<3 or pixel_m<=0 or radius_m<=0 or subpixels<2 or not offsets:raise ValueError('Invalid footprint geometry')
    if any(radius_m+max(abs(dx),abs(dy))>size*pixel_m/2 for dy,dx in offsets):raise ValueError('Footprint extends beyond summary grid')
    centres=(np.arange(size)-size//2)*pixel_m
    within=(np.arange(subpixels)+.5)/subpixels*pixel_m-pixel_m/2
    weights=np.zeros((size,size))
    for dy,dx in offsets:
        for row,y in enumerate(centres):
            for col,x in enumerate(centres):
                weights[row,col]+=np.mean((y+within[:,None]-dy)**2+(x+within[None,:]-dx)**2<=radius_m**2)
    return weights/weights.sum()

def footprint_features(images,weights,prefix='footprint'):
    """Area-weighted means/stds for S2, radar, elevation and forest coverage.

Coordinates locate a shot within its central source pixel; precise subpixel
phase/geolocation uncertainty is unavailable. These are geometric sensitivity
variants, not claimed registration corrections. Finite-data fractions retained.
"""
    size=weights.shape[0];a=(images.shape[-1]-size)//2;b=a+size
    result=[]
    for start in range(0,len(images),512):
        x=np.asarray(images[start:start+512,:,a:b,a:b],dtype=float)
        valid=np.isfinite(x);w=valid*weights[None,None]
        den=w.sum(axis=(-1,-2));safe=np.where(den>0,den,np.nan)
        mean=(np.where(valid,x,0)*w).sum(axis=(-1,-2))/safe
        var=(np.where(valid,(x-mean[...,None,None])**2,0)*w).sum(axis=(-1,-2))/safe
        data={f'{prefix}_ch{j}_mean':mean[:,j] for j in range(x.shape[1])}
        data.update({f'{prefix}_ch{j}_std':np.sqrt(var[:,j]) for j in range(x.shape[1]-1)})
        data[f'{prefix}_optical_valid']=den[:,:12].mean(axis=1)
        result.append(pd.DataFrame(data))
    return pd.concat(result,ignore_index=True)
