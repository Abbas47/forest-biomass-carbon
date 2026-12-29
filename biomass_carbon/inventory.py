"""Design-based difference estimation for an explicitly defined finite population.

Requires probability samples (SRS without replacement within each stratum),
fixed predictions for the full population, and independent sample measurements.
This does not turn convenience-sampled GEDI footprints into a forest inventory.
"""
import numpy as np
from scipy.stats import t

def difference_estimate(population_prediction, sample_indices, sample_reference,
                        strata=None, confidence=.95):
    """Equal-area population-unit mean and stratified t-based sampling interval.

No reference/measurement-error contribution is included. Predictions must be
fixed independently of sample responses. Stratum weights are population counts.
The Welch-Satterthwaite interval is approximate for finite samples.
"""
    pred=np.asarray(population_prediction,dtype=float)
    idx=np.asarray(sample_indices)
    y=np.asarray(sample_reference,dtype=float)
    if pred.ndim!=1 or not len(pred) or not np.isfinite(pred).all():raise ValueError('Finite population predictions required')
    if idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer):raise ValueError('Integer sample indices required')
    if len(idx)!=len(y) or len(np.unique(idx))!=len(idx) or np.any(idx<0) or np.any(idx>=len(pred)):raise ValueError('Invalid sample indices')
    if y.ndim!=1 or not np.isfinite(y).all() or not 0<confidence<1:raise ValueError('Invalid reference/confidence')
    group=np.zeros(len(pred),dtype=int) if strata is None else np.asarray(strata)
    if group.shape!=pred.shape:raise ValueError('Strata must cover the population')
    estimate=0.;direct=0.;terms=[];dfs=[]
    for h in np.unique(group):
        mask=group==h;chosen=mask[idx];nh=int(chosen.sum());Nh=int(mask.sum());weight=Nh/len(pred)
        if nh<2 and nh<Nh:raise ValueError('At least two samples per non-census stratum required')
        if nh==0:raise ValueError('Missing sampled stratum')
        residual=y[chosen]-pred[idx[chosen]]
        estimate+=weight*(pred[mask].mean()+residual.mean());direct+=weight*y[chosen].mean()
        term=0. if nh==Nh else weight**2*(1-nh/Nh)*np.var(residual,ddof=1)/nh
        terms.append(term);dfs.append(max(1,nh-1))
    variance=float(sum(terms));denom=sum(v*v/d for v,d in zip(terms,dfs))
    dof=variance**2/denom if denom else np.inf
    half=float(t.ppf((1+confidence)/2,dof)*np.sqrt(variance)) if variance else 0.
    return {'mean':float(estimate),'direct_mean':float(direct),'map_mean':float(pred.mean()),'sampling_se':float(np.sqrt(variance)),'lower':float(estimate-half),'upper':float(estimate+half),'degrees_freedom':float(dof),'population_n':len(pred),'sample_n':len(idx)}
