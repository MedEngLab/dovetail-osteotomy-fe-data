"""Statistical helpers for elementwise von Mises stresses and element volumes."""
import numpy as np

def volume_weighted_median(values, volumes):
    """50th percentile by cumulative element volume rather than element count.

    The input element stress is still an approximate single value per cell;
    this does not turn the analysis into integration-point stress recovery.
    """
    x=np.asarray(values,float);v=np.asarray(volumes,float)
    if not len(x) or len(x)!=len(v) or np.any(v<=0) or not np.all(np.isfinite(x)):
        raise ValueError('Expected nonempty finite stresses and positive cell volumes')
    order=np.argsort(x)
    return float(x[order][np.searchsorted(np.cumsum(v[order]),.5*v.sum(),side='left')])
