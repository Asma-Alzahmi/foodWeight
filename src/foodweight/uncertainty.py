import numpy as np
def interval(volume_ml,density_g_ml,volume_sd=0,density_sd=0,samples=5000,seed=42):
    rng=np.random.default_rng(seed); v=np.maximum(0,rng.normal(volume_ml,volume_sd,samples)); d=np.maximum(0,rng.normal(density_g_ml,density_sd,samples)); q=np.percentile(v*d,[5,95]); return tuple(map(float,q))
