# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
"""Project-specific estimator policy; reusable FFT/weights remain in molsimflow."""
import numpy as np
from scipy.stats import t
from molsimflow.postprocess.timeseries import autocorrelation_fft, statistical_inefficiency
from molsimflow.postprocess.pimd.weights import frame_log_weights, normalized_log_weights

OBSERVABLES=['positive_basin','central_region','x_squared','transverse_energy']

def batch_asymvar(influence, interval, block_time):
    size=int(round(block_time/interval)); n=len(influence)//size
    if n<4: raise ValueError('At least four complete blocks are required')
    blocks=influence[:n*size].reshape(n,size,-1).mean(axis=1)
    return block_time*blocks.var(axis=0,ddof=1)

def hac_asymvar(values, interval, window_time):
    acf=autocorrelation_fft(values)
    n=min(int(round(window_time/interval)),len(values)-1)
    weights=1-np.arange(1,n+1)/(n+1)
    raw=interval*values.var()*(1+2*np.dot(weights,acf[1:n+1]))
    # Do not clamp anticorrelation to an independent-sample variance.
    return float(raw)

def estimate(data,p,reference,blocks=(2000,4000,8000),interval=.5,diagnostics=True):
    if data.shape[1]!=18 or not np.isfinite(data).all() or not np.all(np.diff(data[:,0])>0):
        raise ValueError('Invalid finite physical frame sequence')
    x,y=data[:,1],data[:,2]
    transverse=6*(y-.8*x*x)**2 if p.model=='curved' else 20*(y-x)**2
    obs=np.column_stack([x>0,abs(x)<.25,x*x,transverse])
    w=np.exp(normalized_log_weights(frame_log_weights('fixed_bias',bias_energy=data[:,14],kbt=1)))
    mean=w@obs
    influence=len(w)*w[:,None]*(obs-mean)
    estimates={str(b):batch_asymvar(influence,interval,b).tolist() for b in blocks}
    core=np.sign(x[abs(x)>.5])
    out={'mean':mean.tolist(),'batch_asymvar':estimates,'frames':len(data),
         'kinetic_mean':float(data[:,16].mean()),'kish_ess':float(1/(w@w)),
         'core_transitions':int(np.count_nonzero(np.diff(core))),
         'positive_weight_extreme':float(w.max()),'sample_interval':interval,
         'variance_unit':'time * variance of recorded self-normalized estimator',
         'precision':reference['precision'],'target':reference['mean']}
    if diagnostics:
        out['hac_asymvar']=[hac_asymvar(influence[:,i],interval,blocks[len(blocks)//2]) for i in range(4)]
        out['ips_diagnostic_asymvar']=[
            interval*influence[:,i].var()*statistical_inefficiency(
                autocorrelation_fft(influence[:,i]),method='initial_positive_pair') for i in range(4)]
    return out

def ratio_ci(a,b,level=.95):
    """Ratio of independent positive means; delta log CI with Welch degrees of freedom."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if min(len(a),len(b))<8 or min(a.mean(),b.mean())<=0:raise ValueError('Invalid ratio samples')
    va=a.var(ddof=1)/(len(a)*a.mean()**2);vb=b.var(ddof=1)/(len(b)*b.mean()**2)
    df=(va+vb)**2/(va*va/(len(a)-1)+vb*vb/(len(b)-1)) if va+vb else 1e9
    width=t.ppf((1+level)/2,df)*np.sqrt(va+vb)
    r=a.mean()/b.mean()
    return {'ratio':float(r),'ci95':(r*np.exp([-width,width])).tolist(),'df':float(df),
            'method':'independent-arm log-delta Welch interval; finite-sample approximation'}

def mean_ci(values):
    a=np.asarray(values); se=a.std(axis=0,ddof=1)/np.sqrt(len(a))
    return a.mean(axis=0),t.ppf(.975,len(a)-1)*se

def independent_difference(a,b):
    a=np.asarray(a);b=np.asarray(b)
    va=a.var(axis=0,ddof=1)/len(a);vb=b.var(axis=0,ddof=1)/len(b)
    df=(va+vb)**2/(va*va/(len(a)-1)+vb*vb/(len(b)-1))
    half=t.ppf(.975,df)*np.sqrt(va+vb)
    return a.mean(axis=0)-b.mean(axis=0),half
