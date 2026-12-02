"""M3 physical endpoint / nonlinear-CV PMF check using existing molsimflow."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import t
from molsimflow.postprocess.umbrella_wham import histogram_pmf
from molsimflow.postprocess.pimd.weights import frame_log_weights,normalized_log_weights
from core import sha
EDGES=np.array([-4.,-1.25,-1.05,-.95,-.75,-.25,-.05,.05,.25,.75,.95,1.05,1.25,4.])
S_EDGES=EDGES+.25*EDGES**3
def run(root,output):
    root=Path(root);start=time.process_time();rows=[];hashes={};maxjac=0.
    for path in sorted(root.glob('case1-h0/r*/samples.npz')):
        with np.load(path) as a:d=a['samples']
        x=d[:,1];s=x+.25*x**3
        lw=frame_log_weights('fixed_bias',bias_energy=d[:,5],kbt=1.)
        shifted=frame_log_weights('fixed_bias',bias_energy=d[:,5]+321,kbt=1.)
        assert np.allclose(normalized_log_weights(lw),normalized_log_weights(shifted),rtol=0,atol=1e-12)
        hx=histogram_pmf(x,lw,EDGES,1.,reference_coordinate=1.)
        hs=histogram_pmf(s,lw,S_EDGES,1.,reference_coordinate=(S_EDGES[10]+S_EDGES[11])/2)
        assert np.array_equal(hx.raw_counts,hs.raw_counts)
        finite=np.isfinite(hx.free_energy)&np.isfinite(hs.free_energy)
        correction=np.log(np.diff(S_EDGES)/np.diff(EDGES));correction-=correction[10]
        err=float(np.max(abs(hs.free_energy[finite]-hx.free_energy[finite]-correction[finite])))
        maxjac=max(maxjac,err)
        rows.append({'replica':path.parent.name,'counts':hx.raw_counts.tolist(),
                     'checked_fes':hx.free_energy[[2,6]].tolist(),'mapped_fes':hs.free_energy[[2,6]].tolist()})
        hashes[str(path)]=sha(path)
    b=.2/(8.617333262145e-5*300)
    probabilities=np.array([quad(lambda x:np.exp(-b*(x*x-1)**2),lo,hi,epsabs=1e-13)[0] for lo,hi in zip(EDGES[:-1],EDGES[1:])])
    free=-np.log(probabilities/np.diff(EDGES));free-=free[10]
    x=np.array([r['checked_fes'] for r in rows]);delta=x.mean(axis=0)-free[[2,6]]
    half=t.ppf(1-.05/4,len(rows)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(rows))
    result={'input_root':str(root),'replicas':len(rows),'kbt':1,'bin_edges_x':EDGES.tolist(),
       'checked_bin_indices':[2,6],'reference_bin_index':10,'reference_bin_free_energy':free.tolist(),
       'error_kbt':delta.tolist(),'simultaneous_half_width':half.tolist(),'tolerance_kbt':.05,
       'pass':(abs(delta)+half<.05).tolist(),'jacobian_max_error':maxjac,
       'claim':'Two declared bins, original M1 bin contract; not pointwise or globally converged FES.',
       'cpu_seconds':time.process_time()-start,'replica_data':rows,'input_sha256':hashes}
    assert maxjac<1e-11
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['replica_data','input_sha256']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('output');a=p.parse_args();run(a.root,a.output)
