"""Additional estimator and partial-block restart checks, independent of campaign."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from core import Parameters,configure,BIN,estimate
from reference import observables
from molsimflow.postprocess.pimd.weights import frame_log_weights,normalized_log_weights

def main(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);p=Parameters(eta=.5,gate=1,alpha=2.)
    configure(root/'input',p,451,cycles=65536,burn_cycles=1024,trace_limit=65536)
    def run(name,stop,old=None):
        args=[str(BIN),str(root/'input'),str(root/(name+'.bin')),str(root/(name+'.state')),str(stop)]
        if old:args.append(str(root/(old+'.state')))
        r=subprocess.run(args,text=True,capture_output=True);assert r.returncode==0,r.stderr
    run('full',66560);run('part1',1937);run('part2',66560,'part1')
    for suffix in ['.bin','.bin.moments']:
        assert (root/('full'+suffix)).read_bytes()==(root/('part1'+suffix)).read_bytes()+(root/('part2'+suffix)).read_bytes()
    assert (root/'full.state').read_bytes()==(root/'part2.state').read_bytes()
    data=np.fromfile(root/'full.bin').reshape(-1,6);m=np.fromfile(root/'full.bin.moments').reshape(-1,13)
    w=np.exp(normalized_log_weights(frame_log_weights('fixed_bias',bias_energy=-p.eta*data[:,3],kbt=1.)))
    obs=observables(data[:,1:3],data[:,3]);mu=w@obs;psi=len(w)*w[:,None]*(obs-mu)
    result=estimate(m,p);errors=[]
    for k in (4,8,16,32):
        size=len(w)//k;blocks=psi.reshape(k,size,5).mean(axis=1)
        v=blocks.var(axis=0,ddof=1)/k
        v2=np.asarray(result['batch_asymvar'][str(k)])/result['frames']
        errors.append(float(np.max(abs(v-v2)/np.maximum(v,1e-15))))
    assert max(errors)<1e-10
    # Gaussian exact harmonic continuous and Euler discrete oracles.
    from scipy.linalg import solve_continuous_lyapunov,solve_discrete_lyapunov
    oracle=[];E=np.array([[0,1],[-1,0]])
    for alpha in [0,.5,1,2,4]:
        B=np.eye(2)-alpha*E;C=solve_continuous_lyapunov(B,2*np.eye(2))
        av=2*np.linalg.inv(B)[0,0];h=.05;M=np.eye(2)-h*B
        Ce=solve_discrete_lyapunov(M,2*h*np.eye(2));exact=1/(1-h*(1+alpha**2)/2)
        assert np.max(abs(C-np.eye(2)))<1e-13 and abs(av-2/(1+alpha**2))<1e-13
        assert np.max(abs(Ce-exact*np.eye(2)))<1e-12
        oracle.append({'alpha':alpha,'continuous_qx_asymvar':float(av),'Euler_covariance_scale':exact,'step':h})
    out={'status':'PASS','partial_fine_block_restart':'byte-identical','all_endpoint_weighted_batch_variance_relative_error':max(errors),
       'harmonic_oracles':oracle,'fine_blocks':len(m),'endpoints':len(data)}
    (root/'CONTRACTS.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root');main(ap.parse_args().root)
