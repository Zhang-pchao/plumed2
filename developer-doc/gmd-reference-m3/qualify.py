"""Independent deterministic and statistical qualification for the M3 map."""
import argparse,json,subprocess
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.signal import lfilter
from core import Parameters,write_config,energy,reference,BIN,sha,estimate
def call(args,ok=True):
    r=subprocess.run([str(BIN),*map(str,args)],capture_output=True,text=True)
    if ok and r.returncode:raise RuntimeError(r.stderr)
    return r
def mapping(config,z,p,n,asym=0):
    q=[z[0],0.] if p.dim==1 else list(z[:2])
    mom=[z[1],0.] if p.dim==1 else list(z[2:])
    r=json.loads(call(['--map',config,*q,*mom,n,asym]).stdout)
    return np.array([r['q'][0],r['p'][0]]) if p.dim==1 else np.array(r['q']+r['p']),r
def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(30001);derivatives=[];inverse=[];jacobians=[];ledger=[]
    for model in range(4):
        p=Parameters(model=model,dim=1 if model<2 else 2,barrier=4.,tilt=.6 if model else 0.,soft=.6,h=.01)
        cfg=out/f'model{model}.txt';write_config(cfg,p,42,cycles=500,burn_cycles=0)
        assert np.max(abs(np.array(reference(p,3)['mean'])-reference(p,4)['mean']))<1e-11
        for _ in range(6):
            q=rng.normal(0,.5,2);q[1]=q[1] if p.dim==2 else 0
            point=json.loads(call(['--point',cfg,*q,'json']).stdout)
            for j in range(p.dim):
                e=np.eye(2)[j]*1e-5
                fd=(energy(q+e,p)-energy(q-e,p))/(2e-5)
                derivatives.append(float(abs(fd+point['force'][j])))
            z=np.concatenate([q[:p.dim],rng.normal(0,.5,p.dim)])
            dest,r=mapping(cfg,z,p,17)
            back,_=mapping(cfg,dest,p,17)
            inverse.append(float(np.max(abs(z-back))))
            jac=np.column_stack([(mapping(cfg,z+np.eye(len(z))[j]*1e-5,p,17)[0]-
                mapping(cfg,z-np.eye(len(z))[j]*1e-5,p,17)[0])/(2e-5) for j in range(len(z))])
            jacobians.append(float(abs(abs(np.linalg.det(jac))-1)))
            ledger.append(abs(r['delta_h']-r['protocol_work']-r['shadow_work']))
    assert max(derivatives)<2e-7
    assert max(inverse)<1e-10
    assert max(jacobians)<2e-5
    assert max(ledger)<1e-10
    # Intentionally wrong one-sided schedule: the simple involution must fail.
    p=Parameters(soft=.9);cfg=out/'asymmetric.txt';write_config(cfg,p,123,cycles=500,burn_cycles=0)
    z=np.array([.7,.8]);dest,_=mapping(cfg,z,p,32,1);back,_=mapping(cfg,dest,p,32,1)
    asymmetric_error=float(max(abs(back-z)));assert asymmetric_error>1e-5
    restart=[]
    for method in (0,1):
        p=Parameters(method=method,soft=.9 if method else 0.)
        cfg=out/f'restart{method}.txt';write_config(cfg,p,778,cycles=512,burn_cycles=0)
        full=out/f'full{method}';part=out/f'part{method}';tail=out/f'tail{method}'
        call([cfg,str(full)+'.bin',str(full)+'.state'])
        call([cfg,str(part)+'.bin',str(part)+'.state','-',73])
        call([cfg,str(tail)+'.bin',str(tail)+'.state',str(part)+'.state'])
        assert Path(str(full)+'.bin').read_bytes()==Path(str(part)+'.bin').read_bytes()+Path(str(tail)+'.bin').read_bytes()
        assert Path(str(full)+'.state').read_bytes()==Path(str(tail)+'.state').read_bytes()
        bad=out/f'bad{method}.txt';bad.write_text(Path(str(part)+'.state').read_text()[:90])
        assert call([cfg,out/'bad.bin',out/'bad.state',bad],False).returncode
        mismatch=out/f'mismatch{method}.txt';write_config(mismatch,replace(p,h=p.h/2),778,cycles=512,burn_cycles=0)
        assert call([mismatch,out/'mismatch.bin',out/'mismatch.state',str(part)+'.state'],False).returncode
        assert call([cfg,str(full)+'.bin',out/'overwrite.state'],False).returncode
        restart.append({'method':method,'exact_state_and_series':True,'refusal':True})
    # Analytic AR controls validate the exact estimator used below, including negative correlation.
    controls=[]
    for phi in (-.8,.95):
        z=lfilter([np.sqrt(1-phi*phi)],[1,-phi],rng.normal(size=2**20))[4096:]
        n=len(z);size=n//128
        batch=size*z[:128*size].reshape(128,size).mean(axis=1).var(ddof=1)
        from molsimflow.postprocess.timeseries import autocorrelation_fft
        acf=autocorrelation_fft(z);w=4096
        hac=z.var()*(1+2*np.dot(1-np.arange(1,w+1)/(w+1),acf[1:w+1]))
        truth=(1+phi)/(1-phi)
        assert abs(batch/truth-1)<.4 and abs(hac/truth-1)<.25
        controls.append({'phi':phi,'truth':truth,'batch':batch,'bartlett':hac})
    report={'status':'PASS','source_sha256':{p.name:sha(p) for p in BIN.parent.glob('*') if p.is_file()},
      'force_derivative_max_error':max(derivatives),'involution_max_error':max(inverse),
      'volume_max_error':max(jacobians),'work_ledger_max_error':max(ledger),
      'asymmetric_negative_control_error':asymmetric_error,'restart':restart,'variance_controls':controls,
      'claim':'Deterministic map and estimator checks only; stationary validation is separate.'}
    (out/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output');run(ap.parse_args().output)
