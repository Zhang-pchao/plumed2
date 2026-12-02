"""Project-local M3 contracts; library weights/FFT remain in molsimflow."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,subprocess,time
import numpy as np
from scipy.integrate import quad
from scipy.stats import t
from molsimflow.postprocess.pimd.weights import frame_log_weights,normalized_log_weights
from molsimflow.postprocess.timeseries import autocorrelation_fft
HERE=Path(__file__).resolve().parent
BIN=HERE/'sampler'
@dataclass(frozen=True)
class Parameters:
    model:int=1
    dim:int=1
    method:int=1
    barrier:float=4.
    tilt:float=0.
    h:float=.025
    gamma:float=1.
    eta:float=0.
    soft:float=0.
    length:int=32

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_config(path,p,seed,production=2**20,burn=2**17,cycles=None,burn_cycles=None):
    cost=1 if p.method==0 else p.length+.5
    n=int(production/cost) if cycles is None else cycles
    b=int(burn/cost) if burn_cycles is None else burn_cycles
    stride=32 if p.method==0 else 1
    n=n//stride*stride
    vals=list(asdict(p).values())+[int(seed),b,b+n,stride]
    text='GMD_M3_V1\n'+' '.join(map(str,vals))+'\n'
    Path(path).write_text(text)
    return {'parameters':asdict(p),'seed':seed,'burn_cycles':b,'production_cycles':n,
            'stride':stride,'configuration_sha256':sha(path)}

def reference(p,domain=4):
    if p.model==0:
        from scipy.special import erf
        return {'mean':[.5,float(erf(.25*np.sqrt(p.barrier/2))),1/p.barrier],'precision':[.02,.02,.05]}
    def weight(x):return np.exp(-p.barrier*(x*x-1)**2-p.tilt*x)
    z=quad(weight,-domain,domain,epsabs=1e-13,epsrel=1e-12,points=[-1,0,1])[0]
    pop=quad(weight,0,domain,epsabs=1e-13)[0]/z
    central=quad(weight,-.25,.25,epsabs=1e-13)[0]/z
    xx=quad(lambda x:x*x*weight(x),-domain,domain,epsabs=1e-13)[0]/z
    means=[pop,central,xx];prec=[.02,.1*central,.05]
    if p.dim==2:means+=[.5];prec+=[.05]
    return {'mean':means,'precision':prec,'partition_x':z,'domain':domain,
            'method':'adaptive quadrature with independent domain enlargement'}

def energy(q,p):
    q=np.asarray(q);x=q[...,0]
    u=.5*p.barrier*x*x if p.model==0 else p.barrier*(x*x-1)**2+p.tilt*x
    if p.model==2:u=u+6*(q[...,1]-.8*x*x)**2
    if p.model==3:u=u+20*(q[...,1]-x)**2
    return u

def observations(d,p):
    x,y=d[:,1],d[:,2]
    a=np.column_stack([x>0,abs(x)<.25,x*x])
    if p.dim==2:
        transverse=6*(y-.8*x*x)**2 if p.model==2 else 20*(y-x)**2
        a=np.column_stack([a,transverse])
    return a

def estimate(d,p,diagnostics=False):
    if d.ndim!=2 or d.shape[1]!=8 or not np.isfinite(d).all() or np.any(np.diff(d[:,0])<=0):
        raise ValueError('Invalid physical endpoint series')
    obs=observations(d,p)
    w=np.exp(normalized_log_weights(frame_log_weights('fixed_bias',bias_energy=d[:,5],kbt=1.)))
    mean=w@obs
    influence=len(d)*w[:,None]*(obs-mean)
    batches={}
    for blocks in (4,8,16):
        size=len(d)//blocks
        if size<8:raise ValueError('Too few observations')
        b=influence[:size*blocks].reshape(blocks,size,-1).mean(axis=1)
        batches[str(blocks)]=(size*b.var(axis=0,ddof=1)).tolist()
    core=np.sign(d[abs(d[:,1])>.5,1])
    result={'mean':mean.tolist(),'batch_asymvar':batches,'frames':len(d),
            'central_count':int(np.sum(abs(d[:,1])<.25)),
            'core_transitions':int(np.count_nonzero(np.diff(core))),
            'kish_ess':float(1/(w@w)),'maximum_weight':float(w.max()),
            'kinetic_mean':float(np.mean(.5*d[:,3]**2+(.5/.05 if p.model==3 else .5)*d[:,4]**2))}
    if diagnostics:
        window=len(d)//8
        estimates=[]
        for i in range(obs.shape[1]):
            acf=autocorrelation_fft(influence[:,i])
            k=min(window,len(acf)-1)
            bart=1-np.arange(1,k+1)/(k+1)
            estimates.append(float(influence[:,i].var()*(1+2*np.dot(bart,acf[1:k+1]))))
        result['bartlett_asymvar']=estimates
    return result

def execute(directory,p,seed,production=2**20,burn=2**17,cycles=None,burn_cycles=None,diagnostics=False):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    cfg=directory/'input.txt';meta=write_config(cfg,p,seed,production,burn,cycles,burn_cycles)
    raw=directory/'samples.bin';state=directory/'state.txt'
    start=time.monotonic()
    r=subprocess.run([str(BIN),str(cfg),str(raw),str(state)],text=True,capture_output=True)
    (directory/'stdout.txt').write_text(r.stdout);(directory/'stderr.txt').write_text(r.stderr)
    if r.returncode:raise RuntimeError(f'Engine failed at {directory}')
    engine=json.loads(r.stdout)
    astart=time.process_time()
    data=np.fromfile(raw,dtype=np.float64).reshape(-1,8)
    result=estimate(data,p,diagnostics)
    result['half']=estimate(data[:len(data)//2],p,False)
    analysis_cpu=time.process_time()-astart
    archive_start=time.process_time()
    np.savez_compressed(directory/'samples.npz',samples=data)
    with np.load(directory/'samples.npz') as z:
        if not np.array_equal(z['samples'],data):raise RuntimeError('Archive mismatch')
    hashes={f:sha(directory/f) for f in ('input.txt','state.txt','samples.npz')}
    archive_cpu=time.process_time()-archive_start
    raw.unlink()
    record={'input':meta,'engine':engine,'analysis_cpu_seconds':analysis_cpu,
            'archive_cpu_seconds':archive_cpu,'wall_seconds':time.monotonic()-start,
            'result':result,'hashes':hashes}
    (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

def score(r,p,blocks=8,kind='force'):
    e=r['result'];tol=np.asarray(reference(p)['precision'])
    v=np.sum(np.asarray(e['batch_asymvar'][str(blocks)])/tol**2)/e['frames']
    cost=r['engine']['production_forces'] if kind=='force' else r['engine']['production_cpu_seconds']+r['analysis_cpu_seconds']
    return float(v*cost)

def ratio(a,b,level=.95):
    a=np.asarray(a);b=np.asarray(b)
    va=a.var(ddof=1)/(len(a)*a.mean()**2);vb=b.var(ddof=1)/(len(b)*b.mean()**2)
    df=(va+vb)**2/(va*va/(len(a)-1)+vb*vb/(len(b)-1))
    width=t.ppf((1+level)/2,df)*np.sqrt(va+vb)
    r=a.mean()/b.mean()
    return {'ratio':float(r),'interval':(r*np.exp([-width,width])).tolist(),'level':level,'df':float(df)}
