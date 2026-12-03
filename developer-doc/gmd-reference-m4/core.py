"""M4 project contracts; molsimflow owns stable weights and FFT."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,subprocess,time,resource
import numpy as np
from scipy.stats import t
from molsimflow.postprocess.pimd.weights import frame_log_weights,normalized_log_weights
from molsimflow.postprocess.timeseries import autocorrelation_fft
from reference import observables,TOL
HERE=Path(__file__).resolve().parent;BIN=HERE/'sampler'
@dataclass(frozen=True)
class Parameters:
    model:int=1
    method:int=1
    eta:float=0.
    h:float=.002
    alpha:float=1.
    gate:int=0
    mobility:float=0.
    metric:float=1.
    gamma:float=1.
    length:int=1

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def configure(path,p,seed,production=2**20,burn=2**17,cycles=None,burn_cycles=None,trace_limit=4096):
    cost=p.length+.5 if p.method==3 else 1.
    n=int(production/cost) if cycles is None else cycles
    b=int(burn/cost) if burn_cycles is None else burn_cycles
    stride=max(1,2**int(np.ceil(np.log2(max(1,n/trace_limit)))))
    align=max(stride,1024) if n>=1024 else stride
    n=n//align*align
    text='GMD_M4_V1\n'+' '.join(map(str,list(asdict(p).values())+[seed,b,b+n,stride]))+'\n'
    Path(path).write_text(text)
    return {'parameters':asdict(p),'seed':seed,'burn_cycles':b,'production_cycles':n,'stride':stride,'config_sha256':sha(path)}

def estimate(m,p,diagnostics=False):
    if m.ndim!=2 or m.shape[1]!=13 or not np.isfinite(m).all() or np.any(m[:,0]<=0) or np.any(m[:,1]<=0):
        raise ValueError('Invalid sufficient statistics')
    if not np.all(m[:,0]==m[0,0]):raise ValueError('Unequal fine block lengths')
    w=np.exp(normalized_log_weights(np.log(m[:,1])))
    obs=m[:,2:7]/m[:,1,None];mean=w@obs
    influence=len(m)*w[:,None]*(obs-mean)
    batches={}
    for blocks in (4,8,16,32):
        size=len(m)//blocks
        if size<8:raise ValueError('Insufficient blocks')
        batch=influence[:size*blocks].reshape(blocks,size,-1).mean(axis=1)
        batches[str(blocks)]=(size*batch.var(axis=0,ddof=1)).tolist()
    probs=np.array([mean[0],mean[1],1-mean[0]-mean[1]])
    fes=[None,None] if np.any(probs<=0) else (-np.log(probs[1:]/probs[0])).tolist()
    result={'mean':mean.tolist(),'batch_asymvar':batches,'frames':len(m),'endpoint_count':int(m[:,0].sum()),
      'region_counts':m[:,7:10].sum(axis=0).astype(int).tolist(),'region_transitions':int(m[:,10].sum()),
      'free_energy_contrasts':fes,'kish_ess':float(m[:,1].sum()**2/m[:,11].sum()),
      'maximum_block_weight':float(w.max()),'production_acceptance':float(m[:,12].sum()/m[:,0].sum())}
    if diagnostics:
        spectral={str(k):[] for k in (32,64)}
        for i in range(5):
            acf=autocorrelation_fft(influence[:,i]);var=influence[:,i].var()
            for div in (32,64):
                k=len(m)//div
                spectral[str(div)].append(float(var*(1+2*np.dot(1-np.arange(1,k+1)/(k+1),acf[1:k+1]))))
        result['bartlett_asymvar']=spectral
    return result

def execute(directory,p,seed,production=2**20,burn=2**17,diagnostics=False):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    meta=configure(directory/'input.txt',p,seed,production,burn)
    raw=directory/'samples.bin';start=time.monotonic()
    child0=resource.getrusage(resource.RUSAGE_CHILDREN)
    r=subprocess.run([str(BIN),str(directory/'input.txt'),str(raw),str(directory/'state.txt')],text=True,capture_output=True)
    child1=resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu=(child1.ru_utime+child1.ru_stime)-(child0.ru_utime+child0.ru_stime)
    (directory/'stdout.txt').write_text(r.stdout);(directory/'stderr.txt').write_text(r.stderr)
    if r.returncode:
        record={'input':meta,'failure':r.stderr,'returncode':r.returncode,'child_cpu_seconds':child_cpu,'wall_seconds':time.monotonic()-start}
        (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n');return record
    engine=json.loads(r.stdout);a=time.process_time();data=np.fromfile(raw,dtype=np.float64).reshape(-1,6)
    m=np.fromfile(str(raw)+'.moments',dtype=np.float64).reshape(-1,13)
    result=estimate(m,p,diagnostics);result['half']=estimate(m[:len(m)//2],p)
    acpu=time.process_time()-a
    start_archive=time.process_time()
    np.savez_compressed(directory/'samples.npz',samples=data,moments=m)
    with np.load(directory/'samples.npz') as z:
        if not np.array_equal(z['samples'],data) or not np.array_equal(z['moments'],m):raise RuntimeError('archive mismatch')
    hashes={f:sha(directory/f) for f in ('input.txt','state.txt','samples.npz')}
    archive=time.process_time()-start_archive;raw.unlink();Path(str(raw)+'.moments').unlink()
    record={'input':meta,'child_cpu_seconds':child_cpu,'engine':engine,'result':result,'analysis_cpu_seconds':acpu,
      'archive_cpu_seconds':archive,'wall_seconds':time.monotonic()-start,'hashes':hashes}
    (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n');return record

def score(r,blocks=16,kind='force'):
    if 'failure' in r:return float('inf')
    e=r['result'];v=np.sum(np.asarray(e['batch_asymvar'][str(blocks)])/TOL**2)/e['frames']
    cost=r['engine']['production_forces'] if kind=='force' else r['engine']['production_cpu_seconds']+r['analysis_cpu_seconds']
    return float(v*cost)

def ratio(a,b,level=.95):
    a=np.asarray(a);b=np.asarray(b);va=a.var(ddof=1)/(len(a)*a.mean()**2);vb=b.var(ddof=1)/(len(b)*b.mean()**2)
    df=(va+vb)**2/(va*va/(len(a)-1)+vb*vb/(len(b)-1));r=a.mean()/b.mean()
    h=t.ppf((1+level)/2,df)*np.sqrt(va+vb)
    return {'ratio':float(r),'interval':(r*np.exp([-h,h])).tolist(),'level':level,'df':float(df)}
