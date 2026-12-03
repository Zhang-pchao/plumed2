"""Independent numerical contracts and deliberately failing controls."""
import argparse,json,subprocess,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.stats import t
from core import Parameters,configure,sha,BIN
from reference import potential

def main(root):
    start=time.process_time();root=Path(root);root.mkdir(parents=True,exist_ok=False)
    p=Parameters();cfg=root/'query.txt';configure(cfg,p,1,cycles=100,burn_cycles=0)
    def cmd(args):
        return np.fromstring(subprocess.check_output([str(BIN)]+list(map(str,args)),text=True),sep=' ')
    rng=np.random.default_rng(4041203);points=rng.uniform([-1.4,-.2],[1.,1.9],(50,2));pe=[];ge=[];he=[]
    for q in points:
        U,g,H=potential(q,True);cpp=cmd(['--point',cfg,*q]);pe.append(abs(cpp[0]-U));ge.append(np.max(abs(cpp[1:]-g)))
        delta=1e-5
        gn=np.array([(potential(q+delta*np.eye(2)[j])-potential(q-delta*np.eye(2)[j]))/(2*delta) for j in range(2)])
        hn=np.column_stack([(potential(q+delta*np.eye(2)[j],True)[1]-potential(q-delta*np.eye(2)[j],True)[1])/(2*delta) for j in range(2)])
        he.append(np.max(abs(hn-H))/max(1,np.max(abs(H))))
        assert np.max(abs(gn-g))/max(1,np.max(abs(g)))<2e-7
    assert max(pe)<1e-10 and max(ge)<1e-9 and max(he)<2e-7
    density=[];wrong=[]
    for method in [0,1,2]:
        for eta in [0.,.5]:
            pp=replace(p,method=method,eta=eta,gate=1,alpha=2.,mobility=4.,metric=2.)
            configure(cfg,pp,1,cycles=100,burn_cycles=0)
            def logq(x,y,sign,omit_det=False):
                U,g,_=potential(x,True);D=np.array([pp.metric,1/pp.metric]);s=1-eta;gate=np.exp(-.5*((U-5)/2)**2)
                a=1+pp.mobility*gate if method==2 else 1.
                drift=-a*D*s*g
                if method==2:drift+=pp.mobility*gate*(5-U)/4*D*g
                if method==1:drift+=sign*pp.alpha*gate*s*np.array([g[1],-g[0]])
                v=-np.sum((y-x-pp.h*drift)**2/(4*pp.h*a*D))
                return v if omit_det else v-.5*np.log(4*np.pi*pp.h*a*D).sum()
            for _ in range(15):
                x=rng.uniform([-1.,0],[.7,1.5]);y=x+rng.normal(0,.07,2);sig=1 if rng.random()<.5 else -1
                cpp=cmd(['--density',cfg,*x,*y,sig]);py=[logq(x,y,sig),logq(y,x,-sig)]
                density.append(np.max(abs(cpp-py)))
                if method==2:wrong.append(abs((py[1]-py[0])-(logq(y,x,-sig,True)-logq(x,y,sig,True))))
    assert max(density)<1e-9 and max(wrong)>.01
    # A finite-state lift checks total stationarity, not only tautological pair ratios.
    n=11;pi=np.exp(-rng.uniform(0,3,n));pi/=pi.sum();Q=rng.uniform(.01,1,(2,n,n));Q/=Q.sum(axis=2,keepdims=True)
    def matrix(flip):
        P=np.zeros((2*n,2*n))
        for s in range(2):
            for i in range(n):
                accept=np.minimum(1,pi*Q[1-s,:,i]/(pi[i]*Q[s,i]))
                P[s*n+i,s*n:(s+1)*n]=Q[s,i]*accept
                P[s*n+i,(1-s if flip else s)*n+i]+=1-sum(Q[s,i]*accept)
        return P
    dist=np.tile(pi/2,2);res=np.max(abs(dist@matrix(True)-dist));bad=np.max(abs(dist@matrix(False)-dist))
    assert res<1e-14 and bad>1e-4
    # HMC involution and volume, independent finite differences.
    pp=replace(p,method=3,h=.025,length=7);configure(cfg,pp,1,cycles=100,burn_cycles=0)
    def map_(z):return cmd(['--map',cfg,*z])
    z=np.array([-.3,.7,.8,-.4]);mapped=map_(z);inv=np.max(abs(map_(mapped)-z));eps=1e-6
    jac=np.column_stack([(map_(z+eps*np.eye(4)[j])-map_(z-eps*np.eye(4)[j]))/(2*eps) for j in range(4)])
    determinant=abs(np.linalg.det(jac));assert inv<1e-10 and abs(determinant-1)<1e-6
    restart={}
    for method in range(7):
        d=root/f'restart-{method}';d.mkdir();pp=replace(p,method=method,gate=1,mobility=2.,length=3,h=.001)
        configure(d/'input',pp,123,cycles=1024,burn_cycles=0)
        def run(name,stop,old=None):
            args=[str(BIN),str(d/'input'),str(d/(name+'.bin')),str(d/(name+'.state')),str(stop)]
            if old:args+=[str(d/(old+'.state'))]
            return subprocess.run(args,capture_output=True,text=True)
        full=run('full',1024);a=run('part1',511);b=run('part2',1024,'part1')
        assert full.returncode==a.returncode==b.returncode==0
        assert (d/'full.bin').read_bytes()==(d/'part1.bin').read_bytes()+(d/'part2.bin').read_bytes()
        assert (d/'full.state').read_bytes()==(d/'part2.state').read_bytes()
        assert (d/'full.bin.moments').read_bytes()==(d/'part1.bin.moments').read_bytes()+(d/'part2.bin.moments').read_bytes()
        assert run('full',1024).returncode!=0
        text=(d/'part1.state').read_text();(d/'bad.state').write_text(text[:100]);assert run('badout',1024,'bad').returncode!=0
        configure(d/'input',replace(pp,h=.0011),123,cycles=1024,burn_cycles=0);assert run('mismatch',1024,'part1').returncode!=0
        restart[str(method)]='PASS'
    # Zero-field GMALA and MALA positions are exactly identical with coupled streams.
    positions=[]
    for method in [0,1]:
        pp=replace(p,method=method,alpha=0.);f=root/f'zero-{method}'
        configure(str(f)+'.in',pp,444,cycles=4096,burn_cycles=0)
        subprocess.run([str(BIN),str(f)+'.in',str(f)+'.bin',str(f)+'.state'],check=True,capture_output=True)
        positions.append(np.fromfile(str(f)+'.bin').reshape(-1,6)[:,1:4])
    assert np.array_equal(*positions)
    # Full endpoint weighting equals streaming sufficient statistics, including rejection repeats.
    from core import estimate
    from reference import observables
    from molsimflow.postprocess.pimd.weights import frame_log_weights,normalized_log_weights
    stream_error=[]
    for eta in [0.,.5]:
        f=root/f'stream-{eta}';pp=replace(p,eta=eta)
        configure(str(f)+'.in',pp,2003,cycles=32768,burn_cycles=1024,trace_limit=65536)
        subprocess.run([str(BIN),str(f)+'.in',str(f)+'.bin',str(f)+'.state'],check=True,capture_output=True)
        data=np.fromfile(str(f)+'.bin').reshape(-1,6);m=np.fromfile(str(f)+'.bin.moments').reshape(-1,13)
        w=np.exp(normalized_log_weights(frame_log_weights('fixed_bias',bias_energy=-eta*data[:,3],kbt=1.)))
        stream_error.append(float(np.max(abs(w@observables(data[:,1:3],data[:,3])-estimate(m,pp)['mean']))))
    assert max(stream_error)<1e-12
    harmonic={}
    for method,alpha,h in [(0,0,.2),(1,2,.1),(1,4,.1),(2,0,.1),(3,0,.2)]:
        means=[]
        for rep in range(8):
            pp=replace(p,model=0,method=method,alpha=alpha,h=h,mobility=4.,length=5)
            f=root/f'harmonic-{method}-{alpha}-{rep}'
            configure(str(f)+'.in',pp,600000+method*10000+int(alpha)*100+rep,cycles=65536,burn_cycles=4096)
            r=subprocess.run([str(BIN),str(f)+'.in',str(f)+'.bin',str(f)+'.state'],check=True,capture_output=True,text=True)
            assert json.loads(r.stdout)['invalid']==0
            q=np.fromfile(str(f)+'.bin').reshape(-1,6)[:,1:3]
            means.append(np.r_[q.mean(axis=0),(q*q).mean(axis=0),(q[:,0]*q[:,1]).mean()])
        means=np.array(means);err=means.mean(axis=0)-[0,0,1,1,0];half=t.ppf(1-.05/50,7)*means.std(axis=0,ddof=1)/np.sqrt(8)
        harmonic[f'{method}-{alpha}']={'error':err.tolist(),'simultaneous_half_width':half.tolist(),'pass':bool(np.all(abs(err)+half<.09))}
    assert all(v['pass'] for v in harmonic.values())
    result={'status':'PASS','point_energy_max':max(pe),'point_gradient_max':max(ge),'hessian_relative_max':max(he),
      'density_max_error':max(density),'omitted_determinant_control_max_error':max(wrong),'lift_stationarity_max':res,
      'wrong_no_flip_stationarity_error':bad,'HMC_inverse_error':inv,'HMC_volume_error':abs(determinant-1),
      'zero_field_exact':True,'streaming_mean_max_error':max(stream_error),'restart':restart,'harmonic':harmonic,'cpu_seconds':time.process_time()-start,
      'source_sha256':{f.name:sha(f) for f in BIN.parent.glob('*') if f.is_file() and not f.name.endswith('.orig')}}
    (root/'QUALIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output');main(ap.parse_args().output)
