"""Independent local-linearized proposal density and exact harmonic oracles."""
from pathlib import Path
from dataclasses import replace
import argparse,json,subprocess
import numpy as np
from scipy.stats import t
from core import Parameters,configure,BIN,execute
from reference import potential

def main(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(9051203)
    E=np.array([[0.,1.],[-1.,0.]])
    errors=[];bad=[]
    for method in [5,6]:
        for gate in [0,1]:
            p=Parameters(method=method,eta=.5,h=.032,alpha=2.,gate=gate,metric=2.)
            cfg=root/f'query-{method}-{gate}';configure(cfg,p,1,cycles=100,burn_cycles=0)
            def density(x,y,sign,omit_det=False):
                U,g,H=potential(x,True);s=1-p.eta;D=np.diag([p.metric,1/p.metric]);k=sign*p.alpha if method==5 else 0.
                G=np.exp(-.5*((U-5)/2)**2) if gate else 1.;Gp=G*(5-U)/4 if gate else 0.
                drift=-s*D@g+k*G*s*E@g
                J=-s*D@H+k*s*E@(G*H+Gp*np.outer(g,g))
                M=np.eye(2)-p.h/2*J
                if abs(np.linalg.det(M))<1e-6 or np.max(abs(M))>1e6:M=np.eye(2)
                covariance=2*p.h*np.linalg.solve(M,D)@np.linalg.inv(M).T
                mean=x+np.linalg.solve(M,p.h*drift);delta=y-mean
                out=-.5*(delta@np.linalg.solve(covariance,delta)+2*np.log(2*np.pi))
                if not omit_det:out-=.5*np.linalg.slogdet(covariance)[1]
                return out
            for _ in range(40):
                x=rng.uniform([-1,0],[.7,1.5]);y=x+rng.normal(0,.1,2);sign=int(rng.choice([-1,1]))
                cpp=np.fromstring(subprocess.check_output([str(BIN),'--density',str(cfg),*map(str,[*x,*y,sign])],text=True),sep=' ')
                py=np.array([density(x,y,sign),density(y,x,-sign)])
                errors.append(float(np.max(abs(cpp-py))/max(1,np.max(abs(py)))))
                bad.append(float(abs((py[1]-py[0])-(density(y,x,-sign,True)-density(x,y,sign,True)))))
    assert max(errors)<1e-10 and max(bad)>.1
    oracles=[]
    for alpha in [0.,1.,4.]:
        for h in [.01,.1,.5,1.]:
            p=Parameters(model=0,method=5,h=h,alpha=alpha,metric=2.)
            cfg=root/'harmonic-query';configure(cfg,p,1,cycles=100,burn_cycles=0)
            D=np.diag([2.,.5]);F=-D+alpha*E;M=np.eye(2)-h/2*F
            R=np.linalg.solve(M,np.eye(2)+h/2*F);C=2*h*np.linalg.solve(M,D)@np.linalg.inv(M).T
            residual=float(np.max(abs(R@R.T+C-np.eye(2))))
            x=rng.normal(size=2);y=rng.normal(size=2)
            logs=np.fromstring(subprocess.check_output([str(BIN),'--density',str(cfg),*map(str,[*x,*y,1])],text=True),sep=' ')
            logR=-.5*(y@y-x@x)+logs[1]-logs[0]
            assert residual<1e-13 and abs(logR)<1e-11
            oracles.append({'alpha':alpha,'h':h,'stationary_covariance_error':residual,'log_acceptance_error':float(logR)})
    pos=[]
    for method in [5,6]:
        p=Parameters(method=method,alpha=0.,h=.04);f=root/f'zero-{method}'
        configure(str(f)+'.in',p,655,cycles=4096,burn_cycles=0)
        subprocess.run([str(BIN),str(f)+'.in',str(f)+'.bin',str(f)+'.state'],check=True,capture_output=True)
        pos.append(np.fromfile(str(f)+'.bin').reshape(-1,6)[:,1:4])
    assert np.array_equal(*pos)
    moments=[];accept=[]
    for rep in range(16):
        p=Parameters(model=0,method=5,h=.2,alpha=2.,metric=2.)
        f=root/f'stationary-{rep}';configure(str(f)+'.in',p,651000+rep,cycles=65536,burn_cycles=4096,trace_limit=65536)
        run=subprocess.run([str(BIN),str(f)+'.in',str(f)+'.bin',str(f)+'.state'],check=True,capture_output=True,text=True)
        engine=json.loads(run.stdout);assert engine['invalid']==0 and engine['accepted']==engine['cycles']
        q=np.fromfile(str(f)+'.bin').reshape(-1,6)[:,1:3]
        moments.append(np.r_[q.mean(axis=0),(q*q).mean(axis=0),(q[:,0]*q[:,1]).mean()]);accept.append(engine['accepted']/engine['cycles'])
    v=np.array(moments);err=v.mean(axis=0)-[0,0,1,1,0];half=t.ppf(1-.05/10,15)*v.std(axis=0,ddof=1)/4
    assert np.all(abs(err)+half<.04)
    result={'status':'PASS','relative_density_error':max(errors),'omit_covariance_determinant_control_error':max(bad),
      'zero_field_exact':True,'harmonic_oracles':oracles,'harmonic_error':err.tolist(),'harmonic_simultaneous_half_width':half.tolist(),
      'harmonic_acceptance':accept,'scope':'Local Gaussian kernel; no nonlinear root or implicit-solver uniqueness assumption.'}
    (root/'LINEARIZED_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root');main(ap.parse_args().root)
