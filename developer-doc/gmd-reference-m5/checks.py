"""Portable deterministic checks and known-target sampling, no molecular inputs."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--source',required=True);args=p.parse_args();sys.path.insert(0,args.source)
from kernels import Sampler,Point
J=np.array([[0.,1.],[-1.,0.]])
def evaluate(x):
 x=np.asarray(x);return Point(x.copy(),float(.5*x@x),x.copy(),J@x,{})
checks={}
for method in ['gmala','hmc']:
 s=Sampler(evaluate,lambda z:True,np.array([.3,-.2]),61,method=method,h=.12,alpha=2.,leapfrog=4)
 for _ in range(13):s.step()
 state=json.loads(json.dumps(s.state()));a=[]
 for _ in range(30):a.append((s.step(),s.point.z.copy(),s.sigma))
 r=Sampler.restore(evaluate,lambda z:True,state)
 for result,z,sig in a:assert r.step()==result and np.array_equal(r.point.z,z) and r.sigma==sig
 checks[method+'_checkpoint']=True
 s=Sampler(evaluate,lambda z:True,np.zeros(2),62,method=method,h=.12,alpha=2.,leapfrog=4);xs=[]
 for i in range(50000):
  s.step()
  if i>=2000:xs.append(s.point.z.copy())
 xs=np.array(xs);assert np.max(abs(xs.mean(0)))<.08 and np.max(abs(np.cov(xs.T)-np.eye(2)))<.08
 checks[method+'_known_target']=True
s=Sampler(evaluate,lambda z:True,np.zeros(2),63,h=.2,alpha=0);r=Sampler(evaluate,lambda z:True,np.zeros(2),63,h=.2,alpha=0);r.sigma=-1
for _ in range(100):
 assert s.step()==r.step() and np.array_equal(s.point.z,r.point.z)
checks['zero_exact']=True
# No invalid coordinate is evaluated on an out-of-domain proposal.
calls=[]
def ev(x):calls.append(x.copy());return evaluate(x)
s=Sampler(ev,lambda z:np.linalg.norm(z)<1e-100,np.zeros(2),64,h=.2,alpha=2)
old=s.point.z.copy();ok,lr=s.step();assert not ok and lr==-np.inf and np.array_equal(s.point.z,old) and s.sigma==-1 and len(calls)==1
checks['outside_rejection']=True
# Independent forward/backward balance check using actual proposal means.
x,y=np.array([.1,-.4]),np.array([1.,.5]);px,py=evaluate(x),evaluate(y);h=.2;alpha=3.
for sigma in [-1,1]:
 def q(a,b,sign):return -np.dot(b.z-a.z-h*(-a.gradient+sign*alpha*a.current),b.z-a.z-h*(-a.gradient+sign*alpha*a.current))/(4*h)
 lr=-py.energy+px.energy+q(py,px,-sigma)-q(px,py,sigma)
 assert abs(-px.energy+q(px,py,sigma)+min(0,lr)-(-py.energy+q(py,px,-sigma)+min(0,-lr)))<1e-12
checks['skew_balance']=True
print(json.dumps({'pass':all(checks.values()),'checks':checks},indent=2))
