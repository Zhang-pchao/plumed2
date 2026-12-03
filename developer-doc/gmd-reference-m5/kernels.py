"""Full-state lifted Gaussian Metropolis and independently refreshed HMC.

This is a known-family sampling reference, not physical molecular dynamics.
All accepted AND rejected endpoints belong to the estimator.
"""
from dataclasses import dataclass
import copy
import numpy as np

@dataclass
class Point:
    z: np.ndarray
    energy: float
    gradient: np.ndarray
    current: np.ndarray
    observables: dict

class Sampler:
    def __init__(self, evaluate, in_domain, z, seed, method='gmala', h=1e-4, alpha=0., leapfrog=5):
        if method not in ('gmala','hmc') or h<=0 or leapfrog<1:
            raise ValueError('Invalid kernel settings')
        self.evaluate=evaluate;self.in_domain=in_domain
        self.method=method;self.h=float(h);self.alpha=float(alpha);self.leapfrog=int(leapfrog)
        self.rng=np.random.default_rng(seed);self.point=evaluate(np.asarray(z).copy())
        self.sigma=1;self.steps=0;self.accepted=0;self.boundary_rejections=0
    def step(self):
        old=self.point; logu=np.log(self.rng.random()); self.steps+=1
        if self.method=='gmala':
            b=-old.gradient+self.sigma*self.alpha*old.current
            y=old.z+self.h*b+np.sqrt(2*self.h)*self.rng.normal(size=old.z.shape)
            if not self.in_domain(y):
                self.boundary_rejections+=1;self.sigma=-self.sigma;return False,-np.inf
            new=self.evaluate(y)
            br=-new.gradient-self.sigma*self.alpha*new.current
            logR=-new.energy+old.energy+(np.sum((y-old.z-self.h*b)**2)-np.sum((old.z-y-self.h*br)**2))/(4*self.h)
        else:
            p0=self.rng.normal(size=old.z.shape);p=p0-.5*self.h*old.gradient
            new=old; y=old.z.copy()
            for i in range(self.leapfrog):
                y=y+self.h*p
                if not self.in_domain(y):
                    self.boundary_rejections+=1;return False,-np.inf
                new=self.evaluate(y)
                p=p-(self.h if i+1<self.leapfrog else .5*self.h)*new.gradient
            logR=-new.energy+old.energy+.5*(np.dot(p0,p0)-np.dot(p,p))
        if np.isnan(logR):raise FloatingPointError('NaN acceptance ratio')
        ok=logu<min(0.,logR)
        if ok:
            self.point=new;self.accepted+=1
        elif self.method=='gmala':
            self.sigma=-self.sigma
        return ok,float(logR)
    def state(self):
        p=self.point
        return {'version':1,'method':self.method,'h':self.h,'alpha':self.alpha,'leapfrog':self.leapfrog,
                'rng':copy.deepcopy(self.rng.bit_generator.state),'sigma':self.sigma,'steps':self.steps,
                'accepted':self.accepted,'boundary_rejections':self.boundary_rejections,
                'point':{'z':p.z.tolist(),'energy':p.energy,'gradient':p.gradient.tolist(),
                         'current':p.current.tolist(),'observables':p.observables}}
    @classmethod
    def restore(cls,evaluate,in_domain,state,verify=True):
        if state['version']!=1:raise ValueError('Unknown checkpoint')
        obj=cls.__new__(cls);obj.evaluate=evaluate;obj.in_domain=in_domain
        for k in ('method','h','alpha','leapfrog','sigma','steps','accepted','boundary_rejections'):setattr(obj,k,state[k])
        obj.rng=np.random.default_rng();obj.rng.bit_generator.state=copy.deepcopy(state['rng'])
        p=state['point'];obj.point=Point(np.array(p['z']),p['energy'],np.array(p['gradient']),np.array(p['current']),p['observables'])
        if verify:
            new=evaluate(obj.point.z)
            if abs(new.energy-obj.point.energy)>1e-8 or np.max(np.abs(new.gradient-obj.point.gradient))>1e-7:
                raise ValueError('Checkpoint/evaluator mismatch')
        return obj
