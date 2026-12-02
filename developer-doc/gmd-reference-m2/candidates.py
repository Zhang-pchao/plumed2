# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
from dataclasses import replace
from reference import Parameters,exact_reference

MODELS=['curved','fastslow']
ETAS=[0.,.6]
FAMILIES=['C0','C1','GLE']

def candidates(model,eta):
    base=Parameters(model=model,dt=.005,eta=eta,auxiliary=False)
    c0=[replace(base,gamma=a,gamma_y=b) for a in (.1,.3,1,3,10,30) for b in (.1,.3,1,3,10,30)]
    c1=[replace(base,auxiliary=True,gamma=g,spring=k,mass=m,friction=m)
        for g in (0,.1,.3,1,3,10) for k in (4,16) for m in (.02,.1,.5)]
    gle=[replace(base,gle=True,gamma=g,omega=w,gamma_s=s)
         for g in (0,.3,3) for w in (.5,2,8) for s in (.3,3,30)]
    gle += [replace(base,gle=True,gamma=g,gamma_s=s,rho=.9,omega=0)
            for g in (.3,3,30) for s in (.3,3,30)]
    return {family:{f'{family}{i:02d}':p for i,p in enumerate(items)} for family,items in zip(FAMILIES,[c0,c1,gle])}

def reference(model):
    ref=exact_reference(model)
    ref['observables'].append('transverse_energy');ref['mean'].append(.5);ref['precision'].append(.05)
    ref['transverse_reference']='Conditional Gaussian centered at .8*x*x (curved) or x (fastslow)'
    return ref
