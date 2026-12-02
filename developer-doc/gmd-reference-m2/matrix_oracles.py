# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
"""Primitive maps independent of the C++ update loops."""
import numpy as np
from scipy.linalg import expm,solve_discrete_lyapunov
from reference import gle_matrices,compose

def drift_matrix(p):
    off=p.rho*np.sqrt(p.gamma*p.gamma_s)
    return np.array([[p.gamma,p.omega+off],[-p.omega+off,p.gamma_s]])

def harmonic(p,H=None,mass=None,native=False):
    H=np.array([[2.,.6],[.6,5.]]) if H is None else np.array(H)
    mass=np.array([1.,1.]) if mass is None else np.array(mass)
    h=p.dt;M=np.diag(mass); sm=np.sqrt(mass)
    n=6 if p.gle else 4
    kick=np.eye(n);kick[2:4,:2]=-.5*h*H
    move=np.eye(n);move[:2,2:4]=h*np.diag(1/mass)*(1 if native else .5)
    ou=np.eye(n);noise=np.zeros((n,n))
    if p.gle:
        e=expm(-drift_matrix(p)*h*(.5 if native else 1))
        q=np.eye(2)-e@e.T
        for i in range(2):
            idx=[2+i,4+i];scale=np.diag([sm[i],1])
            ou[np.ix_(idx,idx)]=scale@e@np.linalg.inv(scale)
            noise[np.ix_(idx,idx)]=scale@q@scale
    else:
        gamma=np.array([p.gamma,p.gamma if p.gamma_y<0 else p.gamma_y])
        d=np.exp(-gamma*h*(.5 if native else 1))
        ou[2:4,2:4]=np.diag(d);noise[2:4,2:4]=np.diag(mass*(1-d*d))
    z=np.zeros((n,n))
    steps=[(ou,noise),(kick,z),(move,z),(kick,z),(ou,noise)] if native else [
        (kick,z),(move,z),(ou,noise),(move,z),(kick,z)]
    e,q=compose(steps);cov=solve_discrete_lyapunov(e,q)
    target=np.eye(n);target[:2,:2]=np.linalg.inv(H);target[2:4,2:4]=M
    values,vectors=np.linalg.eigh(target);whiten=(vectors/np.sqrt(values))@vectors.T
    return {'E':e,'Q':q,'discrete':cov,'target':target,
            'radius':float(max(abs(np.linalg.eigvals(e)))),
            'relative_covariance_error':float(np.linalg.norm(whiten@(cov-target)@whiten.T,2))}

def exact_linear_asymvar(e,cov,index,stride=1,interval=1):
    es=np.linalg.matrix_power(e,stride);n=len(e)
    c=np.eye(n)[index];v=cov@c
    linear=interval*(2*c@np.linalg.solve(np.eye(n)-es,v)-c@v)
    square=2*interval*(2*np.kron(c,c)@np.linalg.solve(np.eye(n*n)-np.kron(es,es),np.kron(v,v))-(c@v)**2)
    return float(linear),float(square)
