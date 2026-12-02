# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
"""M2 isolated contracts: canonical GLE, anisotropic Langevin and frozen zero-field controls."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov
from scipy.integrate import quad

MODELS = {'harmonic':0, 'analytic':1, 'curved':2, 'channels':3, 'fastslow':4, 'hidden':5}
COLUMNS = ['step','x','y','px','py','sx','sy','zx','zy','rx','ry','gle_x','gle_y',
           'physical_energy','removed_scalar','spring_energy','physical_kinetic','auxiliary_kinetic']

@dataclass(frozen=True)
class Parameters:
    model: str = 'harmonic'
    dt: float = 0.01
    gamma: float = 1.0
    gamma_y: float = -1.0
    rho: float = 0.0
    eta: float = 0.0
    auxiliary: bool = True
    gle: bool = False
    fused: bool = True
    spring: float = 4.0
    mass: float = 0.5
    friction: float = 0.5
    a1_scaled: float = 0.0
    a2_scaled: float = 0.0
    omega: float = 0.0
    gamma_s: float = 1.0


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def covariance_factor(q):
    q = (q + q.T)/2
    values, vectors = np.linalg.eigh(q)
    scale = max(1.0, float(np.linalg.norm(q, 2)))
    if values[0] < -1e-12*scale:
        raise ValueError('materially indefinite noise covariance')
    return vectors @ np.diag(np.sqrt(np.maximum(values, 0)))


def auxiliary_matrices(p, duration=None):
    h = (p.dt if p.fused else p.dt/2) if duration is None else duration
    k, m, g = p.spring, p.mass, p.friction
    skew = np.array([[0.,1.],[-1.,0.]])
    a1 = p.a1_scaled/g*skew
    a2 = p.a2_scaled*g*skew
    eye = np.eye(2)
    drift = np.block([[-a1*k, eye/m],[-k*eye, -(g*eye+a2)/m]])
    covariance = np.diag([1/k, 1/k, m, m])
    noise = np.diag([0.,0.,2*g,2*g])
    propagator = expm(h*drift)
    integrated = covariance - propagator @ covariance @ propagator.T
    return propagator, covariance_factor(integrated), drift, covariance, noise


def gle_matrices(p):
    off=p.rho*np.sqrt(p.gamma*p.gamma_s)
    drift = -np.array([[p.gamma,p.omega+off],[-p.omega+off,p.gamma_s]])
    propagator = expm(p.dt*drift)
    covariance = np.eye(2) - propagator @ propagator.T
    return propagator, covariance_factor(covariance)


def write_config(path, p, seed, duration, burn, output_interval=0.5):
    path = Path(path)
    if p.model not in MODELS or (p.auxiliary and p.gle):
        raise ValueError('invalid model/thermostat combination')
    if p.model == 'analytic' and (p.a1_scaled or p.a2_scaled):
        raise ValueError('the analytic 1D regression has no skew field')
    e, b, *_ = auxiliary_matrices(p)
    ge, gb = gle_matrices(p)
    steps = int(round((duration+burn)/p.dt)); discard = int(round(burn/p.dt))
    stride = int(round(output_interval/p.dt))
    if stride <= 0 or abs(stride*p.dt-output_interval)>1e-10:
        raise ValueError('output interval must be an integer number of steps')
    numbers = [MODELS[p.model],int(p.auxiliary),int(p.gle),int(p.fused),p.dt,p.gamma,(p.gamma if p.gamma_y<0 else p.gamma_y),p.eta,
               p.spring,p.mass,p.friction,p.omega,p.gamma_s,seed,steps,discard,stride]
    text = 'GMD_REFERENCE_M2_V3\n'+' '.join(str(v) for v in numbers)+'\n'
    for a in (e,b,ge,gb): text += ' '.join(format(v,'.17g') for v in a.ravel())+'\n'
    path.write_text(text)
    metadata = {'parameters':asdict(p),'seed':seed,'steps':steps,'burn_steps':discard,'stride':stride,
                'duration':duration,'burn':burn,'columns':COLUMNS,'native_dtype':'float64',
                'energy_unit':'kBT','temperature_reduced':1.0,'physical_frames':True,
                'phase':'post_atomic' if p.auxiliary and p.fused else 'committed',
                'schedule':('U(full)-BAOAB' if p.fused else 'U(half)-BAOAB-U(half)') if p.auxiliary else 'BAOAB',
                'removed_bias_columns':['removed_scalar'],
                'excluded_weight_columns':['spring_energy'],'configuration_sha256':digest(path)}
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def energy(q, model):
    """Energy-only oracle, independent of the C++ analytic force expressions."""
    q = np.asarray(q); x,y = q[...,0],q[...,1]
    if model == 'harmonic': return x*x+0.6*x*y+2.5*y*y
    if model == 'analytic':
        kt = 8.617333262145e-5*300
        return 0.2/kt*(x*x-1)**2+0.5/kt*y*y
    if model == 'curved': return 4*(x*x-1)**2+6*(y-0.8*x*x)**2
    if model == 'channels': return 3*(x*x-1)**2+2*(y*y-1)**2+1.5*x*y
    if model == 'fastslow': return 4*(x*x-1)**2+20*(y-x)**2
    if model == 'hidden': return 0.5*x*x+4*(y*y-1)**2
    raise ValueError(model)


def cv(q, model):
    q=np.asarray(q)
    if model=='analytic': return np.stack([q[...,0]+0.25*q[...,0]**3,np.zeros(q.shape[:-1])],axis=-1)
    if model=='hidden': return np.stack([q[...,0],np.zeros(q.shape[:-1])],axis=-1)
    return q.copy()


def bias(q,p):
    if p.model in ('harmonic','hidden'): return np.zeros(np.asarray(q).shape[:-1])
    b = 0.2/(8.617333262145e-5*300) if p.model=='analytic' else (3 if p.model=='channels' else 4)
    return -p.eta*b*(np.asarray(q)[...,0]**2-1)**2


def total_potential(q,z,p):
    result = energy(q,p.model)+bias(q,p)
    if p.auxiliary: result += 0.5*p.spring*np.sum((np.asarray(z)-cv(q,p.model))**2,axis=-1)
    return result


def compose(steps):
    n = len(steps[0][0]); e=np.eye(n); q=np.zeros((n,n))
    for f,noise in steps:
        q=f@q@f.T+noise; e=f@e
    return e,q


def discrete_harmonic(p, hessian=None, jacobian=None, physical_mass=None):
    """Full (q,p,z,r) covariance assembled from primitive maps, not MD updates."""
    if not p.auxiliary or p.gle: raise ValueError('B0 harmonic oracle requires auxiliaries')
    h=p.dt; eye=np.eye(2); zeros=np.zeros((2,2))
    kq=np.array([[2.,0.6],[0.6,5.]]) if hessian is None else np.asarray(hessian)
    j=eye if jacobian is None else np.asarray(jacobian)
    mq=eye if physical_mass is None else np.asarray(physical_mass)
    kz=p.spring*eye; mz=p.mass*eye
    H=np.block([[kq+j.T@kz@j,zeros,-j.T@kz,zeros],
                [zeros,np.linalg.inv(mq),zeros,zeros],
                [-kz@j,zeros,kz,zeros],[zeros,zeros,zeros,np.linalg.inv(mz)]])
    target=np.linalg.inv(H)
    ea,ba,_,_,_=auxiliary_matrices(p)
    u=np.eye(8); u[4:6,:2]=(eye-ea[:2,:2])@j; u[4:6,4:6]=ea[:2,:2]; u[4:6,6:]=ea[:2,2:]
    u[6:,:2]=-ea[2:,:2]@j; u[6:,4:6]=ea[2:,:2]; u[6:,6:]=ea[2:,2:]
    qu=np.zeros((8,8)); qu[4:,4:]=ba@ba.T
    kick=np.eye(8); kick[2:4,:2]=-.5*h*(kq+j.T@kz@j); kick[2:4,4:6]=.5*h*j.T@kz
    drift=np.eye(8); drift[:2,2:4]=.5*h*np.linalg.inv(mq)
    ou=np.eye(8); decay=np.diag(np.exp(-h*np.array([p.gamma,p.gamma if p.gamma_y<0 else p.gamma_y])))
    ou[2:4,2:4]=decay
    qo=np.zeros((8,8)); qo[2:4,2:4]=mq-decay@mq@decay.T
    zero=np.zeros((8,8))
    steps=[(u,qu),(kick,zero),(drift,zero),(ou,qo),(drift,zero),(kick,zero)]
    if not p.fused: steps.append((u,qu))
    e,q=compose(steps)
    radius=float(np.max(np.abs(np.linalg.eigvals(e))))
    if radius>=1: raise ValueError('unstable full discrete map')
    stationary=solve_discrete_lyapunov(e,q)
    value,vec=np.linalg.eigh(target); whitening=(vec/np.sqrt(value))@vec.T
    error=whitening@(stationary-target)@whitening.T
    return {'E':e,'Q':q,'target':target,'discrete':stationary,'radius':radius,
            'relative_covariance_error':float(np.linalg.norm(error,2)),
            'physical_position_error':float(np.linalg.norm(stationary[:2,:2]-target[:2,:2],2))}


def exact_reference(model):
    """Tight quadrature for the three prespecified atomic observables."""
    if model in ('curved','fastslow','analytic'):
        b=0.2/(8.617333262145e-5*300) if model=='analytic' else 4.
        density=lambda x: np.exp(-b*(x*x-1)**2)
    elif model=='channels':
        nodes,weights=np.polynomial.legendre.leggauss(192)
        yy=4*nodes; ww=4*weights
        density=lambda x: float(np.sum(ww*np.exp(-3*(x*x-1)**2-2*(yy*yy-1)**2-1.5*x*yy)))
    else: raise ValueError('reference observables are defined for the four double-well cases')
    Z,zerr=quad(density,-4,4,epsabs=1e-12,epsrel=1e-12,limit=200)
    central,cerr=quad(density,-.25,.25,epsabs=1e-12,epsrel=1e-12,limit=200)
    x2,xerr=quad(lambda x:x*x*density(x),-4,4,epsabs=1e-12,epsrel=1e-12,limit=200)
    edges=np.linspace(-2.5,2.5,51)
    mass=np.array([quad(density,a,b,epsabs=1e-12,epsrel=1e-10)[0]/Z for a,b in zip(edges[:-1],edges[1:])])
    return {'model':model,'observables':['positive_basin','central_region','x_squared'],
            'mean':[0.5,central/Z,x2/Z],'precision':[0.02,0.1*central/Z,0.05],
            'quadrature_absolute_errors':[zerr,cerr,xerr],'x_edges':edges.tolist(),
            'x_bin_probabilities':mass.tolist(),'normalizer':Z,
            'assumption':'Finite [-4,4] quadrature; tail/domain refinement checked in qualification.'}
