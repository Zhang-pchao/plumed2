# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq,root
from scipy.signal import lfilter
from reference import Parameters,discrete_harmonic
from matrix_oracles import drift_matrix,harmonic,exact_linear_asymvar
from statistics_m2 import batch_asymvar,hac_asymvar
from molsimflow.postprocess.timeseries import autocorrelation_fft,statistical_inefficiency

def run(output):
    E=np.array([[0.,1.],[-1.,0.]])
    a1=.02/.05;a2=2.;gz=.05
    z=np.linalg.inv(a1*E+np.linalg.inv(gz*np.eye(2)+a2*E))
    bare=(np.sqrt(5)-1)/2
    coupled=brentq(lambda l:l*l+l-1-.81*l/(l+1),.01,2)
    assert coupled>bare
    counter={'A':[[1,.9],[.9,1]],'noise_BBt':[[2,1.8],[1.8,2]],'bare_gamma_1_root':bare,
             'canonical_GLE_root':coupled,'incremental_memory':'-.81/(lambda+1)',
             'scope':'Refutes all-canonical-GLE extension, not the positive-added-impedance theorem'}
    saddles=[('curved0',np.diag([-16.,12.]),np.ones(2)),
             ('curved06',np.diag([-6.4,12.]),np.ones(2)),
             ('fastslow0',np.array([[24.,-40],[-40,40]]),np.array([1.,.05])),
             ('fastslow06',np.array([[33.6,-40],[-40,40]]),np.array([1.,.05]))]
    saddle=root(lambda q:[12*q[0]*(q[0]**2-1)+1.5*q[1],8*q[1]*(q[1]**2-1)+1.5*q[0]],[.13,.99])
    assert saddle.success
    x,y=saddle.x;saddles.append(('channels0',np.array([[36*x*x-12,1.5],[1.5,24*y*y-8]]),np.ones(2)))
    bounds=[]
    for name,H,m in saddles:
        minv=np.diag(1/m)
        physical=np.block([[np.zeros((2,2)),minv],[-H,-np.eye(2)]])
        c0=max(np.linalg.eigvals(physical).real)
        tested=[]
        for k in (4,16,64):
            for mass in (.02,.1,.5):
                for friction in (.02,.5,5):
                    for av,bv in ((0,0),(.2,2),(1,8),(5,8)):
                        a=av*E;b=bv*E;I=np.eye(2);O=np.zeros((2,2))
                        full=np.block([[O,minv,O,O],[-H-k*I,-I,k*I,O],
                                       [a*k,O,-a*k,I/mass],[k*I,O,-k*I,-(friction*I+b)/mass]])
                        vals=np.linalg.eigvals(full)
                        unstable=vals[vals.real>1e-8]
                        assert len(unstable)==1 and abs(unstable[0].imag)<1e-8
                        tested.append(float(unstable[0].real))
        assert max(tested)<=c0+1e-10
        bounds.append({'saddle':name,'bare_root':float(c0),'max_B0_root':max(tested),'settings':len(tested)})
    stiffness=[]
    for k in (4,16,64):
        for dt in (.01,.005,.0025):
            p=Parameters(model='fastslow',dt=dt,spring=k,mass=.1,friction=.1)
            d=discrete_harmonic(p,hessian=[[72,-40],[-40,40]],physical_mass=np.diag([1,.05]))
            stiffness.append({'K':k,'dt':dt,'relative_covariance_error':d['relative_covariance_error']})
    controls=[]
    rng=np.random.default_rng(973208)
    for phi in (-.8,.95):
        values=lfilter([np.sqrt(1-phi*phi)],[1,-phi],rng.normal(size=600000))[10000:]
        acf=autocorrelation_fft(values)
        ips=values.var()*statistical_inefficiency(acf,method='initial_positive_pair')
        bm=float(batch_asymvar(values[:,None],1,1000)[0])
        controls.append({'AR1_phi':phi,'exact_discrete_asymvar':(1+phi)/(1-phi),
                         'IPS_clamped_estimate':ips,'batch_1000':bm,
                         'Bartlett_1000':hac_asymvar(values,1,1000)})
        assert abs(bm/((1+phi)/(1-phi))-1)<.3
    a=drift_matrix(Parameters(gle=True,gamma=0,omega=2,gamma_s=3))
    e=expm(-a*.005);q=np.eye(2)-e@e.T
    Q=sum(np.linalg.matrix_power(e,j)@q@np.linalg.matrix_power(e,j).T for j in range(4))
    e4=np.linalg.matrix_power(e,4);correct=np.eye(2)-e4@e4.T
    coarsening={'weighted_residual':float(np.linalg.norm(Q-correct)),
                'unweighted_sum_error':float(np.linalg.norm(4*q-correct)),
                'law':'epsilon_coarse=sum_j E_fine^(m-1-j) epsilon_j'}
    assert coarsening['weighted_residual']<1e-12
    linear=harmonic(Parameters(auxiliary=False,gle=True,gamma=.3,omega=2,gamma_s=3,dt=.005))
    exact=exact_linear_asymvar(linear['E'],linear['discrete'],0,stride=100,interval=.5)
    result={'status':'PASS','conditional_saddle_checks':bounds,'canonical_counterexample':counter,
            'repair_cancellation_Z0':z.tolist(),'old_fastslow_stiffness':stiffness,
            'estimator_controls':controls,'OU_coarsening':coarsening,
            'GLE_harmonic_exact_asymvar_x_x2':exact}
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(run(sys.argv[1]),indent=2))
