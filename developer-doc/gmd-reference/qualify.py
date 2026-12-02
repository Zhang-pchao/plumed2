# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
"""Independent derivative, discrete-covariance, restart and isolation qualification."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import time
import numpy as np
from scipy.integrate import quad
from reference import Parameters, write_config, total_potential, energy, discrete_harmonic, exact_reference, digest, COLUMNS


def run(exe, config, output, checkpoint, resume='-', stop=None, expected=0):
    args=[str(exe),str(config),str(output),str(checkpoint),str(resume)]
    if stop is not None: args.append(str(stop))
    result=subprocess.run(args,text=True,capture_output=True)
    if result.returncode != expected:
        raise RuntimeError({'command':args,'returncode':result.returncode,'stderr':result.stderr})
    if expected: return {'rejected':True,'message':result.stderr.strip()}
    return json.loads(result.stdout)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    exe=Path(__file__).with_name('reference_md').resolve()
    results={'started':time.time(),'source_sha256':digest(Path(__file__).with_name('reference_md.cpp')),
             'executable_sha256':digest(exe),'source_files':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},'checks':{},'status':'RUNNING'}
    try:
        rng=np.random.default_rng(99117)
        worst=0.
        for model in ('harmonic','analytic','curved','channels','fastslow','hidden'):
            p=Parameters(model=model,eta=0.0 if model in ('harmonic','hidden') else 0.6)
            config=out/(model+'.config');write_config(config,p,99117,12,0,0.01)
            for point in range(7):
                q=rng.uniform(-1.4,1.4,2);z=rng.normal(size=2)
                cmd=[str(exe),'--point',str(config),*(format(v,'.17g') for v in (*q,*z)),'json']
                raw=subprocess.check_output(cmd,text=True); a=json.loads(raw)
                h=2e-6;eye=np.eye(2)
                fd=np.array([-(total_potential(q+h*e,z,p)-total_potential(q-h*e,z,p))/(2*h) for e in eye])
                err=float(np.linalg.norm(fd-np.array(a['force']))/max(1,np.linalg.norm(fd)))
                worst=max(worst,err)
                assert err<2e-8,(model,q,fd,a)
                assert abs(a['u']-energy(q,model))<1e-10
                assert subprocess.check_output(cmd,text=True)==raw
        results['checks']['independent_force_differences']={'points':42,'worst_relative_error':worst,'pass':True}

        covariance=[]
        for a1,a2 in [(0,0),(.5,0),(0,2),(.5,-2),(2,2)]:
            errors=[]
            for dt in [.01,.005,.0025]:
                p=Parameters(dt=dt,a1_scaled=a1,a2_scaled=a2)
                result=discrete_harmonic(p)
                residual=np.linalg.norm(result['discrete']-result['E']@result['discrete']@result['E'].T-result['Q'])
                assert result['relative_covariance_error']<0.01 and residual<1e-10
                errors.append(result['relative_covariance_error'])
                covariance.append({'a1':a1,'a2':a2,'dt':dt,'spectral_radius':result['radius'],
                  'whitened_covariance_error':errors[-1],'physical_position_error':result['physical_position_error'],
                  'lyapunov_residual':float(residual)})
            assert errors[1]<.3*errors[0] and errors[2]<.3*errors[1],errors
        results['checks']['full_discrete_covariance']={'cases':covariance,'pass':True}

        # Fused and symmetric schedules have the same stationary atomic path law.
        # Auxiliary phase is intentionally different; do not compare all stored coordinates.
        lag_checks=[]
        for spring,mass,friction in [(4,.5,.5),(4,.02,.02),(16,.05,.05),(64,.1,.1)]:
            for a1,actual_a2 in [(0.,0.),(-.02,8.),(.02,-8.)]:
                for dt in (.01,.005,.0025):
                    p=Parameters(dt=dt,spring=spring,mass=mass,friction=friction,
                                 a1_scaled=a1,a2_scaled=actual_a2/friction)
                    fused=discrete_harmonic(p);symmetric=discrete_harmonic(replace(p,fused=False))
                    differences=[]
                    for lag in (0,1,2,8,100):
                        a=(np.linalg.matrix_power(fused['E'],lag)@fused['discrete'])[:4,:4]
                        b=(np.linalg.matrix_power(symmetric['E'],lag)@symmetric['discrete'])[:4,:4]
                        differences.append(float(np.max(np.abs(a-b))))
                    assert max(differences)<1e-9,(p,differences)
                    lag_checks.append({'parameters':p.__dict__,'lags':[0,1,2,8,100],
                                       'maximum_atomic_lag_difference':max(differences),
                                       'whitened_covariance_error':fused['relative_covariance_error']})
        results['checks']['fused_atomic_path_law']={'pass':True,'cases':lag_checks,
            'assumption':'fixed-q OU semigroup, conditional equilibrium initialization; auxiliary frames differ'}

        restarts=[]
        for label,p in [('b0-unfused',Parameters(fused=False,a1_scaled=.5,a2_scaled=-2)),
                        ('b0',Parameters(a1_scaled=.5,a2_scaled=-2)),
                        ('langevin',Parameters(auxiliary=False)),
                        ('gle',Parameters(auxiliary=False,gle=True,omega=4,gamma_s=1))]:
            config=out/(label+'-restart.config');write_config(config,p,99007,12,0,0.01)
            run(exe,config,out/(label+'-whole.bin'),out/(label+'-whole.state'))
            run(exe,config,out/(label+'-first.bin'),out/(label+'-first.state'),stop=517)
            run(exe,config,out/(label+'-second.bin'),out/(label+'-second.state'),out/(label+'-first.state'))
            assert (out/(label+'-whole.bin')).read_bytes()==(out/(label+'-first.bin')).read_bytes()+(out/(label+'-second.bin')).read_bytes()
            assert (out/(label+'-whole.state')).read_bytes()==(out/(label+'-second.state')).read_bytes()
            partial=out/(label+'-broken.state');partial.write_bytes((out/(label+'-first.state')).read_bytes()[:500])
            rejected=run(exe,config,out/(label+'-bad.bin'),out/(label+'-bad.state'),partial,expected=2)
            other=out/(label+'-changed.config');write_config(other,replace(p,gamma=p.gamma+.1),99007,12,0,0.01)
            mismatch=run(exe,other,out/(label+'-mismatch.bin'),out/(label+'-mismatch.state'),out/(label+'-first.state'),expected=2)
            zero=run(exe,config,out/(label+'-zero.bin'),out/(label+'-zero.state'),stop=0)
            assert zero['steps']==0 and (out/(label+'-zero.bin')).stat().st_size==0
            restarts.append({'kind':label,'binary_exact':True,'state_exact':True,'partial_refused':rejected,'mismatch_refused':mismatch,'zero_advance':True})
        # Phase is explicit and a phase-tampered checkpoint cannot be resumed.
        original=out/'b0-first.state';tampered=out/'b0-phase-tampered.state'
        tampered.write_text(original.read_text().replace('post_atomic','committed',1))
        rejection=run(exe,out/'b0-restart.config',out/'bad-phase.bin',out/'bad-phase.state',tampered,expected=2)
        results['checks']['phase_rejected']=rejection
        results['checks']['restart']=restarts

        arrays=[]
        for i,p in enumerate([Parameters(model='hidden',auxiliary=False),Parameters(model='hidden'),
                             Parameters(model='hidden',a1_scaled=2,a2_scaled=-2)]):
            c=out/('hidden-'+str(i)+'.config');write_config(c,p,99333,100,0,0.01)
            run(exe,c,out/('hidden-'+str(i)+'.bin'),out/('hidden-'+str(i)+'.state'))
            arrays.append(np.fromfile(out/('hidden-'+str(i)+'.bin'),dtype=float).reshape(-1,18))
        assert np.array_equal(arrays[0][:,[2,4]],arrays[1][:,[2,4]])
        assert np.array_equal(arrays[0][:,[2,4]],arrays[2][:,[2,4]])
        assert not np.array_equal(arrays[1][:,1],arrays[2][:,1])
        results['checks']['hidden_coordinate']={'y_py_bitwise_equal':True,'coupled_x_changed':True,'pass':True}

        refs={}
        for model in ('analytic','curved','channels','fastslow'):
            ref=exact_reference(model)
            # A separately discretized Cartesian quadrature checks the marginal result.
            nodes,w=np.polynomial.legendre.leggauss(256)
            xx=4*nodes; wx=4*w
            # Curved and stiff conditional Gaussians require a wider/finer y grid;
            # their analytic Gaussian integral is used for the independent check.
            if model=='channels':
                xy=np.stack(np.broadcast_arrays(xx[:,None],xx[None,:]),axis=-1)
                prob=np.exp(-energy(xy,model)); z=float(wx@prob@wx)
                e2=float((wx*xx**2)@prob@wx/z)
                delta=max(abs(z-ref['normalizer'])/z,abs(e2-ref['mean'][2]))
                assert delta<1e-9,delta
            else:
                b=.2/(8.617333262145e-5*300) if model=='analytic' else 4.
                density=np.exp(-b*(xx*xx-1)**2)
                e2=float(np.sum(wx*xx*xx*density)/np.sum(wx*density))
                delta=abs(e2-ref['mean'][2]);assert delta<1e-9,delta
            ref['independent_quadrature_difference']=delta;refs[model]=ref
        (out/'references.json').write_text(json.dumps(refs,indent=2)+'\n')
        results['checks']['reference_quadrature']={'models':list(refs),'pass':True}

        # Long harmonic sample is a numerical qualification, not a performance run.
        p=Parameters(a1_scaled=.5,a2_scaled=-2)
        config=out/'harmonic-statistical.config';write_config(config,p,99441,4000,100,0.1)
        timing=run(exe,config,out/'harmonic-statistical.bin',out/'harmonic-statistical.state')
        data=np.fromfile(out/'harmonic-statistical.bin',dtype=float).reshape(-1,18)
        x=data[:,[1,2,3,4,7,8,9,10]]
        blocks=x.reshape(40,-1,8)
        second=np.einsum('bni,bnj->bij',blocks,blocks)/blocks.shape[1]
        means=second.mean(axis=0); se=second.std(axis=0,ddof=1)/np.sqrt(len(second))
        target=discrete_harmonic(p)['discrete']
        discrepancy=np.abs(means-target)
        qualified=bool(np.all(discrepancy <= 6*se+.003))
        results['checks']['empirical_full_covariance']={'pass':qualified,'maximum_absolute_error':float(discrepancy.max()),
          'maximum_standardized_error':float(np.max(discrepancy/(se+.0005))),'block_count':40,'block_time':100,
          'criterion':'all entries within 6 block standard errors + 0.003; not a scientific convergence claim','timing':timing}
        assert qualified,results['checks']['empirical_full_covariance']
        results['status']='PASS'
    except Exception as exc:
        results['status']='FAIL';results['failure']=repr(exc)
        raise
    finally:
        results['elapsed_seconds']=time.time()-results['started']
        (out/'RESULT.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(results,indent=2))

if __name__=='__main__':main()
