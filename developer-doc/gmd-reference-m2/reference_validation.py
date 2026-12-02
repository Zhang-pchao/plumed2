# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
"""Executable-vs-linear-oracle validation with independent statistical blocks."""
from pathlib import Path
import json,subprocess
import numpy as np
from reference import Parameters,write_config,discrete_harmonic,digest
from matrix_oracles import harmonic,exact_linear_asymvar
from statistics_m2 import mean_ci,batch_asymvar
def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    choices={
      'C0':Parameters(auxiliary=False,gamma=.3,gamma_y=10,dt=.005),
      'C1':Parameters(auxiliary=True,gamma=0,spring=16,mass=.1,friction=.1,dt=.005),
      'GLE0':Parameters(auxiliary=False,gle=True,gamma=0,omega=2,gamma_s=3,dt=.005),
      'GLEsym':Parameters(auxiliary=False,gle=True,gamma=3,gamma_s=.3,rho=.9,dt=.005)}
    exe=Path(__file__).with_name('reference_md').resolve();results={}
    for name,p in choices.items():
        folder=output/name;folder.mkdir()
        config=folder/'input.dat';write_config(config,p,673189,20000,800,output_interval=.1)
        raw=folder/'samples.bin'
        proc=subprocess.run([str(exe),str(config),str(raw),str(folder/'restart.state')],capture_output=True,text=True,check=True)
        data=np.fromfile(raw,dtype=np.float64).reshape(-1,18)
        cols=[1,2,3,4,7,8,9,10] if p.auxiliary else ([1,2,3,4,11,12] if p.gle else [1,2,3,4])
        state=data[:,cols];oracle=discrete_harmonic(p) if p.auxiliary else harmonic(p)
        products=(state[:,:,None]*state[:,None,:]).reshape(len(state),-1)
        n=len(state)//5000;blockmeans=products[:n*5000].reshape(n,5000,-1).mean(axis=1)
        mean,half=mean_ci(blockmeans);expected=oracle['discrete'].reshape(-1)
        tolerance=6*half/2.1+1e-5
        assert np.all(abs(mean-expected)<=tolerance),(name,float(max(abs(mean-expected)/tolerance)))
        x2=state[:,0]**2
        exact=exact_linear_asymvar(oracle['E'],oracle['discrete'],0,20,.1)[1]
        observed=float(batch_asymvar(x2[:,None],.1,500)[0])
        assert .3<observed/exact<2.5,(name,observed/exact)
        np.savez_compressed(folder/'physical_and_auxiliary.npz',state=state,columns=np.array(cols))
        with np.load(folder/'physical_and_auxiliary.npz') as check:assert np.array_equal(check['state'],state)
        raw.unlink()
        results[name]={'engine_timing':json.loads(proc.stdout),'oracle_covariance':oracle['discrete'].tolist(),
                       'sample_second_moments':mean.reshape(len(cols),len(cols)).tolist(),
                       'marginal95_halfwidth':half.reshape(len(cols),len(cols)).tolist(),
                       'maximum_screen_fraction':float(max(abs(mean-expected)/tolerance)),
                       'exact_x_squared_asymvar':exact,'observed_x_squared_asymvar':observed,
                       'variance_ratio_diagnostic':observed/exact,
                       'archive_sha256':digest(folder/'physical_and_auxiliary.npz')}
    result={'status':'PASS','checks':results,'source_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*') if p.is_file()},
            'scope':'Full discrete harmonic second moments and quadratic-observable variance; not nonlinear convergence'}
    (output/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print('REFERENCE_EXECUTABLE_VALIDATION_PASS',flush=True)
    return result

if __name__ == "__main__":
    import sys
    run(sys.argv[1])
