# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Pengchao Zhang
from pathlib import Path
from dataclasses import replace
import json,subprocess,sys
import numpy as np
from reference import Parameters,write_config,digest,total_potential,discrete_harmonic
from matrix_oracles import harmonic,drift_matrix
from candidates import candidates
from audit_math import run as audit

def main(path):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    audit(path/'MATH_AUDIT.json')
    records=[]
    for model in ('curved','fastslow'):
        H=np.array([[62.72,-19.2],[-19.2,12.]]) if model=='curved' else np.array([[72.,-40],[-40,40.]])
        mass=np.array([1.,1.]) if model=='curved' else np.array([1.,.05])
        for family,items in candidates(model,0.).items():
            for name,p in items.items():
                if family=='C1':d=discrete_harmonic(p,hessian=H,physical_mass=np.diag(mass))
                else:d=harmonic(p,H=H,mass=mass)
                assert d['radius']<1 and d['relative_covariance_error']<.01,(model,name,d['relative_covariance_error'])
                if p.gle:
                    a=drift_matrix(p)
                    assert min(np.linalg.eigvalsh(a+a.T))>=-1e-12
                    assert min(np.linalg.eigvals(a).real)>0
                records.append({'model':model,'candidate':name,'covariance_error':d['relative_covariance_error'],'radius':d['radius']})
    exe=Path(__file__).with_name('reference_md').resolve()
    choices={'C0':Parameters(auxiliary=False,gamma=.3,gamma_y=10),
             'C1':Parameters(auxiliary=True,gamma=0,spring=16,mass=.1,friction=.1),
             'GLE':Parameters(auxiliary=False,gle=True,gamma=0,omega=2,gamma_s=3),
             'GLEsym':Parameters(auxiliary=False,gle=True,gamma=3,gamma_s=.3,rho=.9)}
    restart=[];force_error=[]
    rng=np.random.default_rng(73201)
    for name,base in choices.items():
        folder=path/name;folder.mkdir()
        p=replace(base,model='curved',dt=.005)
        config=folder/'input.dat';write_config(config,p,98117,20,1,output_interval=.1)
        for command in [
            [str(exe),str(config),str(folder/'full.bin'),str(folder/'full.state')],
            [str(exe),str(config),str(folder/'part.bin'),str(folder/'part.state'),'-','1333'],
            [str(exe),str(config),str(folder/'tail.bin'),str(folder/'tail.state'),str(folder/'part.state')],
            [str(exe),str(config),str(folder/'zero.bin'),str(folder/'zero.state'),str(folder/'full.state')]]:
            subprocess.run(command,check=True,capture_output=True,text=True)
        assert (folder/'full.bin').read_bytes()==(folder/'part.bin').read_bytes()+(folder/'tail.bin').read_bytes()
        assert (folder/'full.state').read_bytes()==(folder/'tail.state').read_bytes()==(folder/'zero.state').read_bytes()
        assert (folder/'zero.bin').stat().st_size==0
        bad=folder/'bad.dat';write_config(bad,replace(p,dt=.0025),98117,20,1,output_interval=.1)
        refusal=subprocess.run([str(exe),str(bad),str(folder/'bad.bin'),str(folder/'bad.state'),str(folder/'full.state')],capture_output=True,text=True)
        assert refusal.returncode!=0 and 'mismatch' in refusal.stderr
        restart.append({'family':name,'exact_restart':True,'zero_advance':True,'mismatch_refused':True})
        for _ in range(8):
            q=rng.normal(size=2);z=rng.normal(size=2)
            point=json.loads(subprocess.run([str(exe),'--point',str(config),*map(str,q),*map(str,z),'json'],capture_output=True,text=True,check=True).stdout)
            fd=[]
            for i in range(2):
                plus=q.copy();minus=q.copy();plus[i]+=1e-5;minus[i]-=1e-5
                fd.append(-(total_potential(plus,z,p)-total_potential(minus,z,p))/2e-5)
            error=float(max(abs(np.array(point['force'])-fd)))
            assert error<2e-6,error
            force_error.append(error)
    sources={p.name:digest(p) for p in Path(__file__).parent.glob('*') if p.is_file()}
    result={'status':'PASS','covariance_settings':records,'maximum_covariance_error':max(x['covariance_error'] for x in records),
            'restarts':restart,'force_max_error':max(force_error),'source_sha256':sources,
            'scope':'M2 candidate families at specified local Hessians; nonlinear bias needs separate evidence'}
    (path/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','covariance_settings':len(records),'maximum_covariance_error':result['maximum_covariance_error']}),flush=True)

if __name__=='__main__':main(sys.argv[1])
