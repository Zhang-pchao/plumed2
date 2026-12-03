"""Frozen M4 inference. No parameter selection or optional stopping here."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from core import ratio,score,sha
from reference import TOL

def accuracy(rr,ref,part=None):
    values=[]
    for r in rr:
        d=r['result'] if part is None else r['result'][part]
        values.append(d['mean']+[float(x) if x is not None else np.nan for x in d['free_energy_contrasts']])
    values=np.array(values);target=np.r_[ref['mean'],ref['free_energy_contrasts']];tol=np.r_[TOL,[.05,.05]]
    error=values.mean(axis=0)-target;half=t.ppf(1-.05/(2*196),len(values)-1)*values.std(axis=0,ddof=1)/np.sqrt(len(values))
    return {'mean':values.mean(axis=0).tolist(),'error':error.tolist(),'half_width':half.tolist(),
      'tolerance':tol.tolist(),'pass':(np.isfinite(error)&(abs(error)+half<tol)).tolist(),'tests':196}

def main(root,reference):
    root=Path(root);selected=json.loads((root/'SELECTION.json').read_text());ref=json.loads(Path(reference).read_text())['physical']
    assert sha(root/'SELECTION.json')==(root/'SELECTION.sha256').read_text().strip()
    arms={};comparisons=[];costs=[];rng=np.random.default_rng(202612034)
    for eta,chosen in selected.items():
        arms[eta]={};allruns={}
        for family,ch in chosen.items():
            rr=[json.loads(f.read_text()) for f in sorted((root/f'eta{eta}'/'confirmation'/family).glob('r*/result.json'))]
            assert len(rr)==32
            if any('failure' in r for r in rr):raise ValueError('Confirmation engine failure; investigate without omitting replicas')
            allruns[family]=rr
            fs=np.array([score(r) for r in rr]);cs=np.array([score(r,kind='cpu') for r in rr])
            windows={str(k):float(np.mean([score(r,blocks=k) for r in rr])) for k in (4,8,16,32)}
            spectral={str(k):float(np.mean([r['engine']['production_forces']*np.sum(np.array(r['result']['bartlett_asymvar'][str(k)])/TOL**2)/r['result']['frames'] for r in rr])) for k in (32,64)}
            support=all(min(r['result']['region_counts'])>=100 and r['result']['region_transitions']>=100 and r['result']['kish_ess']>=10000 for r in rr)
            means=np.array([r['result']['mean'] for r in rr]);disp=float(np.mean([r['engine']['production_forces'] for r in rr])*np.sum(means.var(axis=0,ddof=1)/TOL**2))
            invalid=sum(r['engine']['invalid'] for r in rr)
            a={'parameters':ch['parameters'],'selection_screen':ch['selection_screen'],'force_score':float(fs.mean()),'cpu_score':float(cs.mean()),
              'accuracy_half':accuracy(rr,ref,'half'),'accuracy_full':accuracy(rr,ref),'support':bool(support),
              'window_scores':windows,'window_screen':bool(max(abs(v/windows['16']-1) for v in windows.values())<.3),
              'bartlett_force_scores':spectral,'replica_dispersion_score':disp,'replica_to_batch':disp/fs.mean(),
              'invalid':invalid,'acceptance':float(np.mean([r['result']['production_acceptance'] for r in rr])),
              'minimum_region_counts':np.min([r['result']['region_counts'] for r in rr],axis=0).tolist(),
              'minimum_transitions':min(r['result']['region_transitions'] for r in rr),'minimum_kish_ess':min(r['result']['kish_ess'] for r in rr)}
            a['diagnostic_gate']=bool(a['selection_screen'] and a['support'] and a['window_screen'] and invalid==0 and all(a['accuracy_half']['pass']) and all(a['accuracy_full']['pass']))
            arms[eta][family]=a
            for phase in ['calibration','confirmation']:
                for f in sorted((root/f'eta{eta}'/phase/family).glob('**/result.json')):
                    r=json.loads(f.read_text());e=r.get('engine',{})
                    costs.append({'eta':eta,'family':family,'phase':phase,'path':str(f.relative_to(root)),'failure':'failure' in r,
                      'child_cpu':r.get('child_cpu_seconds',e.get('cpu_seconds',0.)),'engine_cpu':e.get('cpu_seconds',0.),'production_cpu':e.get('production_cpu_seconds',0.),
                      'analysis_cpu':r.get('analysis_cpu_seconds',0.),'archive_cpu':r.get('archive_cpu_seconds',0.),
                      'force_evaluations':e.get('forces',0)+e.get('cache_forces',0),'wall_seconds':r['wall_seconds']})
        ga=allruns['GMALA']
        for family in ['MALA','LLMALA','VMALA','HMC','C0','ZERO']:
            rb=allruns[family];f1=np.array([score(r) for r in ga]);f0=np.array([score(r) for r in rb]);c1=[score(r,kind='cpu') for r in ga];c0=[score(r,kind='cpu') for r in rb]
            fr=ratio(f1,f0,1-.05/12);cr=ratio(c1,c0,1-.05/12)
            boot=f1[rng.integers(0,32,(10000,32))].mean(axis=1)/f0[rng.integers(0,32,(10000,32))].mean(axis=1)
            per=[]
            for j in range(5):
                aa=[r['engine']['production_forces']*r['result']['batch_asymvar']['16'][j]/r['result']['frames'] for r in ga]
                bb=[r['engine']['production_forces']*r['result']['batch_asymvar']['16'][j]/r['result']['frames'] for r in rb]
                per.append({'nominal':ratio(aa,bb),'simultaneous':ratio(aa,bb,1-.05/60)})
            h1=[];h0=[]
            for group,values in [(ga,h1),(rb,h0)]:
                for r in group:
                    d=r['result']['half'];values.append(.5*r['engine']['production_forces']*np.sum(np.array(d['batch_asymvar']['16'])/TOL**2)/d['frames'])
            half=ratio(h1,h0,1-.05/12)
            compare={'eta':eta,'comparator':family,'force_nominal':ratio(f1,f0),'force_simultaneous':fr,
              'cpu_nominal':ratio(c1,c0),'cpu_simultaneous':cr,'half_force_simultaneous':half,
              'bootstrap_force_nominal':np.quantile(boot,[.025,.975]).tolist(),'per_observable':per}
            compare['statistical_gate']=bool(fr['interval'][1]<.75 and half['interval'][1]<.75 and all(x['simultaneous']['interval'][1]<1.25 for x in per))
            compare['practical_gate']=bool(compare['statistical_gate'] and cr['interval'][1]<1 and arms[eta]['GMALA']['diagnostic_gate'] and arms[eta][family]['diagnostic_gate'])
            # Full family first-use calibration+confirmation proxies, archival cost exposed.
            def first_use(fam):
                cc=[x for x in costs if x['eta']==eta and x['family']==fam]
                total=sum(x['child_cpu']+x['analysis_cpu']+x['archive_cpu'] for x in cc)
                rr=allruns[fam];v=np.mean([score(r)/r['engine']['production_forces'] for r in rr])/len(rr)
                return total*v
            compare['first_use_cpu_proxy_ratio']=first_use('GMALA')/first_use(family)
            comparisons.append(compare)
    result={'status':'MB_SCOPED_ADVANTAGE' if all(c['practical_gate'] for c in comparisons) else 'NO_MB_METHOD_ADMISSION',
      'arms':arms,'comparisons':comparisons,'runs':len(costs),'selection_sha256':sha(root/'SELECTION.json'),
      'interpretation':'Finite-horizon variance/cost proxies. Two strata of one MB model; no molecular/physical-rate/MLIP extrapolation.'}
    (root/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    with (root/'COSTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
    print(json.dumps({'status':result['status'],'runs':len(costs),'comparisons':[{k:c[k] for k in ['eta','comparator','force_simultaneous','cpu_simultaneous','practical_gate']} for c in comparisons]},indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root');ap.add_argument('reference');a=ap.parse_args();main(a.root,a.reference)
