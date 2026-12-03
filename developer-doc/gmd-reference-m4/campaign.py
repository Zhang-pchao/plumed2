"""Prespecified two-stratum MB experiment; independent calibration/confirmation."""
import argparse,json,os
from pathlib import Path
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core import Parameters,execute,score,sha,BIN

def candidates(eta):
    p=Parameters(eta=eta,method=5)
    hs=(.0005,.001,.002,.004,.008,.016);metrics=(.5,1.,2.)
    return {
      'GMALA':[replace(p,h=h,alpha=a,gate=g,metric=m) for h in hs+(.032,.064,.128) for a in (.5,1.,2.,4.) for g in (0,1) for m in metrics],
      'MALA':[replace(p,method=0,alpha=0.,h=h,metric=m) for h in hs+(.032,.064) for m in metrics],
      'LLMALA':[replace(p,method=6,alpha=0.,h=h,metric=m) for h in hs+(.032,.064,.128,.256) for m in metrics],
      'VMALA':[replace(p,method=2,alpha=0.,h=h,mobility=c,metric=m) for h in hs for c in (1.,4.,16.) for m in metrics],
      'HMC':[replace(p,method=3,alpha=0.,h=h,length=l,metric=m) for h in (.02,.04,.08,.12,.16) for l in (1,2,4,8,16,32,64) for m in metrics],
      'C0':[replace(p,method=4,alpha=0.,h=h,gamma=g,metric=m) for h in (.0025,.005,.01,.02) for g in (.1,.3,1.,3.,10.,30.) for m in metrics]}

def task(args):return execute(*args)
def run(root,workers,stage,production):
    root=Path(root)
    if stage=='calibrate':root.mkdir(parents=True,exist_ok=False)
    source={f.name:sha(f) for f in BIN.parent.glob('*') if f.is_file() and not f.name.endswith('.orig')}
    if stage=='calibrate':
        protocol={'source_sha256':source,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'workers':workers,
          'production_force_budget':production,'burn_force_budget':2**16,'repeats':2,'replicas_per_repeat':4,
          'seed_policy':'410000000 + model*10000000 + family*1000000 + setting*100 + replica; confirmation starts510000000',
          'all_endpoints':'Streaming weighted sufficient statistics, 1024 fine blocks. Sparse trace is diagnostic only.'}
        (root/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
        selections={}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for mi,eta in enumerate((0.,.5)):
                selections[str(eta)]={}
                for fi,(family,settings) in enumerate(candidates(eta).items()):
                    tasks=[(root/f'eta{eta}'/'calibration'/family/f'c{ci:03d}'/f'r{ri:02d}',p,
                      410000000+mi*10000000+fi*1000000+ci*100+ri,production,2**16,False)
                      for ci,p in enumerate(settings) for ri in range(8)]
                    rr=list(pool.map(task,tasks,chunksize=1));ss=np.array([score(r) for r in rr]).reshape(len(settings),8)
                    support=[]
                    for ci in range(len(settings)):
                        runs=rr[8*ci:8*ci+8]
                        good=all('failure' not in r and r['engine']['invalid']==0 for r in runs)
                        if good:
                            counts=np.sum([r['result']['region_counts'] for r in runs],axis=0)
                            good=bool(min(counts)>=100 and min(r['result']['region_transitions'] for r in runs)>=10)
                        support.append(good)
                    means=ss.mean(axis=1);eligible=np.where(support,means,np.inf)
                    index=int(np.argmin(eligible if any(support) else means))
                    rank=[int(np.flatnonzero(np.argsort(ss[:,k:k+4].mean(axis=1))==index)[0])+1 for k in (0,4)]
                    chosen={'candidate':index,'parameters':asdict(settings[index]),'scores':ss.tolist(),'support':support,
                      'selected_repeat_rank':rank,'selection_screen':bool(support[index] and max(rank)<=int(np.ceil(len(settings)/3)))}
                    selections[str(eta)][family]=chosen
                    print('SELECT',eta,family,index,rank,'eligible',sum(support),'/',len(settings),'screen',chosen['selection_screen'],flush=True)
        for eta,s in selections.items():
            pp=replace(Parameters(**s['GMALA']['parameters']),alpha=0.)
            s['ZERO']={'parameters':asdict(pp),'selection_screen':s['GMALA']['selection_screen'],'rule':'Exact candidate settings with alpha=0; no reselection'}
        (root/'SELECTION.json').write_text(json.dumps(selections,indent=2)+'\n')
        (root/'SELECTION.sha256').write_text(sha(root/'SELECTION.json')+'\n')
        (root/'CALIBRATION_COMPLETE.json').write_text(json.dumps({'runs':sum(len(v) for v in candidates(0).values())*16,'status':'executed'})+'\n')
    else:
        if sha(root/'SELECTION.json')!=(root/'SELECTION.sha256').read_text().strip():raise ValueError('Selection changed')
        if source!=json.loads((root/'PROTOCOL.json').read_text())['source_sha256']:raise ValueError('Source changed')
        selections=json.loads((root/'SELECTION.json').read_text());tasks=[]
        for mi,(eta,selected) in enumerate(selections.items()):
            for fi,(family,ch) in enumerate(selected.items()):
                p=Parameters(**ch['parameters'])
                for ri in range(32):
                    tasks.append((root/f'eta{eta}'/'confirmation'/family/f'r{ri:02d}',p,
                      510000000+mi*10000000+fi*1000000+ri,production,2**18,True))
        with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(task,tasks,chunksize=1))
        (root/'CONFIRMATION_COMPLETE.json').write_text(json.dumps({'runs':len(tasks),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'status':'executed'})+'\n')
        print('CONFIRMATION COMPLETE',len(tasks),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['calibrate','confirm']);ap.add_argument('output');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--production',type=int,required=True)
    a=ap.parse_args();run(a.output,a.workers,a.stage,a.production)
