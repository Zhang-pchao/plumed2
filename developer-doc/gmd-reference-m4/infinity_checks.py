"""Zero acceptance saturation is distinguished from invalid proposal states."""
import argparse,json,subprocess,math
from pathlib import Path
from core import Parameters,configure,BIN

def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for lr,u,valid,expected in [('-inf',.5,1,[0,0,1]),('-inf',0.,1,[0,0,1]),('-inf',.5,0,[0,1,0]),
       ('nan',.5,1,[0,1,0]),('inf',.5,1,[0,1,0]),('-1',.5,1,[0,0,0]),('1',.5,1,[1,0,0]),('0',0.,1,[1,0,0])]:
        result=list(map(int,subprocess.check_output([str(BIN),'--acceptance',lr,str(u),str(valid)],text=True).split()))
        assert result==expected,(lr,result,expected)
        rows.append({'log_ratio':lr,'uniform':u,'valid_state':valid,'accepted_invalid_zero':result})
    p=Parameters(method=6,eta=.5,h=.032,metric=2.);cfg=out/'input';configure(cfg,p,1,cycles=100,burn_cycles=0)
    point=list(map(float,subprocess.check_output([str(BIN),'--point',str(cfg),'24','-4'],text=True).split()))
    logs=list(map(float,subprocess.check_output([str(BIN),'--density',str(cfg),'-.95','1.55','24','-4','1'],text=True).split()))
    assert all(map(math.isfinite,point)) and math.isfinite(logs[0]) and logs[1]==-math.inf
    result={'status':'PASS','decisions':rows,'finite_extreme_point_energy':point[0],
      'reverse_log_density_saturates_negative_infinity':True,'scope':'Diagnostic semantics only; proposals and acceptance arithmetic are unchanged. Positive infinity remains conservatively ineligible.'}
    (out/'INFINITY_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output');main(ap.parse_args().output)
