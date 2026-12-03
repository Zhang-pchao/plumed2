"""Independent NumPy MB reference, quadrature and local-mechanism oracle."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre,exp1
from scipy.optimize import root
A=np.array([-200.,-100,-170,15]);a=np.array([-1.,-1,-6.5,.7]);b=np.array([0.,0,11,.6]);c=np.array([-10.,-10,-6.5,.7])
centers=np.array([[1.,0],[0,.5],[-.5,1.5],[-1,1]])
TOL=np.array([.01,.01,.02,.02,.05])

def potential(q,derivatives=False):
    q=np.asarray(q);d=q[...,None,:]-centers;x,y=d[...,0],d[...,1]
    t=A*np.exp(a*x*x+b*x*y+c*y*y)
    U=(t.sum(axis=-1)+146.7)/20
    if not derivatives:return U
    gx=2*a*x+b*y;gy=b*x+2*c*y
    grad=np.stack([(t*gx).sum(axis=-1),(t*gy).sum(axis=-1)],axis=-1)/20
    H=np.empty(q.shape[:-1]+(2,2))
    H[...,0,0]=(t*(gx*gx+2*a)).sum(axis=-1)/20
    H[...,1,1]=(t*(gy*gy+2*c)).sum(axis=-1)/20
    H[...,0,1]=H[...,1,0]=(t*(gx*gy+b)).sum(axis=-1)/20
    return U,grad,H

def observables(q,U=None):
    q=np.asarray(q);x,y=q[...,0],q[...,1]
    if U is None:U=potential(q)
    return np.stack([y>=1,(y<1)&(x>=0),x,y,U],axis=-1)

def quadrature(n=192,R=4.,eta=0.):
    z,w=roots_legendre(n);total=np.zeros(11)
    # Exact split at discontinuities, same domain with different independent grids.
    for xl,xh in [(-1-R,0),(0,-1+R)]:
        for yl,yh in [(1-R,1),(1,1+R)]:
            x=(xl+xh)/2+(xh-xl)/2*z;y=(yl+yh)/2+(yh-yl)/2*z
            X,Y=np.meshgrid(x,y,indexing='ij');q=np.stack([X,Y],axis=-1)
            U=potential(q);o=observables(q,U)
            ww=w[:,None]*w[None,:]*(xh-xl)*(yh-yl)/4*np.exp(-(1-eta)*U)
            total[0]+=ww.sum();total[1:6]+=(ww[...,None]*o).sum(axis=(0,1));total[6:]+=(ww[...,None]*o*o).sum(axis=(0,1))
    means=total[1:6]/total[0];var=total[6:]/total[0]-means*means
    regions=[means[0],means[1],1-means[0]-means[1]]
    return {'n':n,'R':R,'eta':eta,'Z':total[0],'mean':means.tolist(),'variance':var.tolist(),
            'regions':regions,'free_energy_contrasts':(-np.log(np.array(regions[1:])/regions[0])).tolist()}

def main(out):
    start=time.process_time();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    points=[]
    for q in [[-.56,1.44],[.62,.03],[-.05,.47],[-.82,.62],[.21,.29]]:
        sol=root(lambda x:potential(x,True)[1],q,jac=lambda x:potential(x,True)[2],tol=1e-12)
        u,g,H=potential(sol.x,True);eig=np.linalg.eigvalsh(H)
        assert np.linalg.norm(g)<1e-8
        item={'q':sol.x.tolist(),'U':float(u),'V':float(u*20-146.7),'gradient_norm':float(np.linalg.norm(g)),
              'hessian_eigenvalues':eig.tolist(),'index':int(sum(eig<0))}
        if item['index']==1:
            E=np.array([[0,1],[-1,0]])
            item['unstable_drift']={}
            for alpha in [0,.5,1,2,4]:
                item['unstable_drift'][str(alpha)]=float(max(np.linalg.eigvals((-np.eye(2)+alpha*E)@H).real))
        points.append(item)
    levels=[quadrature(n,R,eta) for eta in [0.,.5] for n,R in [(96,3.),(192,4.),(320,4.),(384,5.)]]
    checks={}
    for eta in [0.,.5]:
        qq=[x for x in levels if x['eta']==eta]
        delta=max(np.max(abs(np.array(x['mean'])-qq[-1]['mean'])) for x in qq[-3:])
        dz=max(abs(x['Z']/qq[-1]['Z']-1) for x in qq[-3:])
        # Outside the centered R-square: V>=15exp(.4r^2)-470.
        s=1-eta;tail=np.pi/.4*np.exp(s*(470-146.7)/20)*exp1(s*.75*np.exp(.4*4**2))
        checks[str(eta)]={'max_mean_difference':float(delta),'max_partition_relative_difference':float(dz),
                         'outside_R4_partition_upper_bound':float(tail),'pass':bool(delta<1e-9 and dz<1e-9 and tail/qq[-1]['Z']<1e-12)}
    assert all(x['pass'] for x in checks.values())
    result={'status':'PASS','definition':'U=(standard V+146.7)/20; reduced kBT=1',
      'points':points,'quadrature':levels,'convergence':checks,'physical':levels[3],
      'observables':['P(y>=1)','P(y<1,x>=0)','x','y','U'], 'tolerances':TOL.tolist(),
      'free_energy_tolerance':.05,'cpu_seconds':time.process_time()-start,
      'tail_note':'Partition bound rigorous analytically; quadrature convergence is numerical. Moment tail terms are negligible under the same super-exponential envelope.'}
    (out/'REFERENCE.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output');main(ap.parse_args().output)
