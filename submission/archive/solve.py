import numpy as np
import scipy.linalg as la
import scipy.special as sp
import scipy.sparse as sparse
import scipy.sparse.linalg as sla
import os,json,sys,time,multiprocessing as mp
pc=1828
id=int(sys.argv[1]);sm=len(sys.argv)>3
def sample(j):
 rng=np.random.default_rng([pc,id,j])
 return j,work(j,rng)
def finish(n):
 fn=sys.argv[2]
 def dump():
  with open(fn+'.part','w') as f:json.dump(dict(pc=pc,task=id,target=n,samples=rows),f,allow_nan=False,default=lambda x:x.tolist())
  os.replace(fn+'.part',fn)
 rows={};last=time.time()
 if sm:
  j,y=sample(0); rows[j]=y
 else:
  with mp.get_context('fork').Pool(min(n,{4355:8,5460:32,4490:48,1965:16,2612:16}.get(pc,128))) as pool:
   for j,y in pool.imap_unordered(sample,range(n),chunksize=1):
    rows[j]=y
    if len(rows)==1 or time.time()-last>600:dump();last=time.time()
 dump()
def work(j,rng):
 yb=pc==1828;Z=70 if yb else 55
 core=2 if yb else 1
 h=[.006,.003,.0015,.00075][id%4]
 r=np.arange(h,10 if sm else (60+40*(id//4)),h)
 k=1.1+.9*(j%64)/63
 v=-(core+(Z-core)*np.exp(-k*r))/r
 def state(l,n):
  a,b=la.eigh_tridiagonal(v+1/h**2+l*(l+1)/(2*r*r),np.full(len(r)-1,-.5/h**2),select='i',select_range=(0,n-1))
  return a,b*np.sign(b[0])
 e,s=state(0,7);ea=e[5];a=s[:,5]
 if yb:
  d,u=state(2,3);eb=d[2];b=u[:,2]
 else:eb=e[6];b=s[:,6]
 ep,p=state(1,10 if sm else 32)
 # Finite-radius contact probe via symmetrized radial momentum matrix element
 R=[.012,.024,.048,.096][j//64]
 rho=np.exp(-(r/R)**2)/(np.pi**1.5*R**3)
 def weak(u):
  return .5*((rho*u)@np.gradient(p,h,axis=0)-(rho*np.gradient(u,h))@p)
 left=(b*r)@p*weak(a)/(ea-ep)
 right=np.zeros_like(left) if yb else -(a*r)@p*weak(b)/(eb-ep)
 return dict(Z=Z,h=h,k=k,R=R,ea=ea,eb=eb,p=ep,first=left,second=right,partial_sums=np.cumsum(left+right))
finish(256)
