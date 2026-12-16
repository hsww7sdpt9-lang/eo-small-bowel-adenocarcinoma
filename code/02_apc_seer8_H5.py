"""H5 - Alters-Perioden-Kohorten-Modell (SEER 8, 1979-2023), Adenokarzinom Duenndarm + Ampulle.
Poisson-APC, Holford-Parametrisierung; Kenngroessen nach Rosenberg et al. (Net Drift, Local Drifts,
Kohorten-RR entlang des Drifts). Danach der praeregistrierte H5-Test: gepooltes RR der Kohorten
>=1980 (Mitten 1984-1999) gegen Referenzkohorte 1950 (Mitte 1949), GLS mit voller Kovarianz,
einseitig (RR > 1). Sensitivitaet: Referenz 1959.
Aufruf: python 02_apc_seer8_H5.py            (unskaliert, so wurde H5 am 16.12. gerechnet)
        python 02_apc_seer8_H5.py --skaliert (SE x sqrt(Deviance/df)=1,01, so wurden Net Drift/Local Drifts am 05.12. gerechnet)
Eingabe: ../data/seer8/eo_apc_seer8.csv  (SEER*Stat Rate-Session, Crude Rate, Count, Population)
"""
import csv, math, os, sys, numpy as np
SKAL='--skaliert' in sys.argv   # SE mit sqrt(Deviance/df) skalieren (so in den Werten vom 05.12.)
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__))
R=[]
for r in csv.DictReader(open(os.path.join(HERE,'..','data','seer8','eo_apc_seer8.csv'),encoding='utf-8-sig')):
    a=r['Age recode with <1 year olds and 90+']
    try: lo=int(a.split('-')[0])
    except: continue
    if 20<=lo<=80: R.append((lo,int(r['Period 5yr 1979-2023'][:4]),int(r['Count'].replace(',','')),int(r['Population'].replace(',',''))))
R=np.array(R,float); A=np.array(sorted(set(R[:,0]))); P=np.array(sorted(set(R[:,1])))
na,nP=len(A),len(P); nC=na+nP-1
ai=np.searchsorted(A,R[:,0]); pi=np.searchsorted(P,R[:,1]); ci=pi-ai+na-1
y=R[:,2]; off=np.log(R[:,3])
print(f'Faelle gesamt {int(y.sum())}, davon 20-49: {int(y[R[:,0]<50].sum())}; Altersgruppen {na}, Perioden {nP}, Kohorten {nC}')
def onehot(idx,n): M=np.zeros((len(idx),n)); M[np.arange(len(idx)),idx]=1; return M
def orth(n):
    x=np.arange(n)-(n-1)/2; M=np.eye(n)-1/n; M=M-np.outer(x,x)/(x@x)
    U,s,Vt=np.linalg.svd(M); return U[:,:n-2]
Ua,Up,Uc=orth(na),orth(nP),orth(nC)
X=np.c_[np.ones(len(R)),ai-(na-1)/2,pi-(nP-1)/2,onehot(ai,na)@Ua,onehot(pi,nP)@Up,onehot(ci,nC)@Uc]
b=np.zeros(X.shape[1]); b[0]=math.log(y.sum()/R[:,3].sum())
for _ in range(100):
    eta=X@b+off; mu=np.exp(eta); b=np.linalg.solve(X.T@(X*mu[:,None]),X.T@(mu*(eta-off+(y-mu)/mu)))
mu=np.exp(X@b+off); V=np.linalg.inv(X.T@(X*mu[:,None]))
dev=2*np.sum(np.where(y>0,y*np.log(np.where(y>0,y,1)/mu),0)-(y-mu)); df=len(y)-X.shape[1]
if SKAL: V=V*dev/df
print('Varianz skaliert mit Deviance/df' if SKAL else 'Varianz unskaliert (Poisson)')
print('Deviance',round(dev,1),'df',df,'Dispersion',round(((y-mu)**2/mu).sum()/df,2))
f=lambda v:100*(math.exp(v/5)-1)          # log-Steigung pro 5 J -> %/Jahr
nd=b[2]; s=math.sqrt(V[2,2])
print('Net Drift %/J',round(f(nd),2),f'({f(nd-1.96*s):.2f}; {f(nd+1.96*s):.2f})','p',round(2*stats.norm.sf(abs(nd/s)),3))
xpc=np.arange(nP)-(nP-1)/2; wts=xpc/(xpc@xpc); LD=[]
for a in range(na):
    G=np.zeros(len(b))
    for p in range(nP): G+=wts[p]*np.r_[1,a-(na-1)/2,p-(nP-1)/2,Ua[a],Up[p],Uc[p-a+na-1]]
    v=G@b; se=math.sqrt(G@V@G); LD.append(G)
    print(f'  Local Drift {int(A[a])}-{int(A[a])+4}: {f(v):+.2f} ({f(v-1.96*se):.2f}; {f(v+1.96*se):.2f})')
Gm=np.array(LD); Gm=Gm-Gm.mean(0); L=Gm[:-1]; est=L@b
print('Test Local Drifts alle gleich: p',round(stats.chi2.sf(est@np.linalg.solve(L@V@L.T,est),np.linalg.matrix_rank(L)),4))
ic=slice(3+(na-2)+(nP-2),len(b)); ip=slice(3+(na-2),3+(na-2)+(nP-2))
W=b[ic]@np.linalg.solve(V[ic,ic],b[ic]); print('Kohorten-Abweichungen chi2',round(W,1),'df',nC-2,'p',round(stats.chi2.sf(W,nC-2),4))
W=b[ip]@np.linalg.solve(V[ip,ip],b[ip]); print('Perioden-Abweichungen p',round(stats.chi2.sf(W,nP-2),3))
cms=[int(P[0]+2-(A[-1]+2)+5*k) for k in range(nC)]   # Kohortenmitten 1899..1999
def G_rr(k,kref):
    G=np.zeros(len(b)); G[2]=k-kref; G[ic]=Uc[k]-Uc[kref]; return G
for ref in (1949,1959):
    kref=cms.index(ref); print(f'\nKohorten-RR (Referenz {ref}):')
    for k in range(nC):
        if cms[k]>=1959:
            G=G_rr(k,kref); v=G@b; se=math.sqrt(G@V@G)
            print(f'  {cms[k]}: {math.exp(v):.2f} ({math.exp(v-1.96*se):.2f}-{math.exp(v+1.96*se):.2f})')
    ks=[k for k in range(nC) if cms[k]>=1984]
    L=np.array([G_rr(k,kref) for k in ks]); est=L@b; S=L@V@L.T; Si=np.linalg.inv(S); one=np.ones(len(ks))
    pooled=(one@Si@est)/(one@Si@one); sp=math.sqrt(1/(one@Si@one))
    print(f'  H5 gepoolt (GLS, Kohorten {cms[ks[0]]}-{cms[ks[-1]]}): RR {math.exp(pooled):.2f} ({math.exp(pooled-1.96*sp):.2f}-{math.exp(pooled+1.96*sp):.2f}), einseitig p={stats.norm.sf(pooled/sp):.3f}')
    W=est@Si@est; print(f'  gemeinsamer Wald-Test (alle RR=1): p={stats.chi2.sf(W,len(ks)):.3f}')
    yc=[int(y[ci==k].sum()) for k in ks]; print('  Faelle je Kohorte:',dict(zip([cms[k] for k in ks],yc)))
ks=[k for k in range(nC) if cms[k]>=1969]; kref=cms.index(1949)
for nm,LL in (('Kohorten >=1969 RR=1',np.array([G_rr(k,kref) for k in ks])),('Kohorten >=1969 Abweichung vom Drift=0',np.array([np.r_[np.zeros(ic.start),Uc[k]-Uc[kref]] for k in ks]))):
    est=LL@b; print('Sensitivitaet',nm,'p',round(stats.chi2.sf(est@np.linalg.solve(LL@V@LL.T,est),len(ks)),3))
