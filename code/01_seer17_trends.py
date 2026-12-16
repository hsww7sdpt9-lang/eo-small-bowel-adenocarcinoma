"""SEER 17 (Nov 2025 Sub, 2000-2023): Gegenrechnung der Joinpoint-Ergebnisse ohne Joinpoint-Software.
Log-lineares Modell ohne Knick (0 Joinpoints) wie in Joinpoint: WLS auf log(altersstand. Rate),
Gewicht = (Rate/SE)^2, 2020 ausgeschlossen, KI parametrisch (t, df = n-2).
Stimmt exakt mit Joinpoint ueberein, wo Joinpoint 0 Knicke gewaehlt hat; wo Joinpoint einen
Knick gewaehlt hat (NET 50-84, KRK, Fernstadium 50-84, Ampulle), ist der Wert hier die
Steigung ohne Knick und NICHT die AAPC - zum Vergleich dient dann die .jpo-Session.
Zusaetzlich: Differenz EO - LO (z-Test der beiden Steigungen, unabhaengige Gruppen).
"""
import os, math, numpy as np, pandas as pd
from scipy import stats
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','seer17')
def load(fn):
    d=pd.read_csv(os.path.join(D,fn)); c=list(d.columns)
    d=d.rename(columns={c[0]:'age',c[-7]:'year','Age-Adjusted Rate':'rate','Standard Error':'se','Count':'n'})
    if len(c)==9: d=d.rename(columns={c[1]:'grp'})
    else: d['grp']='alle'
    return d
def fit(g,excl2020=True):
    g=g[(g.year!=2020) if excl2020 else g.year>0]; g=g[g.rate>0]
    x=g.year.values.astype(float); yv=np.log(g.rate.values); w=(g.rate.values/g.se.values)**2
    X=np.c_[np.ones_like(x),x]; XtW=X.T*w; beta=np.linalg.solve(XtW@X,XtW@yv)
    r=yv-X@beta; s2=(w*r**2).sum()/(len(x)-2); cov=s2*np.linalg.inv(XtW@X)
    return beta[1],math.sqrt(cov[1,1]),len(x)-2,int(g.n.sum())
pc=lambda b:100*(math.exp(b)-1)
def report(fn,title,excl2020=True):
    d=load(fn); print(f'\n=== {title}  [{fn}]{"" if excl2020 else "  (mit 2020)"}')
    for grp,gg in d.groupby('grp',sort=False):
        res={}
        for age,g in gg.groupby('age'):
            b,se,df,n=fit(g,excl2020); t=stats.t.ppf(.975,df); p=2*stats.t.sf(abs(b/se),df); res[age]=(b,se)
            print(f'  {grp:28s} {age}: n={n:6d}  APC {pc(b):+.2f} % ({pc(b-t*se):.2f}; {pc(b+t*se):.2f}), p={p:.3f}')
        (b1,s1),(b2,s2)=res['20-49 years'],res['50-84 years']; z=(b1-b2)/math.hypot(s1,s2)
        print(f'  {grp:28s} Differenz EO-LO: {100*(b1-b2):+.2f} PP, p={2*stats.norm.sf(abs(z)):.3f}')
report('eo_sba_jp_primary.csv','Adenokarzinom Duenndarm + Ampulle (Primaeranalyse)')
report('eo_sba_jp_primary.csv','Sensitivitaet 6: Adenokarzinom mit 2020',excl2020=False)
report('eo_net_jp.csv','Duenndarm-NET')
report('eo_crc_jp.csv','Positivkontrolle kolorektales AC')
report('eo_sba_stage_jp.csv','AC nach Stadium 2004-2023')
report('eo_sba_subsite_jp.csv','AC nach Subsite')
report('eo_ibm_jp.csv','AC-Mortalitaet (IBM) 2006-2023')
