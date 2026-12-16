"""CI5 Bände VII-XII (detaillierte Datenbanken, IARC) - präregistrierte Organebene-Replikation (H6).
Dünndarm C17 (alle Histologien) und Positivkontrolle Kolon+Rektosigmoid+Rektum (C18-C20).
Register namentlich über die Bände verknüpft; nur Register in allen 6 Bänden mit vollständigen Altersgruppen 20-84,
ohne ethnische Untergruppen. Poisson mit Register x Alter als festen Effekten, Bandmitte linear getrennt für
20-49 und 50-84, Pearson-Skalierung, Differenz per z-Test. Hauptanalyse ohne US-Register (Überlappung mit SEER).
Eingabe: die sechs ZIP-Dateien CI5-VIId.zip ... CI5-XIId.zip (https://ci5.iarc.who.int -> Previous volumes -> Download)
im Ordner ../data/ci5/ oder Pfad als Argument:  python 03_ci5_H6.py C:/Users/.../Downloads
Ausgabe zusätzlich: ../data/ci5/ci5_vii_xii_si_crc_by_registry_age.csv
"""
import os,sys,zipfile,tempfile
_HERE=os.path.dirname(os.path.abspath(__file__))
_ZIPS=sys.argv[1] if len(sys.argv)>1 else os.path.join(_HERE,'..','data','ci5')
B=tempfile.mkdtemp()
for _v in ['VII','VIII','IX','X','XI','XII']:
    zipfile.ZipFile(os.path.join(_ZIPS,f'CI5-{_v}d.zip')).extractall(os.path.join(B,f'CI5-{_v}d'))
import os,re,csv,glob,collections,math,sys
import numpy as np
from scipy import stats
codes={'VII':(41,42,48,49),'VIII':(41,42,48,49),'IX':(41,42,48,49),'X':(41,42,48,49),'XI':(36,37,43,44),'XII':(42,43,53,54)}
mid={'VII':1990,'VIII':1995,'IX':2000,'X':2005,'XI':2010,'XII':2015}
def norm(s):
    s=s.strip().strip('"').strip(); s=s.lstrip('*+').strip(); s=re.sub(r'\(\s*\d{4}.*?\)\s*$','',s).strip(); s=re.sub(r'\s+',' ',s); return {'Ireland, Southern':'Ireland'}.get(s,s)
def rd(p): return open(p,encoding='latin-1').read().splitlines()
data={} # vol -> name -> {(site,age):[cases,py]}
def add(vol,name,site,age,c,py):
    a=data.setdefault(vol,{}).setdefault(name,collections.defaultdict(lambda:[0.0,0.0]))
    a[(site,age)][0]+=c; a[(site,age)][1]+=py
# VII
for vol,d,f in [('VII','CI5-VIId','CI5VII.csv'),('VIII','CI5-VIIId','CI5-VIII.csv')]:
    reg={}
    for l in rd(f'{B}/{d}/registry.txt'):
        m=re.match(r'\s*(\d+)\s*,?\s*(.*)',l)
        if m and m.group(2): reg[int(m.group(1))]=norm(m.group(2))
    for l in rd(f'{B}/{d}/{f}'):
        p=l.split(',');
        if len(p)<6: continue
        r,sx,site,age,c,py=map(float,p[:6]); add(vol,reg[int(r)],int(site),int(age),c,py)
for vol,d,rf in [('IX','CI5-IXd','registry.txt'),('X','CI5-Xd','registry.txt'),('XI','CI5-XId','registry_detailed.txt'),('XII','CI5-XIId','registry_detailed.txt')]:
    reg={}
    for l in rd(f'{B}/{d}/{rf}'):
        m=re.match(r'\s*(\d+)\s+(.*)',l)
        if m: reg[m.group(1)]=norm(m.group(2))
    for fp in glob.glob(f'{B}/{d}/*.csv'):
        rid=os.path.basename(fp)[:-4]
        if rid not in reg: continue
        for l in rd(fp):
            p=l.split(',')
            if len(p)<5: continue
            sx,site,age,c,py=map(float,p[:5]); add(vol,reg[rid],int(site),int(age),c,py)
vols=list(codes)
for v in vols: print(v,len(data[v]))
common=set.intersection(*[set(data[v]) for v in vols])
def ok(name):
    if ':' in name: return False
    for v in vols:
        si=codes[v][0]
        for age in range(5,18):
            if data[v][name][(si,age)][1]<=0: return False
    return True
common=sorted(n for n in common if ok(n))
print('common complete',len(common))
us=[n for n in common if n.startswith('USA')]; print('US',len(us))
nonus=[n for n in common if not n.startswith('USA')]
print(nonus)
def build(regs,sites_idx):
    rows=[]
    for n in regs:
        for v in vols:
            for age in range(5,18):
                c=sum(data[v][n][(codes[v][i],age)][0] for i in sites_idx)
                py=data[v][n][(codes[v][sites_idx[0]],age)][1]
                rows.append((n,age,mid[v],c,py))
    return rows
def fit(rows):
    tot=collections.Counter()
    for r in rows: tot[(r[0],r[1])]+=r[3]
    rows=[r for r in rows if tot[(r[0],r[1])]>0]
    strata=sorted({(r[0],r[1]) for r in rows}); si={s:i for i,s in enumerate(strata)}
    y=np.array([r[3] for r in rows]); off=np.log([r[4] for r in rows]); t=np.array([r[2]-2000 for r in rows],float)
    young=np.array([r[1]<=10 for r in rows])  # age idx 5..10 = 20-49
    S=np.array([si[(r[0],r[1])] for r in rows])
    # alternate: slopes via Newton, FE closed form
    b=np.zeros(2); fe=np.zeros(len(strata))
    for it in range(200):
        lin=np.where(young,b[0]*t,b[1]*t)
        e=np.exp(off+lin); fe=np.log(np.bincount(S,y,len(strata))/np.bincount(S,e,len(strata))+1e-300)
        mu=np.exp(fe[S]+off+lin)
        X=np.c_[np.where(young,t,0),np.where(young,0,t)]
        # profile Newton for slopes accounting FE: use full info with FE via Schur
        g=X.T@(y-mu)
        # Schur complement
        W=mu; sw=np.bincount(S,W,len(strata)); sx=np.vstack([np.bincount(S,W*X[:,k],len(strata)) for k in range(2)])
        H=X.T@(X*W[:,None]) - (sx/sw)@sx.T
        step=np.linalg.solve(H,g); b+=step
        if np.abs(step).max()<1e-10: break
    lin=np.where(young,b[0]*t,b[1]*t); e=np.exp(off+lin); fe=np.log(np.bincount(S,y,len(strata))/np.bincount(S,e,len(strata)))
    mu=np.exp(fe[S]+off+lin); df=len(y)-len(strata)-2; disp=((y-mu)**2/mu).sum()/df
    cov=np.linalg.inv(H)*disp; se=np.sqrt(np.diag(cov))
    f=lambda x:100*(math.exp(x)-1)
    out=[f"{f(b[k]):+.2f} ({f(b[k]-1.96*se[k]):.2f}; {f(b[k]+1.96*se[k]):.2f})" for k in range(2)]
    z=(b[0]-b[1])/math.sqrt(cov[0,0]+cov[1,1]-2*cov[0,1]); p=2*stats.norm.sf(abs(z))
    ny=int(y[young].sum()); no=int(y[~young].sum())
    return f"n {ny}/{no} | 20-49 {out[0]} | 50-84 {out[1]} | p={p:.3f} | disp {disp:.1f}"
nordic=('Denmark','Norway','Iceland','Netherlands','Finland','Sweden')
for lab,regs in [('main nonUS',nonus),('incl US',common),('nonUS excl DK/NO/IS/NL',[n for n in nonus if not any(n.startswith(x) for x in ('Denmark','Norway','Iceland','The Netherlands'))])]:
    print(lab,len(regs),'SI',fit(build(regs,[0])))
    if lab=='main nonUS': print(lab,'CRC',fit(build(regs,[1,2,3])))

# Export der analysierten Tabelle (Hauptanalyse ohne USA)
import csv as _csv
_out=os.path.join(_HERE,'..','data','ci5','ci5_vii_xii_si_crc_by_registry_age.csv')
with open(_out,'w',newline='') as _f:
    _w=_csv.writer(_f); _w.writerow(['registry','age_index_5_17_is_20_84','volume_mid','site','cases','person_years'])
    for _lab,_idx in (('small_intestine_C17',[0]),('colorectum_C18_C20',[1,2,3])):
        for _r in build(nonus,_idx): _w.writerow([_r[0],_r[1],_r[2],_lab,_r[3],_r[4]])
print('geschrieben:',os.path.abspath(_out))
