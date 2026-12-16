"""Organebene-Replikation (H6) in USCS, NORDCAN und NKR - gleiche Poisson-Trendanalyse für alle Quellen.
Modell: Fälle ~ Poisson, log(mu) = Altersgruppe (Faktor) + Jahr x (20-49) + Jahr x (50-84) + log(Bevölkerung),
2020 ausgeschlossen, Überdispersion per Pearson-Skalierung (phi = chi2/df). Differenz EO - LO per Wald-z-Test.
Eingabe: CSV mit genau den Spalten  year, age_lo, cases, population
  (age_lo = Untergrenze der 5-Jahres-Altersgruppe: 20, 25, ..., 80; eine Zeile je Jahr x Altersgruppe)
Aufruf:  python 04_registry_trends_H6.py DATEI.csv [--from 2001] [--to 2023] [--eo-min 25] [--keep2020]
  USCS:    Hauptanalyse --from 2001 --to 2023 --eo-min 25 (20-24 in vielen Jahren unterdrückt)
  NORDCAN: --from 1990 --to 2024 ;  NKR: --from 1989 --to 2024
Wie die CSV-Dateien entstehen: siehe ANLEITUNG.md, Abschnitt 4.
"""
import sys, math, argparse, numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
ap=argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--from',dest='y0',type=int)
ap.add_argument('--to',dest='y1',type=int); ap.add_argument('--eo-min',type=int,default=20); ap.add_argument('--keep2020',action='store_true')
a=ap.parse_args()
d=pd.read_csv(a.csv)
d=d[(d.age_lo>=a.eo_min)&(d.age_lo<=80)]
if a.y0: d=d[d.year>=a.y0]
if a.y1: d=d[d.year<=a.y1]
if not a.keep2020: d=d[d.year!=2020]
d=d[d.population>0].copy()
d['eo']=(d.age_lo<50).astype(int); t=d.year-2000
X=pd.get_dummies(d.age_lo.astype(str),prefix='age',drop_first=False).astype(float)
X['t_eo']=t*d.eo; X['t_lo']=t*(1-d.eo)
m=sm.GLM(d.cases,X,family=sm.families.Poisson(),offset=np.log(d.population)).fit(scale='X2')
b,V=m.params,m.cov_params(); pc=lambda v:100*(math.exp(v)-1)
print(f'Datei {a.csv}: Jahre {d.year.min()}-{d.year.max()}{"" if a.keep2020 else " ohne 2020"}, Dispersion phi={m.scale:.2f}')
for k,lab in (('t_eo',f'{a.eo_min}-49'),('t_lo','50-84')):
    se=math.sqrt(V.loc[k,k]); n=int(d.cases[d.eo==(k=='t_eo')].sum())
    print(f'  {lab}: n={n}  {pc(b[k]):+.2f} %/J ({pc(b[k]-1.96*se):.2f}; {pc(b[k]+1.96*se):.2f})')
z=(b.t_eo-b.t_lo)/math.sqrt(V.loc['t_eo','t_eo']+V.loc['t_lo','t_lo']-2*V.loc['t_eo','t_lo'])
print(f'  Differenz EO-LO p={2*stats.norm.sf(abs(z)):.3f}')
