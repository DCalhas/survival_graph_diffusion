import sys

sys.path.append("../../")

import os

import argparse

import pandas as pd

from autocurve.genetics.prs import read_score, associate

parser=argparse.ArgumentParser(prog='RateMapPRS', description='Association of a polygenic score (plink2 sscore) with the primary rate-map phenotypes, A1 covariates.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dir', type=str, required=True, action='store', help='rate-map GWAS folder with pheno.plink and covar_A1.plink; writes prs_assoc.csv')
parser.add_argument('-s', '--score', type=str, required=True, action='store', help='plink2 sscore file (e.g. APOE-free AD score)')
parser.add_argument('-P', '--phenos', type=str, nargs='+', default=["rm_tau_int", "rm_vol_int"], action='store')

options=parser.parse_args()

d=options.dir
score=options.score
phenos=options.phenos

ph=pd.read_csv(os.path.join(d, "pheno.plink"), sep="\t")
cv=pd.read_csv(os.path.join(d, "covar_A1.plink"), sep="\t").drop(columns=["#FID"])
m=ph.merge(cv, on="IID").merge(read_score(score), on="IID")
m["PRS"]=(m.PRS - m.PRS.mean()) / m.PRS.std()
covs=[c for c in cv.columns if c!="IID"]

out=[]
for p in phenos:
	r=associate(m, p, covs)
	out.append(dict(pheno=p, n=r["n"], beta=round(r["beta"], 4), se=round(r["se"], 4), p=float(f"{r['p']:.3e}")))
res=pd.DataFrame(out)
res.to_csv(os.path.join(d, "prs_assoc.csv"), index=False)
print(res.to_string(index=False))
