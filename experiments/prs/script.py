import sys

sys.path.append("../../")

import os

import argparse

import pandas as pd

from autocurve.genetics.prs import read_score, associate

parser=argparse.ArgumentParser(prog='PRSAssoc', description='Association of the AD polygenic scores (full, APOE-free) with the GWAS phenotypes, same covariates as the GWAS.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-g', '--gwas', type=str, required=True, action='store', help='GWAS folder with pheno.plink and covar.plink')
parser.add_argument('-s', '--scores', type=str, required=True, action='store', help='folder with <tag>.sscore')
parser.add_argument('-t', '--tags', type=str, nargs='+', default=["full", "noapoe"], action='store')
parser.add_argument('-o', '--out', type=str, required=True, action='store', help='output csv')

options=parser.parse_args()

gwas=options.gwas
scores=options.scores
tags=options.tags
out=options.out

ph=pd.read_csv(os.path.join(gwas, "pheno.plink"), sep="\t")
cv=pd.read_csv(os.path.join(gwas, "covar.plink"), sep="\t")
df=ph.merge(cv, on="IID")
covs=[c for c in cv.columns if c not in ("#FID", "IID")]

res=[]
for tag in tags:
	m=df.merge(read_score(os.path.join(scores, tag + ".sscore")), on="IID")
	m["PRS"]=(m.PRS - m.PRS.mean()) / m.PRS.std()
	for p in [c for c in ph.columns if c.endswith("_int")]:
		r=associate(m, p, covs)
		res.append(dict(score=tag, pheno=p.replace("_int", ""), n=r["n"], beta=round(r["beta"], 4), se=round(r["se"], 4),
						p=float(f"{r['p']:.3e}"), partial_r2=round(r["partial_r2"], 4)))
res=pd.DataFrame(res)
res.to_csv(out, index=False)
print(res.to_string(index=False))
